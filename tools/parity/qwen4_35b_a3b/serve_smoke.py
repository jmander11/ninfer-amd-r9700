"""Qualify Qwen4 JSON/SSE on an isolated, private localhost server under the GPU helper."""

from __future__ import annotations

import argparse
import json
import math
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

MODEL, ALIAS, ECHO = "qwen4-35b-a3b", "qwen4-preview", "informational-other-model"
CHAT, RESPONSES, MESSAGES = "/v1/chat/completions", "/v1/responses", "/v1/messages"
SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string", "enum": ["Paris"]}},
    "required": ["city"],
    "additionalProperties": False,
}
CITY = {"city": "Paris"}
PROMPT = 'Return {"city":"Paris"} as JSON.'
TOOL = {"name": "record_city", "description": "Record the specified city", "parameters": SCHEMA}
TOOL_PROMPT = "Call record_city for Paris, then stop."
LONG = "List positive integers 1 through 100 in order, separated by spaces, without other words."


def turns(text):
    return [{"role": "user", "content": text}]


class Smoke:
    def __init__(self, base, out):
        self.base, self.out = base, out
        self.expected = []

    def fetch(self, path, body=None):
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        data = None if body is None else json.dumps({"model": ECHO, **body}).encode()
        return urllib.request.urlopen(
            urllib.request.Request(self.base + path, data, headers), timeout=90
        )

    def request(self, path, body=None, name=None):
        with self.fetch(path, body) as reply:
            assert reply.headers.get_content_type() == "application/json"
            raw = reply.read()
        if name:
            (self.out / f"{name}.json").write_bytes(raw)
        return json.loads(raw)

    def reject(self, name, path, body, message, code=None, param=None):
        try:
            self.request(path, body)
        except urllib.error.HTTPError as e:
            with e:
                assert e.code == 400 and e.headers.get_content_type() == "application/json", (
                    path,
                    e.code,
                )
                actual = json.load(e)
            expected = {"error": {"type": "invalid_request_error", "message": message}}
            if path == MESSAGES:
                expected["type"] = "error"
            else:
                expected["error"].update(code=code, param=param)
            assert actual == expected, (name, actual, expected)
            (self.out / f"{name}.error.json").write_text(json.dumps(actual) + "\n")
        else:
            raise AssertionError(f"{name}: unsupported options accepted")

    def stream(self, name, path, body):
        with self.fetch(path, {**body, "stream": True}) as reply:
            assert reply.headers.get_content_type() == "text/event-stream"
            raw = reply.read()
        (self.out / f"{name}.sse").write_bytes(raw)
        frames = []
        wire = raw.decode().replace("\r\n", "\n")
        assert wire.endswith("\n\n"), wire[-200:]
        for frame in wire.removesuffix("\n\n").split("\n\n"):
            lines = frame.splitlines()
            if path == CHAT:
                assert len(lines) == 1 and lines[0].startswith("data: "), frame
            else:
                assert (
                    len(lines) == 2
                    and lines[0].startswith("event: ")
                    and lines[1].startswith("data: ")
                ), frame
            frames.append(
                lines[-1][6:] if lines[-1] == "data: [DONE]" else json.loads(lines[-1][6:])
            )
            if path != CHAT:
                assert lines[0][7:] == frames[-1]["type"], frame
        if path == CHAT:
            assert frames.pop() == "[DONE]"
        return frames

    def account(
        self, usage, effort, limit, stopped, *, budget=False, tools=False, named_prompt=None
    ):
        if "prompt_tokens" in usage:
            inputs, outputs = usage["prompt_tokens"], usage["completion_tokens"]
        else:
            inputs, outputs = usage["input_tokens"], usage["output_tokens"]
        assert (
            type(inputs) is int and type(outputs) is int and inputs > 0 and 0 < outputs <= limit
        ), usage
        assert outputs < limit if stopped else outputs == limit, usage
        if named_prompt is not None:
            assert inputs == named_prompt, usage
        if "total_tokens" in usage:
            assert usage["total_tokens"] == inputs + outputs, usage
        forced = usage.get("ninfer", {}).get("reasoning_limit")
        if budget:
            assert forced and {k: v for k, v in forced.items() if k != "forced_tokens"} == {
                "budget_tokens": 3,
                "used_tokens": 3,
                "forced_closes": 1,
                "budget_retries": 0,
                "limit_reached": True,
            }, forced
            (control,) = forced["forced_tokens"]
            assert control["policy_forced"] is True and control["token"] == 248069, control
            assert control["generated_token_index"] == 3 and outputs > 4, control
            lp = control["target_logprob"]
            details = usage.get("completion_tokens_details", usage.get("output_tokens_details"))
            if details is None:  # Messages has no wire logprobs or reasoning-token count.
                assert lp is None, control
            else:
                assert lp is not None and math.isfinite(lp) and lp < 0, control
                assert (
                    details["reasoning_tokens"] == forced["used_tokens"] + forced["forced_closes"]
                ), details
        else:
            assert forced is None, usage
        self.expected.append((inputs, outputs, effort, stopped, tools, forced))
        return inputs, outputs

    def errors(self, path, body, with_effort, budget_conflict, budget_param, effort_param):
        label = path.split("/")[-1]
        for effort in ("high", "medium"):
            self.reject(
                f"{label}-{effort}",
                path,
                with_effort(body, effort),
                f"reasoning effort '{effort}' is not supported by the loaded chat template",
                "reasoning_effort_not_supported",
                effort_param,
            )
        self.reject(
            f"{label}-budget",
            path,
            budget_conflict,
            "thinking token budget requires enabled thinking",
            "conflicting_template_option",
            budget_param,
        )

    def check_logs(self, with_niah):
        events = [
            json.loads(line) for line in (self.out / "requests.jsonl").read_text().splitlines()
        ]
        start = events[0]
        assert start["event"] == "server_start" and start["schema_version"] == 29
        assert start["engine"]["xattention_qualification"] is False
        assert all(e["server_instance_id"] == start["server_instance_id"] for e in events)
        done = [e for e in events if e["event"] == "request_done"]
        assert len(done) == len(self.expected) + with_niah
        for event, (inputs, outputs, effort, stopped, tools, forced) in zip(
            done[with_niah:], self.expected, strict=True
        ):
            assert event["request"]["effective_reasoning_effort"] == effort, event["request"]
            outcome = event["result"]
            assert (
                outcome["prompt_tokens"],
                outcome["computed_prefill_tokens"],
                outcome["completion_tokens"],
            ) == (inputs, inputs, outputs), outcome
            assert outcome["finish_reason"] == ("stop_token" if stopped else "output_limit"), (
                outcome
            )
            assert outcome["tool_call_count"] == int(tools), outcome
            if forced:
                assert event["reasoning_limit"] == forced


def check_logprobs(text, records):
    assert records and b"".join(bytes(r["bytes"]) for r in records) == text.encode(), (
        text,
        records,
    )
    for row in records:
        assert row["token"] == bytes(row["bytes"]).decode(errors="replace")
        assert math.isfinite(row["logprob"]) and row["logprob"] <= 0
        top = row["top_logprobs"]
        assert len(top) == 2 and 0 >= top[0]["logprob"] >= top[1]["logprob"]
        assert all(math.isfinite(t["logprob"]) for t in top)


def chat(smoke, name, body, effort, finish, *, budget=False, tools=False, named_prompt=None):
    direct = smoke.request(CHAT, body, name)
    assert direct["model"] == ECHO and direct["object"] == "chat.completion"
    (choice,) = direct["choices"]
    assert choice["index"] == 0 and choice["finish_reason"] == finish
    message = choice["message"]
    assert message["role"] == "assistant"
    a = smoke.account(
        direct["usage"],
        effort,
        body["max_tokens"],
        finish != "length",
        budget=budget,
        tools=tools,
        named_prompt=named_prompt,
    )
    events = smoke.stream(name, CHAT, {**body, "stream_options": {"include_usage": True}})
    assert all(e["model"] == ECHO and e["object"] == "chat.completion.chunk" for e in events)
    assert all(e["id"] == events[0]["id"] and e["created"] == events[0]["created"] for e in events)
    role, *deltas, done, usage = events
    assert role["choices"] == [
        {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
    ], role
    assert done["choices"] == [{"index": 0, "delta": {}, "finish_reason": finish}], done
    assert usage["choices"] == [] and usage["usage"] == done["usage"]
    assert all(e["usage"] is None for e in events[:-2])
    b = smoke.account(
        usage["usage"], effort, body["max_tokens"], finish != "length", budget=budget, tools=tools
    )
    # Separate requests may select different adaptive arms; only each request's own
    # publication is exact. Legal JSON whitespace and prose need not be token-identical.
    assert a[0] == b[0]
    choices = [e["choices"][0] for e in deltas]
    assert all(len(e["choices"]) == 1 for e in deltas)
    assert all(
        c["index"] == 0 and c["finish_reason"] is None and "role" not in c["delta"] for c in choices
    )
    content = "".join(c["delta"].get("content", "") for c in choices)
    reasoning = "".join(c["delta"].get("reasoning_content", "") for c in choices)
    assert bool(reasoning) == bool(message.get("reasoning_content")) == (effort != "off"), message
    channels = ["reasoning_content" in c["delta"] for c in choices]
    assert channels == sorted(channels, reverse=True), choices
    calls = [call for c in choices for call in c["delta"].get("tool_calls", [])]
    if tools:
        assert message["content"] is None and not content
        (call,) = message["tool_calls"]
        assert (
            call["id"] and call["type"] == "function" and call["function"]["name"] == TOOL["name"]
        )
        assert json.loads(call["function"]["arguments"]) == CITY
        assert calls and calls[0]["id"] and calls[0]["type"] == "function"
        assert calls[0]["function"]["name"] == TOOL["name"] and all(c["index"] == 0 for c in calls)
        assert all("id" not in c and "name" not in c["function"] for c in calls[1:]), calls
        assert json.loads("".join(c["function"].get("arguments", "") for c in calls)) == CITY
    else:
        assert not calls and "tool_calls" not in message
    if body.get("logprobs"):
        check_logprobs(message["content"], choice["logprobs"]["content"])
        check_logprobs(
            content, [r for c in choices for r in (c.get("logprobs") or {}).get("content", [])]
        )
    if body.get("response_format"):
        assert json.loads(message["content"]) == json.loads(content) == CITY


def check_chat(smoke):
    body = {
        "messages": turns(PROMPT),
        "reasoning_effort": "low",
        "thinking_token_budget": 3,
        "max_tokens": 96,
        "logprobs": True,
        "top_logprobs": 2,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "city", "schema": SCHEMA},
        },
    }
    chat(smoke, "chat-json", body, "low", "stop", budget=True, named_prompt=31)
    smoke.errors(
        CHAT,
        body,
        lambda b, e: {**b, "reasoning_effort": e},
        {**body, "reasoning_effort": "none"},
        "thinking_token_budget",
        "reasoning_effort",
    )
    smoke.reject(
        "chat-checkpoint",
        CHAT,
        {"messages": turns(PROMPT), "ninfer": {"capture_context_checkpoint": True}},
        "The loaded target does not support public context checkpoint capture",
        "context_checkpoint_unavailable",
        "ninfer.capture_context_checkpoint",
    )
    tool = {
        "messages": turns(TOOL_PROMPT),
        "reasoning_effort": "none",
        "max_tokens": 96,
        "tools": [{"type": "function", "function": TOOL}],
        "tool_choice": {"type": "function", "function": {"name": TOOL["name"]}},
    }
    chat(smoke, "chat-tool", tool, "off", "tool_calls", tools=True, named_prompt=190)
    chat(
        smoke,
        "chat-limit",
        {"messages": turns(LONG), "reasoning_effort": "none", "max_tokens": 2},
        "off",
        "length",
    )


def responses(smoke, name, body, effort, status, *, budget=False, tools=False, named_prompt=None):
    direct = smoke.request(RESPONSES, body, name)
    events = smoke.stream(name, RESPONSES, body)
    assert [event["sequence_number"] for event in events] == list(range(len(events)))
    created, started, *middle, terminal = events
    assert (created["type"], started["type"], terminal["type"]) == (
        "response.created",
        "response.in_progress",
        f"response.{status}",
    )
    final = terminal["response"]
    for event in (created, started):
        r = event["response"]
        assert (
            r["id"] == final["id"]
            and r["model"] == ECHO
            and r["status"] == "in_progress"
            and r["output"] == []
        )
    a = smoke.account(
        direct["usage"],
        effort,
        body["max_output_tokens"],
        status == "completed",
        budget=budget,
        tools=tools,
        named_prompt=named_prompt,
    )
    b = smoke.account(
        final["usage"],
        effort,
        body["max_output_tokens"],
        status == "completed",
        budget=budget,
        tools=tools,
    )
    assert a[0] == b[0]
    for r in (direct, final):
        assert r["model"] == ECHO and r["status"] == status and r["error"] is None
        assert r["incomplete_details"] == (
            None if status == "completed" else {"reason": "max_output_tokens"}
        )
    assert [i["type"] for i in final["output"]] == [i["type"] for i in direct["output"]]
    cursor = iter(middle)
    for index, (expected, item) in enumerate(zip(direct["output"], final["output"], strict=True)):

        def require_event(kind, event=None, *, content=False, index=index, item=item):
            event = next(cursor) if event is None else event
            assert event["type"] == f"response.{kind}" and event["output_index"] == index, event
            if "item_id" in event:
                assert event["item_id"] == item["id"], event
            if content:
                assert event["content_index"] == 0, event
            return event

        start = require_event("output_item.added")["item"]
        assert (
            start["id"] == item["id"]
            and start["status"] == "in_progress"
            and start["type"] == item["type"]
        )
        if item["type"] == "function_call":
            assert start["name"] == item["name"] == expected["name"] == TOOL["name"]
            assert start["call_id"] == item["call_id"] and item["call_id"]
            assert start["arguments"] == ""
            fragments = []
            e = next(cursor)
            while e["type"] == "response.function_call_arguments.delta":
                fragments.append(require_event("function_call_arguments.delta", e)["delta"])
                e = next(cursor)
            args = require_event("function_call_arguments.done", e)["arguments"]
            assert "".join(fragments) == args == item["arguments"]
            assert json.loads(args) == json.loads(expected["arguments"]) == CITY
            assert item["status"] == expected["status"] == "completed"
        else:
            (part,) = item["content"]
            text_type = "reasoning_text" if item["type"] == "reasoning" else "output_text"
            added = require_event("content_part.added", content=True)["part"]
            assert added["type"] == part["type"] == text_type and added["text"] == ""
            assert start["content"] == []
            chunks, records = [], []
            e = next(cursor)
            while e["type"] == f"response.{text_type}.delta":
                delta = require_event(f"{text_type}.delta", e, content=True)
                chunks.append(delta["delta"])
                records.extend(delta.get("logprobs", []))
                e = next(cursor)
            end = require_event(f"{text_type}.done", e, content=True)
            assert "".join(chunks) == end["text"] == part["text"]
            (direct_part,) = expected["content"]
            assert direct_part["type"] == text_type
            assert require_event("content_part.done", content=True)["part"] == part
            if text_type == "output_text" and "top_logprobs" in body:
                assert records == end["logprobs"] == part["logprobs"]
                check_logprobs(part["text"], records)
                check_logprobs(direct_part["text"], direct_part["logprobs"])
                assert json.loads(part["text"]) == json.loads(direct_part["text"]) == CITY
        assert require_event("output_item.done")["item"] == item
    assert next(cursor, None) is None
    assert any(i["type"] == "function_call" for i in final["output"]) == tools
    assert any(i["type"] == "reasoning" for i in final["output"]) == (effort != "off")


def check_responses(smoke):
    body = {
        "input": PROMPT,
        "reasoning": {"effort": "xhigh"},
        "ninfer": {"thinking_token_budget": 3},
        "max_output_tokens": 96,
        "store": False,
        "top_logprobs": 2,
        "text": {"format": {"type": "json_schema", "name": "city", "schema": SCHEMA}},
    }
    responses(smoke, "responses-json", body, "xhigh", "completed", budget=True, named_prompt=32)
    smoke.errors(
        RESPONSES,
        body,
        lambda b, e: {**b, "reasoning": {"effort": e}},
        {**body, "reasoning": {"effort": "none"}},
        "ninfer.thinking_token_budget",
        "reasoning.effort",
    )
    tool = {
        "input": TOOL_PROMPT,
        "reasoning": {"effort": "none"},
        "max_output_tokens": 96,
        "store": False,
        "tools": [{"type": "function", **TOOL}],
        "tool_choice": {"type": "function", "name": TOOL["name"]},
    }
    responses(smoke, "responses-tool", tool, "off", "completed", tools=True, named_prompt=190)
    responses(
        smoke,
        "responses-limit",
        {"input": LONG, "reasoning": {"effort": "none"}, "max_output_tokens": 16, "store": False},
        "off",
        "incomplete",
    )


def anthropic(smoke, name, body, effort, finish, *, budget=False, tools=False, named_prompt=None):
    direct = smoke.request(MESSAGES, body, name)
    assert (
        direct["model"],
        direct["role"],
        direct["type"],
        direct["stop_reason"],
        direct["stop_sequence"],
    ) == (ECHO, "assistant", "message", finish, None)
    a = smoke.account(
        direct["usage"],
        effort,
        body["max_tokens"],
        finish != "max_tokens",
        budget=budget,
        tools=tools,
        named_prompt=named_prompt,
    )
    events = smoke.stream(name, MESSAGES, body)
    start, *middle, delta, stop = events
    assert start["type"] == "message_start" and stop == {"type": "message_stop"}
    message = start["message"]
    assert (message["model"], message["role"], message["type"], message["content"]) == (
        ECHO,
        "assistant",
        "message",
        [],
    )
    assert (
        message["stop_reason"] is None
        and message["stop_sequence"] is None
        and message["id"] != direct["id"]
    )
    assert message["usage"] == {"input_tokens": a[0], "output_tokens": 0}, message
    assert delta["type"] == "message_delta" and delta["delta"] == {
        "stop_reason": finish,
        "stop_sequence": None,
    }
    assert set(delta["usage"]) == ({"output_tokens", "ninfer"} if budget else {"output_tokens"}), (
        delta
    )
    b = smoke.account(
        {"input_tokens": message["usage"]["input_tokens"], **delta["usage"]},
        effort,
        body["max_tokens"],
        finish != "max_tokens",
        budget=budget,
        tools=tools,
    )
    assert a[0] == b[0]
    cursor = iter(middle)
    for idx, expected in enumerate(direct["content"]):
        first = next(cursor)
        assert first["type"] == "content_block_start" and first["index"] == idx
        block = first["content_block"]
        kind = expected["type"]
        assert kind == block["type"]
        wire, key = {
            "text": ("text_delta", "text"),
            "thinking": ("thinking_delta", "thinking"),
            "tool_use": ("input_json_delta", "partial_json"),
        }[kind]
        if kind == "tool_use":
            assert (
                block["id"]
                and expected["id"]
                and block["input"] == {}
                and block["name"] == expected["name"] == TOOL["name"]
            )
        else:
            assert block[key] == "", block
        parts = []
        event = next(cursor)
        while event["type"] == "content_block_delta" and event["delta"]["type"] == wire:
            assert event["index"] == idx
            parts.append(event["delta"][key])
            event = next(cursor)
        if kind == "thinking":
            assert event == {
                "type": "content_block_delta",
                "index": idx,
                "delta": {"type": "signature_delta", "signature": message["id"]},
            }
            assert expected["signature"] == direct["id"]
            event = next(cursor)
        assert event == {"type": "content_block_stop", "index": idx}
        if kind == "tool_use":
            assert json.loads("".join(parts)) == expected["input"] == CITY
        else:
            assert parts and expected[key], (event, expected)
    assert next(cursor, None) is None
    assert any(p["type"] == "thinking" for p in direct["content"]) == (effort != "off")
    assert any(p["type"] == "tool_use" for p in direct["content"]) == tools


def check_anthropic(smoke):
    body = {
        "messages": turns(TOOL_PROMPT),
        "thinking": {"type": "enabled", "budget_tokens": 3},
        "max_tokens": 96,
        "tools": [
            {"name": TOOL["name"], "description": TOOL["description"], "input_schema": SCHEMA}
        ],
        "tool_choice": {"type": "tool", "name": TOOL["name"]},
    }
    # Omitted effort is the native high default, not a public value.
    anthropic(
        smoke, "anthropic-tool", body, "high", "tool_use", budget=True, tools=True, named_prompt=189
    )
    smoke.errors(
        MESSAGES,
        body,
        lambda b, e: {**b, "output_config": {"effort": e}},
        {**body, "thinking": {"type": "disabled", "budget_tokens": 3}},
        "thinking.budget_tokens",
        "output_config.effort",
    )
    smoke.reject(
        "anthropic-format",
        MESSAGES,
        {**body, "output_config": {"format": {"type": "json_schema"}}},
        "output_config.format is not supported",
    )
    short = {
        "messages": turns("Reply with exactly the word Paris."),
        "thinking": {"type": "disabled"},
        "max_tokens": 24,
    }
    count = smoke.request(MESSAGES + "/count_tokens", short)["input_tokens"]
    anthropic(smoke, "anthropic-natural", short, "off", "end_turn", named_prompt=count)
    anthropic(
        smoke,
        "anthropic-limit",
        {**short, "messages": turns(LONG), "max_tokens": 2},
        "off",
        "max_tokens",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--serve-bin", required=True, type=Path)
    ap.add_argument("--artifact", required=True, type=Path)
    ap.add_argument("--ngram-table", required=True, type=Path)
    ap.add_argument("--kv-cache", required=True, choices=("nvfp4", "tq-k4-v3"))
    ap.add_argument("--expect-spec", required=True, choices=("none", "dflash"))
    ap.add_argument("--port", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument(
        "--niah-fixture", type=Path, help="optional exactly 8192-token Qwen4 Chat fixture"
    )
    args = ap.parse_args()
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))  # fail rather than testing an unrelated server
    base = f"http://127.0.0.1:{args.port}"
    args.out.mkdir(parents=True, exist_ok=False)
    smoke = Smoke(base, args.out)
    context = "8448" if args.niah_fixture else "512"
    log_path = args.out / "requests.jsonl"
    command = [
        str(args.serve_bin.resolve()),
        str(args.artifact.resolve()),
        "--ngram-table",
        str(args.ngram_table.resolve()),
        "--kv-cache",
        args.kv_cache,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model-id",
        ALIAS,
        "--max-context",
        context,
        "--no-prefix-reuse",
        "--greedy",
        "--seed",
        "0",
        "--log-stats-interval-ms",
        "0",
        "--request-log-jsonl",
        str(log_path),
    ]
    with (
        (args.out / "server.log").open("w") as log,
        subprocess.Popen(command, stdout=log, stderr=log) as server,
    ):
        try:
            deadline = time.monotonic() + 110
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    if smoke.request("/health")["status"] == "ok":
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError(f"Qwen4 server did not start: see {log.name}")
            (model,) = smoke.request("/v1/models")["data"]
            assert model["id"] == ALIAS and smoke.request(f"/v1/models/{ALIAS}")["id"] == ALIAS
            if args.niah_fixture:
                # Measure before any other generation event; the durable runner requires a fresh log.
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "tools.bench.run_niah_check",
                        "--target",
                        MODEL,
                        "--base",
                        base,
                        "--model",
                        ALIAS,
                        "--fixture",
                        str(args.niah_fixture.resolve(strict=True)),
                        "--expected-prompt-tokens",
                        "8192",
                        "--exact-answer",
                        "--needle",
                        "ORCHID=493817; COLOR=COBALT",
                        "--max-tokens",
                        "32",
                        "--timeout",
                        "90",
                        "--server-log",
                        str(log_path),
                        "--artifact",
                        command[1],
                        "--serve-bin",
                        command[0],
                        "--out",
                        str(args.out / "niah.json"),
                    ],
                    check=True,
                )
            check_chat(smoke)
            check_responses(smoke)
            check_anthropic(smoke)
            smoke.check_logs(args.niah_fixture is not None)
            metrics = smoke.request("/metrics.json")
            engine = metrics["engine"]
            assert (
                engine["model_id"] == ALIAS
                and engine["spec"] == args.expect_spec
                and engine["target"] == "qwen4_35b_a3b"
            )
            assert engine["adaptive_draft"] == ("true" if args.expect_spec == "dflash" else "false")
            assert engine["kv_cache_format"] == args.kv_cache and engine["full_context_lanes"] == 1
            assert engine["resident_expert_bytes"] > 0 and engine["mapped_host_expert_bytes"] >= 0
            assert (
                metrics["gpu_kv"]["main"]["capacity_tokens"] >= int(context)
                and "kv_ram" in metrics
                and "kv_disk" in metrics
            )
            with smoke.fetch("/metrics") as reply:
                assert 'ninfer_expert_memory_bytes{placement="device"}' in reply.read().decode()
            print(
                f"Qwen4 {args.kv_cache} {args.expect_spec}: full Chat, Responses and Messages JSON/SSE transcripts passed"
            )
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
