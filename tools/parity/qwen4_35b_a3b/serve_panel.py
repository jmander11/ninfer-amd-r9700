"""AMD Qwen4 DFlash speed/tap/memory and fixed-K server panels (run via the GPU helper)."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import socket
import subprocess
import time
from pathlib import Path

from .serve_smoke import CHAT, Smoke, turns
from .speculation_diagnostics import sessions, summarize


def wave(client, prompts, token_limit, temperature, seed, thinking):
    def generate(index, prompt):
        body = {
            "messages": turns(prompt),
            "max_tokens": token_limit,
            "temperature": temperature,
            "seed": seed + index,
            "stream": True,
            "enable_thinking": thinking,
            "stream_options": {"include_usage": True},
        }
        begin = time.perf_counter()
        first = usage = finish = None
        output, reasoning = [], []
        with client.fetch(CHAT, body) as stream:
            for line in stream:
                if not line.startswith(b"data: "):
                    continue
                if line.strip() == b"data: [DONE]":
                    break
                event = json.loads(line[6:])
                for choice in event.get("choices", []):
                    if choice["finish_reason"]:
                        finish = choice["finish_reason"]
                    delta = choice["delta"]
                    for key, channel in (("content", output), ("reasoning_content", reasoning)):
                        if text := delta.get(key):
                            if first is None:
                                first = time.perf_counter() - begin
                            channel.append(text)
                if event.get("usage"):
                    usage = event["usage"]
        if usage is None or first is None or finish is None:
            raise ValueError(f"incomplete panel response: {index}")
        return {
            "output": "".join(output),
            "reasoning": "".join(reasoning),
            "finish": finish,
            "usage": usage,
            "first_delta_s": first,
            "wall_s": time.perf_counter() - begin,
        }

    interrupted = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        tasks = [pool.submit(generate, i, p) for i, p in enumerate(prompts)]
        responses = [t.result() for t in tasks]
    elapsed = time.perf_counter() - interrupted
    return {
        "prompts": prompts,
        "results": responses,
        "wall_s": elapsed,
        "output_tok_s": sum(r["usage"]["completion_tokens"] for r in responses) / elapsed,
    }


def cell(args, c, k, prompts, directory, port):
    directory.mkdir()
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", port))
    trace = directory / "speculation.jsonl"
    client = Smoke(f"http://127.0.0.1:{port}", directory)
    command = [
        str(args.serve_bin.resolve()),
        str(args.artifact.resolve()),
        "--port",
        str(port),
        "--host",
        "127.0.0.1",
        "--max-concurrency",
        str(c),
        "--max-context",
        str(args.context),
        "--ngram-table",
        str(args.ngram_table.resolve()),
        "--kv-cache",
        args.kv_cache,
        "--prefill-chunk",
        str(args.chunk),
        "--expert-prefill-activation",
        args.activation,
        "--qsa-select-budget",
        str(args.qsa_budget),
        "--kv-capacity",
        args.kv_capacity,
        "--no-prefix-reuse",
        "--log-stats-interval-ms",
        "0",
        "--spec",
        "dflash",
        "--speculation-log",
        str(trace),
    ]
    if k is not None:
        command += ["--draft-tokens", str(k)]
    with (
        (directory / "server.log").open("w") as log,
        subprocess.Popen(command, stdout=log, stderr=log) as server,
    ):
        try:
            deadline = time.monotonic() + 110
            while server.poll() is None and time.monotonic() < deadline:
                try:
                    if client.request("/health")["status"] == "ok":
                        break
                except OSError:
                    time.sleep(0.2)
            else:
                raise RuntimeError(f"server not ready: {log.name}")
            before = client.request("/metrics.json")
            waves = []
            for offset in range(0, len(prompts), c):
                waves.append(
                    wave(
                        client,
                        prompts[offset : offset + c],
                        args.tokens,
                        args.temperature,
                        args.seed + offset,
                        args.thinking,
                    )
                )
            after = client.request("/metrics.json")
        finally:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
    (data,) = sessions(trace).values()
    # No overlapping waves. Server warmup outcomes, if present, precede the panel requests.
    ordered = sorted(data["outcomes"])[-len(prompts) :] if prompts else []
    if len(ordered) != len(prompts):
        raise ValueError("panel outcomes are missing from the trace")
    for index, metrics in enumerate(waves):
        reqs = set(ordered[index * c : (index + 1) * c])
        observed = sorted(data["outcomes"][r]["generated"] for r in reqs)
        expected = sorted(out["usage"]["completion_tokens"] for out in metrics["results"])
        if observed != expected:
            raise ValueError(f"stream/trace outcome mismatch: {observed} != {expected}")
        metrics["engine_request_ids"] = sorted(reqs)
        metrics["trace"] = summarize(data, reqs)
    report = {
        "mode": args.mode,
        "concurrency": c,
        "fixed_k": k,
        "command": command,
        "before": before,
        "after": after,
        "waves": waves,
        "trace": summarize(data, set(ordered)),
        "tap": "next_mixer_read",
    }
    (directory / "panel.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("speed", "tap", "memory", "fixed"))
    for arg in ("serve-bin", "artifact", "ngram-table", "out"):
        ap.add_argument(f"--{arg}", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, help="named JSON array of distinct request texts")
    ap.add_argument(
        "--port", required=True, type=int, help="first localhost port; consecutive port per cell"
    )
    ap.add_argument("--concurrency", type=int, nargs="+", help="defaults: fixed C1/C4; others C1")
    ap.add_argument("--fixed-k", type=int, nargs="+")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0)
    ap.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        help="thinking on/off (default: on for tap, off for other panels)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--activation", choices=("a8", "a16"), default="a16")
    ap.add_argument("--kv-capacity", default="auto")
    ap.add_argument("--kv-cache", choices=("nvfp4", "tq-k4-v3"), default="nvfp4")
    ap.add_argument("--qsa-budget", type=int, choices=(512, 1024, 2048), default=512)
    args = ap.parse_args()
    if args.thinking is None:
        args.thinking = args.mode == "tap"
    if not args.prompts and args.mode != "memory":
        ap.error("generation panels require --prompts")
    if args.mode == "fixed" and not args.fixed_k:
        ap.error("fixed requires a named --fixed-k list")
    if args.mode == "tap" and args.fixed_k:
        ap.error("tap measures the native next-mixer tap at fixed K3")
    cs = args.concurrency or ([1, 4] if args.mode == "fixed" else [1])
    ks = args.fixed_k or ([3] if args.mode == "tap" else [None])
    if len(set(cs)) != len(cs) or any(not 1 <= c <= 12 for c in cs):
        ap.error("concurrency requires distinct values in [1,12]")
    if len(set(ks)) != len(ks) or any(k is not None and not 0 <= k <= 7 for k in ks):
        ap.error("fixed widths require distinct values in [0,7]")
    prompts = json.loads(args.prompts.read_text()) if args.prompts else []
    if not isinstance(prompts, list) or not all(isinstance(p, str) and p for p in prompts):
        ap.error("--prompts must contain a JSON array of prompt strings")
    if args.prompts and (
        len(set(prompts)) != len(prompts) or any(not prompts or len(prompts) % c for c in cs)
    ):
        ap.error("use distinct prompts in complete waves for every requested concurrency")
    port = args.port
    if not 1 <= port <= 65536 - len(cs) * len(ks):
        ap.error("--port must leave enough consecutive ports for all cells")
    args.out.mkdir(parents=True, exist_ok=False)
    for c in cs:
        for k in ks:
            cell(
                args, c, k, prompts, args.out / f"c{c}-{'adaptive' if k is None else f'k{k}'}", port
            )
            port += 1


if __name__ == "__main__":
    main()
