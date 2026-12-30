"""Freeze the Qwen4 KL, deep teacher-forced NLL and single-token retrieval inputs."""

import argparse
import importlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np

from .panel import DOMAIN, PANEL_SCHEMA, snapshot_id, write_json

PROSE = "docs/maintainer/paged-kv-cache.md"
CODE = "src/ops/r9700/kv/fp8_int4_kv_attention.hip"
DEEP = "docs/maintainer/concurrent-inference-architecture.md"
LONG_DOCS = (
    "README.md",
    DEEP,
    PROSE,
    "docs/maintainer/softmax-attention.md",
    "docs/maintainer/replayssm-gdn.md",
    "docs/maintainer/artifact-container.md",
    "docs/maintainer/qwen3.8-27b-model.md",
    "docs/cli.md",
    "docs/serving.md",
    "docs/performance.md",
)
LONG_LENGTH = 32768


def kl_positions(length, count):
    """Evenly spaced absolute head rows, never the unscored final row."""
    if not 0 < count <= length - 1:
        raise ValueError("invalid KL sample size")
    return (np.arange(count, dtype=np.int64) * (length - 1) // count).astype("<i4")


def needle_cases(encode, haystack, sources):
    preamble = encode(
        "Read these technical notes carefully. One of the notes records a vault digit.\n\n"
    )
    query = encode(
        "\n\nQuestion: What is the vault digit assigned to field station Kestrel? "
        "Answer with only the digit.\nAnswer: "
    )
    for length, depths, digits in ((8192, (25, 75), (7, 4)), (32768, (25, 75), (3, 9))):
        for depth, digit in zip(depths, digits, strict=True):
            needle = f"\n\nField station Kestrel has been assigned vault digit {digit}.\n\n"
            at = length * depth // 100
            before = at - len(preamble)
            after = length - at - len(query) - len(encode(needle))
            ids = (
                preamble
                + haystack[:before]
                + encode(needle)
                + haystack[before : before + after]
                + query
            )
            answer = encode(f"{digit}")
            if len(ids) != length or len(answer) != 1:
                raise ValueError("expected exact prompt length and a one-token digit")
            yield (
                {
                    "name": f"niah-{length}-{depth}",
                    "mode": "needle",
                    "source": sources,
                    "needle_start": at,
                    "needle_depth_percent": depth,
                    "needle_text": needle,
                    "expected_ids": answer,
                    "draft_frontiers": [],
                },
                ids,
            )


def git_text(revision, path):
    return subprocess.check_output(("git", "show", f"{revision}:{path}"), encoding="utf-8")


def tokenizer_from_checkpoint(checkpoint):
    # Use the supplied checkpoint's trusted local tokenizer, including segmented chat encoding.
    package = ModuleType("_qwen4_reference_checkpoint")
    package.__path__ = [str(checkpoint.resolve())]
    sys.modules[package.__name__] = package
    module = importlib.import_module(".tokenization_qwen4", package.__name__)
    return module.Qwen4Tokenizer.from_pretrained(str(checkpoint), local_files_only=True)


def make_panel(checkpoint, revision, out):
    revision = subprocess.check_output(("git", "rev-parse", revision), text=True).strip()
    tok = tokenizer_from_checkpoint(checkpoint)

    def encode(text):
        return tok.encode(text, allow_special_tokens=False)

    prose, code, deep = (git_text(revision, p) for p in (PROSE, CODE, DEEP))
    messages = [
        {"role": "system", "content": "You are a careful code reviewer. Use precise language."},
        {
            "role": "user",
            "content": "Review the caching rules in the following design.\n\n"
            + tok.decode(encode(prose)[96:392]),
        },
        {
            "role": "assistant",
            "content": (
                "The relevant distinction is between allocated storage and published state. "
                "First check what the reader is allowed to observe, then check how the writer "
                "signals completion. A page can have room for a new token without making that "
                "token visible. A cancelled write must not move the reader's frontier. Tests "
                "should cross page boundaries and include a trial where the request is resumed "
                "on a different lane. In that trial the logical order matters more than the "
                "physical page numbers. The comparison should use the same inputs and verify "
                "both the visible prefix and the first token after resumption."
            ),
        },
        {
            "role": "user",
            "content": (
                "Write a small test plan for the cancelled write, including the setup, action, "
                "and expected result. Explain how you would distinguish a visibility bug from "
                "a simple numerical difference."
            ),
        },
    ]
    chat_options = {"add_generation_prompt": True, "enable_thinking": False}
    chat = tok.apply_chat_template(messages, tokenize=True, **chat_options)
    sources = [
        ("prose", encode(prose)[0:512], PROSE, 0, 127),
        ("code", encode(code)[0:512], CODE, 0, 255),
        ("chat", chat, "chat.messages.json", None, len(chat) - 1),
        ("qsa-deep", encode(deep)[0:4096], DEEP, 0, 4095),
    ]
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "chat.messages.json", {"messages": messages, **chat_options})
    (out / "chat.rendered.txt").write_text(
        tok.apply_chat_template(messages, **chat_options), encoding="utf-8"
    )
    entries = []
    for name, ids, source, offset, frontier in sources:
        if (offset is not None and len(ids) != (4096 if name == "qsa-deep" else 512)) or not (
            0 <= min(ids) <= max(ids) < DOMAIN
        ):
            raise ValueError(f"invalid canonical panel sequence: {name}")
        entries.append(
            (
                {
                    "name": name,
                    "mode": "diagnostic",
                    "source": source,
                    "source_token_offset": offset,
                    "draft_frontiers": [frontier],
                    "kl_positions": kl_positions(
                        len(ids), 512 if name == "qsa-deep" else 256
                    ).tolist(),
                },
                ids,
            )
        )
    haystack = encode("\n\n".join(git_text(revision, p) for p in LONG_DOCS))[:LONG_LENGTH]
    if len(haystack) != LONG_LENGTH:
        raise ValueError("insufficient document tokens for deep panel")
    entries.append(
        (
            {
                "name": "qsa-32k",
                "mode": "nll",
                "source": LONG_DOCS,
                "source_token_offset": 0,
                "draft_frontiers": [],
            },
            haystack,
        )
    )
    entries.extend(needle_cases(encode, haystack, LONG_DOCS))
    sequences = []
    for spec, ids in entries:
        file = f"{spec['name']}.npy"
        np.save(out / file, np.asarray(ids, dtype="<i4"))
        sequences.append({**spec, "length": len(ids), "tokens": file})
    write_json(
        out / "panel.json",
        {
            "schema": PANEL_SCHEMA,
            "source_commit": revision,
            "target_snapshot": snapshot_id(checkpoint, "config.json"),
            "sequences": sequences,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="git commit for the raw source windows")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    make_panel(args.checkpoint, args.revision, args.out)


if __name__ == "__main__":
    main()
