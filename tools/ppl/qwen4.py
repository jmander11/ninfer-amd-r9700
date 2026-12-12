"""Score a named Qwen4 BF16 reference sequence through the public Engine and gate paired NLL."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import numpy as np

from tools.reference.qwen4_35b_a3b.compare import paired_nll
from tools.reference.qwen4_35b_a3b.panel import DOMAIN, DUMP_SCHEMA

SEVERE_NLL = 10.0


def gate(reference, candidate, max_mean_delta, max_new_severe):
    result = paired_nll(reference, candidate)
    new_severe = np.flatnonzero((reference < SEVERE_NLL) & (candidate >= SEVERE_NLL))
    result.update(
        new_severe_rows=new_severe.tolist(),
        max_mean_delta_nll=max_mean_delta,
        max_new_severe=max_new_severe,
        passed=(result["mean_delta_nll"] <= max_mean_delta and len(new_severe) <= max_new_severe),
    )
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ppl-bin", required=True, type=Path)
    ap.add_argument("--artifact", required=True, type=Path)
    ap.add_argument("--ngram-table", required=True, type=Path)
    ap.add_argument("--reference", required=True, type=Path, help="BF16 hf_forward dump directory")
    ap.add_argument("--sequence", required=True, help="name in the reference's run.json")
    ap.add_argument("--kv-cache", choices=("nvfp4", "tq-k4-v3"), default="nvfp4")
    ap.add_argument("--prefill-chunk", type=int, default=2048)
    ap.add_argument("--expert-prefill-activation", choices=("a16", "a8"), default="a16")
    ap.add_argument("--ngram-ram-capacity", type=int, default=0, metavar="MIB")
    ap.add_argument("--tokens", type=int, help="score a prefix of this many reference input IDs")
    ap.add_argument("--skip", type=int, default=0, help="number of labeled head rows to skip")
    ap.add_argument(
        "--max-mean-delta", type=float, required=True, help="allowed mean NLL increase (nats)"
    )
    ap.add_argument(
        "--max-new-severe", type=int, required=True, help="allowed new positions at NLL >= 10"
    )
    ap.add_argument(
        "--out", type=Path, required=True, help="new directory for the cell and gate reports"
    )
    args = ap.parse_args()
    if not math.isfinite(args.max_mean_delta) or args.max_mean_delta < 0 or args.max_new_severe < 0:
        ap.error("gate margins must be finite and nonnegative")
    if not 1 <= args.prefill_chunk <= 16384 or not 0 <= args.ngram_ram_capacity < 1 << 44:
        ap.error("invalid Qwen4 prefill chunk or n-gram RAM capacity")
    if Path(args.sequence).name != args.sequence or args.sequence in ("", ".", ".."):
        ap.error("--sequence must name one sequence, not a path")
    reference = args.reference.resolve(strict=True)
    run = json.loads((reference / "run.json").read_text())
    if (
        run.get("schema") != DUMP_SCHEMA
        or run.get("artifact") is not None
        or run.get("dtype") != "bfloat16"
        or run.get("domain") != DOMAIN
        or not any(seq.get("name") == args.sequence for seq in run.get("sequences", []))
    ):
        ap.error("--reference must be an original BF16 Qwen4 dump containing the named sequence")
    seq = reference / args.sequence
    ids = np.load(seq / "tokens.npy", allow_pickle=False)
    ref_nll = np.load(seq / "nll.npy", allow_pickle=False)
    if (
        ids.ndim != 1
        or ids.dtype != np.dtype("<i4")
        or np.any((ids < 0) | (ids >= DOMAIN))
        or ref_nll.shape != (len(ids) - 1,)
        or not np.isfinite(ref_nll).all()
    ):
        ap.error("reference does not have a valid aligned token-ID and next-token NLL sequence")
    length = len(ids) if args.tokens is None else args.tokens
    if not 2 <= length <= len(ids) or not 0 <= args.skip < length - 1:
        ap.error("--tokens and --skip must retain at least one labeled row from the reference")
    ids, ref_nll = ids[:length], ref_nll[: length - 1]
    budget = run.get("qsa_blocks")
    if budget not in (512, 1024, 2048):
        ap.error("reference is missing its QSA selection budget")

    binary = args.ppl_bin.resolve(strict=True)
    artifact = args.artifact.resolve(strict=True)
    table = args.ngram_table.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    ids_path = args.out / "tokens.ids"
    ids_path.write_text(" ".join(map(str, ids)) + "\n")
    cell = args.out / "cell.json"
    command = [
        str(binary),
        "--weights",
        str(artifact),
        "--ngram-table",
        str(table),
        "--ngram-ram-capacity",
        str(args.ngram_ram_capacity),
        "--ids",
        str(ids_path),
        "--schedule",
        "prefill",
        "--spec",
        "none",
        "--kv-cache",
        args.kv_cache,
        "--qsa-select-budget",
        str(budget),
        "--expert-prefill-activation",
        args.expert_prefill_activation,
        "--prefill-chunk",
        str(args.prefill_chunk),
        "--skip",
        str(args.skip),
        "--out-json",
        str(cell),
    ]
    subprocess.run(command, check=True)
    scored = json.loads(cell.read_text())
    expected = {
        "model_id": "qwen4-35b-a3b",
        "weights_id": "nvfp4-fp8",
        "schedule": "prefill",
        "kv_format": args.kv_cache,
        "qsa_select_budget": budget,
        "spec": "none",
        "expert_prefill_activation": args.expert_prefill_activation,
        "prefill_chunk": args.prefill_chunk,
        "ngram_ram_capacity_mib": args.ngram_ram_capacity,
        "ngram_table": str(table),
        "prompt_tokens": len(ids),
        "skip_tokens": args.skip,
        "tokens_scored": len(ref_nll) - args.skip,
        "non_finite": 0,
    }
    if mismatches := {k: (scored.get(k), v) for k, v in expected.items() if scored.get(k) != v}:
        raise ValueError(f"score report differs from requested cell: {mismatches!r}")
    candidate = np.fromfile(cell.with_suffix(".nllf32"), dtype="<f4")
    result = gate(ref_nll[args.skip :], candidate, args.max_mean_delta, args.max_new_severe)
    report = {
        "schema": "ninfer.qwen4.paired-ppl.v1",
        "reference": str(reference),
        "reference_snapshot": run.get("target_snapshot"),
        "sequence": args.sequence,
        "first_scored_head_row": args.skip,
        "candidate_command": command,
        **result,
    }
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (args.out / "gate.json").write_text(text)
    print(text, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
