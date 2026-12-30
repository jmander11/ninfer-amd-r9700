"""Compare a compact Qwen4 evidence dump with a same-token compact or raw parity dump."""

import argparse
import json
from pathlib import Path

import numpy as np

from .panel import DOMAIN, DUMP_SCHEMA, LAYERS, write_json


def residual_errors(ref, cand):
    if ref.shape != cand.shape:
        raise ValueError(f"residual shape differs: {ref.shape} vs {cand.shape}")
    ref = ref.astype(np.float64)
    diff = cand.astype(np.float64) - ref
    norm = np.linalg.norm(ref)
    return {
        "rel_l2": float(np.linalg.norm(diff) / norm) if norm else None,
        "max_abs": float(np.abs(diff).max()),
        "ref_max_abs": float(np.abs(ref).max()),
    }


def with_tail(logp, selected):
    """Represent a subset by singleton buckets and one bucket for its complement."""
    probs = np.where(selected, np.exp(logp), 0.0)
    # Rounded FP32 logsumexp can make the represented singleton mass just exceed 1.
    probs /= np.maximum(probs.sum(-1, keepdims=True), 1.0)
    return np.concatenate((probs, np.maximum(1.0 - probs.sum(-1, keepdims=True), 0.0)), axis=-1)


def bucket_kl(ref_lp, cand_lp, selected):
    p, q = with_tail(ref_lp, selected), with_tail(cand_lp, selected)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, p * (np.log(p) - np.log(q)), 0.0)
    return np.maximum(terms.sum(-1), 0.0)


def distribution_metrics(ref_top1, cand_top1, top1_error):
    agrees = ref_top1 == cand_top1
    return {
        "positions": len(agrees),
        "top1_agree": float(agrees.mean()),
        "top1_mismatch_rows": np.flatnonzero(~agrees).tolist(),
        "ref_top1_logprob_matched_rows": len(top1_error),
        "ref_top1_logprob_max_abs_err": float(top1_error.max()) if len(top1_error) else None,
    }


def compact_distribution(ref_ids, ref_lp, cand_ids, cand_lp, exclude=()):
    """Singletons are the intersection of the two top-k lists; all other tokens are one bucket."""
    match = ref_ids[:, :, None] == cand_ids[:, None, :]
    selected = match.any(-1)
    gathered = np.take_along_axis(cand_lp, match.argmax(-1), -1)
    kl = bucket_kl(ref_lp, gathered, selected)
    rows = selected[:, 0]
    metrics = distribution_metrics(
        ref_ids[:, 0], cand_ids[:, 0], np.abs(ref_lp[rows, 0] - gathered[rows, 0])
    )
    metrics.update(bucket_summary(kl, exclude))
    return metrics


def paired_nll(ref, cand):
    if (
        ref.shape != cand.shape
        or ref.ndim != 1
        or not ref.size
        or not (np.isfinite(ref).all() and np.isfinite(cand).all())
    ):
        raise ValueError("NLL vectors must cover the same nonempty set of finite positions")
    ref, cand = ref.astype(np.float64), cand.astype(np.float64)
    delta = cand - ref
    return {
        "positions": len(delta),
        "reference_ppl": float(np.exp(ref.mean())),
        "candidate_ppl": float(np.exp(cand.mean())),
        "mean_delta_nll": float(delta.mean()),
        "max_abs_delta_nll": float(np.abs(delta).max()),
        "worst_increase_row": int(delta.argmax()),
        "worst_increase": float(delta.max()),
    }


def array(root, name):
    return np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def expand_bf16(words):
    return (words.astype("<u4") << 16).view("<f4")


def log_softmax(rows):
    result = rows.astype(np.float64)
    result -= result.max(-1, keepdims=True)
    result -= np.log(np.exp(result).sum(-1, keepdims=True))
    return result


def kl_rows(ref, cand):
    """KL(ref || cand) over every represented vocabulary entry, accumulated in FP64."""
    ref, cand = log_softmax(ref), log_softmax(cand)
    return np.maximum((np.exp(ref) * (ref - cand)).sum(-1), 0.0)


def load_full(path, length):
    with np.load(path, allow_pickle=False) as file:
        pos, words = file["positions"], file["logits"]
    if (
        pos.dtype != "<i4"
        or pos.ndim != 1
        or not pos.size
        or pos[0] < 0
        or pos[-1] >= length - 1
        or np.any(np.diff(pos) <= 0)
        or words.dtype not in (np.dtype("<u2"), np.dtype("<f2"))
        or words.shape != (len(pos), DOMAIN)
    ):
        raise ValueError(f"{path}: invalid dense positions/logits")
    return pos, words


def exact_distribution(ref_path, cand_path, length, dense=None):
    pos, ref = load_full(ref_path, length)
    if dense is None:
        cpos, cand = load_full(cand_path, length)
        if not np.array_equal(pos, cpos):
            raise ValueError(f"{cand_path}: full KL positions differ from reference")

    def decode(words):
        return expand_bf16(words) if words.dtype == "<u2" else words

    result = []
    for start in range(0, len(pos), 16):
        chunk = slice(start, start + 16)
        ref_rows = decode(ref[chunk])
        cand_rows = dense[pos[chunk], :DOMAIN] if dense is not None else decode(cand[chunk])
        if not np.isfinite(ref_rows).all() or not np.isfinite(cand_rows).all():
            raise ValueError("nonfinite full-vocabulary logits")
        result.extend(kl_rows(ref_rows, cand_rows))
    return pos, np.asarray(result)


def summarize_exact(positions, kl):
    percentiles = (50, 90, 95, 99)
    return {
        "positions": len(kl),
        "mean": float(kl.mean()),
        "max": float(kl.max()),
        **{
            f"p{p}": float(v)
            for p, v in zip(percentiles, np.percentile(kl, percentiles), strict=True)
        },
        "worst_row": int(positions[kl.argmax()]),
        "head_rows": positions.tolist(),
        "kl_per_row": kl.tolist(),
    }


def dense_distribution(logprobs, tokens, ids, lp, exclude=()):
    kl, top1, errs, nll = [], [], [], []
    for start in range(0, len(logprobs), 32):
        end = min(start + 32, len(logprobs))
        # The parity writer normalizes over padded head rows. Normalize again over the domain.
        logits = log_softmax(logprobs[start:end, :DOMAIN])
        top1.extend(logits.argmax(-1))
        known = np.take_along_axis(logits, ids[start:end], -1)
        kl.extend(bucket_kl(lp[start:end], known, np.ones_like(known, dtype=bool)))
        errs.extend(np.abs(lp[start:end, 0] - known[:, 0]))
        next_ids = tokens[start + 1 : end + 1]
        nll.extend(-logits[np.arange(len(next_ids)), next_ids])
    metrics = distribution_metrics(ids[: len(logprobs), 0], np.asarray(top1), np.asarray(errs))
    metrics.update(bucket_summary(kl, exclude))
    return metrics, np.asarray(nll)


def bucket_summary(kl, exclude):
    keep = np.ones(len(kl), dtype=bool)
    keep[list(exclude)] = False
    kl = np.asarray(kl)[keep]
    finite = np.isfinite(kl)
    return {
        "bucket_kl_rows": len(kl),
        "bucket_kl_mean": float(kl.mean()) if kl.size and finite.all() else None,
        "bucket_kl_max": float(kl.max()) if kl.size and finite.all() else None,
        "bucket_kl_nonfinite_rows": int((~finite).sum()),
    }


def sequence_report(ref, cand, spec, *, parity):
    tokens = array(ref, "tokens")
    ctokens = np.fromfile(cand / "tokens.i32", dtype="<i4") if parity else array(cand, "tokens")
    if not np.array_equal(tokens, ctokens):
        raise ValueError(f"{cand}: tokens differ from reference")
    if spec["mode"] == "needle":
        expected = spec["expected_ids"]
        ref_answer, cand_answer = (
            array(root, "greedy_answer_ids").tolist() for root in (ref, cand)
        )
        if len(cand_answer) != len(expected) or any(not 0 <= i < DOMAIN for i in cand_answer):
            raise ValueError(f"{cand}: invalid greedy answer length or IDs")
        return {
            "expected_ids": expected,
            "reference_ids": ref_answer,
            "candidate_ids": cand_answer,
            "candidate_matches_reference": cand_answer == ref_answer,
            "candidate_matches_expected": cand_answer == expected,
        }

    residuals = {}
    if spec["mode"] == "diagnostic":
        positions = array(ref, "positions")
        if not parity and not np.array_equal(positions, array(cand, "positions")):
            raise ValueError(f"{cand}: residual checkpoints differ from reference")
        for layer in LAYERS:
            name = f"residual_l{layer}"
            if parity:
                words = np.memmap(cand / f"residual_s0_l{layer}.bf16", dtype="<u2", mode="r")
                values = expand_bf16(words.reshape(len(tokens), 4, 2048)[positions])
            else:
                values = array(cand, name)
            residuals[str(layer)] = residual_errors(array(ref, name), values)

    # The long NLL gate can consume just scorer output without materializing any candidate logits.
    if (
        spec["mode"] == "nll"
        and (cand / "nll.npy").is_file()
        and not (cand / "topk_ids.npy").is_file()
    ):
        return {"nll": paired_nll(array(ref, "nll"), array(cand, "nll"))}

    ids = array(ref, "topk_ids")
    lp = array(ref, "topk_logits").astype(np.float64) - array(ref, "logsumexp")[:, None]
    head = None
    if parity and (cand / "logprobs.npy").is_file():
        head = array(cand, "logprobs")
        if head.shape != (1, len(tokens) - 1, 248320) or head.dtype != "<f2":
            raise ValueError(f"{cand}: expected F16 [1, T-1, 248320] parity logprobs")
        head = head[0]

    exact = None
    subset = ()
    ref_full, cand_full = (root / "full_logits.npz" for root in (ref, cand))
    if spec.get("full_kl_positions"):
        if head is not None or cand_full.is_file():
            subset, kl = exact_distribution(ref_full, cand_full, len(tokens), head)
            if len(subset) != spec["full_kl_positions"]:
                raise ValueError(f"{ref_full}: KL position count differs from run manifest")
            exact = summarize_exact(subset, kl)
        else:
            exact = {"unavailable": "candidate does not include full-vocabulary rows"}

    if head is not None:
        distribution, nll = dense_distribution(head, tokens, ids, lp, exclude=subset)
        if (cand / "nll.npy").is_file():
            nll = array(cand, "nll")
    else:
        cids = array(cand, "topk_ids")
        clp = array(cand, "topk_logits").astype(np.float64) - array(cand, "logsumexp")[:, None]
        distribution = compact_distribution(ids, lp, cids, clp, exclude=subset)
        nll = array(cand, "nll")
    result = {"distribution": distribution, "nll": paired_nll(array(ref, "nll"), nll)}
    if exact is not None:
        result["full_kl"] = exact
    if residuals:
        result["residuals"] = residuals
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, action="append", default=[], help="compact dump root")
    ap.add_argument("--parity", type=Path, action="append", default=[], help="raw parity dump root")
    ap.add_argument("--sequence", action="append", help="sequence names; default all")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if not (args.candidate or args.parity):
        ap.error("at least one --candidate or --parity is required")
    ref = json.loads((args.reference / "run.json").read_text())
    if ref["schema"] != DUMP_SCHEMA:
        raise ValueError("unsupported reference dump schema")
    specs = {s["name"]: s for s in ref["sequences"]}
    names = list(specs)
    if args.sequence and not set(args.sequence) <= set(names):
        ap.error(f"--sequence must be one of {names}")
    report = {"reference": str(args.reference), "candidates": {}}
    for parity, candidates in ((False, args.candidate), (True, args.parity)):
        for cand in candidates:
            if not parity:
                meta = json.loads((cand / "run.json").read_text())
                if meta["schema"] != DUMP_SCHEMA:
                    raise ValueError(f"{cand}: unsupported candidate dump schema")
            sequences = {
                name: sequence_report(
                    args.reference / name, cand / name, specs[name], parity=parity
                )
                for name in args.sequence or names
            }
            cell = {
                "bucket_kl_partition": "reference top-k plus other with dense parity logits; common top-k otherwise",
                "reference_qsa_blocks": ref["qsa_blocks"],
                "sequences": sequences,
            }
            if not parity:
                cell["candidate_qsa_blocks"] = meta["qsa_blocks"]
            exact = [(name, s["full_kl"]) for name, s in sequences.items() if "full_kl" in s]
            if exact and all("kl_per_row" in s for _, s in exact):
                values = np.concatenate([s["kl_per_row"] for _, s in exact])
                rows = [(name, p) for name, s in exact for p in s["head_rows"]]
                pooled = summarize_exact(np.arange(len(values)), values)
                pooled["worst_sequence"], pooled["worst_row"] = rows[pooled["worst_row"]]
                del pooled["head_rows"], pooled["kl_per_row"]
                cell["pooled_full_kl"] = pooled
            report["candidates"][str(cand)] = cell
    if args.json:
        write_json(args.json, report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
