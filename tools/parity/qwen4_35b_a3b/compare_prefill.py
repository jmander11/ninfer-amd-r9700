#!/usr/bin/env python3
"""Prepare Qwen4 token panels and compare 40-layer R9700 prefill/score evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

LAYERS = (0, 1, 2, 3, 7, 19, 39)
TAPS = (*[f"residual_l{i}" for i in LAYERS], "hc_after_ple_l1")
VOCAB, DOMAIN, TOPK = 248320, 248077, 64
SHORT_SPLITS, DEEP_SPLITS = (1, 64), (1, 64, 4096, 4097)
# (max relative L2, min cosine). Early A16 limits retained from S8a part 1.
# New limits allow ~1.6-1.8x the measured worst relative L2 and cosine loss
# across the NVFP4 A16 panels. Increments compare consecutive *saved* taps;
# e.g. update_l7 is L7-L3, not L7-L6. L1-L0 includes PLE.
PANEL_GATES = {
    "residual_l0": (0.066, 0.99870),
    "residual_l1": (0.067, 0.99865),
    "residual_l2": (0.074, 0.99835),
    "residual_l3": (0.090, 0.99760),
    "residual_l7": (0.100, 0.99720),
    "residual_l19": (0.240, 0.98300),
    "residual_l39": (0.325, 0.96850),
    "hc_after_ple_l1": (0.074, 0.99838),
    "ple_delta": (0.060, 0.99913),
    "update_l1": (0.085, 0.99778),
    "update_l2": (0.141, 0.99430),
    "update_l3": (0.232, 0.98410),
    "update_l7": (0.152, 0.99330),
    "update_l19": (0.271, 0.97830),
    "update_l39": (0.331, 0.96740),
}
# Preserve the previous A8 early-tap gates; later limits calibrated on A8 prose.
A8_PANEL_GATES = {
    "residual_l0": (0.077, 0.99850),
    "residual_l1": (0.071, 0.99883),
    "residual_l2": (0.080, 0.99855),
    "hc_after_ple_l1": (0.071, 0.99889),
    "ple_delta": (0.064, 0.99912),
    "update_l1": (0.067, 0.99903),
    "update_l2": (0.156, 0.99436),
    "residual_l3": (0.084, 0.99820),
    "update_l3": (0.214, 0.98660),
    "residual_l7": (0.101, 0.99730),
    "update_l7": (0.134, 0.99500),
    "residual_l19": (0.178, 0.99090),
    "update_l19": (0.198, 0.98860),
    "residual_l39": (0.140, 0.99430),
    "update_l39": (0.140, 0.99430),
}
# Same represented weights/cache, not necessarily identical arithmetic: compact
# and tiled paths and roundoff amplified by expert routing. Check every column
# collectively and both columns around each boundary. Keep the early split gate.
SPLIT_GATES = {
    "residual_l3": (0.061, 0.99890),
    "residual_l7": (0.064, 0.99880),
    "residual_l19": (0.216, 0.98630),
    "residual_l39": (0.355, 0.96310),
}
EARLY_SPLIT_GATE = (0.02, 0.9998)


def array(root, name):
    return np.load(root / f"{name}.npy", mmap_mode="r", allow_pickle=False)


def prepare(reference, out, extend):
    ids = array(reference, "tokens").astype("<i4")
    if extend:
        if ids.size != 4096:
            raise ValueError("--extend expects exactly 4096 reference ids")
        ids = np.concatenate((ids, ids[:2]))
    out.parent.mkdir(parents=True, exist_ok=True)
    ids.tofile(out)


def words(dump, name, shape):
    path = dump / f"{name}.bf16"
    if path.stat().st_size != 2 * np.prod(shape, dtype=np.int64):
        raise ValueError(f"unexpected dump size: {path}")
    return np.memmap(path, dtype="<u2", mode="r", shape=shape)


def represented(bits):
    return (bits.astype("<u4") << 16).view("<f4")


def residual_metrics(blocks, gate):
    ref2 = got2 = diff2 = dot = 0.0
    for ref, got in blocks:
        if ref.shape != got.shape or not (np.isfinite(ref).all() and np.isfinite(got).all()):
            raise ValueError("shape mismatch or nonfinite residual")
        a, b = (x.astype(np.float64).ravel() for x in (ref, got))
        d = a - b
        ref2 += np.dot(a, a)
        got2 += np.dot(b, b)
        diff2 += np.dot(d, d)
        dot += np.dot(a, b)
    if not (ref2 > 0.0 and got2 > 0.0):
        raise ValueError("zero-norm residual")
    rel, cos = float(np.sqrt(diff2 / ref2)), float(dot / np.sqrt(ref2 * got2))
    report = {"rel_l2": rel, "cosine": cos}
    if gate is not None:
        report.update(
            max_rel_l2=gate[0], min_cosine=gate[1], passed=rel <= gate[0] and cos >= gate[1]
        )
    return report


def check_schedule(ref_ids, dump):
    ids = np.fromfile(dump / "one" / "tokens.i32", dtype="<i4")
    splits = DEEP_SPLITS if len(ids) > DEEP_SPLITS[-1] else SHORT_SPLITS
    expected = np.concatenate((ref_ids, ref_ids[:2])) if len(ref_ids) == 4096 else ref_ids
    if not np.array_equal(ids, expected) or not np.array_equal(
        ids, np.fromfile(dump / "split" / "tokens.i32", dtype="<i4")
    ):
        raise ValueError("input IDs differ across schedules or from the prepared reference")
    if splits[-1] >= ids.size:
        raise ValueError("need a token on both sides of each split")
    for run, ends in (("one", [len(ids)]), ("split", [*splits, len(ids)])):
        if not np.array_equal(np.fromfile(dump / run / "chunks.i32", dtype="<i4"), ends):
            raise ValueError(f"{run} did not use the required chunk endpoints {ends}")
    return ids, splits


def residuals(reference, dump, count, boundaries, profile):
    panel_gates = {"a16 nvfp4": PANEL_GATES, "a8 nvfp4": A8_PANEL_GATES}.get(profile, {})
    split_gates = (
        SPLIT_GATES
        if profile == "a16 nvfp4"
        else {
            "residual_l3": (0.032, 0.99970),
            "residual_l7": (0.057, 0.99904),
            "residual_l19": (0.252, 0.98130),
            "residual_l39": (0.222, 0.98545),
        }
    )
    positions = array(reference, "positions")
    ple_delta = array(reference, "ple_inject_l1")
    bf16, split_metrics, increments = {}, {}, {}
    previous, pre_ple = None, None
    for tap in TAPS:
        ref = array(reference, tap)
        rows = np.arange(len(ple_delta)) if tap == "hc_after_ple_l1" else positions
        one, split = (words(dump / run, tap, (count, 4, 2048)) for run in ("one", "split"))
        sample = represented(one[rows])
        bf16[tap] = residual_metrics([(ref, sample)], panel_gates.get(tap))
        if tap == "residual_l0":
            pre_ple = represented(one[: len(ple_delta)])
        if tap == "hc_after_ple_l1":
            # The reference stores the additive branch, not its rounded stream difference.
            increments["ple_delta"] = residual_metrics(
                [(ple_delta, sample - pre_ple)], panel_gates.get("ple_delta")
            )
        else:
            if previous is not None:
                name = tap.replace("residual", "update")
                ref_prev, sample_prev = previous
                increments[name] = residual_metrics(
                    [(ref - ref_prev, sample - sample_prev)], panel_gates.get(name)
                )
            previous = ref, sample
        gate = split_gates.get(tap, EARLY_SPLIT_GATE) if panel_gates else None
        split_metrics[tap] = {
            "all": residual_metrics(
                (
                    (represented(one[i : i + 64]), represented(split[i : i + 64]))
                    for i in range(0, count, 64)
                ),
                gate,
            ),
            **{
                str(i): residual_metrics(
                    [(represented(one[i - 1 : i + 1]), represented(split[i - 1 : i + 1]))], gate
                )
                for i in boundaries
            },
        }
    return {"bf16": bf16, "increments": increments, "split": split_metrics}


def logsumexp(rows):
    top = rows.max(axis=1)
    return top + np.log(np.exp(rows - top[:, None]).sum(axis=1, dtype=np.float64))


def stable_topk(rows):
    # Partition determines only the threshold; explicitly choose lower IDs at its tie.
    cutoff = np.partition(rows, -TOPK, axis=1)[:, -TOPK]
    ids = []
    for row, limit in zip(rows, cutoff, strict=True):
        above = np.flatnonzero(row > limit)
        chosen = np.concatenate((above, np.flatnonzero(row == limit)[: TOPK - len(above)]))
        ids.append(chosen[np.lexsort((chosen, -row[chosen]))])
    ids = np.asarray(ids, dtype="<i4")
    return ids, np.take_along_axis(rows, ids, axis=1)


def exact_kl(ref_lp, cand_lp):
    return np.maximum((np.exp(ref_lp) * (ref_lp - cand_lp)).sum(axis=1), 0.0)


def bucket_kl(ref_lp, cand_lp, ref_ids):
    # Keep the reference top-k as singleton bins, combine everything else.
    p = np.exp(ref_lp)
    p /= np.maximum(p.sum(axis=1, keepdims=True), 1.0)  # reference LSE is rounded FP32
    p_tail = np.maximum(0.0, 1.0 - p.sum(axis=1))
    known = np.take_along_axis(cand_lp, ref_ids, axis=1)
    q = np.exp(cand_lp)
    np.put_along_axis(q, ref_ids, 0.0, axis=1)
    q_tail = q.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0.0, p * (np.log(p) - known), 0.0).sum(axis=1)
        terms += np.where(p_tail > 0.0, p_tail * (np.log(p_tail) - np.log(q_tail)), 0.0)
    return np.maximum(terms, 0.0)


def kl_summary(kl, positions):
    if len(kl) != len(positions) or not kl.size or not np.isfinite(kl).all() or (kl < 0).any():
        raise ValueError("invalid KL values")
    return {
        "rows": len(kl),
        "mean": float(kl.mean()),
        "p99": float(np.percentile(kl, 99)),
        "max": float(kl.max()),
        "worst_row": int(positions[kl.argmax()]),
    }


def nll(path, size):
    value = np.fromfile(path / "nll.f32", dtype="<f4").astype(np.float64)
    if value.shape != (size,) or not np.isfinite(value).all() or (value < -1e-5).any():
        raise ValueError(f"{path}: invalid teacher-forced NLL")
    np.save(path / "nll.npy", value.astype("<f4"))
    return value


def paired_nll(ref, got):
    if ref.shape != got.shape or not ref.size or not np.isfinite(ref).all():
        raise ValueError("invalid paired NLL")
    delta = got - ref
    return {
        "rows": len(ref),
        "reference_ppl": float(np.exp(ref.mean())),
        "candidate_ppl": float(np.exp(got.mean())),
        "mean_delta_nll": float(delta.mean()),
        "ppl_ratio": float(np.exp(delta.mean())),
        "max_abs_delta_nll": float(np.abs(delta).max()),
    }


def full_reference(ref, length):
    path = ref / "full_logits.npz"
    if not path.is_file():
        return np.empty(0, dtype=np.int32), None
    with np.load(path, allow_pickle=False) as data:
        pos, rows = data["positions"], data["logits"]
    if (
        pos.ndim != 1
        or pos.dtype != "<i4"
        or not len(pos)
        or pos[0] < 0
        or pos[-1] >= length
        or (np.diff(pos) <= 0).any()
        or rows.shape != (len(pos), DOMAIN)
        or rows.dtype not in (np.dtype("<u2"), np.dtype("<f2"))
    ):
        raise ValueError(f"{path}: invalid full-vocabulary evidence")
    return pos, rows


def heads(ref, dump, ids, ref_count, splits):
    ref_top_ids = array(ref, "topk_ids")
    ref_lp = array(ref, "topk_logits").astype(np.float64) - array(ref, "logsumexp")[:, None]
    if (
        ref_top_ids.shape != (ref_count, TOPK)
        or ref_lp.shape != ref_top_ids.shape
        or (ref_top_ids < 0).any()
        or (ref_top_ids >= DOMAIN).any()
        or not np.isfinite(ref_lp).all()
    ):
        raise ValueError("invalid reference top-k or normalizer")
    exact_pos, exact_rows = full_reference(ref, ref_count)
    count = len(ids)
    ref_nll = array(ref, "nll").astype(np.float64)
    runs = (dump / "one", dump / "split") if splits else (dump,)
    nruns = len(runs)
    logits = [words(run, "logits", (count, VOCAB)) for run in runs]
    scores = [nll(run, count - 1) for run in runs]
    all_top = np.empty((nruns, count, TOPK), dtype="<i4")
    all_values = np.empty((nruns, count, TOPK), dtype="<f4")
    all_lse = np.empty((nruns, count), dtype="<f8")
    bucket = np.empty((nruns, ref_count), dtype=np.float64)
    exact = np.empty((nruns, len(exact_pos)), dtype=np.float64)
    split_kl = np.empty(count, dtype=np.float64)
    nll_error = np.zeros(nruns, dtype=np.float64)
    for start in range(0, count, 16):
        end = min(start + 16, count)
        take = slice(start, end)
        ex = slice(*exact_pos.searchsorted([start, end]))
        exact_ref_lp = None
        if ex.start < ex.stop:
            x = exact_rows[ex]
            x = (represented(x) if x.dtype == "<u2" else x).astype(np.float64)
            if not np.isfinite(x).all():
                raise ValueError("nonfinite full-vocabulary reference")
            exact_ref_lp = x - logsumexp(x)[:, None]
        batch_lp = []
        for run in range(nruns):
            rows = represented(logits[run][take, :DOMAIN]).astype(np.float64)
            if not np.isfinite(rows).all():
                raise ValueError("nonfinite R9700 logits")
            all_top[run, take], all_values[run, take] = stable_topk(rows)
            lse = logsumexp(rows)
            all_lse[run, take] = lse
            lp = rows - lse[:, None]
            batch_lp.append(lp)
            targets = ids[start + 1 : end + 1]
            if len(targets):
                recovered = -lp[np.arange(len(targets)), targets]
                err = np.max(np.abs(recovered - scores[run][start : start + len(targets)]))
                nll_error[run] = max(nll_error[run], err)
            stop = min(end, ref_count)
            if start < stop:
                rr = slice(start, stop)
                bucket[run, rr] = bucket_kl(ref_lp[rr], lp[: stop - start], ref_top_ids[rr])
            if exact_ref_lp is not None:
                exact[run, ex] = exact_kl(exact_ref_lp, lp[exact_pos[ex] - start])
        if splits:
            split_kl[take] = exact_kl(*batch_lp)
    # This is a scorer alignment/FP32 normalization check against the *same* BF16
    # logits, not a gate on artifact quality vs BF16 source or across schedules.
    if (nll_error > 3e-5).any():
        raise ValueError(f"teacher-forced scores disagree with represented logits: {nll_error}")
    kept = np.setdiff1d(np.arange(ref_count), exact_pos, assume_unique=True)
    report = {}
    for run, root in enumerate(runs):
        np.save(root / "topk_ids.npy", all_top[run])
        np.save(root / "topk_logits.npy", all_values[run])
        np.save(root / "logsumexp.npy", all_lse[run])
        agree = all_top[run, :ref_count, 0] == ref_top_ids[:, 0]
        report[root.name] = {
            "top1_agreement": float(agree.mean()),
            "logit_rows": ref_count,
            "nll": paired_nll(ref_nll, scores[run][: ref_count - 1]),
            "scorer_max_abs_error": float(nll_error[run]),
        }
        if kept.size:
            report[root.name]["bucket_kl"] = kl_summary(bucket[run, kept], kept)
        if exact_pos.size:
            report[root.name]["exact_kl"] = kl_summary(exact[run], exact_pos)
    if not splits:
        return report[dump.name]
    report["one_vs_split"] = {
        "top1_agreement": float((all_top[0, :, 0] == all_top[1, :, 0]).mean()),
        "exact_kl": kl_summary(split_kl, np.arange(count)),
        "nll": paired_nll(*scores),
        "boundaries": {
            str(i): {
                "kl": split_kl[i - 1 : i + 1].tolist(),
                "one_top1": all_top[0, i - 1 : i + 1, 0].tolist(),
                "split_top1": all_top[1, i - 1 : i + 1, 0].tolist(),
            }
            for i in splits
        },
    }
    return report


def compare(reference, dump, head_only):
    ids = array(reference, "tokens")
    profile = (dump / "profile.txt").read_text().strip()
    report = {"panel": reference.name, "profile": profile, "reference_tokens": len(ids)}
    if profile not in {"a16 nvfp4", "a8 nvfp4", "a16 tq-k4-v3", "a8 tq-k4-v3"}:
        raise ValueError(f"unknown candidate profile: {profile}")
    if head_only:
        if not np.array_equal(ids, np.fromfile(dump / "tokens.i32", dtype="<i4")):
            raise ValueError("scored IDs differ from reference")
        report["head"] = heads(reference, dump, ids, len(ids), ())
        return report, True
    got, splits = check_schedule(ids, dump)
    report.update(input_tokens=len(got), split_endpoints=splits)
    taps = residuals(reference, dump, len(got), splits, profile)
    report["residuals"] = taps
    report["head"] = heads(reference, dump, got, len(ids), splits)
    results = [
        *taps["bf16"].values(),
        *taps["increments"].values(),
        *(r for tap in taps["split"].values() for r in tap.values()),
    ]
    return report, all(r.get("passed", True) for r in results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("prepare", help="write little-endian I32 tokens for the HIP driver")
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extend", action="store_true", help="add two tokens to the 4096-token panel")
    p = sub.add_parser("compare", help="compare BF16-source and same-artifact schedules")
    p.add_argument("reference", type=Path)
    p.add_argument("dump", type=Path)
    p.add_argument(
        "--head-only", action="store_true", help="single score run without residual dumps"
    )
    args = parser.parse_args()
    try:
        if args.mode == "prepare":
            prepare(args.reference, args.output, args.extend)
        else:
            report, ok = compare(args.reference, args.dump, args.head_only)
            print(json.dumps(report, indent=2, allow_nan=False))
            if not ok:
                raise SystemExit(1)
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
