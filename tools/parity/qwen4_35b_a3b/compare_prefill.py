#!/usr/bin/env python3
"""Prepare HF token panels and check the R9700 prefill dump through layer 2."""

import argparse
from pathlib import Path

import numpy as np

TAPS = ("residual_l0", "residual_l1", "residual_l2", "hc_after_ple_l1")
DEEP_SPLIT = 4096
# (max relative L2, min cosine). About 1.6–1.8 times the worst observed relative
# L2 and cosine loss per tap on the original RTN panels: prose/code/chat/deep
# for A16, prose for A8. Unlike accumulated residuals, updates are sensitive to
# missing or attenuated layer work. Layer 1's update includes PLE.
PANEL_GATES = {
    "a16": {
        "residual_l0": (0.066, 0.99870),
        "residual_l1": (0.067, 0.99865),
        "residual_l2": (0.074, 0.99835),
        "hc_after_ple_l1": (0.074, 0.99838),
        "ple_delta": (0.060, 0.99913),
        "update_l1": (0.085, 0.99778),
        "update_l2": (0.141, 0.99430),
    },
    "a8": {
        "residual_l0": (0.077, 0.99850),
        "residual_l1": (0.071, 0.99883),
        "residual_l2": (0.080, 0.99855),
        "hc_after_ple_l1": (0.071, 0.99889),
        "ple_delta": (0.064, 0.99912),
        "update_l1": (0.067, 0.99903),
        "update_l2": (0.156, 0.99436),
    },
}
SPLIT_GATE = (0.02, 0.9998)  # same artifact, different tiled/compact and BF16 rounding paths


def prepare(reference: Path, out: Path, extend: bool) -> None:
    ids = np.load(reference / "tokens.npy").astype("<i4")
    if extend:
        if ids.size != DEEP_SPLIT:
            raise ValueError("--extend expects exactly 4096 reference ids")
        # Cross the 4096 boundary without changing any of the BF16 reference positions.
        ids = np.concatenate((ids, ids[:1]))
    out.parent.mkdir(parents=True, exist_ok=True)
    ids.tofile(out)


def words(dump: Path, tap: str, tokens: int) -> np.ndarray:
    path = dump / f"{tap}.bf16"
    if path.stat().st_size != tokens * 4 * 2048 * 2:
        raise ValueError(f"unexpected dump size: {path}")
    return np.memmap(path, dtype="<u2", mode="r", shape=(tokens, 4, 2048))


def represented(words: np.ndarray) -> np.ndarray:
    return (words.astype("<u4") << 16).view("<f4")


def metrics(blocks):
    ref2 = got2 = diff2 = dot = 0.0
    for ref, got in blocks:
        if ref.shape != got.shape or not (np.isfinite(ref).all() and np.isfinite(got).all()):
            raise ValueError("shape mismatch or nonfinite tap")
        a = ref.astype(np.float64).ravel()
        b = got.astype(np.float64).ravel()
        d = a - b
        ref2 += np.dot(a, a)
        got2 += np.dot(b, b)
        diff2 += np.dot(d, d)
        dot += np.dot(a, b)
    if not (ref2 > 0.0 and got2 > 0.0):
        raise ValueError("zero-norm tap")
    return np.sqrt(diff2 / ref2), dot / np.sqrt(ref2 * got2)


def check(label, pairs, gate):
    rel, cosine = metrics(pairs)
    ok = rel <= gate[0] and cosine >= gate[1]
    print(f"  {label:30s} rel-L2={rel:.8f}/{gate[0]:.5f} "
          f"cosine={cosine:.9f}/{gate[1]:.5f} {'PASS' if ok else 'FAIL'}")
    return ok


def check_schedule(dump: Path, boundaries: list[int]) -> np.ndarray:
    ids = np.fromfile(dump / "one" / "tokens.i32", dtype="<i4")
    if not np.array_equal(ids, np.fromfile(dump / "split" / "tokens.i32", dtype="<i4")):
        raise ValueError("one-shot and split tokens differ")
    if boundaries != sorted(set(boundaries)) or any(not 0 < i < ids.size for i in boundaries):
        raise ValueError(f"require tokens on both sides of each split {boundaries}, got {ids.size} tokens")
    for run, ends in (("one", [ids.size]), ("split", [*boundaries, ids.size])):
        if not np.array_equal(np.fromfile(dump / run / "chunks.i32", dtype="<i4"), ends):
            raise ValueError(f"{run} did not execute the required chunk schedule {ends}")
    return ids


def check_split(tap, one, split, boundaries) -> bool:
    ok = check(f"{tap} split/all", ((represented(one[i : i + 64]), represented(split[i : i + 64]))
                                     for i in range(0, len(one), 64)), SPLIT_GATE)
    for i in boundaries:
        ok &= check(f"{tap} split@{i}", [(represented(one[i - 1 : i + 1]),
                                          represented(split[i - 1 : i + 1]))], SPLIT_GATE)
    return ok


def compare(reference: Path, dump: Path, activation: str, boundaries: list[int]) -> bool:
    ids = np.load(reference / "tokens.npy")
    got = check_schedule(dump, boundaries)
    expected = np.concatenate((ids, ids[:1])) if DEEP_SPLIT in boundaries and ids.size == DEEP_SPLIT else ids
    if not np.array_equal(expected, got):
        raise ValueError("dump and reference tokens differ")
    if (dump / "activation.txt").read_text().strip() != activation:
        raise ValueError(f"dump does not match required activation profile {activation}")
    gate = PANEL_GATES[activation]
    positions = np.load(reference / "positions.npy")
    ple_delta = np.load(reference / "ple_inject_l1.npy")
    success = True

    print(f"{reference.name} {activation}: {ids.size} BF16 reference tokens, {got.size} emitted, {boundaries=}")
    previous = None
    for tap in TAPS:
        ref = np.load(reference / f"{tap}.npy", mmap_mode="r")
        rows = np.arange(len(ple_delta)) if tap == "hc_after_ple_l1" else positions
        one = words(dump / "one", tap, got.size)
        split = words(dump / "split", tap, got.size)
        sample = represented(one[rows])
        success &= check(f"{tap} BF16-source", [(ref, sample)], gate[tap])
        if tap == "hc_after_ple_l1":
            # The HF module reports the additive PLE branch, not the updated BF16 streams.
            pre = words(dump / "one", "residual_l0", got.size)
            delta = sample - represented(pre[rows])
            success &= check("PLE delta BF16-source", [(ple_delta, delta)], gate["ple_delta"])
        else:
            if previous is not None:
                update = tap.replace("residual", "update")
                ref_prev, sample_prev = previous
                success &= check(f"{update} BF16-source", [(ref - ref_prev, sample - sample_prev)],
                                 gate[update])
            previous = ref, sample
        success &= check_split(tap, one, split, boundaries)
    return success


def smoke(dump: Path, tokens: int, boundaries: list[int]) -> bool:
    got = check_schedule(dump, boundaries)
    if got.size != tokens:
        raise ValueError(f"expected {tokens} smoke tokens, got {got.size}")
    success = True
    for tap in TAPS:
        success &= check_split(tap, words(dump / "one", tap, tokens),
                               words(dump / "split", tap, tokens), boundaries)
    return success


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="mode", required=True)
    p = subs.add_parser("prepare", help="write I32 token input for the HIP dumper")
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--extend", action="store_true", help="append one token to the 4096-token panel")
    compare_args = subs.add_parser("compare", help="BF16-source and split parity")
    compare_args.add_argument("reference", type=Path)
    compare_args.add_argument("--activation", choices=PANEL_GATES, required=True)
    smoke_args = subs.add_parser("smoke", help="split parity without a BF16-source reference")
    smoke_args.add_argument("--tokens", type=int, required=True)
    for p in (compare_args, smoke_args):
        p.add_argument("dump", type=Path)
        p.add_argument("--splits", type=int, nargs="+", required=True,
                       help="required interior chunk endpoints in the split run")
    args = parser.parse_args()
    try:
        if args.mode == "prepare":
            prepare(args.reference, args.output, args.extend)
        elif args.mode == "compare":
            if not compare(args.reference, args.dump, args.activation, args.splits):
                raise SystemExit(1)
        elif not smoke(args.dump, args.tokens, args.splits):
            raise SystemExit(1)
    except ValueError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
