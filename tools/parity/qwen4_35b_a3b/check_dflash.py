#!/usr/bin/env python3
"""Check DFlash greedy panels, accepted-prefix state and the packed verifier's numerical floor."""

import argparse
from pathlib import Path

import numpy as np


def tokens(path):
    lines = (line.split() for line in path.read_text().splitlines())
    return {
        tuple(x[:3] if x[0] == "tokens" else x[:1]): tuple(
            map(int, x[3:] if x[0] == "tokens" else x[1:])
        )
        for x in lines
        if x and x[0] in ("tokens", "masked")
    }


def exact(root, adaptive=False):
    for c in (1, 4):
        baseline = root / f"exact-c{c}-k-1.log"
        expected = tokens(baseline)
        if len(expected) != 3 * c + 1:
            raise ValueError(f"incomplete target-only panels at C{c}")
        # Qualify a contiguous prefix using only the ordinary BF16 top-2 separation.
        # Don't compare after a near tie: then the continuations may no longer condition
        # on the same history. K0 and the constrained panel have no qualification filter.
        margins = {
            ("tokens", x[1], x[2]): tuple(map(float, x[3:]))
            for line in baseline.read_text().splitlines()
            if (x := line.split()) and x[0] == "margins"
        }
        cuts = {
            key: next((i for i, gap in enumerate(margins[key]) if gap <= 0.25), len(values))
            if key[0] == "tokens"
            else len(values)
            for key, values in expected.items()
        }
        if min(cuts.values()) < 5:
            raise ValueError(f"insufficient qualified tokens at C{c}: {cuts}")
        for k in ("adaptive",) if adaptive else range(8):
            got = tokens(root / f"exact-c{c}-k{k}.log")
            bad = [
                key
                for key in expected
                if key not in got
                or len(expected[key]) != len(got[key])
                or expected[key][: cuts[key] if k else None] != got[key][: cuts[key] if k else None]
            ]
            if bad or got.keys() != expected.keys():
                raise ValueError(f"C{c} K{k} exact greedy mismatch: {bad}")
        if adaptive:
            print(f"C{c}: adaptive matched all {sum(cuts.values())} qualified greedy/masked tokens")
        else:
            print(
                f"C{c}: K0 matched all {sum(map(len, expected.values()))} tokens; "
                f"K1-7 matched all {sum(cuts.values())} qualified greedy/masked tokens per width"
            )


def bf16(raw):
    return (raw.view("<u2").astype("<u4") << 16).view("<f4")


def fold(root):
    eager, verify = (
        np.memmap(root / f"{mode}-state.bin", dtype="u1", mode="r") for mode in ("eager", "verify")
    )

    # The two forwards use different arithmetic profiles and must see the same forced inputs.
    # Compare represented BF16 conv/PLE and FP32 recurrent states, not quantized page words:
    # an upstream arithmetic difference may move an individual value over a codec threshold.
    def rel(a, b):
        return float(np.linalg.norm(a - b)) / max(float(np.linalg.norm(a)), 1e-12)

    pos = 0

    def plane(size, decode):
        nonlocal pos
        part = slice(pos, pos + size)
        pos += size
        return rel(decode(eager[part]), decode(verify[part]))

    gdn = np.array(
        [
            (plane(8192 * 3 * 2, bf16), plane(128 * 128 * 32 * 4, lambda x: x.view("<f4")))
            for _ in range(30)
        ]
    )
    ple = plane(8192 * 9 * 2, bf16)
    logits = plane(248077 * 2, bf16)
    conv, recurrent = gdn.max(axis=0)
    if not (conv < 0.065 and recurrent < 0.045 and ple < 0.001 and logits < 0.09):
        raise ValueError(
            f"partial fold differs from eager: conv={conv}, recurrent={recurrent}, PLE={ple}, logits={logits}"
        )
    print(
        f"partial fold max relative L2: conv={conv:.5f}, recurrent={recurrent:.5f}, PLE={ple:.7f}, logits={logits:.5f}"
    )


def verify_floor(root):
    def logits(path, width):
        values = bf16(np.fromfile(path, dtype="<u2")).reshape(2, width, 248320)[..., :248077]
        if not np.isfinite(values).all():
            raise ValueError(f"nonfinite logical logits: {path}")
        return values.astype(np.float64)

    def kl(logp, p, logq):
        logq = logq - logq.max(axis=-1, keepdims=True)
        logq -= np.log(np.exp(logq).sum(axis=-1, keepdims=True))
        return np.maximum(np.sum(p * (logp - logq), axis=-1), 0)

    for width in range(2, 9):
        errors, misses = [], []
        for panel in range(3):
            base = root / f"w{width}-p{panel}"
            serial, *candidates = (
                logits(Path(f"{base}-{route}.bf16"), width)
                for route in ("serial", "packed", "floor", "prefill")
            )
            top = serial.argmax(axis=-1)
            serial -= serial.max(axis=-1, keepdims=True)
            serial -= np.log(np.exp(serial).sum(axis=-1, keepdims=True))
            p = np.exp(serial)
            errors.append([kl(serial, p, x) for x in candidates])
            misses.append([top != x.argmax(axis=-1) for x in candidates])
        packed, compact, prefill = np.concatenate(errors, axis=1)
        measured = np.maximum(compact, prefill)
        # These are empirical route envelopes, not exact arithmetic equivalence. Use the
        # ordinary wider decode and A16 block prefill on each identical forced history.
        # Allow 0.05 nats excess over that pointwise floor for packed-only reductions.
        excess = packed - measured
        packed_miss, compact_miss, prefill_miss = np.concatenate(misses, axis=1)
        total = packed.size

        def fmt(a):
            return ",".join(f"{x:.4g}" for x in a)

        print(
            f"W{width} top1={total - packed_miss.sum()}/{total} "
            f"packed KL p50/p95/max={fmt(np.percentile(packed, (50, 95, 100)))} "
            f"floor max={measured.max():.5g}\n"
            f"  per-column max packed={fmt(packed.max(axis=0))}\n"
            f"  per-column max floor ={fmt(measured.max(axis=0))}\n"
            f"  per-column max excess={fmt(excess.max(axis=0))}"
        )
        if excess.max() > 0.05 or packed_miss.sum() > (compact_miss | prefill_miss).sum():
            raise ValueError(
                f"W{width} packed verification exceeded the same-column numerical floor"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fold-only", action="store_true")
    mode.add_argument("--verify-floor", action="store_true")
    mode.add_argument("--adaptive-exact", action="store_true")
    args = parser.parse_args()
    if args.verify_floor:
        verify_floor(args.evidence / "verify")
    elif args.adaptive_exact:
        exact(args.evidence, adaptive=True)
    else:
        fold(args.evidence / "fold")
        if not args.fold_only:
            exact(args.evidence)
