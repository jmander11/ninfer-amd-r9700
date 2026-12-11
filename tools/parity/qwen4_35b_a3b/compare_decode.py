#!/usr/bin/env python3
"""Check represented Qwen4 decode panel outputs from ninfer_qwen4_decode_qual."""

import argparse
import json
from pathlib import Path

import numpy as np

from compare_prefill import DOMAIN, VOCAB, represented, words


def compare(reference, graph, eager):
    if not np.array_equal(graph, eager):
        raise ValueError("graph/eager logits are not bitwise identical")
    kl, top1 = [], []
    for a_bits, b_bits in zip(reference, graph, strict=True):
        a, b = (represented(bits[:DOMAIN]).astype(np.float64) for bits in (a_bits, b_bits))
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("nonfinite decoder logits")
        top1.append(a.argmax() == b.argmax())
        a -= a.max()
        b -= b.max()
        p = np.exp(a)
        norm = p.sum()
        kl.append(np.sum(p * (a - b + np.log(np.exp(b).sum()) - np.log(norm))) / norm)
    return {
        "rows": len(kl),
        "graph_eager_exact": True,
        "mean_kl": float(np.mean(kl)),
        "max_kl": float(np.max(kl)),
        "top1": float(np.mean(top1)),
    }


def teacher(root):
    prefill = words(root, "prefill", (96, VOCAB))
    graph, eager = (words(root, name, (40, VOCAB)) for name in ("decode", "eager"))
    return {"teacher_forced": compare(prefill[56:], graph, eager)}


def compact(root):
    result = {}
    for batch in (4, 12):
        for panel in ("identical", "different"):
            key = f"b{batch}-{panel}"
            single, graph, eager = (
                words(root, f"{key}-{name}", (8 * batch, VOCAB))
                for name in ("single", "graph", "eager")
            )
            lanes = graph.reshape(8, batch, VOCAB)
            if panel == "identical" and not np.all(lanes == lanes[:, :1, :]):
                raise ValueError("identical lanes have different compact outputs")
            result[key] = compare(single, graph, eager)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("teacher", "compact"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    result = (teacher if args.mode == "teacher" else compact)(args.root)
    print(json.dumps(result, indent=2))
    # These are same-weight schedule panels, not BF16-source admission gates. Route
    # flips from independent reduction profiles are tolerated; graph replay is exact.
    if any(
        row["mean_kl"] > 0.035 or row["max_kl"] > 0.40 or row["top1"] < 0.8
        for row in result.values()
    ):
        raise SystemExit("same-weight decode panel outside numerical bounds")


if __name__ == "__main__":
    main()
