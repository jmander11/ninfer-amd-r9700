"""Read AMD Qwen4 --speculation-log v1 sessions; summarize acceptance and settled timings."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def sessions(path: Path):
    by_session = {}
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            record = json.loads(line)
            sid, event = record["session"], record["event"]
            if event == "session_start":
                if sid in by_session or (record["version"], record["target"]) != (
                    1,
                    "qwen4_35b_a3b",
                ):
                    raise ValueError(f"{path}:{line_number}: duplicate or unsupported session")
                by_session[sid] = {
                    "start": record,
                    "timing": {},
                    "rows": defaultdict(list),
                    "outcomes": {},
                    "drops": None,
                    "closed": False,
                }
                continue
            data = by_session[sid]
            if data["closed"] or (data["drops"] is not None and event != "session_end"):
                raise ValueError(f"{path}:{line_number}: record after session terminal records")
            if event == "row":
                data["rows"][record["batch"]].append(record)
            elif event == "timing":
                batch = record["batch"]
                if batch in data["timing"]:
                    raise ValueError(f"duplicate batch {batch} in {sid}")
                data["timing"][batch] = record
            elif event == "request_outcome":
                request = record["request"]
                if request in data["outcomes"]:
                    raise ValueError(f"duplicate outcome {request} in {sid}")
                data["outcomes"][request] = record
            elif event == "drops":
                data["drops"] = record
            elif event == "session_end":
                data["closed"] = True
            else:
                raise ValueError(f"unknown event {event!r}")
    if not by_session:
        raise ValueError("no speculation sessions")
    for sid, data in by_session.items():
        if not data["closed"] or data["drops"] is None:
            raise ValueError(f"session {sid} did not close (server exit or log write failure)")
        drops = data["drops"]
        if drops["batches"] or drops["outcomes"]:
            raise ValueError(f"session {sid} dropped telemetry: {drops}")
        if data["timing"].keys() != data["rows"].keys():
            raise ValueError(f"missing batch timing or row records in {sid}")
        for batch, timing in data["timing"].items():
            rows = data["rows"][batch]
            k = timing["k"]
            if (
                len(rows) != timing["concurrency"]
                or len({r["request"] for r in rows}) != len(rows)
                or not 0 <= k <= data["start"]["ceiling"]
                or any(
                    not math.isfinite(timing[key]) or timing[key] < 0
                    for key in ("verify_ms", "host_decode_ms", "host_commit_ms")
                )
            ):
                raise ValueError(f"invalid timing/membership for {sid}/{batch}")
            for row in rows:
                if (
                    row["request"] not in data["outcomes"]
                    or not 0 <= row["extent"] <= k
                    or not 0 <= row["accepted"] <= min(row["published"], row["raw_accepted"])
                    or row["raw_accepted"] > row["extent"]
                    or not 0 <= row["published"] <= row["raw_accepted"] + 1
                    or row["sampler"] not in ("greedy", "p-less", "sampled")
                    or len(row["top1_q"]) != k
                    or len(row["prior_hazard_exposure"]) != 7
                ):
                    raise ValueError(f"invalid trace row for {sid}/{batch}: {row}")
    return by_session


def summarize(data, requests=None):
    batches = defaultdict(list)
    for batch, timing in data["timing"].items():
        rows = data["rows"][batch]
        if requests is not None and not any(row["request"] in requests for row in rows):
            continue
        if requests is not None and any(row["request"] not in requests for row in rows):
            raise ValueError(f"wave splits a compact batch: {batch}")
        batches[timing["concurrency"], timing["k"]].append((timing, rows))
    cells = []
    for (lanes, k), batch_rows in sorted(batches.items()):
        clean = [timing for timing, _ in batch_rows if not timing["copy_overlap"]]
        rows = [row for _, batch in batch_rows for row in batch]
        full = [row for row in rows if row["full_walk"] and row["extent"] == k]
        samplers = {}
        for sampler in sorted({r["sampler"] for r in rows}):
            chosen = [r for r in rows if r["sampler"] == sampler]
            drafted, accepted = sum(r["extent"] for r in chosen), sum(r["accepted"] for r in chosen)
            samplers[sampler] = {
                "rows": len(chosen),
                "accepted": accepted,
                "drafted": drafted,
                "acceptance": accepted / drafted if drafted else None,
            }
        cells.append(
            {
                "lanes": lanes,
                "k": k,
                "batches": len(batch_rows),
                "clean_batches": len(clean),
                "published": sum(r["published"] for r in rows),
                "full_walk_rows": len(full),
                "full_walk_accepted_per_row": mean(r["accepted"] for r in full) if full else None,
                "mean_verify_ms": mean(t["verify_ms"] for t in clean) if clean else None,
                "mean_host_decode_ms": mean(t["host_decode_ms"] for t in clean) if clean else None,
                "mean_host_commit_ms": mean(t["host_commit_ms"] for t in clean) if clean else None,
                "samplers": samplers,
            }
        )
    outcomes = defaultdict(int)
    for request, record in data["outcomes"].items():
        if requests is None or request in requests:
            outcomes[record["finish"]] += 1
    return {
        "session": data["start"]["session"],
        "ceiling": data["start"]["ceiling"],
        "adaptive": data["start"]["adaptive"],
        "outcomes": dict(outcomes),
        "cells": cells,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = (
        json.dumps([summarize(data) for data in sessions(args.trace).values()], indent=2) + "\n"
    )
    if args.out:
        with args.out.open("x") as out:
            out.write(result)
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
