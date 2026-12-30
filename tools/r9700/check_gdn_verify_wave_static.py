#!/usr/bin/env python3
"""Static admission checks for the compile-selected GDN verify normalization association."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


def fail(message: str) -> None:
    raise RuntimeError(message)


def exactly_one(matches: list[str], label: str) -> str:
    if len(matches) != 1:
        fail(f"expected one {label}, got {len(matches)}")
    return matches[0]


def section(text: str, kernel: str) -> str:
    # clang may re-enter the text section after emitting the kernel descriptor. Match the
    # function label and its own .size directive rather than counting section switches.
    matches = [
        m.group(0)
        for m in re.finditer(
            rf"(?ms)^(?P<name>_Z\w*{kernel}\w*):[^\n]*\n"
            rf".*?^[ \t]*\.size[ \t]+(?P=name),[^\n]*$",
            text,
        )
    ]
    return exactly_one(matches, f"assembly body for {kernel}")


def metadata(text: str, kernel: str) -> tuple[int, ...]:
    # Select the entire YAML entry, never fields belonging to the previous/next kernel.
    entries = re.split(r"(?m)^  - \.", text)
    block = exactly_one(
        [e for e in entries if re.search(rf"(?m)^[ \t]*\.name:[ \t]+_Z\w*{kernel}\w*[ \t]*$", e)],
        f"metadata entry for {kernel}",
    )
    fields = ("group_segment_fixed_size", "private_segment_fixed_size", "sgpr_count", "vgpr_count")
    return tuple(
        int(
            exactly_one(
                re.findall(rf"(?m)^[ \t]*\.{field}:[ \t]+(\d+)[ \t]*$", block),
                f"{field} for {kernel}",
            )
        )
        for field in fields
    )


def instruction_count(asm: str, mnemonic: str) -> int:
    return len(re.findall(rf"(?m)^[ \t]+{mnemonic}\b", asm))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("off", type=Path)
    parser.add_argument("on", type=Path)
    args = parser.parse_args()
    off = args.off.read_text(encoding="utf-8")
    on = args.on.read_text(encoding="utf-8")

    # The candidate selector and its resource budget apply only to the 48-head instantiation.
    ordinary_true = "15ordinary_kernelILb1ELi48EE"
    ordinary_false = "15ordinary_kernelILb0ELi48EE"
    snapshot_false = "15snapshot_kernelILb0EE"
    for symbol in (ordinary_true, ordinary_false, snapshot_false):
        if section(off, symbol) != section(on, symbol):
            fail(f"selector changed an excluded kernel: {symbol}")

    expected = {
        ("off", "15snapshot_kernelILb1EE"): (1536, 0, 44, 58),
        ("on", "15snapshot_kernelILb1EE"): (1032, 0, 48, 60),
        ("off", "13record_kernelILb1ELi48EE"): (18560, 0, 50, 60),
        ("on", "13record_kernelILb1ELi48EE"): (18560, 0, 50, 60),
        ("off", "13record_kernelILb0ELi48EE"): (18560, 0, 40, 54),
        ("on", "13record_kernelILb0ELi48EE"): (18560, 0, 40, 58),
    }
    for (arm, symbol), wanted in expected.items():
        actual = metadata(off if arm == "off" else on, symbol)
        if actual != wanted:
            fail(f"{arm} {symbol} resources {actual} != {wanted}")
    snapshot = "15snapshot_kernelILb1EE"
    incumbent, candidate = section(off, snapshot), section(on, snapshot)
    if instruction_count(candidate, "ds_bpermute_b32") <= instruction_count(
        incumbent, "ds_bpermute_b32"
    ):
        fail(f"{snapshot}: candidate does not add the wave32 permutation reduction")
    if instruction_count(candidate, "s_barrier_signal") >= instruction_count(
        incumbent, "s_barrier_signal"
    ):
        fail(f"{snapshot}: candidate does not remove shared-tree synchronization")

    # Both record profiles already normalize in the wave. Changing the association must not
    # add workgroup synchronization. The fold-record body is intentionally not selected.
    for record in ("13record_kernelILb1ELi48EE", "13record_kernelILb0ELi48EE"):
        incumbent, candidate = section(off, record), section(on, record)
        for mnemonic in ("ds_bpermute_b32", "s_barrier_signal"):
            if instruction_count(candidate, mnemonic) != instruction_count(incumbent, mnemonic):
                fail(f"{record}: candidate changes {mnemonic} count")
    print("gdn verify wave-Q/K static checks: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
