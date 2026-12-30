"""Append the causal Qwen4-35B-A3B DFlash2 companion: NVFP4 matrices and BF16 codebooks.

Only config JSON and safetensors data are read from the checkpoint. Run with CPU PyTorch in
Python 3.11. The base artifact's object payloads are copied unchanged to a distinct output file.
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import torch

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ObjectSpec,
    ResourceObject,
    plan_objects,
)
from tools.convert.common import dflash2
from tools.convert.common.dflash2 import DrafterTensor
from tools.convert.common.nvfp4_quantize import ENCODER_PROFILE
from tools.convert.common.safetensors import ShardReader

from . import dflash_validation
from .inventory import FRONTEND_RESOURCES, HIDDEN, MODEL_ID, VOCAB, WEIGHTS_ID, build_inventory

__all__ = [
    "MODEL_ID",
    "WEIGHTS_ID",
    "DrafterTensor",
    "append",
    "inventory",
    "validate",
    "validate_config",
]

GEOMETRY = dflash2.Dflash2Geometry(
    hidden=HIDDEN, intermediate=6144, query_heads=16, kv_heads=2, vocab=VOCAB
)
FEATURE_LAYERS = (19, 23, 27, 31, 35)
ROPE = {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": False,
}


def inventory() -> tuple[DrafterTensor, ...]:
    return dflash2.inventory(GEOMETRY)


def validate_config(path: Path) -> None:
    """The facts the family drafter (src/targets/qwen4) and the Qwen4 leaf geometry assume."""
    dflash2.require_config(
        path,
        {
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": GEOMETRY.hidden,
            "intermediate_size": GEOMETRY.intermediate,
            "num_hidden_layers": dflash2.LAYERS,
            "num_attention_heads": GEOMETRY.query_heads,
            "num_key_value_heads": GEOMETRY.kv_heads,
            "head_dim": dflash2.HEAD_DIM,
            "vocab_size": GEOMETRY.vocab,
            "draft_vocab_size": GEOMETRY.vocab,
            "sliding_window": 2048,
            "rms_norm_eps": 1e-6,
            "use_gemma_norm": False,
            "attention_bias": False,
            "attention_sink_bias": False,
            "is_causal": True,
            "has_embed_tokens": False,
            "hidden_act": "silu",
            "layer_types": ["sliding_attention"] * dflash2.LAYERS,
            "rope_is_neox_style": True,
            "rope_parameters": ROPE,
            "dflash_config": {
                "block_size": 8,
                "target_layer_ids": list(FEATURE_LAYERS),
                "num_target_layers": None,
                "mask_token_id": 248077,
                "mask_token": "<|MASK|>",
                "attention_mode": "gqa",
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": dflash2.SELECTOR_RANK,
                "selector_top_k": 16,
                "output_multiplier": 1.0,
                "final_logit_softcapping": None,
                "projector_type": None,
                "attention_sink_bias": False,
                "attention_value_scale": None,
            },
        },
    )


def _base_specs(source: Artifact) -> tuple[ObjectSpec, ...]:
    if source.identity != ArtifactIdentity(MODEL_ID, WEIGHTS_ID):
        raise ValueError(f"the base must be {MODEL_ID}/{WEIGHTS_ID}")
    if any(obj.name.startswith("dflash/") for obj in source.objects):
        raise ValueError("the base already contains DFlash2 objects (complete or partial)")
    frontend_bytes = {
        obj.name.removeprefix("frontend/"): obj.bytes
        for obj in source.objects
        if isinstance(obj, ResourceObject) and obj.name.startswith("frontend/")
    }
    if frontend_bytes.keys() != FRONTEND_RESOURCES.keys():
        raise ValueError("base artifact does not match the Qwen4 frontend inventory")
    specs = tuple(plan.spec for plan in build_inventory(frontend_bytes))
    if source.objects != plan_objects(specs):
        raise ValueError("base artifact does not match the canonical AMD Qwen4 inventory")
    return specs


def _receipt_path(output: Path) -> Path:
    return output.with_name(output.name + ".conversion.json")


def _require_absent(path: Path) -> None:
    try:
        path.lstat()  # A dangling symlink is also an occupied destination.
    except FileNotFoundError:
        return
    raise FileExistsError(errno.EEXIST, "destination already exists", str(path))


def _receipt_report(
    base: Path, checkpoint: Path, base_objects: int, source_tensors: int, companion_objects: int
) -> dict[str, object]:
    return {
        "base": str(base.resolve()),
        "checkpoint": str(checkpoint.resolve()),
        "encoder": ENCODER_PROFILE,
        "base_objects": base_objects,
        "source_tensors": source_tensors,
        "companion_objects": companion_objects,
        "total_objects": base_objects + companion_objects,
        "matrices": "NVFP4",
        "selector_codebooks": "BF16",
    }


@contextmanager
def _staged_receipt(receipt: Path, report: dict[str, object]) -> Iterator[Path]:
    receipt.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(  # noqa: SIM115
        mode="w", encoding="utf-8", dir=receipt.parent, prefix=f".{receipt.name}.", delete=False
    )
    staged = Path(file.name)
    try:
        with file:
            json.dump(report, file, indent=2)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        yield staged
    finally:
        with suppress(OSError):
            staged.unlink(missing_ok=True)


def _publish_receipt(staged: Path, receipt: Path) -> None:
    # As with ArtifactWriter, only create the destination if still absent. Never open it.
    os.link(staged, receipt, follow_symlinks=False)


def append(base: Path, checkpoint: Path, output: Path) -> None:
    _require_absent(output)
    receipt = _receipt_path(output)
    _require_absent(receipt)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    plans = inventory()
    with Artifact.open(base) as source:
        base_specs = _base_specs(source)
        validate_config(checkpoint / "config.json")
        with ShardReader.from_file(checkpoint / "model.safetensors") as reader:
            source_tensors = dflash2.check_checkpoint(reader, plans)
            report = _receipt_report(base, checkpoint, len(base_specs), source_tensors, len(plans))
            with _staged_receipt(receipt, report) as staged:
                dflash2.append(source, reader, output, base_specs, plans)
                try:
                    _publish_receipt(staged, receipt)
                except OSError as error:
                    raise RuntimeError(
                        f"bundle published at {output}, but receipt publication failed: {error}. "
                        "After resolving the receipt path, rerun with --receipt-only."
                    ) from error


def _base_stamp(path: Path) -> tuple[int, int, int, int, int]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def validate(
    base: Path, checkpoint: Path, output: Path, *, receipt_only: bool = False
) -> dict[str, object]:
    """Check an existing bundle exactly; only write a receipt when explicitly requested."""
    receipt = _receipt_path(output)
    if receipt_only:
        _require_absent(receipt)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    validate_config(checkpoint / "config.json")
    base_before = _base_stamp(base)
    with (
        Artifact.open(base) as source,
        Artifact.open(output) as bundle,
        ShardReader.from_file(checkpoint / "model.safetensors") as reader,
    ):
        specs = _base_specs(source)
        result = dflash_validation.validate_payloads(source, bundle, specs, reader)
        if _base_stamp(base) != base_before:
            raise dflash_validation.ValidationError("base artifact changed during validation")
        if receipt_only:
            receipt_report = _receipt_report(
                base, checkpoint, len(specs), len(reader.names), len(bundle.objects) - len(specs)
            )
            with _staged_receipt(receipt, receipt_report) as staged:
                _publish_receipt(staged, receipt)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-artifact", required=True, type=Path)
    parser.add_argument("--dflash-model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--validate-only", action="store_true", help="check an existing --out without writing"
    )
    modes.add_argument(
        "--receipt-only",
        action="store_true",
        help="validate an existing --out and publish its missing receipt",
    )
    args = parser.parse_args()
    try:
        if args.validate_only or args.receipt_only:
            report = validate(
                args.base_artifact, args.dflash_model, args.out, receipt_only=args.receipt_only
            )
            print(json.dumps(report, indent=2))
        else:
            append(args.base_artifact, args.dflash_model, args.out)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
