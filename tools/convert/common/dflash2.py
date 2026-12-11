"""Append a fixed DFlash2 drafter companion to a base artifact: NVFP4 matrices, BF16 tensors.

The target owns the geometry, base inventory and checkpoint config. This module owns the
five-layer companion object order, source transforms and append transport. It does not handle
the fork's Qwen3.8-27B companion recipe.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch

from tools.artifact.container import (
    Artifact,
    ArtifactWriter,
    ObjectSpec,
    TensorSpec,
)
from tools.artifact.layouts import BLOCKSCALE_K16_M128X4_V1, CONTIGUOUS_LE_V1, encode_direct
from tools.convert.common.nvfp4_quantize import encode_nvfp4_from_bf16
from tools.convert.common.safetensors import ShardReader

LAYERS = 5
HEAD_DIM = 128
SELECTOR_RANK = 256


@dataclass(frozen=True, slots=True)
class Dflash2Geometry:
    """The drafter widths that shape the companion's objects; vocab is the target head's rows,
    which the selector codebooks match."""

    hidden: int
    intermediate: int
    query_heads: int
    kv_heads: int
    vocab: int

    @property
    def query(self) -> int:
        return self.query_heads * HEAD_DIM

    @property
    def kv(self) -> int:
        return self.kv_heads * HEAD_DIM


@dataclass(frozen=True, slots=True)
class DrafterTensor:
    spec: TensorSpec
    sources: tuple[str, ...]
    source_shapes: tuple[tuple[int, ...], ...]


def inventory(geometry: Dflash2Geometry) -> tuple[DrafterTensor, ...]:
    """The companion objects in artifact order, each with its checkpoint sources."""
    hidden, intermediate = geometry.hidden, geometry.intermediate
    # The grouped dynamic convolution projects two taps by two phases per group of 16 channels.
    kernel_rows = hidden // 16 * 4
    tensors: list[DrafterTensor] = []

    def add(
        name: str,
        shape: tuple[int, ...],
        sources: tuple[str, ...],
        source_shapes: tuple[tuple[int, ...], ...],
        *,
        matrix: bool = False,
    ) -> None:
        tensors.append(
            DrafterTensor(
                TensorSpec(
                    "dflash/" + name,
                    shape,
                    "NVFP4" if matrix else "BF16",
                    BLOCKSCALE_K16_M128X4_V1.name if matrix else CONTIGUOUS_LE_V1.name,
                ),
                sources,
                source_shapes,
            )
        )

    add(
        "feature_projection",
        (hidden, LAYERS * hidden),
        ("fc.weight",),
        ((hidden, LAYERS * hidden),),
        matrix=True,
    )
    add("context_norm", (hidden,), ("hidden_norm.weight",), ((hidden,),))
    for layer in range(LAYERS):
        dst = f"layers/{layer}/"
        src = f"layers.{layer}."
        add(dst + "input_norm", (hidden,), (src + "input_layernorm.weight",), ((hidden,),))
        add(
            dst + "attention/query_key_value",
            (geometry.query + 2 * geometry.kv, hidden),
            tuple(src + f"self_attn.{kind}_proj.weight" for kind in ("q", "k", "v")),
            ((geometry.query, hidden), (geometry.kv, hidden), (geometry.kv, hidden)),
            matrix=True,
        )
        for kind in ("query", "key"):
            add(
                dst + f"attention/{kind}_norm",
                (HEAD_DIM,),
                (src + f"self_attn.{kind[0]}_norm.weight",),
                ((HEAD_DIM,),),
            )
        add(
            dst + "attention/output",
            (hidden, geometry.query),
            (src + "self_attn.o_proj.weight",),
            ((hidden, geometry.query),),
            matrix=True,
        )
        add(
            dst + "attention_conv/base_kernel",
            (hidden, 2, 2),
            (src + "attention_conv.base_kernel",),
            ((2, 2, hidden),),
        )
        add(
            dst + "attention_conv/kernel_projection",
            (kernel_rows, hidden),
            (src + "attention_conv.kernel_projection.weight",),
            ((kernel_rows, hidden),),
            matrix=True,
        )
        add(
            dst + "post_attention_norm",
            (hidden,),
            (src + "post_attention_layernorm.weight",),
            ((hidden,),),
        )
        add(
            dst + "mlp/gate_up",
            (2 * intermediate, hidden),
            (src + "mlp.gate_proj.weight", src + "mlp.up_proj.weight"),
            ((intermediate, hidden), (intermediate, hidden)),
            matrix=True,
        )
        add(
            dst + "mlp/down",
            (hidden, intermediate),
            (src + "mlp.down_proj.weight",),
            ((hidden, intermediate),),
            matrix=True,
        )
        add(
            dst + "mlp_conv/base_kernel",
            (hidden, 2, 2),
            (src + "mlp_conv.base_kernel",),
            ((2, 2, hidden),),
        )
        add(
            dst + "mlp_conv/kernel_projection",
            (kernel_rows, hidden),
            (src + "mlp_conv.kernel_projection.weight",),
            ((kernel_rows, hidden),),
            matrix=True,
        )
    add("final_norm", (hidden,), ("norm.weight",), ((hidden,),))
    add(
        "selector/hidden_projection",
        (SELECTOR_RANK, hidden),
        ("candidate_selector.hidden_projection.weight",),
        ((SELECTOR_RANK, hidden),),
        matrix=True,
    )
    for kind in ("predecessor", "successor"):
        add(
            f"selector/{kind}_codebook",
            (SELECTOR_RANK, geometry.vocab),
            (f"candidate_selector.{kind}_codebook",),
            ((geometry.vocab, SELECTOR_RANK),),
        )
    return tuple(tensors)


def require_config(path: Path, expected: dict[str, object]) -> None:
    """Raise ValueError unless every expected top-level config entry is present and equal."""
    config = json.loads(path.read_text())
    if not isinstance(config, dict):
        raise ValueError("DFlash2 config must be a JSON object")
    for name, value in expected.items():
        if name not in config or config[name] != value:
            raise ValueError(f"DFlash2 config {name}: expected {value!r}, got {config.get(name)!r}")


def _chunks(data: memoryview) -> Iterator[memoryview]:
    for start in range(0, len(data), 16 << 20):
        yield data[start : start + (16 << 20)]


def check_checkpoint(reader: ShardReader, plans: tuple[DrafterTensor, ...]) -> int:
    """Require the exact source names, BF16 dtype and checkpoint shapes before writing."""
    names = {name for plan in plans for name in plan.sources}
    present = set(reader.names)
    if names != present:
        raise ValueError(
            f"DFlash2 source inventory: missing {sorted(names - present)}, "
            f"unexpected {sorted(present - names)}"
        )
    metadata = reader.metadata(sorted(names))
    for plan in plans:
        for name, shape in zip(plan.sources, plan.source_shapes, strict=True):
            item = metadata[name]
            if item.dtype != "BF16" or item.shape != shape:
                raise ValueError(f"{name}: expected BF16 {shape}, got {item.dtype} {item.shape}")
    return len(names)


def append(
    source: Artifact,
    reader: ShardReader,
    output: Path,
    base_specs: tuple[ObjectSpec, ...],
    plans: tuple[DrafterTensor, ...],
) -> None:
    """Copy the checked base payloads unchanged, then encode and append the drafter."""
    output.parent.mkdir(parents=True, exist_ok=True)
    specs = base_specs + tuple(plan.spec for plan in plans)
    with ArtifactWriter(output, source.identity, specs) as writer:
        for obj in source.objects:
            with source.payload(obj) as data:
                writer.write(obj.name, _chunks(data))
        for plan in plans:
            parts = [reader.get(name) for name in plan.sources]
            tensor = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            if plan.spec.format == "NVFP4":
                payload = encode_nvfp4_from_bf16(tensor, plan.spec.shape)
            else:
                if not bool(torch.isfinite(tensor).all()):
                    raise ValueError(f"{plan.spec.name}: nonfinite checkpoint values")
                # Convolution kernels and codebooks use the source linear byte order,
                # even though their artifact descriptors name different logical axes.
                payload = encode_direct(tensor, "BF16")
            writer.write(plan.spec.name, payload)
            print(plan.spec.name, flush=True)
