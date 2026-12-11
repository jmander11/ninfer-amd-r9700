"""Checkpoint word transforms and dense row-scaled FP8 RTN encoding."""

from __future__ import annotations

import sys

import torch

from tools.artifact.container import TensorSpec
from tools.artifact.layouts import encode_direct, encode_fp8_row_scaled
from tools.convert.common.safetensors import ShardReader

from .inventory import (
    BF16,
    EXPERTS,
    FP32,
    GDN_CONV_CHANNELS,
    GDN_HEADS,
    GDN_VALUE,
    I32,
    INDEX_KEY,
    INDEX_QUERY,
    MOE_CONTROL_ROWS,
    QSA_HEAD_DIM,
    QSA_HEADS,
    QSA_KV,
    QSA_QUERY,
    Family,
    ObjectPlan,
    Transform,
)


def source_shapes(plan: ObjectPlan) -> tuple[tuple[int, ...], ...]:
    """Shapes of the individual checkpoint tensors, before any slicing or fusion."""

    assert isinstance(plan.spec, TensorSpec)
    shape = plan.spec.shape
    transform = plan.transform
    if transform is Transform.FP8_ATTENTION_INPUT:
        hidden = shape[1]
        return ((2 * QSA_QUERY, hidden), (QSA_KV, hidden), (QSA_KV, hidden))
    if plan.family is Family.GDN_INPUT:
        return ((GDN_CONV_CHANNELS, shape[1]), (GDN_VALUE, shape[1]))
    if plan.family is Family.GDN_CONTROL and transform is Transform.ROWS and len(plan.sources) == 2:
        return ((GDN_HEADS, shape[1]),) * 2
    if transform in (Transform.INDEX_QUERY, Transform.INDEX_KEY):
        return ((INDEX_QUERY + INDEX_KEY, shape[1]),)
    if transform is Transform.MOE_CONTROL:
        return ((EXPERTS, shape[1]), (1, shape[1]))
    if transform is Transform.CONV_TAP_MAJOR:
        return ((shape[1], 1, shape[0]),)
    if transform is Transform.CONV_TAPS_FASTEST:
        return ((shape[0], 1, shape[1]),)
    if transform is Transform.INT64_WORDS:
        return ((shape[0],),)
    return (shape,)


def source_dtype(plan: ObjectPlan) -> str:
    return "I64" if plan.transform is Transform.INT64_WORDS else "BF16"


def load_sources(plan: ObjectPlan, reader: ShardReader) -> list[torch.Tensor]:
    dtype = {"I64": torch.int64, "BF16": torch.bfloat16}[source_dtype(plan)]
    parts = []
    for name, shape in zip(plan.sources, source_shapes(plan), strict=True):
        tensor = reader.get(name)
        if tensor.dtype != dtype or tuple(tensor.shape) != shape:
            raise ValueError(
                f"{name}: expected {dtype} {shape}, got {tensor.dtype} {tuple(tensor.shape)}"
            )
        parts.append(tensor)
    return parts


def pack_moe_control(router: torch.Tensor, shared_gate: torch.Tensor) -> torch.Tensor:
    """Router rows 0..255, the shared-expert gate row 256, positive-zero rows 257..287."""

    padding = torch.zeros(
        (MOE_CONTROL_ROWS - router.shape[0] - shared_gate.shape[0], router.shape[1]),
        dtype=router.dtype,
    )
    return torch.cat((router, shared_gate, padding), dim=0)


def int64_words(values: torch.Tensor) -> torch.Tensor:
    """Exact little-endian `(low, high)` I32 word pairs of int64 values."""

    if sys.byteorder != "little":
        raise RuntimeError("int64 word split assumes a little-endian host")
    return values.contiguous().view(torch.int32).reshape(-1, 2)


def materialize(plan: ObjectPlan, reader: ShardReader) -> torch.Tensor:
    """Build the logical stored tensor of one checkpoint-derived plan."""

    spec = plan.spec
    assert isinstance(spec, TensorSpec)
    transform = plan.transform
    parts = load_sources(plan, reader)
    if transform is Transform.INT64_WORDS:
        tensor = int64_words(parts[0])
    elif transform is Transform.WIDEN_FP32:
        tensor = parts[0].to(torch.float32)
    else:
        if transform is Transform.ROWS:
            tensor = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        elif transform is Transform.INDEX_QUERY:
            tensor = parts[0][:INDEX_QUERY]
        elif transform is Transform.INDEX_KEY:
            tensor = parts[0][INDEX_QUERY:]
        elif transform is Transform.MOE_CONTROL:
            tensor = pack_moe_control(parts[0], parts[1])
        elif transform is Transform.CONV_TAP_MAJOR:
            tensor = parts[0].reshape(parts[0].shape[0], -1).t()
        elif transform is Transform.CONV_TAPS_FASTEST:
            tensor = parts[0].reshape(parts[0].shape[0], -1)
        else:
            raise ValueError(f"{spec.name}: transform {transform} is not a checkpoint transform")
    if tuple(tensor.shape) != spec.shape:
        raise ValueError(f"{spec.name}: source yields {tuple(tensor.shape)}, expected {spec.shape}")
    return tensor.contiguous()


def encode_payload(spec: TensorSpec, tensor: torch.Tensor) -> bytes:
    """The direct-word payload of a checkpoint-derived tensor (BF16, FP32 or I32)."""

    if spec.format not in (BF16, FP32, I32):
        raise ValueError(f"{spec.name}: {spec.format} is not a direct checkpoint format")
    return encode_direct(tensor, spec.format)


def fp8_rtn_rows(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round-to-nearest FP8 row encoding of BF16 rows `[M,N]`: (E4M3FN codes uint8, FP32 scales).

    Multiplier `FP32(BF16_rne(amax / 448))` from an FP32 division, codes `E4M3FN_rne(clamp(x / s, -448,
    448))` with `s` the multiplier in FP32 (1e-30 for an all-zero row), all in FP32 on the CPU
    (contract, Section 3.2).
    """

    if weight.dtype != torch.bfloat16 or weight.dim() != 2:
        raise ValueError("fp8_rtn_rows takes a BF16 matrix")
    values = weight.float()
    scales = (values.abs().amax(dim=-1, keepdim=True) / 448).bfloat16().float()
    divisor = torch.where(scales > 0, scales, torch.full_like(scales, 1e-30))
    codes = (values / divisor).clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes, scales.reshape(-1)


def attention_input_rows() -> torch.Tensor:
    """Source row of each `[query, key, gate, value]` row in `q_proj | k_proj | v_proj` order.

    `q_proj` holds 16 heads of `[query 256, gate 256]`; query row `256 h + d` is `q_proj` row
    `512 h + d` and gate row `256 h + d` is `q_proj` row `512 h + 256 + d`.
    """

    heads = torch.arange(QSA_HEADS * 2 * QSA_HEAD_DIM).reshape(QSA_HEADS, 2, QSA_HEAD_DIM)
    query, gate = heads[:, 0].reshape(-1), heads[:, 1].reshape(-1)
    key = torch.arange(2 * QSA_QUERY, 2 * QSA_QUERY + QSA_KV)
    value = key + QSA_KV
    return torch.cat((query, key, gate, value))


def encode_fp8_payload(plan: ObjectPlan, reader: ShardReader) -> bytes:
    """RTN-encode each source row, then arrange rows in the artifact order."""

    spec = plan.spec
    assert isinstance(spec, TensorSpec)
    codes, scales = zip(*(fp8_rtn_rows(part) for part in load_sources(plan, reader)), strict=True)
    codes = codes[0] if len(codes) == 1 else torch.cat(codes)
    scales = scales[0] if len(scales) == 1 else torch.cat(scales)
    if plan.transform is Transform.FP8_ATTENTION_INPUT:
        rows = attention_input_rows()
        codes, scales = codes[rows], scales[rows]
    elif plan.transform is not Transform.FP8_ROWS:
        raise ValueError(f"{spec.name}: transform {plan.transform} is not an FP8 transform")
    return encode_fp8_row_scaled(codes, scales, spec.shape)
