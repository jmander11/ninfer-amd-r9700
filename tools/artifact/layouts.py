"""Persistent tensor layouts shared by NInfer converters and reference models.

Maps encoded numeric words to their registered byte layouts. Quantization and
model-specific tensor roles belong to callers.
"""

from __future__ import annotations

import importlib
import math
import operator
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from math import prod
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeAlias

if TYPE_CHECKING:
    import torch
else:
    torch = None  # type: ignore[assignment]

from .numeric import (
    E2M1G16_E4M3FN,
    NVFP4,
    CodebookFormat,
    DirectFormat,
    ExpertCodeFormat,
    NumericFormat,
    QuantFormat,
    RowScaledFormat,
    get_format,
    lq4_group_magnitudes,
)

PLANE_ALIGNMENT = 256
K_ALIGNMENT = 128
_PACK_TEMP_BYTES = 4 * 1024 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class Layout:
    name: str
    alignment: int
    formats: frozenset[str]


@dataclass(frozen=True, slots=True)
class RowSplitGeometry:
    n: int
    k: int
    k_pad: int
    groups_per_row: int
    base_bytes_per_group: int
    high_bytes_per_group: int
    base_row_bytes: int
    high_row_bytes: int
    scale_row_bytes: int
    base_offset: int
    base_bytes: int
    high_offset: int
    high_bytes: int
    scale_offset: int
    scale_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class RowScaledGeometry:
    n: int
    k: int
    k_pad: int
    code_row_bytes: int
    code_offset: int
    code_bytes: int
    scale_row_bytes: int
    scale_offset: int
    scale_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class BlockScaleGeometry:
    n: int
    k: int
    groups_per_row: int
    k_tiles: int
    code_plane_bytes: int
    scale_plane_offset: int
    scale_plane_bytes: int
    weight_divisor_offset: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class ExpertTilesGeometry:
    """Byte geometry of ``moe-expert-tiles-v1`` for ``[experts, hidden, intermediate]``."""

    experts: int
    hidden: int
    intermediate: int
    code_bits: int
    group_size: int
    gate_up_tiles: int
    gate_up_k_chunks: int
    down_tiles: int
    down_k_chunks: int
    chunk_bytes: int
    record_bytes: int
    payload_bytes: int


@dataclass(frozen=True, slots=True)
class CodebookGeometry:
    n: int
    k: int
    k_pad: int
    code_row_bytes: int
    code_bytes: int
    group_row_bytes: int
    group_offset: int
    group_bytes: int
    scale_offset: int
    scale_bytes: int
    payload_bytes: int


Plane: TypeAlias = bytes | bytearray | memoryview | Any
Payload: TypeAlias = bytes | bytearray | memoryview | Any


def _require_torch() -> None:
    global torch  # noqa: PLW0603  lazy optional import; framing works without torch
    if torch is None:
        try:
            torch = importlib.import_module("torch")
        except ModuleNotFoundError:
            raise ModuleNotFoundError(
                "Torch is required for tensor encoding and decoding, not artifact framing"
            ) from None


def _is_tensor(value: object) -> bool:
    if torch is None and type(value).__module__.partition(".")[0] == "torch":
        _require_torch()
    return torch is not None and isinstance(value, torch.Tensor)


@dataclass(frozen=True, slots=True)
class RowPlanes:
    """Three plane spans for one or more rows, without inter-plane padding."""

    base: Plane
    high: Plane
    scale: Plane
    rows: int


CONTIGUOUS_LE_V1 = Layout("contiguous-le-v1", 256, frozenset(("BF16", "FP32", "I32")))
ROW_SPLIT_K128_V1 = Layout(
    "row-split-k128-v1",
    256,
    frozenset(("Q4G64_F16S", "Q5G64_F16S", "Q6G64_F16S", "W8G32_F16S")),
)
R9700_Q4G64_N16_K16_V1 = Layout("r9700-q4g64-n16-k16-v1", 256, frozenset(("Q4G64_F16S",)))
R9700_W8G32_N16_K16_V1 = Layout("r9700-w8g32-n16-k16-v1", 256, frozenset(("W8G32_F16S",)))
ROW_SCALED_K128_V1 = Layout("row-scaled-k128-v1", 256, frozenset(("F8E4M3_ROW_F32S",)))
R9700_LQ4_N16K64_V1 = Layout("r9700-lq4-n16k64-v1", 256, frozenset(("LQ4",)))
MOE_EXPERT_TILES_V1 = Layout("moe-expert-tiles-v1", 256, frozenset(("E2M1G16_E4M3FN",)))
BLOCKSCALE_K16_M128X4_V1 = Layout("blockscale-k16-m128x4-v1", 256, frozenset(("NVFP4",)))
LAYOUTS = MappingProxyType(
    {
        layout.name: layout
        for layout in (
            CONTIGUOUS_LE_V1,
            ROW_SPLIT_K128_V1,
            R9700_Q4G64_N16_K16_V1,
            R9700_W8G32_N16_K16_V1,
            ROW_SCALED_K128_V1,
            R9700_LQ4_N16K64_V1,
            MOE_EXPERT_TILES_V1,
            BLOCKSCALE_K16_M128X4_V1,
        )
    }
)


def align_up(value: int, alignment: int) -> int:
    if value < 0 or alignment <= 0:
        raise ValueError("align_up requires a nonnegative value and positive alignment")
    return (value + alignment - 1) // alignment * alignment


def get_layout(name: str) -> Layout:
    try:
        return LAYOUTS[name]
    except KeyError:
        raise ValueError(f"unknown tensor layout: {name!r}") from None


def _format(value: str | NumericFormat) -> NumericFormat:
    if isinstance(value, str):
        return get_format(value)
    registered = get_format(value.name)
    if value != registered:
        raise ValueError(f"numeric format does not match registered {value.name!r}")
    return registered


def _layout(value: str | Layout) -> Layout:
    if isinstance(value, str):
        return get_layout(value)
    registered = get_layout(value.name)
    if value != registered:
        raise ValueError(f"layout does not match registered {value.name!r}")
    return registered


def _shape(value: Sequence[int], *, rank: int | None = None) -> tuple[int, ...]:
    dims = []
    for dim in value:
        if isinstance(dim, bool):
            raise ValueError("shape dimensions must be positive integers")
        try:
            item = operator.index(dim)
        except TypeError:
            raise ValueError("shape dimensions must be positive integers") from None
        if item <= 0:
            raise ValueError("shape dimensions must be positive integers")
        dims.append(item)
    result = tuple(dims)
    if rank is not None and len(result) != rank:
        raise ValueError(f"layout requires rank {rank}, got rank {len(result)}")
    return result


def row_split_geometry(format: str | QuantFormat, shape: Sequence[int]) -> RowSplitGeometry:
    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row-split-k128-v1 requires a grouped quantized format")
    n, k = _shape(shape, rank=2)
    k_pad = align_up(k, K_ALIGNMENT)
    groups_per_row = k_pad // spec.group_size
    base_bytes_per_group = spec.group_size if spec.bits == 8 else spec.group_size // 2
    high_bytes_per_group = 0 if spec.bits in (4, 8) else spec.group_size * (spec.bits - 4) // 8
    base_row_bytes = groups_per_row * base_bytes_per_group
    high_row_bytes = groups_per_row * high_bytes_per_group
    scale_row_bytes = groups_per_row * 2
    base_bytes = n * base_row_bytes
    high_bytes = n * high_row_bytes
    scale_bytes = n * scale_row_bytes
    high_offset = align_up(base_bytes, PLANE_ALIGNMENT)
    scale_offset = high_offset + align_up(high_bytes, PLANE_ALIGNMENT)
    return RowSplitGeometry(
        n=n,
        k=k,
        k_pad=k_pad,
        groups_per_row=groups_per_row,
        base_bytes_per_group=base_bytes_per_group,
        high_bytes_per_group=high_bytes_per_group,
        base_row_bytes=base_row_bytes,
        high_row_bytes=high_row_bytes,
        scale_row_bytes=scale_row_bytes,
        base_offset=0,
        base_bytes=base_bytes,
        high_offset=high_offset,
        high_bytes=high_bytes,
        scale_offset=scale_offset,
        scale_bytes=scale_bytes,
        payload_bytes=scale_offset + scale_bytes,
    )


def q4_n16k16_geometry(shape: Sequence[int]) -> RowSplitGeometry:
    n, k = _shape(shape, rank=2)
    if n % 16:
        raise ValueError("r9700-q4g64-n16-k16-v1 requires N divisible by 16")
    k_pad = align_up(k, K_ALIGNMENT)
    groups = k_pad // 64
    base_bytes = n * k_pad // 2
    scale_offset = align_up(base_bytes, PLANE_ALIGNMENT)
    scale_bytes = n * groups * 2
    return RowSplitGeometry(
        n,
        k,
        k_pad,
        groups,
        32,
        0,
        groups * 32,
        0,
        groups * 2,
        0,
        base_bytes,
        scale_offset,
        0,
        scale_offset,
        scale_bytes,
        scale_offset + scale_bytes,
    )


def w8_n16k16_geometry(shape: Sequence[int]) -> RowSplitGeometry:
    n, _ = _shape(shape, rank=2)
    if n % 16:
        raise ValueError("r9700-w8g32-n16-k16-v1 requires N divisible by 16")
    return row_split_geometry("W8G32_F16S", shape)


def transcode_q4_n16k16(
    source: bytes | bytearray | memoryview, shape: Sequence[int], *, inverse: bool = False
):
    """Stream an exact Q4 code/FP16-word permutation in bounded N16 blocks.

    Forward consumes row-split and yields N16/K16; inverse consumes N16/K16
    and yields row-split. Both layouts have identical plane sizes and offsets.
    """
    import numpy as np

    geometry = q4_n16k16_geometry(shape)
    view = memoryview(source)
    if view.nbytes != geometry.payload_bytes:
        raise ValueError("Q4 transcode payload size differs from descriptor")
    groups = geometry.groups_per_row
    code_block = 16 * groups * 32
    scale_block = 16 * groups * 2
    for offset in range(0, geometry.base_bytes, code_block):
        raw = np.frombuffer(view[offset : offset + code_block], dtype=np.uint8)
        if inverse:
            block = raw.reshape(groups, 4, 16, 8).transpose(2, 0, 1, 3)
        else:
            block = raw.reshape(16, groups, 4, 8).transpose(1, 2, 0, 3)
        yield block.tobytes()
    yield bytes(view[geometry.base_bytes : geometry.scale_offset])
    for offset in range(geometry.scale_offset, geometry.payload_bytes, scale_block):
        # Keep FP16 words as two uninterpreted bytes, including signed zero.
        raw = np.frombuffer(view[offset : offset + scale_block], dtype=np.uint8)
        if inverse:
            block = raw.reshape(groups, 16, 2).transpose(1, 0, 2)
        else:
            block = raw.reshape(16, groups, 2).transpose(1, 0, 2)
        yield block.tobytes()


def transcode_w8_n16k16(
    source: bytes | bytearray | memoryview, shape: Sequence[int], *, inverse: bool = False
):
    """Stream an exact W8 code/FP16-word permutation in bounded N16 blocks.

    Forward consumes row-split and yields N16/K16; inverse consumes N16/K16
    and yields row-split. No numerical conversion or requantization occurs.
    """
    import numpy as np

    geometry = w8_n16k16_geometry(shape)
    view = memoryview(source)
    if view.nbytes != geometry.payload_bytes:
        raise ValueError("W8 transcode payload size differs from descriptor")
    groups = geometry.groups_per_row
    code_block = 16 * geometry.k_pad
    scale_block = 16 * groups * 2
    for offset in range(0, geometry.base_bytes, code_block):
        raw = np.frombuffer(view[offset : offset + code_block], dtype=np.uint8)
        if inverse:
            block = raw.reshape(groups, 2, 16, 16).transpose(2, 0, 1, 3)
        else:
            block = raw.reshape(16, groups, 2, 16).transpose(1, 2, 0, 3)
        yield block.tobytes()
    yield bytes(view[geometry.base_bytes : geometry.scale_offset])
    for offset in range(geometry.scale_offset, geometry.payload_bytes, scale_block):
        # Keep FP16 words as two uninterpreted bytes, including signed zero.
        raw = np.frombuffer(view[offset : offset + scale_block], dtype=np.uint8)
        if inverse:
            block = raw.reshape(groups, 16, 2).transpose(1, 0, 2)
        else:
            block = raw.reshape(16, groups, 2).transpose(1, 0, 2)
        yield block.tobytes()


def row_scaled_geometry(format: str | RowScaledFormat, shape: Sequence[int]) -> RowScaledGeometry:
    spec = _format(format)
    if not isinstance(spec, RowScaledFormat):
        raise ValueError("row-scaled-k128-v1 requires a row-scaled format")
    n, k = _shape(shape, rank=2)
    k_pad = align_up(k, K_ALIGNMENT)
    code_bytes = n * k_pad
    scale_offset = align_up(code_bytes, PLANE_ALIGNMENT)
    scale_bytes = n * 4
    return RowScaledGeometry(
        n=n,
        k=k,
        k_pad=k_pad,
        code_row_bytes=k_pad,
        code_offset=0,
        code_bytes=code_bytes,
        scale_row_bytes=4,
        scale_offset=scale_offset,
        scale_bytes=scale_bytes,
        payload_bytes=scale_offset + scale_bytes,
    )


def _validate_fp8_row_words(codes: torch.Tensor, scales: torch.Tensor) -> None:
    if bool(((codes & 0x7F) == 0x7F).any()):
        raise ValueError("row-scaled FP8 codes must be finite E4M3FN words")
    if not bool((torch.isfinite(scales) & (scales >= 0)).all()):
        raise ValueError("row-scaled FP8 multipliers must be finite and nonnegative")


def encode_fp8_row_scaled(codes: torch.Tensor, scales: torch.Tensor, shape: Sequence[int]) -> bytes:
    """Store exact FP8 code bytes and FP32 multipliers in row-scaled-k128-v1."""

    _require_torch()
    geometry = row_scaled_geometry("F8E4M3_ROW_F32S", shape)
    codes = _exact_uint8_matrix(codes, (geometry.n, geometry.k), "FP8 codes")
    if scales.dtype != torch.float32 or tuple(scales.shape) != (geometry.n,):
        raise TypeError("FP8 multipliers must be an FP32 vector with one element per row")
    _validate_fp8_row_words(codes, scales)
    if geometry.k_pad != geometry.k:
        codes = torch.nn.functional.pad(codes, (0, geometry.k_pad - geometry.k))
    return b"".join(
        (
            codes.detach().contiguous().cpu().numpy().tobytes(),
            bytes(geometry.scale_offset - geometry.code_bytes),
            encode_direct(scales, "FP32"),
        )
    )


def decode_fp8_row_scaled_words(
    payload: Payload, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Read E4M3FN code bytes and FP32 multipliers, checking the stored padding."""

    _require_torch()
    geometry = row_scaled_geometry("F8E4M3_ROW_F32S", shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(f"expected {geometry.payload_bytes} bytes for row-scaled FP8")
    raw = _payload_tensor(payload, torch.device("cpu"))
    plane = raw[: geometry.code_bytes].reshape(geometry.n, geometry.k_pad)
    if bool(plane[:, geometry.k :].any()) or bool(
        raw[geometry.code_bytes : geometry.scale_offset].any()
    ):
        raise ValueError("row-scaled FP8 padding must be zero")
    codes = plane[:, : geometry.k]
    scales = decode_direct(raw[geometry.scale_offset :], "FP32", (geometry.n,))
    _validate_fp8_row_words(codes, scales)
    return codes, scales


def lq4_geometry(shape: Sequence[int]) -> CodebookGeometry:
    """K128-padded planes of N16 x K64 tiles (N % 16 == 0), each plane 256-byte aligned.

    Tile (row block b = r / 16, step s = k / 64) is tile index b * (K / 64) + s. Within a tile,
    slot p = 16 * ((k % 64) / 32) + r % 16 holds 16 code bytes (32 codes of that half step, low
    nibble = even k) in the 512-byte code tile and one group code byte in the 32-byte group tile.
    FP32 row multipliers [N] follow.
    """

    n, k = _shape(shape, rank=2)
    if n % 16:
        raise ValueError("r9700-lq4-n16k64-v1 requires N divisible by 16")
    k_pad = align_up(k, K_ALIGNMENT)
    code_bytes = n * (k_pad // 2)
    group_offset = align_up(code_bytes, PLANE_ALIGNMENT)
    group_bytes = n * (k_pad // 32)
    scale_offset = align_up(group_offset + group_bytes, PLANE_ALIGNMENT)
    scale_bytes = n * 4
    return CodebookGeometry(
        n=n,
        k=k,
        k_pad=k_pad,
        code_row_bytes=k_pad // 2,
        code_bytes=code_bytes,
        group_row_bytes=k_pad // 32,
        group_offset=group_offset,
        group_bytes=group_bytes,
        scale_offset=scale_offset,
        scale_bytes=scale_bytes,
        payload_bytes=scale_offset + scale_bytes,
    )


@lru_cache(maxsize=1)
def lq4_magnitude_table() -> tuple[tuple[int, ...], ...]:
    """E4M3FN magnitude words [256 group codes][8 magnitudes]."""

    return tuple(lq4_group_magnitudes(code) for code in range(256))


def lq4_tile_codes(packed: torch.Tensor) -> torch.Tensor:
    """Row-major packed codes uint8 [N, K/2] -> N16 x K64 tile order (flat uint8)."""

    n, half_k = packed.shape
    return (
        packed.reshape(n // 16, 16, half_k // 32, 2, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(-1)
    )


def lq4_tile_groups(groups: torch.Tensor) -> torch.Tensor:
    """Row-major group codes uint8 [N, K/32] -> N16 x K64 tile order (flat uint8)."""

    n, k32 = groups.shape
    return groups.reshape(n // 16, 16, k32 // 2, 2).permute(0, 2, 3, 1).contiguous().reshape(-1)


def encode_lq4_planes(codes: torch.Tensor, groups: torch.Tensor, scales: torch.Tensor) -> bytes:
    """Pack exact LQ4 words: codes uint8 [N, K_pad] in 0..15 (bit 3 = sign, bits 0..2 =
    magnitude index), group codes uint8 [N, K_pad / 32], FP32 row multipliers [N]."""

    _require_torch()
    if codes.dtype != torch.uint8 or groups.dtype != torch.uint8 or scales.dtype != torch.float32:
        raise TypeError("LQ4 planes require uint8 codes/groups and FP32 scales")
    n, k_pad = codes.shape
    geometry = lq4_geometry((n, k_pad))
    if (
        geometry.k_pad != k_pad
        or tuple(groups.shape) != (n, k_pad // 32)
        or tuple(scales.shape) != (n,)
    ):
        raise ValueError("LQ4 planes have inconsistent shapes")
    if bool((codes > 15).any()):
        raise ValueError("LQ4 codes must be four-bit words")
    if not bool(torch.isfinite(scales).all()) or bool((scales < 0).any()):
        raise ValueError("LQ4 row multipliers must be finite and nonnegative")
    c = codes.to("cpu")
    packed = (c[:, 0::2] | (c[:, 1::2] << 4)).contiguous()
    out = bytearray(geometry.payload_bytes)
    out[: geometry.code_bytes] = lq4_tile_codes(packed).numpy().tobytes()
    out[geometry.group_offset : geometry.group_offset + geometry.group_bytes] = (
        lq4_tile_groups(groups.to("cpu")).numpy().tobytes()
    )
    out[geometry.scale_offset :] = scales.to("cpu").contiguous().numpy().astype("<f4").tobytes()
    return bytes(out)


def decode_lq4(source: Payload, shape: Sequence[int]) -> torch.Tensor:
    """Exact logical FP64 [N, K] values (E4M3 magnitude times FP32 row multiplier) of one
    LQ4 payload."""

    _require_torch()
    import numpy as np

    geometry = lq4_geometry(shape)
    view = memoryview(source).cast("B")
    if len(view) != geometry.payload_bytes:
        raise ValueError(f"LQ4 payload has {len(view)} bytes, expected {geometry.payload_bytes}")
    n, k_pad = geometry.n, geometry.k_pad
    tiles = np.frombuffer(view[: geometry.code_bytes], dtype=np.uint8)
    packed = (
        tiles.reshape(n // 16, k_pad // 64, 2, 16, 16)
        .transpose(0, 3, 1, 2, 4)
        .reshape(n, k_pad // 2)
    )
    codes = np.empty((n, k_pad), dtype=np.uint8)
    codes[:, 0::2] = packed & 15
    codes[:, 1::2] = packed >> 4
    groups = (
        np.frombuffer(
            view[geometry.group_offset : geometry.group_offset + geometry.group_bytes],
            dtype=np.uint8,
        )
        .reshape(n // 16, k_pad // 64, 2, 16)
        .transpose(0, 3, 1, 2)
    )
    groups = groups.reshape(n, k_pad // 32)
    scales = np.frombuffer(view[geometry.scale_offset :], dtype="<f4").astype(np.float64)
    words = np.array(lq4_magnitude_table(), dtype=np.uint8)  # [256, 8]
    lut = torch.tensor(words).view(torch.float8_e4m3fn).to(torch.float64).numpy()
    magnitude = lut[np.repeat(groups, 32, axis=1), codes & 7]
    value = np.where(codes & 8, -magnitude, magnitude) * scales[:, None]
    return torch.from_numpy(np.ascontiguousarray(value[:, : geometry.k]))


# moe-expert-tiles-v1 chunk geometry. A chunk covers 32 matrix rows and 128 consecutive K; lane
# L = 4 g + c of a chunk owns rows g + 8 k (k in [0,4)) and K offsets 32 c .. 32 c + 31. A gate|up
# chunk holds 16 gate rows then the 16 up rows of the same intermediate indices.
EXPERT_CHUNK_ROWS = 32
EXPERT_CHUNK_K = 128
EXPERT_GATE_UP_TILE_ROWS = 16


def _expert_chunk_bytes(spec: ExpertCodeFormat) -> int:
    """Bytes of one chunk: its E4M3FN scale words, then its codes."""

    elements = EXPERT_CHUNK_ROWS * EXPERT_CHUNK_K
    return elements // spec.group_size + elements * spec.code_bits // 8


def expert_tiles_geometry(
    format: str | ExpertCodeFormat, shape: Sequence[int]
) -> ExpertTilesGeometry:
    spec = _format(format)
    if spec is not E2M1G16_E4M3FN:
        raise ValueError("moe-expert-tiles-v1 requires E2M1G16_E4M3FN")
    experts, hidden, intermediate = _shape(shape, rank=3)
    if hidden % EXPERT_CHUNK_K or intermediate % EXPERT_CHUNK_K:
        raise ValueError("moe-expert-tiles-v1 requires hidden and intermediate divisible by 128")
    gate_up_tiles = intermediate // EXPERT_GATE_UP_TILE_ROWS
    gate_up_k_chunks = hidden // EXPERT_CHUNK_K
    down_tiles = hidden // EXPERT_CHUNK_ROWS
    down_k_chunks = intermediate // EXPERT_CHUNK_K
    chunk_bytes = _expert_chunk_bytes(spec)
    chunks = gate_up_tiles * gate_up_k_chunks + down_tiles * down_k_chunks
    record_bytes = align_up(chunks * chunk_bytes, PLANE_ALIGNMENT)
    return ExpertTilesGeometry(
        experts=experts,
        hidden=hidden,
        intermediate=intermediate,
        code_bits=spec.code_bits,
        group_size=spec.group_size,
        gate_up_tiles=gate_up_tiles,
        gate_up_k_chunks=gate_up_k_chunks,
        down_tiles=down_tiles,
        down_k_chunks=down_k_chunks,
        chunk_bytes=chunk_bytes,
        record_bytes=record_bytes,
        payload_bytes=experts * record_bytes,
    )


def block_scale_geometry(shape: Sequence[int]) -> BlockScaleGeometry:
    n, k = _shape(shape, rank=2)
    if n % 128 or k % 64:
        raise ValueError(
            "blockscale-k16-m128x4-v1 requires N divisible by 128 and K divisible by 64"
        )
    code_plane_bytes = n * k // 2
    scale_plane_offset = align_up(code_plane_bytes, PLANE_ALIGNMENT)
    scale_plane_bytes = n * k // NVFP4.group_size
    weight_divisor_offset = scale_plane_offset + scale_plane_bytes
    return BlockScaleGeometry(
        n=n,
        k=k,
        groups_per_row=k // NVFP4.group_size,
        k_tiles=k // 64,
        code_plane_bytes=code_plane_bytes,
        scale_plane_offset=scale_plane_offset,
        scale_plane_bytes=scale_plane_bytes,
        weight_divisor_offset=weight_divisor_offset,
        payload_bytes=weight_divisor_offset + 4,
    )


def encoded_size(
    layout: str | Layout,
    format: str | NumericFormat,
    shape: Sequence[int],
) -> int:
    layout_spec = _layout(layout)
    numeric_spec = _format(format)
    if numeric_spec.name not in layout_spec.formats:
        raise ValueError(
            f"layout {layout_spec.name!r} does not accept format {numeric_spec.name!r}"
        )
    if layout_spec is CONTIGUOUS_LE_V1:
        if not isinstance(numeric_spec, DirectFormat):
            raise ValueError("contiguous-le-v1 requires a direct format")
        dims = _shape(shape)
        if len(dims) > 16:
            raise ValueError("contiguous-le-v1 supports rank 0 through 16")
        return prod(dims) * numeric_spec.word_bytes
    if layout_spec is ROW_SPLIT_K128_V1:
        if not isinstance(numeric_spec, QuantFormat):
            raise ValueError("row-split-k128-v1 requires a grouped quantized format")
        return row_split_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is ROW_SCALED_K128_V1:
        if not isinstance(numeric_spec, RowScaledFormat):
            raise ValueError("row-scaled-k128-v1 requires a row-scaled format")
        return row_scaled_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is R9700_LQ4_N16K64_V1:
        if not isinstance(numeric_spec, CodebookFormat):
            raise ValueError("r9700-lq4-n16k64-v1 requires a codebook format")
        return lq4_geometry(shape).payload_bytes
    if layout_spec is R9700_Q4G64_N16_K16_V1:
        return q4_n16k16_geometry(shape).payload_bytes
    if layout_spec is R9700_W8G32_N16_K16_V1:
        return w8_n16k16_geometry(shape).payload_bytes
    if layout_spec is MOE_EXPERT_TILES_V1:
        return expert_tiles_geometry(numeric_spec, shape).payload_bytes
    if layout_spec is BLOCKSCALE_K16_M128X4_V1:
        return block_scale_geometry(shape).payload_bytes
    raise ValueError(f"unsupported tensor layout: {layout_spec.name!r}")


def _direct_dtypes():
    _require_torch()
    return {"BF16": torch.bfloat16, "FP32": torch.float32, "I32": torch.int32}


def encode_direct(tensor: torch.Tensor, format: str | DirectFormat) -> bytes:
    """Encode exact direct-format words; implicit dtype conversion is forbidden."""

    _require_torch()
    spec = _format(format)
    if not isinstance(spec, DirectFormat):
        raise ValueError("direct encoding requires BF16, FP32, or I32")
    expected_dtype = _direct_dtypes()[spec.name]
    if tensor.dtype != expected_dtype:
        raise TypeError(f"{spec.name} encoding requires {expected_dtype}, got {tensor.dtype}")
    if tensor.dim() > 16 or any(dim <= 0 for dim in tensor.shape):
        raise ValueError("contiguous-le-v1 requires rank 0..16 with positive dimensions")
    host = tensor.detach().contiguous().cpu().reshape(-1)
    raw = host.view(torch.uint8).reshape(host.numel(), spec.word_bytes)
    if sys.byteorder != "little":
        raw = raw.flip(1)
    return raw.reshape(-1).numpy().tobytes()


def _payload_length(payload: Payload) -> int:
    if _is_tensor(payload):
        if payload.dtype != torch.uint8 or payload.dim() != 1 or not payload.is_contiguous():
            raise TypeError("tensor payloads must be contiguous one-dimensional uint8 tensors")
        return payload.numel()
    return memoryview(payload).nbytes


def _payload_tensor(payload: Payload, device: torch.device) -> torch.Tensor:
    _require_torch()
    if _is_tensor(payload):
        _payload_length(payload)
        return payload if payload.device == device else payload.to(device)
    raw = bytearray(payload)
    if not raw:
        return torch.empty(0, dtype=torch.uint8, device=device)
    host = torch.frombuffer(raw, dtype=torch.uint8)
    return host if device.type == "cpu" else host.to(device)


def decode_direct(
    payload: Payload,
    format: str | DirectFormat,
    shape: Sequence[int],
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Decode exact direct-format words into their registered torch dtype."""

    _require_torch()
    spec = _format(format)
    if not isinstance(spec, DirectFormat):
        raise ValueError("direct decoding requires BF16, FP32, or I32")
    dims = _shape(shape)
    if len(dims) > 16:
        raise ValueError("contiguous-le-v1 supports rank 0 through 16")
    expected = prod(dims) * spec.word_bytes
    if _payload_length(payload) != expected:
        raise ValueError(
            f"direct payload has {_payload_length(payload)} bytes, expected {expected}"
        )
    target = torch.device(device)
    raw = _payload_tensor(payload, target)
    if sys.byteorder != "little" and target.type == "cpu":
        raw = raw.reshape(-1, spec.word_bytes).flip(1).contiguous().reshape(-1)
    return raw.view(_direct_dtypes()[spec.name]).reshape(dims)


def _exact_uint8_matrix(tensor: torch.Tensor, shape: tuple[int, int], label: str) -> torch.Tensor:
    if tensor.dtype != torch.uint8 or tuple(tensor.shape) != shape:
        raise TypeError(f"{label} must be uint8 with shape {shape}")
    return tensor.detach().contiguous().cpu()


def _validate_nvfp4_scales(scales: torch.Tensor) -> None:
    if bool((scales > 0x7E).any()):
        raise ValueError("NVFP4 scales must be nonnegative finite E4M3FN words")


def _validate_nvfp4_divisor(raw: bytes) -> None:
    (divisor,) = struct.unpack("<f", raw)
    if not math.isfinite(divisor) or divisor <= 0.0:
        raise ValueError("NVFP4 weight divisor must be finite and positive")


def encode_nvfp4(
    packed_codes: torch.Tensor,
    natural_scales: torch.Tensor,
    weight_divisor: torch.Tensor,
    shape: Sequence[int],
) -> bytes:
    """Preserve exact code, scale and divisor words in the blockscale layout."""

    _require_torch()
    geometry = block_scale_geometry(shape)
    codes = _exact_uint8_matrix(packed_codes, (geometry.n, geometry.k // 2), "NVFP4 packed codes")
    scales = _exact_uint8_matrix(
        natural_scales, (geometry.n, geometry.groups_per_row), "NVFP4 scales"
    )
    _validate_nvfp4_scales(scales)
    if weight_divisor.numel() != 1:
        raise TypeError("NVFP4 weight divisor must be one FP32 word")
    divisor = encode_direct(weight_divisor.reshape(()), "FP32")
    _validate_nvfp4_divisor(divisor)
    swizzled = scales.reshape(geometry.n // 128, 4, 32, geometry.k_tiles, 4).permute(0, 3, 2, 1, 4)
    return b"".join(
        (
            codes.numpy().tobytes(),
            bytes(geometry.scale_plane_offset - geometry.code_plane_bytes),
            swizzled.numpy().tobytes(),
            divisor,
        )
    )


def decode_nvfp4_words(
    payload: Payload, shape: Sequence[int]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read packed E2M1 bytes, natural E4M3FN scale words and the FP32 divisor."""

    _require_torch()
    geometry = block_scale_geometry(shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(f"expected {geometry.payload_bytes} bytes for NVFP4")
    raw = _payload_tensor(payload, torch.device("cpu"))
    if bool(raw[geometry.code_plane_bytes : geometry.scale_plane_offset].any()):
        raise ValueError("NVFP4 padding must be zero")
    stored_scales = raw[geometry.scale_plane_offset : geometry.weight_divisor_offset]
    _validate_nvfp4_scales(stored_scales)
    scales = (
        stored_scales.reshape(geometry.n // 128, geometry.k_tiles, 32, 4, 4)
        .permute(0, 3, 2, 1, 4)
        .reshape(geometry.n, geometry.groups_per_row)
    )
    divisor = raw[geometry.weight_divisor_offset :].numpy().tobytes()
    _validate_nvfp4_divisor(divisor)
    codes = raw[: geometry.code_plane_bytes].reshape(geometry.n, geometry.k // 2)
    return codes, scales, decode_direct(divisor, "FP32", ())


def _pack_low_nibbles(codes: torch.Tensor) -> torch.Tensor:
    groups, group_size = codes.shape
    out = torch.empty((groups, group_size // 2), dtype=torch.uint8, device=codes.device)
    chunk = max(1, _PACK_TEMP_BYTES // max(1, group_size * 2))
    for begin in range(0, groups, chunk):
        end = min(groups, begin + chunk)
        unsigned = codes[begin:end].to(torch.int16) & 0x0F
        out[begin:end] = (unsigned[:, 0::2] | (unsigned[:, 1::2] << 4)).to(torch.uint8)
    return out


def _pack_high_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    groups, group_size = codes.shape
    high_bits = bits - 4
    bytes_per_group = group_size * high_bits // 8
    out = torch.empty((groups, bytes_per_group), dtype=torch.uint8, device=codes.device)
    shifts = torch.arange(high_bits, device=codes.device, dtype=torch.int32)
    bit_weights = 1 << torch.arange(8, device=codes.device, dtype=torch.int32)
    chunk = max(
        1,
        _PACK_TEMP_BYTES // max(1, group_size * high_bits * torch.int32.itemsize),
    )
    mask = (1 << bits) - 1
    for begin in range(0, groups, chunk):
        end = min(groups, begin + chunk)
        upper = ((codes[begin:end].to(torch.int32) & mask) >> 4) & ((1 << high_bits) - 1)
        unpacked = ((upper.unsqueeze(-1) >> shifts) & 1).reshape(end - begin, bytes_per_group, 8)
        out[begin:end] = (unpacked * bit_weights).sum(-1).to(torch.uint8)
    return out


def _pack_codes(codes: torch.Tensor, spec: QuantFormat) -> tuple[torch.Tensor, torch.Tensor]:
    if spec.bits == 8:
        return (
            codes.contiguous().view(torch.uint8),
            torch.empty((codes.shape[0], 0), dtype=torch.uint8, device=codes.device),
        )
    base = _pack_low_nibbles(codes)
    high = (
        torch.empty((codes.shape[0], 0), dtype=torch.uint8, device=codes.device)
        if spec.bits == 4
        else _pack_high_bits(codes, spec.bits)
    )
    return base, high


def encode_row_split(
    codes: torch.Tensor,
    scales: torch.Tensor,
    format: str | QuantFormat,
    shape: Sequence[int],
) -> bytes:
    """Pack physical grouped codes and scales into a row-split payload.

    ``codes`` has shape ``[N, groups_per_row, group_size]`` and dtype int8.
    ``scales`` has shape ``[N, groups_per_row]`` and dtype float16. The caller
    owns quantization and the required zero-filled physical padding groups.
    """

    _require_torch()
    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row-split encoding requires a grouped quantized format")
    geometry = row_split_geometry(spec, shape)
    expected_codes = (geometry.n, geometry.groups_per_row, spec.group_size)
    expected_scales = (geometry.n, geometry.groups_per_row)
    if codes.dtype != torch.int8 or tuple(codes.shape) != expected_codes:
        raise TypeError(f"codes must be int8 with shape {expected_codes}")
    if scales.dtype != torch.float16 or tuple(scales.shape) != expected_scales:
        raise TypeError(f"scales must be float16 with shape {expected_scales}")
    if codes.device != scales.device:
        raise ValueError("codes and scales must be on the same device")
    grouped = codes.reshape(-1, spec.group_size)
    base, high = _pack_codes(grouped, spec)
    planes = RowPlanes(
        base.reshape(-1),
        high.reshape(-1),
        scales.contiguous().view(torch.uint8).reshape(-1),
        geometry.n,
    )
    payload = assemble_row_planes(planes, spec, geometry.k)
    assert isinstance(payload, torch.Tensor)
    return payload.cpu().numpy().tobytes()


def encode_q4_n16k16(codes: torch.Tensor, scales: torch.Tensor, shape: Sequence[int]) -> bytes:
    """Encode represented Q4G64 groups in the production gfx1201 N16/K16 order."""
    _require_torch()
    geometry = q4_n16k16_geometry(shape)
    expected_codes = (geometry.n, geometry.groups_per_row, 64)
    expected_scales = (geometry.n, geometry.groups_per_row)
    if codes.dtype != torch.int8 or tuple(codes.shape) != expected_codes:
        raise TypeError(f"codes must be int8 with shape {expected_codes}")
    if scales.dtype != torch.float16 or tuple(scales.shape) != expected_scales:
        raise TypeError(f"scales must be float16 with shape {expected_scales}")
    if codes.device != scales.device:
        raise ValueError("codes and scales must be on the same device")
    spec = _format("Q4G64_F16S")
    assert isinstance(spec, QuantFormat)
    base, high = _pack_codes(codes.reshape(-1, 64), spec)
    assert high.numel() == 0
    tiled_codes = (
        base.reshape(geometry.n // 16, 16, geometry.groups_per_row, 4, 8)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .reshape(-1)
    )
    tiled_scales = (
        scales.reshape(geometry.n // 16, 16, geometry.groups_per_row)
        .permute(0, 2, 1)
        .contiguous()
        .view(torch.uint8)
        .reshape(-1)
    )
    payload = torch.zeros(geometry.payload_bytes, dtype=torch.uint8, device=codes.device)
    payload[: geometry.base_bytes].copy_(tiled_codes)
    payload[geometry.scale_offset : geometry.scale_offset + geometry.scale_bytes].copy_(
        tiled_scales
    )
    return payload.cpu().numpy().tobytes()


def decode_q4_n16k16_codes(
    source: Payload, shape: Sequence[int], device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode production N16/K16 Q4 bytes to logical row/group code and scale tensors."""
    _require_torch()
    geometry = q4_n16k16_geometry(shape)
    if _payload_length(source) != geometry.payload_bytes:
        raise ValueError(
            f"N16/K16 payload has {_payload_length(source)} bytes, expected {geometry.payload_bytes}"
        )
    resident = _payload_tensor(source, torch.device(device))
    base = resident[: geometry.base_bytes]
    scale = resident[geometry.scale_offset : geometry.scale_offset + geometry.scale_bytes]
    row_base = (
        base.reshape(geometry.n // 16, geometry.groups_per_row, 4, 16, 8)
        .permute(0, 3, 1, 2, 4)
        .contiguous()
        .reshape(-1, 32)
        .to(torch.int16)
    )
    unsigned = torch.empty((row_base.shape[0], 64), dtype=torch.int16, device=row_base.device)
    unsigned[:, 0::2] = row_base & 15
    unsigned[:, 1::2] = (row_base >> 4) & 15
    codes = torch.where((unsigned & 8) != 0, unsigned - 16, unsigned).to(torch.int8)
    scales = (
        scale.reshape(geometry.n // 16, geometry.groups_per_row, 16, 2)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(torch.float16)
        .reshape(geometry.n, geometry.groups_per_row)
    )
    return scales, codes.reshape(geometry.n, geometry.groups_per_row, 64)


def dequantize_q4_n16k16(
    source: Payload,
    shape: Sequence[int],
    device: torch.device | str = "cpu",
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    _require_torch()
    target_dtype = torch.bfloat16 if dtype is None else dtype
    if not target_dtype.is_floating_point:
        raise TypeError("dequantized output dtype must be floating point")
    geometry = q4_n16k16_geometry(shape)
    scales, codes = decode_q4_n16k16_codes(source, shape, device)
    physical = codes.float().mul(scales.float().unsqueeze(-1)).reshape(geometry.n, geometry.k_pad)
    return physical[:, : geometry.k].to(target_dtype)


def dequantize_q4_n16k16_rows(
    source: Payload,
    shape: Sequence[int],
    rows: Sequence[int],
    device: torch.device | str = "cpu",
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decode selected logical rows without materializing the complete Q4 matrix."""
    _require_torch()
    geometry = q4_n16k16_geometry(shape)
    indices = _sequence_rows(rows, geometry.n)
    resident = _payload_tensor(source, torch.device(device))
    tile = torch.tensor([row // 16 for row in indices], dtype=torch.long, device=resident.device)
    lane = torch.tensor([row % 16 for row in indices], dtype=torch.long, device=resident.device)
    base = resident[: geometry.base_bytes].reshape(
        geometry.n // 16, geometry.groups_per_row, 4, 16, 8
    )[tile, :, :, lane, :]
    packed = base.reshape(-1, 32).to(torch.int16)
    unsigned = torch.empty((packed.shape[0], 64), dtype=torch.int16, device=packed.device)
    unsigned[:, 0::2] = packed & 15
    unsigned[:, 1::2] = (packed >> 4) & 15
    codes = torch.where((unsigned & 8) != 0, unsigned - 16, unsigned).reshape(
        len(indices), geometry.groups_per_row, 64
    )
    scale = resident[geometry.scale_offset : geometry.scale_offset + geometry.scale_bytes].reshape(
        geometry.n // 16, geometry.groups_per_row, 16, 2
    )[tile, :, lane, :]
    scales = scale.contiguous().view(torch.float16).reshape(len(indices), geometry.groups_per_row)
    target_dtype = torch.bfloat16 if dtype is None else dtype
    physical = codes.float().mul(scales.float().unsqueeze(-1)).reshape(len(indices), geometry.k_pad)
    return physical[:, : geometry.k].to(target_dtype)


def _byte_view(payload: bytes | bytearray | memoryview) -> memoryview:
    view = memoryview(payload)
    if not view.c_contiguous:
        raise TypeError("byte payloads must be contiguous")
    return view.cast("B")


def split_row_planes(
    payload: Payload,
    geometry: RowSplitGeometry,
    row_begin: int = 0,
    row_count: int | None = None,
) -> RowPlanes:
    """Return non-owning plane spans for a consecutive row range."""

    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"row-split payload has {_payload_length(payload)} bytes, "
            f"expected {geometry.payload_bytes}"
        )
    count = geometry.n - row_begin if row_count is None else row_count
    if row_begin < 0 or count <= 0 or row_begin + count > geometry.n:
        raise IndexError("row range is outside the row-split tensor")
    source: memoryview | torch.Tensor
    source = payload if _is_tensor(payload) else _byte_view(payload)
    base_begin = geometry.base_offset + row_begin * geometry.base_row_bytes
    high_begin = geometry.high_offset + row_begin * geometry.high_row_bytes
    scale_begin = geometry.scale_offset + row_begin * geometry.scale_row_bytes
    return RowPlanes(
        source[base_begin : base_begin + count * geometry.base_row_bytes],
        source[high_begin : high_begin + count * geometry.high_row_bytes],
        source[scale_begin : scale_begin + count * geometry.scale_row_bytes],
        count,
    )


def _sequence_rows(rows: Sequence[int], n: int) -> list[int]:
    result = []
    for row in rows:
        if isinstance(row, bool):
            raise TypeError("row indices must be integers")
        try:
            index = operator.index(row)
        except TypeError:
            raise TypeError("row indices must be integers") from None
        if index < 0 or index >= n:
            raise IndexError("row index is outside the row-split tensor")
        result.append(index)
    if not result:
        raise ValueError("at least one row is required")
    return result


def gather_row_planes(
    payload: Payload,
    geometry: RowSplitGeometry,
    rows: Sequence[int] | torch.Tensor,
) -> RowPlanes:
    """Materialize arbitrary rows independently in each physical plane."""

    full = split_row_planes(payload, geometry)
    if _is_tensor(payload):
        if _is_tensor(rows):
            if rows.dim() != 1 or rows.numel() == 0:
                raise ValueError("rows must be a nonempty one-dimensional tensor")
            if rows.dtype not in (torch.int32, torch.int64):
                raise TypeError("row-index tensors must use int32 or int64")
            indices = rows.to(device=payload.device, dtype=torch.long)
        else:
            indices = torch.tensor(
                _sequence_rows(rows, geometry.n), dtype=torch.long, device=payload.device
            )
        count = indices.numel()

        def gather(plane: torch.Tensor, row_bytes: int) -> torch.Tensor:
            if row_bytes == 0:
                return plane[:0]
            return plane.reshape(geometry.n, row_bytes).index_select(0, indices).reshape(-1)

        assert isinstance(full.base, torch.Tensor)
        assert isinstance(full.high, torch.Tensor)
        assert isinstance(full.scale, torch.Tensor)
        return RowPlanes(
            gather(full.base, geometry.base_row_bytes),
            gather(full.high, geometry.high_row_bytes),
            gather(full.scale, geometry.scale_row_bytes),
            count,
        )

    if _is_tensor(rows):
        indices_list = _sequence_rows(rows.detach().cpu().tolist(), geometry.n)
    else:
        indices_list = _sequence_rows(rows, geometry.n)

    def gather_bytes(plane: Plane, row_bytes: int) -> bytes:
        if row_bytes == 0:
            return b""
        return b"".join(
            plane[index * row_bytes : (index + 1) * row_bytes] for index in indices_list
        )

    return RowPlanes(
        gather_bytes(full.base, geometry.base_row_bytes),
        gather_bytes(full.high, geometry.high_row_bytes),
        gather_bytes(full.scale, geometry.scale_row_bytes),
        len(indices_list),
    )


def _plane_length(plane: Plane) -> int:
    if _is_tensor(plane):
        if plane.dtype != torch.uint8 or plane.dim() != 1 or not plane.is_contiguous():
            raise TypeError("row planes must be contiguous one-dimensional uint8 tensors")
        return plane.numel()
    return memoryview(plane).nbytes


def _validate_planes(planes: RowPlanes, geometry: RowSplitGeometry) -> None:
    if planes.rows != geometry.n:
        raise ValueError(f"row planes contain {planes.rows} rows, expected {geometry.n}")
    actual = (
        _plane_length(planes.base),
        _plane_length(planes.high),
        _plane_length(planes.scale),
    )
    expected = (geometry.base_bytes, geometry.high_bytes, geometry.scale_bytes)
    if actual != expected:
        raise ValueError(f"row plane sizes are {actual}, expected {expected}")


def assemble_row_planes(
    planes: RowPlanes,
    format: str | QuantFormat,
    logical_k: int,
) -> bytes | torch.Tensor:
    """Assemble plane spans as a standalone row-split payload."""

    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row plane assembly requires a grouped quantized format")
    geometry = row_split_geometry(spec, (planes.rows, logical_k))
    _validate_planes(planes, geometry)
    values = (planes.base, planes.high, planes.scale)
    tensor_mode = _is_tensor(planes.base)
    if any(_is_tensor(value) != tensor_mode for value in values):
        raise TypeError("row planes must all be tensors or all be byte buffers")
    if tensor_mode:
        assert isinstance(planes.base, torch.Tensor)
        assert isinstance(planes.high, torch.Tensor)
        assert isinstance(planes.scale, torch.Tensor)
        if planes.high.device != planes.base.device or planes.scale.device != planes.base.device:
            raise ValueError("tensor row planes must be on the same device")
        payload = torch.zeros(geometry.payload_bytes, dtype=torch.uint8, device=planes.base.device)
        payload[: geometry.base_bytes].copy_(planes.base)
        if geometry.high_bytes:
            payload[geometry.high_offset : geometry.high_offset + geometry.high_bytes].copy_(
                planes.high
            )
        payload[geometry.scale_offset : geometry.scale_offset + geometry.scale_bytes].copy_(
            planes.scale
        )
        return payload

    payload = bytearray(geometry.payload_bytes)
    payload[: geometry.base_bytes] = bytes(planes.base)
    if geometry.high_bytes:
        payload[geometry.high_offset : geometry.high_offset + geometry.high_bytes] = bytes(
            planes.high
        )
    payload[geometry.scale_offset : geometry.scale_offset + geometry.scale_bytes] = bytes(
        planes.scale
    )
    return bytes(payload)


def _plane_tensor(plane: Plane, device: torch.device) -> torch.Tensor:
    _require_torch()
    if _is_tensor(plane):
        _plane_length(plane)
        return plane if plane.device == device else plane.to(device)
    raw = bytearray(plane)
    if not raw:
        return torch.empty(0, dtype=torch.uint8, device=device)
    host = torch.frombuffer(raw, dtype=torch.uint8)
    return host if device.type == "cpu" else host.to(device)


def _planes_on_device(
    source: Payload | RowPlanes,
    geometry: RowSplitGeometry,
    device: torch.device,
) -> RowPlanes:
    if isinstance(source, RowPlanes):
        _validate_planes(source, geometry)
        return RowPlanes(
            _plane_tensor(source.base, device),
            _plane_tensor(source.high, device),
            _plane_tensor(source.scale, device),
            source.rows,
        )
    if _payload_length(source) != geometry.payload_bytes:
        raise ValueError(
            f"row-split payload has {_payload_length(source)} bytes, "
            f"expected {geometry.payload_bytes}"
        )
    resident = _payload_tensor(source, device)
    return split_row_planes(resident, geometry)


@lru_cache(maxsize=32)
def _high_indices(
    device_type: str,
    device_index: int | None,
    bits: int,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = (
        torch.device(device_type)
        if device_index is None
        else torch.device(device_type, device_index)
    )
    if bits in (4, 8):
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty
    bit_positions = torch.arange(group_size, device=device, dtype=torch.long) * (bits - 4)
    return bit_positions // 8, bit_positions % 8


def _unpack_codes(
    planes: RowPlanes,
    spec: QuantFormat,
    geometry: RowSplitGeometry,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert isinstance(planes.base, torch.Tensor)
    assert isinstance(planes.high, torch.Tensor)
    assert isinstance(planes.scale, torch.Tensor)
    groups = geometry.n * geometry.groups_per_row
    scales = planes.scale.view(torch.float16).reshape(geometry.n, geometry.groups_per_row)
    if spec.bits == 8:
        codes = planes.base.view(torch.int8).reshape(
            geometry.n, geometry.groups_per_row, spec.group_size
        )
        return scales, codes
    packed = planes.base.reshape(groups, geometry.base_bytes_per_group).to(torch.int16)
    low = torch.empty((groups, spec.group_size), dtype=torch.int16, device=packed.device)
    low[:, 0::2] = packed & 0x0F
    low[:, 1::2] = (packed >> 4) & 0x0F
    if spec.bits == 4:
        unsigned = low
    else:
        byte_indices, shifts = _high_indices(
            packed.device.type, packed.device.index, spec.bits, spec.group_size
        )
        high = (
            planes.high.reshape(groups, geometry.high_bytes_per_group)
            .index_select(1, byte_indices)
            .to(torch.int16)
            >> shifts
        ) & ((1 << (spec.bits - 4)) - 1)
        unsigned = low | (high << 4)
    sign = 1 << (spec.bits - 1)
    codes = torch.where((unsigned & sign) != 0, unsigned - (1 << spec.bits), unsigned)
    return scales, codes.to(torch.int8).reshape(
        geometry.n, geometry.groups_per_row, spec.group_size
    )


def decode_row_split_codes(
    source: Payload | RowPlanes,
    format: str | QuantFormat,
    shape: Sequence[int],
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode binary16 scales and physical signed-code groups.

    The returned shapes are ``[N, groups_per_row]`` and
    ``[N, groups_per_row, group_size]``. Logical K padding is retained here so
    kernels can consume group geometry directly; :func:`dequantize_row_split`
    removes it from the reconstructed tensor.
    """

    _require_torch()
    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row-split decoding requires a grouped quantized format")
    geometry = row_split_geometry(spec, shape)
    planes = _planes_on_device(source, geometry, torch.device(device))
    return _unpack_codes(planes, spec, geometry)


def _scales(scale: torch.Tensor) -> torch.Tensor:
    return scale.view(torch.float16).reshape(-1, 1).float()


def _low_g64(base: torch.Tensor, groups: int) -> torch.Tensor:
    packed = base.reshape(groups, 32).to(torch.int16)
    return torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1).reshape(groups, 64)


def _dequant4(base, _high, scale, _byte_indices, _shifts):
    scales = _scales(scale)
    unsigned = _low_g64(base, scales.numel())
    codes = torch.where((unsigned & 8) != 0, unsigned - 16, unsigned).float()
    return (codes * scales).to(torch.bfloat16)


def _dequant5(base, high, scale, byte_indices, shifts):
    scales = _scales(scale)
    groups = scales.numel()
    upper = (high.reshape(groups, 8).index_select(1, byte_indices).to(torch.int16) >> shifts) & 1
    unsigned = _low_g64(base, groups) | (upper << 4)
    codes = torch.where((unsigned & 16) != 0, unsigned - 32, unsigned).float()
    return (codes * scales).to(torch.bfloat16)


def _dequant6(base, high, scale, byte_indices, shifts):
    scales = _scales(scale)
    groups = scales.numel()
    upper = (high.reshape(groups, 16).index_select(1, byte_indices).to(torch.int16) >> shifts) & 3
    unsigned = _low_g64(base, groups) | (upper << 4)
    codes = torch.where((unsigned & 32) != 0, unsigned - 64, unsigned).float()
    return (codes * scales).to(torch.bfloat16)


def _dequant8(base, _high, scale, _byte_indices, _shifts):
    scales = _scales(scale)
    codes = base.view(torch.int8).reshape(scales.numel(), -1).float()
    return (codes * scales).to(torch.bfloat16)


_EAGER_DEQUANTIZERS = {
    4: _dequant4,
    5: _dequant5,
    6: _dequant6,
    8: _dequant8,
}


@lru_cache(maxsize=4)
def _compiled_dequantizer(bits: int):
    return torch.compile(_EAGER_DEQUANTIZERS[bits], dynamic=True, fullgraph=True)


def dequantize_row_split(
    source: Payload | RowPlanes,
    format: str | QuantFormat,
    shape: Sequence[int],
    device: torch.device | str = "cpu",
    *,
    dtype: torch.dtype | None = None,
    compiled: bool = False,
) -> torch.Tensor:
    """Reconstruct a logical ``[N,K]`` tensor from a row-split payload."""

    _require_torch()
    if dtype is None:
        dtype = torch.bfloat16
    spec = _format(format)
    if not isinstance(spec, QuantFormat):
        raise ValueError("row-split dequantization requires a grouped quantized format")
    if not dtype.is_floating_point:
        raise TypeError("dequantized output dtype must be floating point")
    geometry = row_split_geometry(spec, shape)
    target = torch.device(device)
    planes = _planes_on_device(source, geometry, target)
    if dtype == torch.bfloat16:
        byte_indices, shifts = _high_indices(target.type, target.index, spec.bits, spec.group_size)
        function = (
            _compiled_dequantizer(spec.bits)
            if compiled and target.type == "cuda"
            else _EAGER_DEQUANTIZERS[spec.bits]
        )
        assert isinstance(planes.base, torch.Tensor)
        assert isinstance(planes.high, torch.Tensor)
        assert isinstance(planes.scale, torch.Tensor)
        physical = function(planes.base, planes.high, planes.scale, byte_indices, shifts).reshape(
            geometry.n, geometry.k_pad
        )
        return physical[:, : geometry.k]
    scales, codes = _unpack_codes(planes, spec, geometry)
    physical = (codes.float() * scales.float().unsqueeze(-1)).reshape(geometry.n, geometry.k_pad)
    return physical[:, : geometry.k].to(dtype)


@dataclass(frozen=True, slots=True)
class ExpertMatrixWords:
    """Natural-order stored words of one routed-expert matrix ``[rows, K]``.

    ``codes`` is uint8 ``[rows, K]``: an E2M1 nibble. ``scales`` is uint8 ``[rows, K / group]`` E4M3FN words.
    """

    codes: torch.Tensor
    scales: torch.Tensor


@dataclass(frozen=True, slots=True)
class ExpertRecordWords:
    gate: ExpertMatrixWords
    up: ExpertMatrixWords
    down: ExpertMatrixWords


def _expert_spec(format: str | ExpertCodeFormat) -> ExpertCodeFormat:
    spec = _format(format)
    if spec is not E2M1G16_E4M3FN:
        raise ValueError("expert record codecs require E2M1G16_E4M3FN")
    return spec


def _check_expert_words(
    words: ExpertMatrixWords, spec: ExpertCodeFormat, rows: int, columns: int, label: str
) -> None:
    if words.codes.dtype != torch.uint8 or tuple(words.codes.shape) != (rows, columns):
        raise TypeError(f"{label} codes must be uint8 with shape {(rows, columns)}")
    scale_shape = (rows, columns // spec.group_size)
    if words.scales.dtype != torch.uint8 or tuple(words.scales.shape) != scale_shape:
        raise TypeError(f"{label} scales must be uint8 with shape {scale_shape}")
    if bool((words.codes >> spec.code_bits).any()):
        raise ValueError(f"{label} codes exceed {spec.code_bits} bits")
    if bool((((words.scales & 0x80) != 0) | (words.scales == 0x7F)).any()):
        raise ValueError(f"{label} scales must be nonnegative finite E4M3FN words")


def _encode_expert_chunks(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Encode ``[chunks, 32, 128]`` codes and their scales as chunk byte strings.

    Local row ``rho = g + 8 k`` and K offset ``32 c + i`` belong to lane ``L = 4 g + c``. The
    scale of (rho, c, h) is byte ``8 L + 2 k + h``, and
    the code byte at ``256 + 16 (32 j + L) + 4 k + b`` holds K offsets ``32 c + 8 j + 2 b`` (low
    nibble) and the next one (high nibble).
    """

    chunks = codes.shape[0]
    lanes_k = (chunks, 4, 8, 4)  # (chunk, k, g, c)
    scale_bytes = scales.reshape(*lanes_k, 2).permute(0, 2, 3, 1, 4)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    code_bytes = packed.reshape(*lanes_k, 4, 4).permute(0, 4, 2, 3, 1, 5)
    return torch.cat((scale_bytes.reshape(chunks, -1), code_bytes.reshape(chunks, -1)), dim=-1)


def encode_expert_tiles_record(
    words: ExpertRecordWords,
    format: str | ExpertCodeFormat,
    hidden: int,
    intermediate: int,
) -> torch.Tensor:
    """Encode one routed expert's exact stored words as a ``moe-expert-tiles-v1`` record.

    Gate and up are ``[intermediate, hidden]``, down is ``[hidden, intermediate]``. Gate|up chunk
    ``(r, q)`` is chunk ``r * hidden / 128 + q``; down chunk ``(r, q)`` follows all gate|up chunks
    at ``r * intermediate / 128 + q``. Returns a contiguous uint8 tensor of ``record_bytes``;
    record padding is zero.
    """

    _require_torch()
    spec = _expert_spec(format)
    geometry = expert_tiles_geometry(spec, (1, hidden, intermediate))
    for label, matrix, rows, columns in (
        ("gate", words.gate, intermediate, hidden),
        ("up", words.up, intermediate, hidden),
        ("down", words.down, hidden, intermediate),
    ):
        _check_expert_words(matrix, spec, rows, columns, label)

    def chunked(matrix: torch.Tensor, tiles: int, k_chunks: int) -> torch.Tensor:
        columns = matrix.shape[-1] // k_chunks
        return (
            matrix.reshape(tiles, EXPERT_CHUNK_ROWS, k_chunks, columns)
            .permute(0, 2, 1, 3)
            .reshape(tiles * k_chunks, EXPERT_CHUNK_ROWS, columns)
        )

    def gate_up(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        tiles = geometry.gate_up_tiles
        stacked = torch.stack(
            (
                gate.reshape(tiles, EXPERT_GATE_UP_TILE_ROWS, -1),
                up.reshape(tiles, EXPERT_GATE_UP_TILE_ROWS, -1),
            ),
            dim=1,
        )
        return chunked(
            stacked.reshape(tiles * EXPERT_CHUNK_ROWS, -1), tiles, geometry.gate_up_k_chunks
        )

    codes = torch.cat(
        (
            gate_up(words.gate.codes, words.up.codes),
            chunked(words.down.codes, geometry.down_tiles, geometry.down_k_chunks),
        )
    )
    scales = torch.cat(
        (
            gate_up(words.gate.scales, words.up.scales),
            chunked(words.down.scales, geometry.down_tiles, geometry.down_k_chunks),
        )
    )
    body = _encode_expert_chunks(codes, scales).reshape(-1)
    if body.numel() == geometry.record_bytes:
        return body
    record = body.new_zeros(geometry.record_bytes)
    record[: body.numel()] = body
    return record


@lru_cache(maxsize=1)
def _expert_chunk_indices():
    # Address formulas, independent of the encoder's permutes. Gather whole packed bytes.
    import numpy as np

    rho = np.arange(32)[:, None]
    i = np.arange(0, 128, 2)[None, :] % 32
    lane = 4 * (rho % 8) + np.arange(0, 128, 2)[None, :] // 32
    k = rho // 8
    return 256 + 16 * (32 * (i // 8) + lane) + 4 * k + i % 8 // 2, (8 * lane + 2 * k + i // 16)[
        :, ::8
    ]


def decode_expert_tiles_record(
    record: Payload, format: str | ExpertCodeFormat, hidden: int, intermediate: int
) -> ExpertRecordWords:
    """Read natural-order words using the per-chunk byte address formulas."""

    import numpy as np

    _require_torch()
    geometry = expert_tiles_geometry(format, (1, hidden, intermediate))
    if _payload_length(record) != geometry.record_bytes:
        raise ValueError(f"expert record must have {geometry.record_bytes} bytes")
    raw = record.detach().cpu().numpy() if _is_tensor(record) else np.frombuffer(record, np.uint8)
    gu_chunks = geometry.gate_up_tiles * geometry.gate_up_k_chunks
    chunks = gu_chunks + geometry.down_tiles * geometry.down_k_chunks
    used = chunks * geometry.chunk_bytes
    if raw[used:].any():
        raise ValueError("expert record padding must be zero")
    body = raw[:used].reshape(chunks, geometry.chunk_bytes)
    code_index, scale_index = _expert_chunk_indices()
    packed = body[:, code_index]
    scales = body[:, scale_index]
    if (scales >= 0x7F).any():
        raise ValueError("expert scales must be nonnegative finite E4M3FN words")
    codes = np.empty((chunks, 32, 128), np.uint8)
    codes[..., ::2] = packed & 0xF
    codes[..., 1::2] = packed >> 4

    def rows(plane, tiles, k_chunks):
        return plane.reshape(tiles, k_chunks, 32, -1).transpose(0, 2, 1, 3)

    gu_codes = rows(codes[:gu_chunks], geometry.gate_up_tiles, geometry.gate_up_k_chunks)
    gu_scales = rows(scales[:gu_chunks], geometry.gate_up_tiles, geometry.gate_up_k_chunks)
    down_codes = rows(codes[gu_chunks:], geometry.down_tiles, geometry.down_k_chunks)
    down_scales = rows(scales[gu_chunks:], geometry.down_tiles, geometry.down_k_chunks)

    def matrix(codes, scales, k):
        return ExpertMatrixWords(
            torch.from_numpy(codes.reshape(-1, k)), torch.from_numpy(scales.reshape(-1, k // 16))
        )

    return ExpertRecordWords(
        matrix(gu_codes[:, :16], gu_scales[:, :16], hidden),
        matrix(gu_codes[:, 16:], gu_scales[:, 16:], hidden),
        matrix(down_codes, down_scales, intermediate),
    )


__all__ = [
    "BLOCKSCALE_K16_M128X4_V1",
    "CONTIGUOUS_LE_V1",
    "K_ALIGNMENT",
    "LAYOUTS",
    "MOE_EXPERT_TILES_V1",
    "PLANE_ALIGNMENT",
    "R9700_LQ4_N16K64_V1",
    "R9700_Q4G64_N16_K16_V1",
    "R9700_W8G32_N16_K16_V1",
    "ROW_SCALED_K128_V1",
    "ROW_SPLIT_K128_V1",
    "BlockScaleGeometry",
    "CodebookGeometry",
    "ExpertMatrixWords",
    "ExpertRecordWords",
    "ExpertTilesGeometry",
    "Layout",
    "RowPlanes",
    "RowScaledGeometry",
    "RowSplitGeometry",
    "align_up",
    "assemble_row_planes",
    "block_scale_geometry",
    "decode_direct",
    "decode_expert_tiles_record",
    "decode_fp8_row_scaled_words",
    "decode_lq4",
    "decode_nvfp4_words",
    "decode_q4_n16k16_codes",
    "decode_row_split_codes",
    "dequantize_q4_n16k16",
    "dequantize_q4_n16k16_rows",
    "dequantize_row_split",
    "encode_direct",
    "encode_expert_tiles_record",
    "encode_fp8_row_scaled",
    "encode_lq4_planes",
    "encode_nvfp4",
    "encode_q4_n16k16",
    "encode_row_split",
    "encoded_size",
    "expert_tiles_geometry",
    "gather_row_planes",
    "get_layout",
    "lq4_geometry",
    "lq4_magnitude_table",
    "lq4_tile_codes",
    "lq4_tile_groups",
    "q4_n16k16_geometry",
    "row_scaled_geometry",
    "row_split_geometry",
    "split_row_planes",
    "transcode_w8_n16k16",
    "w8_n16k16_geometry",
]
