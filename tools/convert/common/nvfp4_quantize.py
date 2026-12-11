"""DFlash2-owned BF16→NVFP4 encoder.

NInfer has no canonical source-to-NVFP4 encoder. This profile is the two-level
max-abs used to append DFlash2 companions. Stored ``d_w`` matches the A16 Linear
contract ``W = e2m1(c) * e4m3(s) / d_w``: one positive FP32 weight divisor for
the matrix, one nonnegative finite E4M3FN scale per K=16 group, and E2M1 codes.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from tools.artifact.layouts import block_scale_geometry, encode_nvfp4
from tools.artifact.numeric import E2M1_MAGNITUDES, NVFP4

ENCODER_PROFILE = "DFLASH2_NVFP4_MAXABS_TWOLEVEL_V2"
_E2M1_MAX = 6.0
_E4M3_MAX = 448.0
_GROUP = NVFP4.group_size
_ROWS_PER_CHUNK = 128


def quantize_nvfp4_matrix(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a contiguous logical ``[N,K]`` matrix. Returns packed codes, E4M3 scales, d_w.

    ``d_w`` is the kernel denominator: ``e2m1 * e4m3 / d_w`` reconstructs the source.
    It is ``(6 * 448) / amax`` so the global-amax group uses scale 448.
    """

    geometry = block_scale_geometry(weight.shape)
    rows, columns = geometry.n, geometry.k
    source = weight.detach().to(dtype=torch.float32, memory_format=torch.contiguous_format)
    if not torch.isfinite(source).all():
        raise ValueError("NVFP4 source contains NaN or infinity")

    amax = source.abs().amax()
    divisor = (
        torch.tensor(1.0, dtype=torch.float32, device=source.device)
        if float(amax) == 0.0
        else ((_E2M1_MAX * _E4M3_MAX) / amax).clamp(min=torch.finfo(torch.float32).tiny)
    )
    magnitudes = torch.tensor(E2M1_MAGNITUDES, dtype=torch.float32, device=source.device)
    packed = torch.empty((rows, columns // 2), dtype=torch.uint8, device=source.device)
    scale_words = torch.empty(
        (rows, geometry.groups_per_row), dtype=torch.uint8, device=source.device
    )
    # Bound the FP32 nearest-code search scratch; all tiles use the one matrix divisor.
    for start in range(0, rows, _ROWS_PER_CHUNK):
        end = min(start + _ROWS_PER_CHUNK, rows)
        groups = source[start:end].view(end - start, geometry.groups_per_row, _GROUP)
        scale = (groups.abs().amax(dim=-1) * divisor / _E2M1_MAX).clamp(0.0, _E4M3_MAX)
        e4m3 = scale.to(torch.float8_e4m3fn)
        scale_words[start:end] = e4m3.view(torch.uint8)
        decoded = e4m3.to(torch.float32)
        safe = torch.where(decoded > 0, decoded, 1.0)
        quantized = groups * divisor / safe.unsqueeze(-1)
        # argmin selects the smaller magnitude code on ties; use the strict sign test upstream.
        codes = (quantized.abs().unsqueeze(-1) - magnitudes).abs().argmin(dim=-1).to(torch.uint8)
        codes |= (quantized < 0).to(torch.uint8) << 3
        packed[start:end] = (codes[..., 0::2] | (codes[..., 1::2] << 4)).reshape(end - start, -1)
    return packed.cpu(), scale_words.cpu(), divisor.cpu()


def encode_nvfp4_from_bf16(weight: torch.Tensor, shape: Sequence[int]) -> bytes:
    if weight.dtype != torch.bfloat16 or weight.device.type != "cpu":
        raise TypeError("DFlash2 NVFP4 encoding requires CPU BF16 source weights")
    if tuple(weight.shape) != tuple(shape):
        raise ValueError(f"NVFP4 source shape {tuple(weight.shape)} does not match {tuple(shape)}")
    packed, scales, divisor = quantize_nvfp4_matrix(weight)
    return encode_nvfp4(packed, scales, divisor, shape)
