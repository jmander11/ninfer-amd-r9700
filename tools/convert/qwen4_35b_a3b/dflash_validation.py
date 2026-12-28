"""Independent ordered mapping and exact payload oracle for the AMD Qwen4 companion."""

from __future__ import annotations

import hashlib
import struct
from collections import Counter

import numpy as np
import torch

from tools.artifact.container import Artifact, ObjectSpec, TensorSpec, plan_objects
from tools.convert.common.dflash2 import DrafterTensor
from tools.convert.common.safetensors import ShardReader


class ValidationError(ValueError):
    """The bundle disagrees with the base, the checkpoint, or the companion contract."""


def contract() -> tuple[DrafterTensor, ...]:
    """Artifact §10 order and shapes, with the upstream Qwen4 reference's checkpoint roles.

    Do not derive these rows from the converter's inventory or transforms: distinct roles can
    have identical shapes (including Q and attention output, K and V, and the codebooks).
    """
    prefix = (
        ("feature_projection", (2048, 10240), (("fc.weight", (2048, 10240)),)),
        ("context_norm", (2048,), (("hidden_norm.weight", (2048,)),)),
    )
    layer = (
        ("input_norm", (2048,), (("input_layernorm.weight", (2048,)),)),
        (
            "attention/query_key_value",
            (2560, 2048),
            (
                ("self_attn.q_proj.weight", (2048, 2048)),
                ("self_attn.k_proj.weight", (256, 2048)),
                ("self_attn.v_proj.weight", (256, 2048)),
            ),
        ),
        ("attention/query_norm", (128,), (("self_attn.q_norm.weight", (128,)),)),
        ("attention/key_norm", (128,), (("self_attn.k_norm.weight", (128,)),)),
        ("attention/output", (2048, 2048), (("self_attn.o_proj.weight", (2048, 2048)),)),
        (
            "attention_conv/base_kernel",
            (2048, 2, 2),
            (("attention_conv.base_kernel", (2, 2, 2048)),),
        ),
        (
            "attention_conv/kernel_projection",
            (512, 2048),
            (("attention_conv.kernel_projection.weight", (512, 2048)),),
        ),
        ("post_attention_norm", (2048,), (("post_attention_layernorm.weight", (2048,)),)),
        (
            "mlp/gate_up",
            (12288, 2048),
            (("mlp.gate_proj.weight", (6144, 2048)), ("mlp.up_proj.weight", (6144, 2048))),
        ),
        ("mlp/down", (2048, 6144), (("mlp.down_proj.weight", (2048, 6144)),)),
        ("mlp_conv/base_kernel", (2048, 2, 2), (("mlp_conv.base_kernel", (2, 2, 2048)),)),
        (
            "mlp_conv/kernel_projection",
            (512, 2048),
            (("mlp_conv.kernel_projection.weight", (512, 2048)),),
        ),
    )
    suffix = (
        ("final_norm", (2048,), (("norm.weight", (2048,)),)),
        (
            "selector/hidden_projection",
            (256, 2048),
            (("candidate_selector.hidden_projection.weight", (256, 2048)),),
        ),
        (
            "selector/predecessor_codebook",
            (256, 248320),
            (("candidate_selector.predecessor_codebook", (248320, 256)),),
        ),
        (
            "selector/successor_codebook",
            (256, 248320),
            (("candidate_selector.successor_codebook", (248320, 256)),),
        ),
    )
    layers = tuple(
        (
            f"layers/{index}/{name}",
            shape,
            tuple((f"layers.{index}.{source}", source_shape) for source, source_shape in sources),
        )
        for index in range(5)
        for name, shape, sources in layer
    )
    plans = []
    for name, shape, inputs in prefix + layers + suffix:
        sources, source_shapes = zip(*inputs, strict=True)
        if len(shape) == 2 and not name.endswith("_codebook"):
            fmt, layout = "NVFP4", "blockscale-k16-m128x4-v1"
        else:
            fmt, layout = "BF16", "contiguous-le-v1"
        spec = TensorSpec(f"dflash/{name}", shape, fmt, layout)
        plans.append(DrafterTensor(spec, sources, source_shapes))
    return tuple(plans)


def nvfp4_oracle(values: np.ndarray) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Exact words from widened BF16, with table searches and explicit swizzle indexing."""
    n, k = values.shape
    peak = np.abs(values).max()
    # The profile's FP32 scalar reciprocal then multiply (2688 / scalar tensor).
    with np.errstate(over="ignore"):
        divisor = (
            np.float32(1)
            if peak == 0
            else np.maximum((np.float32(1) / peak) * np.float32(2688), np.finfo(np.float32).tiny)
        )
    if not np.isfinite(divisor):
        raise ValidationError("NVFP4 weight divisor is not finite")
    words = np.arange(127, dtype=np.uint8)
    e4m3 = np.where(
        words < 8,
        words.astype(np.float32) / np.float32(512),
        np.ldexp(1 + (words % 8).astype(np.float32) / np.float32(8), (words // 8).astype(int) - 7),
    )
    scale_mid = (e4m3[:-1] + e4m3[1:]) * np.float32(0.5)
    e2m1_mid = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    packed = np.empty((n, k // 2), dtype=np.uint8)
    scales = np.empty((n, k // 16), dtype=np.uint8)
    for lo in range(0, n, 128):
        groups = values[lo : lo + 128].reshape(-1, k // 16, 16)
        scale = np.minimum((np.abs(groups).max(axis=-1) * divisor) / np.float32(6), 448)
        lower = np.searchsorted(scale_mid, scale, side="left")
        tie = scale_mid[np.minimum(lower, len(scale_mid) - 1)] == scale
        word = lower + (tie & (lower % 2 == 1))
        scales[lo : lo + 128] = word
        normalized = (groups * divisor) / np.where(word == 0, np.float32(1), e4m3[word])[..., None]
        codes = np.searchsorted(e2m1_mid, np.abs(normalized), side="left").astype(np.uint8)
        codes |= (normalized < 0).astype(np.uint8) << 3
        packed[lo : lo + 128] = (codes[..., ::2] | (codes[..., 1::2] << 4)).reshape(-1, k // 2)
    row = np.arange(n)[:, None]
    group = np.arange(k // 16)[None, :]
    offset = ((row // 128) * (k // 64) + group // 4) * 512
    offset = offset + (row % 32) * 16 + (row % 128 // 32) * 4 + group % 4
    swizzled = np.empty(scales.size, dtype=np.uint8)
    swizzled[offset] = scales
    payload = packed.tobytes() + swizzled.tobytes() + struct.pack("<f", divisor)
    return payload, packed, scales


def _compare_payload(name: str, actual: memoryview, expected: memoryview) -> None:
    if len(actual) != len(expected):
        raise ValidationError(f"{name}: payload length differs from the source")
    # Use the bytes comparison fast path without materializing large base objects.
    chunk = 16 << 20
    for start in range(0, len(actual), chunk):
        end = min(start + chunk, len(actual))
        if bytes(actual[start:end]) != bytes(expected[start:end]):
            raise ValidationError(
                f"{name}: payload differs from the source in bytes [{start}, {end})"
            )


def validate_payloads(
    base: Artifact, bundle: Artifact, base_specs: tuple[ObjectSpec, ...], reader: ShardReader
) -> dict[str, object]:
    plans = contract()
    if bundle.identity != base.identity:
        raise ValidationError("bundle identity differs from the base")
    if bundle.objects != plan_objects(base_specs + tuple(plan.spec for plan in plans)):
        raise ValidationError("bundle directory differs from the AMD Qwen4 companion contract")
    last = bundle.objects[-1]
    if bundle.file_bytes != bundle.payload_offset + last.offset + last.bytes:
        raise ValidationError("unexpected trailing bytes after the companion")
    names = {name for plan in plans for name in plan.sources}
    present = set(reader.names)
    if names != present:
        raise ValidationError(
            f"DFlash2 source inventory: missing {sorted(names - present)}, "
            f"unexpected {sorted(present - names)}"
        )

    for obj in base.objects:
        with base.payload(obj) as original, bundle.payload(obj.name) as copied:
            _compare_payload(obj.name, copied, original)

    formats: Counter[str] = Counter()
    bytes_checked: Counter[str] = Counter()
    codebook_sha256 = {}
    for plan in plans:
        parts = []
        for name, shape in zip(plan.sources, plan.source_shapes, strict=True):
            part = reader.get(name)
            found_shape = tuple(part.shape)
            if found_shape != shape or part.dtype != torch.bfloat16:
                raise ValidationError(
                    f"{name}: expected BF16 {shape}, got {part.dtype} {found_shape}"
                )
            if not torch.isfinite(part).all():
                raise ValidationError(f"{name}: nonfinite checkpoint values")
            parts.append(part)
        if plan.spec.format == "NVFP4":
            matrix = torch.cat(parts, dim=0) if len(parts) > 1 else parts[0]
            expected, _, _ = nvfp4_oracle(matrix.float().numpy())
        else:
            # Both convolution kernels and selector codebooks retain the checkpoint word order.
            expected = parts[0].view(torch.uint8).numpy().tobytes()
        name = plan.spec.name
        with bundle.payload(name) as actual:
            _compare_payload(name, actual, memoryview(expected))
            if name.endswith("_codebook"):
                codebook_sha256[name] = hashlib.sha256(actual).hexdigest()
        formats[plan.spec.format] += 1
        bytes_checked[plan.spec.format] += len(expected)
    return {
        "validation": "pass",
        "bundle": str(bundle.path),
        "bundle_file_bytes": bundle.file_bytes,
        "total_objects": len(bundle.objects),
        "source_tensors": len(names),
        "byte_identical_base_objects": len(base.objects),
        "byte_identical_base_payload_bytes": sum(obj.bytes for obj in base.objects),
        "companion_objects_by_format": dict(formats),
        "companion_payload_bytes_checked_against_independent_oracle": dict(bytes_checked),
        "codebook_sha256": codebook_sha256,
    }
