"""Layer-at-a-time HF parameter substitution from the validated AMD RTN payload."""

from copy import copy

import numpy as np
import torch
from torch import nn

from tools.artifact.container import Artifact
from tools.artifact.layouts import (
    decode_direct,
    decode_expert_tiles_record,
    decode_fp8_row_scaled_words,
    expert_tiles_geometry,
)
from tools.artifact.numeric import E2M1_MAGNITUDES
from tools.convert.qwen4_35b_a3b.inventory import (
    E2M1,
    EXPERTS,
    FP8_TRANSFORMS,
    FRONTEND_RESOURCES,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    MATRIX_SCALES,
    MODEL_ID,
    ROUTED_RECORDS,
    WEIGHTS_ID,
    Transform,
    build_inventory,
)
from tools.convert.qwen4_35b_a3b.materialize import attention_input_rows, source_shapes
from tools.convert.qwen4_35b_a3b.ngram_table import (
    DIM,
    PAGE_BYTES,
    ROW_BYTES,
    ROWS_PER_PAGE,
    header_page,
    open_source,
    table_bytes,
)
from tools.convert.qwen4_35b_a3b.rtn import expert_tensor_names


def nvfp4_kv(x):
    """Represent a core K (after RoPE) or V by the fork's G16 cache law."""
    groups = x.float().reshape(*x.shape[:-1], -1, 16)
    scale = (groups.abs().amax(-1, keepdim=True) / 6).clamp(max=448).to(torch.float8_e4m3fn).float()
    mag = (groups / torch.where(scale != 0, scale, 1.0)).abs()
    levels = x.new_tensor(E2M1_MAGNITUDES, dtype=torch.float32)
    hi = torch.bucketize(mag.contiguous(), levels).clamp(max=7)
    lo = (hi - 1).clamp(min=0)
    dl, dh = mag - levels[lo], levels[hi] - mag
    nearest = torch.where((dh < dl) | ((dh == dl) & (hi % 2 == 0)), hi, lo)
    return torch.copysign(levels[nearest] * scale, groups).reshape_as(x).to(x.dtype)


def use_nvfp4_attention(layer):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

    def represented_attention(module, query, key, value, mask, **kwargs):
        return hf.eager_attention_forward(
            module, query, nvfp4_kv(key), nvfp4_kv(value), mask, **kwargs
        )

    # Only the core attention operation changes. Do not quantize the indexer or the query.
    name = "ninfer_reference_nvfp4"
    hf.ALL_ATTENTION_FUNCTIONS.register(name, represented_attention)
    layer.self_attn.config = copy(layer.self_attn.config)
    layer.self_attn.config._attn_implementation = name


class TableRows(nn.Module):
    def __init__(self, path, checkpoint, dtype):
        super().__init__()
        source = open_source(checkpoint)
        with path.open("rb") as table:
            if table.read(PAGE_BYTES) != header_page(source) or path.stat().st_size != table_bytes(
                source.rows
            ):
                raise ValueError("n-gram row table header or length differs from the checkpoint")
        self.pages = np.memmap(path, mode="r", offset=PAGE_BYTES, dtype="u1").reshape(
            -1, PAGE_BYTES
        )
        self.register_buffer("weight", torch.empty(0, dtype=dtype), persistent=False)

    def forward(self, ids):
        page, slot = np.divmod(ids.numpy(), ROWS_PER_PAGE)
        rows = self.pages[page[..., None], slot[..., None] * ROW_BYTES + np.arange(ROW_BYTES)]
        scale = rows[..., :2].view("<f2").astype(np.float32)
        return torch.from_numpy(scale * rows[..., -DIM:].view("i1")).to(self.weight.dtype)


class Represented:
    """Unquantized parameters pass through from the BF16 checkpoint. No GPU kernels used."""

    def __init__(self, source, path, dtype):
        self.source = source
        self.names = source.names
        self.file = Artifact(path)
        if (self.file.identity.model_id, self.file.identity.weights_id) != (MODEL_ID, WEIGHTS_ID):
            raise ValueError(f"unexpected artifact identity: {self.file.identity}")
        inventory = build_inventory(
            {n: self.file.find("frontend/" + n).bytes for n in FRONTEND_RESOURCES}
        )
        self.dense = {n: p for p in inventory if p.transform in FP8_TRANSFORMS for n in p.sources}
        self.experts = {n: i for i in range(LAYERS) for n in expert_tensor_names(i)}
        self.records = self.file.find(ROUTED_RECORDS)
        self.stride = expert_tiles_geometry(E2M1, self.records.shape).record_bytes
        self.scales = decode_direct(self.file.payload(MATRIX_SCALES), "FP32", (LAYERS, EXPERTS, 3))
        self.dtype = dtype
        self.pending = {}
        m = np.asarray(E2M1_MAGNITUDES, dtype=np.float32)
        self.lookup = np.concatenate([m, -m])

    def read(self, name):
        if name in self.pending:
            return self.pending.pop(name)
        if name in self.experts:
            i = self.experts[name]
            gu = torch.empty((EXPERTS, 2 * INTERMEDIATE, HIDDEN), dtype=self.dtype)
            down = torch.empty((EXPERTS, HIDDEN, INTERMEDIATE), dtype=self.dtype)
            raw = self.file.payload(self.records)
            for e in range(EXPERTS):
                start = (i * EXPERTS + e) * self.stride
                rec = decode_expert_tiles_record(
                    raw[start : start + self.stride], E2M1, HIDDEN, INTERMEDIATE
                )
                for j, (mat, dest) in enumerate(
                    zip((rec.gate, rec.up, rec.down), (*gu[e].chunk(2), down[e]), strict=True)
                ):
                    values = torch.from_numpy(self.lookup[mat.codes.numpy()]).view(-1, 16)
                    values *= mat.scales.view(torch.float8_e4m3fn).float().reshape(-1, 1)
                    dest.copy_((values * self.scales[i, e, j]).reshape_as(dest))
            self.pending.update(zip(expert_tensor_names(i), (gu, down), strict=True))
        elif name in self.dense:
            p = self.dense[name]
            codes, scales = decode_fp8_row_scaled_words(
                self.file.payload(p.spec.name), p.spec.shape
            )
            rows = torch.empty(p.spec.shape, dtype=self.dtype)
            for begin in range(0, len(rows), 4096):
                take = slice(begin, begin + 4096)
                rows[take] = codes[take].view(torch.float8_e4m3fn).float() * scales[take, None]
            if p.transform is Transform.FP8_ATTENTION_INPUT:
                rows = rows[attention_input_rows().argsort()]
            parts = rows.split([s[0] for s in source_shapes(p)])
            self.pending.update(zip(p.sources, parts, strict=True))
        else:
            return self.source.read(name)
        return self.pending.pop(name)
