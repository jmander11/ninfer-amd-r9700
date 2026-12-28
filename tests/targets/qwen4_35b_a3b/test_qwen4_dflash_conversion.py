"""Qwen4 DFlash2 checkpoint, append transport and NVFP4 byte contract (CPU only)."""

from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tools.artifact import (
    Artifact,
    ArtifactIdentity,
    ResourceSpec,
    TensorSpec,
    decode_nvfp4_words,
    encoded_size,
    write_artifact,
)
from tools.convert.common.nvfp4_quantize import encode_nvfp4_from_bf16
from tools.convert.qwen4_35b_a3b import dflash, dflash_validation
from tools.convert.qwen4_35b_a3b.dflash_validation import nvfp4_oracle


def _config():
    return {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 5,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 128,
        "vocab_size": 248320,
        "draft_vocab_size": 248320,
        "sliding_window": 2048,
        "rms_norm_eps": 1e-6,
        "use_gemma_norm": False,
        "attention_bias": False,
        "attention_sink_bias": False,
        "is_causal": True,
        "has_embed_tokens": False,
        "hidden_act": "silu",
        "layer_types": ["sliding_attention"] * 5,
        "rope_is_neox_style": True,
        "rope_parameters": {
            "rope_theta": 10000000,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": False,
        },
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [19, 23, 27, 31, 35],
            "num_target_layers": None,
            "mask_token_id": 248077,
            "mask_token": "<|MASK|>",
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 256,
            "selector_top_k": 16,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
            "projector_type": None,
            "attention_sink_bias": False,
            "attention_value_scale": None,
        },
    }


def test_inventory_matches_the_ordered_qwen4_source_contract():
    plans = dflash.inventory()
    assert len(plans) == 66
    assert len({name for plan in plans for name in plan.sources}) == 81
    assert sum(plan.spec.format == "NVFP4" for plan in plans) == 32
    assert sum(plan.spec.format == "BF16" for plan in plans) == 34
    assert plans == dflash_validation.contract()


def _edit(config, path, value):
    target = config
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("is_causal",), False),
        (("rope_parameters", "rope_theta"), 10000),
        (("num_key_value_heads",), 8),
        (("dflash_config", "target_layer_ids"), [5, 15, 25, 35, 45]),
        (("dflash_config", "attention_value_scale"), 0.5),
    ],
)
def test_config_check_rejects_a_different_drafter(tmp_path, path, value):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_config()))
    dflash.validate_config(good)
    config = _config()
    _edit(config, path, value)
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        dflash.validate_config(bad)


@pytest.mark.parametrize("all_zero", [False, True])
def test_nvfp4_exact_words_and_swizzle(all_zero):
    # Multiple scale tiles in both dimensions. Include ties, signed values, and scale underflow.
    rng = np.random.default_rng(7)
    source = torch.tensor(rng.normal(size=(256, 128)), dtype=torch.bfloat16)
    if all_zero:
        source.zero_()
    else:
        source *= torch.tensor([1.0, 0.1, 0.000001, 0.0] * 2).repeat_interleave(16)
        source[0, :16] = torch.tensor([6.0, 0.75, -0.75, -0.0, 0.25, -0.25, 5.0, -5.0] * 2)
        source[0, 16:32] = 1.125  # scale 84 is halfway between 80 and 88
    expected, codes, scales = nvfp4_oracle(source.float().numpy())
    payload = encode_nvfp4_from_bf16(source, source.shape)
    assert payload == expected
    assert len(payload) == encoded_size("blockscale-k16-m128x4-v1", "NVFP4", source.shape)
    got_codes, got_scales, divisor = decode_nvfp4_words(payload, source.shape)
    np.testing.assert_array_equal(got_codes.numpy(), codes)
    np.testing.assert_array_equal(got_scales.numpy(), scales)
    assert struct.pack("<f", divisor) == expected[-4:]


@pytest.mark.parametrize("shape", [(129, 64), (128, 80)])
def test_nvfp4_rejects_off_tile_dimensions(shape):
    with pytest.raises(ValueError, match="divisible"):
        encoded_size("blockscale-k16-m128x4-v1", "NVFP4", shape)


@pytest.mark.parametrize(
    "corruption", ["negative_scale", "nan_scale", "zero_divisor", "inf_divisor"]
)
def test_nvfp4_rejects_illegal_stored_words(corruption):
    shape = (128, 64)
    payload = bytearray(128 * 64 // 2 + 128 * 64 // 16) + struct.pack("<f", 1.0)
    if corruption.endswith("scale"):
        payload[128 * 64 // 2] = 0x80 if corruption == "negative_scale" else 0x7F
    else:
        payload[-4:] = struct.pack("<f", 0.0 if corruption == "zero_divisor" else float("inf"))
    with pytest.raises(ValueError, match="scale" if corruption.endswith("scale") else "divisor"):
        decode_nvfp4_words(payload, shape)


@pytest.fixture
def small_append(tmp_path, monkeypatch):
    base = tmp_path / "base.ninfer"
    output = tmp_path / "bundle.ninfer"
    checkpoint = tmp_path / "draft"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(json.dumps(_config()))
    base_entries = [
        (ResourceSpec("frontend/tokenizer.json", "raw-bytes-v1", 2), b"{}"),
        (TensorSpec("text/fixture", (2,), "I32", "contiguous-le-v1"), struct.pack("<ii", -19, 73)),
    ]
    identity = ArtifactIdentity(dflash.MODEL_ID, dflash.WEIGHTS_ID)
    write_artifact(base, identity, base_entries)
    monkeypatch.setattr(dflash, "FRONTEND_RESOURCES", {"tokenizer.json": "tokenizer.json"})
    base_plans = tuple(SimpleNamespace(spec=spec) for spec, _ in base_entries)
    monkeypatch.setattr(dflash, "build_inventory", lambda _: base_plans)
    converter = {plan.spec.name: plan for plan in dflash.inventory()}
    contract = {plan.spec.name: plan for plan in dflash_validation.contract()}
    plans, checks, tensors, expected = [], [], {}, {}

    def add(name, shape, source_shapes):
        reference = contract[name]
        spec = TensorSpec(name, shape, reference.spec.format, reference.spec.layout)
        plans.append(dflash.DrafterTensor(spec, converter[name].sources, source_shapes))
        checks.append(dflash.DrafterTensor(spec, reference.sources, source_shapes))
        return reference.sources

    for role, values in (
        ("attention/query_key_value", (1, 2, 3)),
        ("attention/output", (-4,)),
        ("mlp/gate_up", (-5, 6)),
    ):
        name = f"dflash/layers/0/{role}"
        shape = (len(values) * 128, 64)
        for key, value in zip(add(name, shape, ((128, 64),) * len(values)), values, strict=True):
            tensors[key] = torch.full((128, 64), value, dtype=torch.bfloat16)
        rows = np.array(values, dtype=np.float32).repeat(128)
        expected[name] = nvfp4_oracle(np.broadcast_to(rows[:, None], shape))[0]
    for role, src_shape, dst_shape, start in (
        ("layers/0/attention_conv/base_kernel", (2, 2, 16), (16, 2, 2), -64),
        ("selector/predecessor_codebook", (8, 4), (4, 8), -32),
        ("selector/successor_codebook", (8, 4), (4, 8), 32),
    ):
        name = f"dflash/{role}"
        (source,) = add(name, dst_shape, (src_shape,))
        tensor = torch.arange(start, start + np.prod(src_shape), dtype=torch.bfloat16)
        tensor = tensor.reshape(src_shape)
        tensors[source] = tensor
        expected[name] = tensor.view(torch.uint8).numpy().tobytes()
    monkeypatch.setattr(dflash, "inventory", lambda: tuple(plans))
    monkeypatch.setattr(dflash_validation, "contract", lambda: tuple(checks))
    save_file(tensors, checkpoint / "model.safetensors")
    return base, output, checkpoint, base_entries, identity, tensors, expected


def test_append_copies_base_and_fuses_companion(small_append):
    base, output, checkpoint, base_entries, identity, _, expected = small_append
    original = base.read_bytes()
    dflash.append(base, checkpoint, output)
    assert base.read_bytes() == original
    expected = {**{spec.name: payload for spec, payload in base_entries}, **expected}
    with Artifact.open(output) as artifact:
        assert artifact.identity == identity
        assert [obj.name for obj in artifact.objects] == list(expected)
        for name, payload in expected.items():
            with artifact.payload(name) as actual:
                assert actual == payload
    with pytest.raises(FileExistsError):
        dflash.append(base, checkpoint, base)
    with pytest.raises(FileExistsError):
        dflash.append(base, checkpoint, output)


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ("identity", "base must be"),
        ("partial_base", "contains DFlash2"),
        ("missing", "source inventory"),
        ("shape", "expected BF16"),
        ("dtype", "expected BF16"),
    ],
)
def test_append_rejects_wrong_base_or_incomplete_drafter(small_append, tmp_path, bad, message):
    base, output, checkpoint, base_entries, identity, tensors, _ = small_append
    if bad in {"identity", "partial_base"}:
        base = tmp_path / "wrong.ninfer"
        if bad == "identity":
            identity = ArtifactIdentity(identity.model_id, "other-weights")
        else:
            extra = TensorSpec("dflash/context_norm", (1,), "BF16", "contiguous-le-v1")
            base_entries.append((extra, b"\0\0"))
        write_artifact(base, identity, base_entries)
    else:
        name = next(iter(tensors))
        if bad == "missing":
            tensors.pop(name)
        elif bad == "shape":
            tensors[name] = tensors[name][:-1]
        else:
            tensors[name] = tensors[name].float()
        save_file(tensors, checkpoint / "model.safetensors")
    with pytest.raises(ValueError, match=message):
        dflash.append(base, checkpoint, output)
    assert not output.exists()
    assert not (output.parent / "bundle.ninfer.conversion.json").exists()


@pytest.mark.parametrize("occupied", ["base", "hardlink", "symlink", "dangling_symlink"])
def test_receipt_collision_leaves_base_and_destination_untouched(small_append, occupied):
    base, output, checkpoint, *_ = small_append
    receipt = output.parent / "bundle.ninfer.conversion.json"
    original = base.read_bytes()
    if occupied == "base":
        base = base.rename(receipt)
    elif occupied == "hardlink":
        receipt.hardlink_to(base)
    else:
        receipt.symlink_to(base if occupied == "symlink" else output.parent / "missing")
    before = receipt.lstat()
    with pytest.raises(FileExistsError, match=r"conversion\.json"):
        dflash.append(base, checkpoint, output)
    assert not output.exists()
    assert base.read_bytes() == original
    after = receipt.lstat()
    assert (after.st_ino, after.st_mode, after.st_mtime_ns) == (
        before.st_ino,
        before.st_mode,
        before.st_mtime_ns,
    )


def test_receipt_staging_failure_prevents_bundle_publication(small_append, monkeypatch):
    base, output, checkpoint, *_ = small_append

    def no_space(_fd):
        raise OSError("no space for receipt")

    monkeypatch.setattr(dflash.os, "fsync", no_space)
    with pytest.raises(OSError, match="no space for receipt"):
        dflash.append(base, checkpoint, output)
    assert not output.exists()
    assert sorted(path.name for path in output.parent.iterdir()) == [base.name, checkpoint.name]


def test_receipt_only_recovers_after_bundle_publication(small_append, monkeypatch):
    base, output, checkpoint, *_ = small_append
    receipt = output.parent / "bundle.ninfer.conversion.json"
    original = base.read_bytes()
    append_bundle = dflash.dflash2.append

    def collide_after_publish(*args):
        append_bundle(*args)
        receipt.symlink_to(base)

    with monkeypatch.context() as patch:
        patch.setattr(dflash.dflash2, "append", collide_after_publish)
        with pytest.raises(RuntimeError, match=r"bundle published .*--receipt-only"):
            dflash.append(base, checkpoint, output)
    assert receipt.is_symlink() and base.read_bytes() == original
    receipt.unlink()
    published = output.stat()
    assert dflash.validate(base, checkpoint, output)["validation"] == "pass"
    assert not receipt.exists()
    dflash.validate(base, checkpoint, output, receipt_only=True)
    assert output.stat().st_ino == published.st_ino
    assert output.stat().st_mtime_ns == published.st_mtime_ns
    report = json.loads(receipt.read_text())
    assert report["base"] == str(base)
    assert report["source_tensors"] == 9
    assert report["total_objects"] == 8
    with pytest.raises(FileExistsError, match=r"conversion\.json"):
        dflash.validate(base, checkpoint, output, receipt_only=True)


@pytest.mark.parametrize(
    ("swap", "name"),
    [
        (None, "text/fixture"),
        (
            ("layers.0.self_attn.q_proj.weight", "layers.0.self_attn.o_proj.weight"),
            "dflash/layers/0/attention/query_key_value",
        ),
        (
            ("candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook"),
            "dflash/selector/predecessor_codebook",
        ),
    ],
)
def test_validate_rejects_payload_mismatches(small_append, swap, name):
    base, output, checkpoint, _, _, tensors, _ = small_append
    model = checkpoint / "model.safetensors"
    if swap is not None:
        a, b = swap
        save_file({**tensors, a: tensors[b], b: tensors[a]}, model)
    dflash.append(base, checkpoint, output)
    receipt = output.parent / "bundle.ninfer.conversion.json"
    receipt.unlink()
    if swap is None:
        with Artifact.open(output) as bundle:
            offset = bundle.payload_offset + bundle.find(name).offset
        with output.open("r+b") as handle:
            handle.seek(offset)
            handle.write(b"\0")
    else:
        save_file(tensors, model)

    with pytest.raises(dflash_validation.ValidationError, match=f"{name}: payload differs"):
        dflash.validate(base, checkpoint, output, receipt_only=True)
    assert not receipt.exists()
