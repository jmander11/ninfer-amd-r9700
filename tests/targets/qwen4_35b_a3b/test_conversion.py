"""CPU word-level and fixture tests for the Qwen4 BF16-to-RTN artifact."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from tools.artifact.container import (
    Artifact,
    ArtifactIdentity,
    ArtifactWriter,
    ResourceSpec,
    TensorSpec,
)
from tools.artifact.layouts import (
    ExpertMatrixWords,
    ExpertRecordWords,
    decode_expert_tiles_record,
    decode_fp8_row_scaled_words,
    encode_expert_tiles_record,
    encode_fp8_row_scaled,
    encoded_size,
)
from tools.convert.common.safetensors import ShardReader
from tools.convert.qwen4_35b_a3b import convert, inventory, rtn, validate
from tools.convert.qwen4_35b_a3b.materialize import (
    attention_input_rows,
    encode_fp8_payload,
    encode_payload,
    fp8_rtn_rows,
    materialize,
    pack_moe_control,
)
from tools.convert.qwen4_35b_a3b.rtn import (
    EncodedExperts,
    matrix_divisors,
    mse_oracle,
    nvfp4_mse_bank,
    reference_divisor,
)
from tools.convert.qwen4_35b_a3b.validate import rtn_oracle, source_row


def _words(scales: torch.Tensor) -> np.ndarray:
    return scales.numpy().view(np.uint32)


def _bank_against_oracle(bank: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    codes, scales, multipliers = nvfp4_mse_bank(bank)
    for expert in range(bank.shape[0]):
        maximum = float(bank[expert].float().abs().max())
        divisor, multiplier_word = reference_divisor(maximum)
        assert int(multipliers[expert : expert + 1].view(torch.int32)) & 0xFFFFFFFF == (
            multiplier_word
        )
        rows = bank[expert].float().numpy()
        want_codes, want_scales = mse_oracle(rows, np.full(rows.shape[0], divisor, np.float32))
        assert np.array_equal(codes[expert].numpy(), want_codes)
        assert np.array_equal(scales[expert].numpy(), want_scales)
    return codes, scales, multipliers


class ConversionTest(unittest.TestCase):
    def test_every_finite_e4m3_word_and_every_midpoint_in_both_signs(self) -> None:
        words = np.arange(127)
        exp, mant = words >> 3, words & 7
        finite = np.ldexp(np.where(exp, 8 + mant, mant).astype(float), np.maximum(exp, 1) - 10)
        mid = ((finite[1:] + finite[:-1]) / 2).astype(np.float32)
        # Probe one BF16 unit on either side of every tie as well as the tie itself.
        mid_bits = mid.view(np.uint32)
        samples = np.concatenate(
            (finite, mid, (mid_bits - 65536).view(np.float32), (mid_bits + 65536).view(np.float32))
        )
        weight = torch.from_numpy(np.stack((samples, -samples))).bfloat16()
        # The last midpoint neighbor does not change the 448 maximum, so this is a unit scale.
        codes, scales = fp8_rtn_rows(weight)
        assert np.array_equal(_words(scales), np.full(2, 0x3F800000, np.uint32))
        even_first = np.r_[words[::2], words[1::2]]
        expected = even_first[np.abs(samples[:, None] - finite[even_first]).argmin(axis=1)]
        np.testing.assert_array_equal(codes.numpy(), np.stack((expected, expected | 0x80)))
        assert codes[1, 0].item() == 0x80
        # Scaling rounds down, so both signs of amax exceed the finite range before clamping.
        extremes = torch.tensor([[9984.0, -9984.0, -0.0]], dtype=torch.bfloat16)
        codes, scales = fp8_rtn_rows(extremes)
        assert float(extremes[0, 0]) / scales.item() > 448
        assert codes.tolist() == [[0x7E, 0xFE, 0x80]]

    def test_fp8_physical_row_padding_and_FP32_multiplier_words(self) -> None:
        original = torch.tensor([[1.25, -0.0, 0.0], [-99.5, 7.0, 5.25]], dtype=torch.bfloat16)
        codes, scales = fp8_rtn_rows(original)
        payload = encode_fp8_row_scaled(codes, scales, original.shape)
        assert len(payload) == 264
        expected_codes, expected_scales = rtn_oracle(original.float().numpy())
        assert payload[:3] == expected_codes[0].tobytes()
        assert payload[128:131] == expected_codes[1].tobytes()
        assert not any(payload[3:128] + payload[131:256])
        assert payload[256:] == expected_scales.astype("<f4").tobytes()
        have, have_scales = decode_fp8_row_scaled_words(payload, original.shape)
        assert torch.equal(have, codes)
        np.testing.assert_array_equal(_words(have_scales), _words(scales))
        assert not (_words(scales) & 0xFFFF).any()

    def test_fp8_round_to_nearest_matches_the_table_oracle_on_ties_and_edges(self) -> None:
        rows = torch.zeros((4, 64), dtype=torch.float32)
        # Row 0: amax 448 gives multiplier 1.0, so values are their own quotients. 1.0625 lies midway
        # between 1.0 (0x38, even) and 1.125; 1.1875 midway between 1.125 and 1.25 (0x3A, even).
        rows[0, :6] = torch.tensor([448.0, 1.0625, 1.1875, -1.0625, 2.0**-10, -(2.0**-11)])
        # Row 1 stays zero: multiplier 0 and every code +0.
        rows[2] = torch.linspace(-3.0e-3, 2.0e-3, 64)
        rows[3, 0] = 1.0e4  # saturating multiplier rounding
        rows[3, 1] = -7.0e3
        weight = rows.bfloat16()
        codes, scales = fp8_rtn_rows(weight)
        want_codes, want_scales = rtn_oracle(weight.float().numpy())
        assert np.array_equal(codes.numpy(), want_codes)
        assert np.array_equal(_words(scales), want_scales.view(np.uint32))
        assert (
            codes[0, 1].item() == 0x38 and codes[0, 2].item() == 0x3A and codes[0, 3].item() == 0xB8
        )
        assert codes[0, 5].item() == 0x80  # a negative value rounding to zero keeps its sign
        assert not codes[1].any() and _words(scales)[1] == 0

    def test_fp8_round_to_nearest_matches_the_oracle_on_random_rows(self) -> None:
        generator = torch.Generator().manual_seed(7)
        magnitudes = torch.logspace(-9, 3, 128).unsqueeze(1)
        weight = (torch.randn((128, 512), generator=generator) * magnitudes).bfloat16()
        codes, scales = fp8_rtn_rows(weight)
        want_codes, want_scales = rtn_oracle(weight.float().numpy())
        assert np.array_equal(codes.numpy(), want_codes)
        assert np.array_equal(_words(scales), want_scales.view(np.uint32))

    def test_nvfp4_mse_matches_the_search_oracle_on_exact_ties(self) -> None:
        # amax 2688 gives divisor 1, so the targets are the values themselves. Multiples of 1/8 sit
        # exactly on E2M1 midpoints for many scale words and give equal errors for several words.
        generator = torch.Generator().manual_seed(11)
        steps = torch.randint(-48, 49, (2, 8, 64), generator=generator).float() / 8
        steps[0, 0, 0] = 2688.0
        steps[1, 0, 0] = -2688.0
        steps[:, 1, :16] = 0.0  # an all-zero group
        steps[:, 2, :16] = -0.0  # an all-negative-zero group stores positive codes
        steps[:, 3, 16:32] = 1.0  # an equal-error tie between words; the smallest word wins
        steps[:, 4, 32] = -0.0  # a negative zero in a nonzero group keeps its sign bit
        codes, scales, multipliers = _bank_against_oracle(steps.bfloat16())
        assert not codes[:, 1:3, :16].any() and not scales[:, 1:3, 0].any()
        assert codes[0, 4, 32].item() == 8
        # 1.0 is exact at magnitude 4 with scale 0.25 (word 0x28) and at every larger exact scale.
        assert scales[0, 3, 1].item() == 0x28 and (codes[0, 3, 16:32] == 6).all()
        assert int(multipliers[0:1].view(torch.int32)) == 0x3F800000

    def test_nvfp4_mse_matches_the_search_oracle_on_random_banks(self) -> None:
        generator = torch.Generator().manual_seed(5)
        magnitudes = torch.tensor([1e-3, 3e-2, 0.7, 40.0]).reshape(4, 1, 1)
        bank = torch.randn((4, 16, 128), generator=generator) * magnitudes
        bank[2] = torch.randn((16, 128), generator=generator).pow(3)  # heavy tails
        bank[3, 5] = 0.0
        _bank_against_oracle(bank.bfloat16())

    def test_nvfp4_mse_group_chunks_preserve_words(self) -> None:
        generator = torch.Generator().manual_seed(13)
        bank = (
            torch.randn((3, 4, 48), generator=generator)
            * torch.tensor([0.1, 5.0, 1e-4])[:, None, None]
        ).bfloat16()
        whole = nvfp4_mse_bank(bank)
        # Each matrix has 12 groups; a chunk of 5 leaves a partial last chunk.
        chunked = nvfp4_mse_bank(bank, chunk_groups=5)
        for have, want in zip(chunked, whole, strict=True):
            assert torch.equal(have, want)
        _bank_against_oracle(bank)

    def test_nvfp4_mse_zero_matrix_has_unit_multiplier(self) -> None:
        codes, scales, multipliers = nvfp4_mse_bank(torch.zeros((1, 4, 32), dtype=torch.bfloat16))
        assert not codes.any() and not scales.any() and multipliers.item() == 1.0

    def test_matrix_divisors_match_the_independent_derivation(self) -> None:
        generator = np.random.default_rng(9)
        maxima = np.concatenate(
            [np.exp(generator.uniform(-30, 30, 4000)), [0.0, 1.0, 2688.0, 3.0e38]]
        ).astype(np.float32)
        divisors, multipliers = matrix_divisors(torch.from_numpy(maxima))
        for index, maximum in enumerate(maxima.tolist()):
            divisor, multiplier_word = reference_divisor(maximum)
            assert divisors[index].item() == float(divisor)
            assert int(multipliers[index : index + 1].view(torch.int32)) & 0xFFFFFFFF == (
                multiplier_word
            )

    def test_encoded_experts_split_gate_and_up_and_share_their_multiplier(self) -> None:
        gate_up = torch.arange(2 * 1024 * 4, dtype=torch.uint8).reshape(2, 1024, 4)
        down = torch.zeros((2, 2048, 1), dtype=torch.uint8)
        multipliers = torch.tensor([0.25, 0.5])
        experts = EncodedExperts(gate_up, gate_up, multipliers, down, down, multipliers * 2)
        words = experts.words(1)
        assert torch.equal(words.gate.codes, gate_up[1, :512])
        assert torch.equal(words.up.scales, gate_up[1, 512:])
        assert experts.scale_words(1) == (0x3F000000, 0x3F000000, 0x3F800000)

    def test_attention_input_rows_de_interleave_query_and_gate(self) -> None:
        rows = attention_input_rows()
        assert rows.tolist() == [source_row(row) for row in range(9216)]
        assert sorted(rows.tolist()) == list(range(9216))
        assert rows[255].item() == 255 and rows[256].item() == 512  # query head 1 starts at 512
        assert rows[4096].item() == 8192  # key
        assert rows[4608].item() == 256  # gate head 0
        assert rows[8704].item() == 8704  # value

    def test_fused_projection_sources_are_checked_before_conversion_and_validation(self) -> None:
        # Keep the actual row geometry but shrink the input width.
        with patch.object(inventory, "HIDDEN", 4):
            plans = inventory.build_inventory(dict.fromkeys(inventory.FRONTEND_RESOURCES, 1))
        by_name = {plan.spec.name: plan for plan in plans}
        cases = (
            ("3/attention/query_key_gate_value", (8192, 512, 512), (8193, 512, 512)),
            ("0/gdn/query_key_value_z", (8192, 4096), (8193, 4095)),
            ("0/gdn/a_b_projection", (32, 32), (33, 31)),
        )
        for projection, row_counts, bad_counts in cases:
            with self.subTest(projection=projection), tempfile.TemporaryDirectory() as temporary:
                plan = by_name["text/layers/" + projection]
                model = Path(temporary)
                checkpoint = model / "fixture.safetensors"
                (model / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": dict.fromkeys(plan.sources, checkpoint.name)})
                )

                tensors = {
                    name: torch.zeros((rows, 4), dtype=torch.bfloat16)
                    for name, rows in zip(plan.sources, row_counts, strict=True)
                }
                save_file(tensors, checkpoint)
                is_fp8 = plan.transform in inventory.FP8_TRANSFORMS
                with ShardReader(model) as reader:
                    if is_fp8:
                        payload = encode_fp8_payload(plan, reader)
                    else:
                        payload = encode_payload(plan.spec, materialize(plan, reader))
                artifact = model / "fixture.ninfer"
                identity = ArtifactIdentity(inventory.MODEL_ID, inventory.WEIGHTS_ID)
                with ArtifactWriter(artifact, identity, [plan.spec]) as writer:
                    writer.write(plan.spec.name, payload)

                # Isolate the dense projection on the real validate-only path.
                with (
                    patch.object(validate, "build_inventory", return_value=(plan,)),
                    patch.multiple(validate, LAYERS=0, ROUTED_TRANSFORMS=()),
                    patch.object(rtn, "LAYERS", 0),
                    patch.object(validate, "_check_routed_rtn"),
                    patch.object(convert, "validate_config"),
                    patch.object(convert, "frontend_bytes", return_value={}),
                    patch.object(convert, "_log"),
                ):
                    convert.validate_only(model, artifact)
                    # The old fusion produced these same all-zero words despite a shifted
                    # partition (and a dropped V row for QSA), or a non-BF16 source.
                    for counts, dtype in (
                        (bad_counts, torch.bfloat16),
                        (row_counts, torch.float32),
                    ):
                        tensors = {
                            name: torch.zeros((rows, 4), dtype=dtype if i == 0 else torch.bfloat16)
                            for i, (name, rows) in enumerate(zip(plan.sources, counts, strict=True))
                        }
                        save_file(tensors, checkpoint)
                        with (
                            ShardReader(model) as reader,
                            self.assertRaisesRegex(ValueError, "expected.*got"),
                        ):
                            if is_fp8:
                                encode_fp8_payload(plan, reader)
                            else:
                                materialize(plan, reader)
                        with self.assertRaisesRegex(validate.ValidationError, "expected BF16.*got"):
                            convert.validate_only(model, artifact)

    def test_tokenizer_requires_exact_integer_domain(self) -> None:
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.multiple(
                convert, TOKEN_DOMAIN=3, FRONTEND_RESOURCES={"tokenizer.json": "tokenizer.json"}
            ),
        ):
            model = Path(temporary)
            for token_id in (1, -1, 1.0, True):
                with self.subTest(token_id=token_id):
                    data = {
                        "model": {"vocab": {"a": 0, "c": 2}},
                        "added_tokens": [{"id": token_id}],
                    }
                    (model / "tokenizer.json").write_text(json.dumps(data))
                    if type(token_id) is int and token_id == 1:
                        assert convert.frontend_bytes(model)["tokenizer.json"] > 0
                    else:
                        with self.assertRaisesRegex(ValueError, "token domain"):
                            convert.frontend_bytes(model)

    def test_moe_control_packs_router_shared_gate_and_zero_rows(self) -> None:
        router = torch.arange(256 * 4, dtype=torch.float32).reshape(256, 4).bfloat16()
        shared = torch.full((1, 4), -2.0).bfloat16()
        packed = pack_moe_control(router, shared)
        assert packed.shape == (288, 4)
        assert torch.equal(packed[:256], router) and torch.equal(packed[256], shared[0])
        assert not packed[257:].view(torch.int16).any()

    def test_inventory_matches_the_contract_summary(self) -> None:
        sizes = dict.fromkeys(inventory.FRONTEND_RESOURCES, 1)
        plans = inventory.build_inventory(sizes)
        names = [plan.spec.name for plan in plans]
        assert len(plans) == 792 and len(set(names)) == 792
        specs = {plan.spec.name: plan.spec for plan in plans}
        assert specs["text/layers/3/attention/query_key_gate_value"].shape == (9216, 2048)
        assert specs["text/layers/0/gdn/query_key_value_z"].shape == (12288, 2048)
        assert specs["text/layers/39/moe/shared_down"].shape == (2048, 512)
        assert specs["text/routed_experts/records"].shape == (10240, 2048, 512)
        assert specs["text/routed_experts/matrix_scales"].shape == (40, 256, 3)
        assert names.index("text/layers/1/ple/key_projection") < names.index(
            "text/layers/1/mixer_hyper_connection/norm"
        )
        assert "text/final_hyper_connection/write" not in specs
        assert (
            sum(
                spec.format == inventory.FP8
                for spec in specs.values()
                if isinstance(spec, TensorSpec)
            )
            == 363
        )
        assert all(
            spec.layout == "row-scaled-k128-v1"
            for spec in specs.values()
            if isinstance(spec, TensorSpec) and spec.format == inventory.FP8
        )
        records = specs[inventory.ROUTED_RECORDS]
        assert encoded_size(records.layout, records.format, records.shape) == 18_119_393_280

    def test_record_gate_up_16_plus_16_chunks_have_exact_bytes(self) -> None:
        hidden, intermediate = 256, 128  # two gate|up K chunks per row tile
        rng = np.random.default_rng(3)

        def random_matrix(n, k):
            return ExpertMatrixWords(
                torch.from_numpy(rng.integers(0, 16, (n, k), dtype=np.uint8)),
                torch.from_numpy(rng.integers(0, 127, (n, k // 16), dtype=np.uint8)),
            )

        words = ExpertRecordWords(
            random_matrix(intermediate, hidden),
            random_matrix(intermediate, hidden),
            random_matrix(hidden, intermediate),
        )
        record = encode_expert_tiles_record(words, inventory.E2M1, hidden, intermediate)
        # Build expected bytes by iterating source rows/columns (no encoder reshape or permute).
        expected = np.zeros((24, 2304), np.uint8)  # 8*2 gate/up, 8*1 down
        for role, matrix in enumerate((words.gate, words.up, words.down)):
            codes, scales = matrix.codes.numpy(), matrix.scales.numpy()
            for r, row in enumerate(codes):
                for c in range(0, len(row), 2):
                    n_tile, n_local = divmod(r, 32 if role == 2 else 16)
                    k_tile, k_local = divmod(c, 128)
                    chunk = 16 + n_tile if role == 2 else 2 * n_tile + k_tile
                    rho = n_local + (16 if role == 1 else 0)
                    quarter, i = divmod(k_local, 32)
                    lane = 4 * (rho % 8) + quarter
                    k = rho // 8
                    expected[chunk, 256 + 16 * (32 * (i // 8) + lane) + 4 * k + i % 8 // 2] = int(
                        row[c]
                    ) + 16 * int(row[c + 1])
                    if i % 16 == 0:
                        expected[chunk, 8 * lane + 2 * k + i // 16] = scales[r, c // 16]
        np.testing.assert_array_equal(record.numpy().reshape(expected.shape), expected)
        decoded = decode_expert_tiles_record(
            expected.tobytes(), inventory.E2M1, hidden, intermediate
        )
        for matrix in inventory.MATRICES:
            got, want = getattr(decoded, matrix), getattr(words, matrix)
            assert torch.equal(got.codes, want.codes) and torch.equal(got.scales, want.scales)
        expected[16, 0] = 0x80
        with self.assertRaisesRegex(ValueError, "nonnegative finite"):
            decode_expert_tiles_record(expected.tobytes(), inventory.E2M1, hidden, intermediate)

    def test_conversion_and_validate_only_receipts(self) -> None:
        family = inventory.Family
        tx = inventory.Transform
        plan = inventory.ObjectPlan
        tensors_plan = (
            plan(
                TensorSpec("text/token_embedding", (2, 128), "BF16", "contiguous-le-v1"),
                family.VOCABULARY,
                tx.ROWS,
                ("embed",),
            ),
            plan(
                TensorSpec("text/output_head", (2, 128), inventory.FP8, "row-scaled-k128-v1"),
                family.VOCABULARY,
                tx.FP8_ROWS,
                ("head",),
            ),
            plan(
                TensorSpec(
                    inventory.ROUTED_RECORDS, (1, 128, 128), inventory.E2M1, "moe-expert-tiles-v1"
                ),
                family.ROUTED_EXPERTS,
                tx.ROUTED_RECORDS,
                (),
            ),
            plan(
                TensorSpec(inventory.MATRIX_SCALES, (1, 1, 3), "FP32", "contiguous-le-v1"),
                family.ROUTED_EXPERT_TABLES,
                tx.ROUTED_SCALES,
                (),
            ),
        )
        tokenizer = b'{"model":{"vocab":{"a":0}}}'

        def fixture_inventory(sizes):
            resource = ResourceSpec(
                "frontend/tokenizer.json", "raw-bytes-v1", sizes["tokenizer.json"]
            )
            return (
                plan(resource, family.FRONTEND, tx.RESOURCE, ("tokenizer.json",)),
                *tensors_plan,
            )

        with tempfile.TemporaryDirectory() as temporary, ExitStack() as patches:
            model = Path(temporary)
            gate_up, down = rtn.expert_tensor_names(0)
            generator = torch.Generator().manual_seed(42)
            tensors = {
                name: torch.randn(shape, generator=generator).bfloat16()
                for name, shape in (
                    (gate_up, (1, 256, 128)),
                    (down, (1, 128, 128)),
                    ("head", (2, 128)),
                    ("embed", (2, 128)),
                )
            }
            save_file(tensors, model / "fixture.safetensors")
            index = json.dumps(
                {"weight_map": dict.fromkeys(tensors, "fixture.safetensors")}
            ).encode()
            (model / "model.safetensors.index.json").write_bytes(index)
            (model / "tokenizer.json").write_bytes(tokenizer)
            (model / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4_moe",
                        "text_config": {
                            **convert._TEXT_CONFIG,
                            "layer_types": ["linear_attention"],
                        },
                    }
                )
            )
            for module in (convert, validate, rtn):
                patches.enter_context(
                    patch.multiple(module, LAYERS=1, EXPERTS=1, HIDDEN=128, INTERMEDIATE=128)
                )
            for module in (convert, validate):
                patches.enter_context(patch.object(module, "build_inventory", fixture_inventory))
            patches.enter_context(
                patch.multiple(
                    convert, TOKEN_DOMAIN=1, FRONTEND_RESOURCES={"tokenizer.json": "tokenizer.json"}
                )
            )
            patches.enter_context(patch.object(convert, "_log"))

            artifact = model / "fixture.ninfer"
            receipt = json.loads(convert.convert(model, artifact).read_text())
            check = json.loads(convert.validate_only(model, artifact).read_text())
            assert receipt["identity"] == {
                "model_id": inventory.MODEL_ID,
                "weights_id": inventory.WEIGHTS_ID,
            }
            assert receipt["quantization"] == check["quantization"] == "rtn"
            assert receipt["recipe_id"] == "qwen4_35b_a3b_nvfp4_fp8-r9700-rtn-v1"
            assert (
                receipt["source"]["safetensors_index_sha256"] == hashlib.sha256(index).hexdigest()
            )
            assert receipt["artifact"]["bytes"] == artifact.stat().st_size
            assert receipt["inventory"]["objects"] == 5
            assert receipt["inventory"]["tensors"] == 4 and receipt["inventory"]["resources"] == 1
            for result in (receipt["validation"], check["validation"]):
                assert result["passed"] and result["objects_checked"] == 5
                assert result["round_to_nearest_rows_checked"] == 2
                assert (
                    result["routed_experts_checked"] == 1
                    and result["routed_oracle_rows_checked"] == 3
                )
            with self.assertRaises(FileExistsError):
                convert.convert(model, artifact)
            with Artifact(artifact) as opened:
                offset = opened.payload_offset + opened.find(inventory.MATRIX_SCALES).offset
            with artifact.open("r+b") as stream:
                stream.seek(offset)
                stream.write(b"\x00\x00\x00\x00")
            with self.assertRaisesRegex(validate.ValidationError, "matrix scales differ"):
                convert.validate_only(model, artifact)
