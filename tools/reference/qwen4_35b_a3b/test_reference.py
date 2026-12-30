"""Pure CPU checks for the teacher/drafter evidence math and layout; no model load."""

import numpy as np
import pytest
import torch

from .compare import (
    compact_distribution,
    dense_distribution,
    exact_distribution,
    expand_bf16,
    paired_nll,
    sequence_report,
    summarize_exact,
)
from .dflash2 import causal_window, selector_walk
from .hf_forward import chunked_qsa_layer, hf, score_rows
from .make_kl_panel import kl_positions
from .panel import DOMAIN, checkpoint_positions, ordered_qsa_ids
from .route_profile import cold_share, read_counts


def test_represented_nvfp4_kv_midpoints_and_group_boundary():
    from .represented import nvfp4_kv

    # amax=6 fixes the stored scale at one: exact E2M1 ties go to even indices.
    group = torch.tensor(
        [0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 6, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5],
        dtype=torch.bfloat16,
    )
    want = torch.tensor([0, 0, 1, 1, 2, 2, 4, 4, 6, 0, -1, -1, -2, -2, -4, -4], dtype=group.dtype)
    x = torch.cat([group, group / 2, torch.zeros_like(group)])
    assert torch.equal(nvfp4_kv(x), torch.cat([want, want / 2, torch.zeros_like(group)]))


def test_teacher_row_alignment_and_cutoff_ties():
    logits = torch.tensor([[0.0, 9.0, 9.0, 9.0], [3.0, 10.0, 1.0, 2.0], [0.0, 1.0, 3.0, 2.0]])
    result = score_rows(logits, torch.tensor([2, 3]), 2)
    np.testing.assert_array_equal(result["topk_ids"], [[1, 2], [1, 0], [2, 3]])
    np.testing.assert_array_equal(result["topk_logits"], [[9, 9], [10, 3], [3, 2]])
    lse = np.log(np.exp(logits.numpy().astype(np.float64)).sum(-1))
    np.testing.assert_allclose(result["logsumexp"], lse, atol=1e-6, rtol=0)
    np.testing.assert_allclose(result["nll"], lse[:2] - [9, 2], atol=1e-6, rtol=0)


def test_compact_kl_uses_common_singletons_and_one_other_bucket():
    report = compact_distribution(
        np.array([[2, 1], [1, 0]]),
        np.log([[0.5, 0.3], [0.45, 0.3]]),
        np.array([[0, 2], [1, 0]]),
        np.log([[0.4, 0.25], [0.45, 0.3]]),
    )
    # Row 0 only shares token 2: p=(.5,.5), q=(.25,.75). Row 1 is identical.
    assert report["bucket_kl_mean"] == pytest.approx(0.25 * np.log(4 / 3))
    assert report["top1_mismatch_rows"] == [0]
    assert report["ref_top1_logprob_max_abs_err"] == pytest.approx(np.log(2))


def test_parity_dtype_and_domain_alignment():
    np.testing.assert_array_equal(expand_bf16(np.array([0x3F80, 0xBF00], dtype="<u2")), [1, -0.5])
    logprobs = np.full((1, 248320), -80, dtype="<f2")
    logprobs[0, [1, 2, DOMAIN]] = [0, -1, 5]  # Padding must not participate in top-1 or LSE.
    lse = np.log1p(np.exp(-1))
    metrics, nll = dense_distribution(
        logprobs, [1, 2], np.array([[1, 2]]), np.array([[0, -1]]) - lse
    )
    assert metrics["top1_agree"] == 1.0
    assert metrics["bucket_kl_mean"] == pytest.approx(0.0, abs=1e-14)
    np.testing.assert_allclose(nll, [1 + lse])
    assert paired_nll(nll, nll + 0.5)["mean_delta_nll"] == pytest.approx(0.5)


def test_full_kl_sees_tail_reordering_missed_by_buckets(tmp_path):
    ref, cand = tmp_path / "ref.npz", tmp_path / "cand.npz"
    pos = np.array([0, 3], dtype="<i4")
    # Logits are exactly representable in both BF16 and FP16.
    r = np.full((2, DOMAIN), -80, dtype="<f4")
    r[:, :3] = [0, -1, -3]
    c = r.copy()
    c[1, [1, 2]] = [-3, -1]
    np.savez_compressed(ref, positions=pos, logits=(r.view("<u4") >> 16).astype("<u2"))
    np.savez_compressed(cand, positions=pos, logits=c.astype("<f2"))
    positions, kl = exact_distribution(ref, cand, 5)
    expected = 2 * (np.exp(-1) - np.exp(-3)) / (1 + np.exp(-1) + np.exp(-3))
    np.testing.assert_array_equal(positions, pos)
    np.testing.assert_allclose(kl, [0, expected], atol=1e-14, rtol=0)
    padded = np.full((4, 248320), 100, dtype="<f2")
    padded[pos, :DOMAIN] = c
    np.testing.assert_array_equal(exact_distribution(ref, None, 5, padded)[1], kl)
    summary = summarize_exact(positions, kl)
    assert summary["mean"] == pytest.approx(expected / 2)
    assert summary["p95"] == pytest.approx(expected * 0.95)
    assert summary["worst_row"] == 3
    top1 = np.zeros((2, 1), dtype=np.int32)
    lp = np.full((2, 1), -np.log(1 + np.exp(-1) + np.exp(-3)))
    buckets = compact_distribution(top1, lp, top1, lp, exclude=[0])
    assert buckets["bucket_kl_rows"] == 1 and buckets["bucket_kl_mean"] == 0


def test_kl_sampling_covers_scored_rows_without_final_row():
    np.testing.assert_array_equal(kl_positions(4096, 512), [0, *range(7, 4095, 8)])
    for length in (500, 512):
        pos = kl_positions(length, 256)
        assert len(np.unique(pos)) == 256 and pos[-1] < length - 1


def test_long_score_and_needle_comparisons_require_frozen_tokens(tmp_path):
    ref, cand = tmp_path / "ref", tmp_path / "cand"
    ref.mkdir()
    cand.mkdir()
    tokens = np.array([9, 17, 2], dtype="<i4")
    np.save(ref / "tokens.npy", tokens)
    tokens.tofile(cand / "tokens.i32")
    np.save(ref / "nll.npy", np.array([1.0, 2.0], dtype="<f4"))
    np.save(cand / "nll.npy", np.array([1.0, 3.0], dtype="<f4"))
    assert sequence_report(ref, cand, {"mode": "nll"}, parity=True)["nll"]["mean_delta_nll"] == 0.5
    np.save(ref / "greedy_answer_ids.npy", np.array([3], dtype="<i4"))
    np.save(cand / "greedy_answer_ids.npy", np.array([1], dtype="<i4"))
    spec = {"mode": "needle", "expected_ids": [1]}
    report = sequence_report(ref, cand, spec, parity=True)
    assert report["candidate_matches_expected"] and not report["candidate_matches_reference"]
    tokens[::-1].tofile(cand / "tokens.i32")
    with pytest.raises(ValueError, match="tokens differ"):
        sequence_report(ref, cand, spec, parity=True)


def test_chunked_qsa_retains_index_and_kv_history():
    torch.manual_seed(311)
    config = hf.Qwen4MoeTextConfig(
        vocab_size=128,
        hidden_size=32,
        head_dim=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        indexer_head_dim=16,
        indexer_budget=8,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        num_experts=4,
        num_experts_per_tok=2,
    )
    config._attn_implementation = "eager"
    layer = hf.Qwen4MoeTextModel(config).eval().layers[0]
    x = torch.randn(1, 23, config.hc_count * config.hidden_size)
    rope = hf.Qwen4MoeTextRotaryEmbedding(config)(x, torch.arange(23).expand(3, 1, -1))
    mask = hf.create_compression_mask(config=config, inputs_embeds=x, attention_mask=None)
    with torch.inference_mode():
        whole = layer(x, position_embeddings=rope, attention_mask=mask, cache=None)
        tiled = chunked_qsa_layer(layer, x, rope, config, chunk=8)
    torch.testing.assert_close(tiled, whole, atol=1e-6, rtol=1e-5)


def test_residual_and_qsa_checkpoint_layout():
    np.testing.assert_array_equal(checkpoint_positions(130), [*range(8), 64, 128, 129])
    ids = np.array([[-1, 5, 0, -1, 2], [4, 3, 1, 0, 2]], dtype="<i4")
    np.testing.assert_array_equal(ordered_qsa_ids(ids), [[0, 2, 5, -1, -1], [0, 1, 2, 3, 4]])


def test_causal_window_is_per_query_at_absolute_positions():
    visible = causal_window(
        torch.tensor([4095, 4096, 4097]),
        torch.tensor([2047, 2048, 2049, 2050, 4095, 4096, 4097]),
        2048,
    )
    np.testing.assert_array_equal(
        visible.numpy(),
        [
            [0, 1, 1, 1, 1, 0, 0],
            [0, 0, 1, 1, 1, 1, 0],
            [0, 0, 0, 1, 1, 1, 1],
        ],
    )


def test_selector_uses_previous_proposal_and_breaks_ties_by_id():
    ids = torch.tensor([[2, 1], [3, 2]])
    values = torch.tensor([[0.5, 0.5], [0.0, 1.0]])
    pred = torch.tensor([[0.0], [-1.0], [1.0], [1.0]])
    succ = torch.tensor([[0.0], [1.0], [2.0], [-1.0]])
    proposal = selector_walk(ids, values, torch.ones(2, 1), pred, succ, 0)
    np.testing.assert_array_equal(proposal["draft_ids"], [1, 3])
    np.testing.assert_array_equal(proposal["selector_scores"], [[0.5, 0.5], [1, -1]])


def test_route_profile_counts_and_fraction(tmp_path):
    path = tmp_path / "counts.npy"
    counts = np.zeros((40, 256), dtype="<i8")
    counts[:, :8] = 1
    np.save(path, counts)
    raw = read_counts(path)
    assert cold_share(raw, np.argsort(raw.reshape(-1), kind="stable"), 0.9) == 0
    counts[0, 0] += 1
    np.save(path, counts)
    with pytest.raises(ValueError, match="selection total"):
        read_counts(path)
