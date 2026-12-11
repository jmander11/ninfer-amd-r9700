#pragma once

#include "core/linear_attention_state.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/ple.h"
#include "targets/qwen4/impl/runtime/qsa_state.h"

namespace ninfer::targets::qwen4 {

struct StateLayout {
    LinearAttentionStatePoolLayout gdn;
    TensorRegion ple_history, tail_logits;
    std::size_t bytes;
};

[[nodiscard]] StateLayout plan_state(int lanes, int ple_slots = 1);
[[nodiscard]] std::size_t qsa_pool_bytes(int context, KvCacheFormat codec, int lanes,
                                         std::uint32_t pages);

inline constexpr int kScoreLogitColumns = 32;

struct ForwardLayout {
    LayoutRegion embedding_image, scratch, append_lane, append_result;
    TensorRegion residual, input, output, write_scale, logits, score_targets, score_logprobs,
        score_top_id, score_top_logprob, score_enabled, ple_rows, qsa_slots, qsa_positions,
        represented_k, state_slots;
    std::size_t bytes;
};

[[nodiscard]] ForwardLayout plan_forward(int max_chunk, ops::MoeActivationProfile profile,
                                          int qsa_context, ops::QsaSelectBudget budget, int lanes,
                                          int verify_width = 1);
[[nodiscard]] int qsa_prefill_envelope(int visible, int context, ops::QsaSelectBudget budget);

// Shared by the arena dry run and by enqueue. Only one phase's scratch is live at a time;
// the remainder at the end of a phase belongs to that Op (HC, recurrence, PLE or MoE).
struct PleScratch {
    Tensor embedding, key, value;
};

template <class Arena>
PleScratch allocate_ple(Arena& arena, int t) {
    return {arena.alloc(DType::BF16, {kHidden, t}),
            arena.alloc(DType::FP32, {kPleKeyRows, t}),
            arena.alloc(DType::FP32, {kPleValueRows, t})};
}

struct GdnScratch {
    Tensor z, q, k, v, gates, decay, beta, core, normed;
};

template <class Arena>
GdnScratch allocate_gdn(Arena& arena, int t) {
    return {arena.alloc(DType::BF16, {kGdnValueDim, t}),
            arena.alloc(DType::BF16, {kGdnKeyDim, t}),
            arena.alloc(DType::BF16, {kGdnKeyDim, t}),
            arena.alloc(DType::BF16, {kGdnValueDim, t}),
            arena.alloc(DType::FP32, {kGdnGateRows, t}),
            arena.alloc(DType::FP32, {kGdnValueHeads, t}),
            arena.alloc(DType::FP32, {kGdnValueHeads, t}),
            arena.alloc(DType::BF16, {kGdnHeadDim, kGdnValueHeads, t}),
            arena.alloc(DType::BF16, {kGdnHeadDim, kGdnValueHeads, t})};
}

struct QsaScratch {
    Tensor q, k, gate, v, index_q, index_k, attention, selected_ids, selected_count;
};

template <class Arena>
QsaScratch allocate_qsa(Arena& arena, int t, ops::QsaSelectBudget budget) {
    return {arena.alloc(DType::BF16, {kQsaQueryDim, t}),
            arena.alloc(DType::BF16, {kQsaKvDim, t}),
            arena.alloc(DType::BF16, {kQsaQueryDim, t}),
            arena.alloc(DType::BF16, {kQsaKvDim, t}),
            arena.alloc(DType::BF16, {kQsaIndexQueryDim, t}),
            arena.alloc(DType::BF16, {kQsaIndexHeadDim, t}),
            arena.alloc(DType::BF16, {kQsaQueryDim, t}),
            arena.alloc(DType::I32, {ops::qsa_selected_capacity(budget), t}),
            arena.alloc(DType::I32, {t})};
}

struct MoeScratch {
    Tensor control, expert_ids, route_weights, shared_scale;
};

template <class Arena>
MoeScratch allocate_moe(Arena& arena, int t) {
    return {arena.alloc(DType::FP32, {kMoeControlRows, t}),
            arena.alloc(DType::I32, {kMoe.top_k, t}),
            arena.alloc(DType::FP32, {kMoe.top_k, t}),
            arena.alloc(DType::FP32, {t})};
}

} // namespace ninfer::targets::qwen4
