#include "targets/qwen4/impl/runtime/layouts.h"

#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/a8_projection.h"
#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/moe_experts.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::targets::qwen4 {
namespace {

// Bound wasted index scoring to at most 1023 tokens while keeping the startup scan
// over exact dispatch geometries small. Undersubscribed prefixes need no scratch.
constexpr int kQsaPrefillEnvelopeStep = 1024;

std::size_t qsa_scratch_capacity(int max_width, int context, ops::QsaSelectBudget budget) {
    const int selected = ops::qsa_selected_capacity(budget);
    // Past the selected-slot cap, additional context only changes index scratch.
    std::size_t peak = 0;
    for (int width = 1; width <= std::min(max_width, context); ++width) {
        peak =
            std::max(peak, ops::qsa_selected_attention_workspace_bytes(width, 1, context, budget));
    }
    for (int visible = 1; visible <= context;) {
        const int envelope = qsa_prefill_envelope(visible, context, budget);
        // Neither selection slabs nor attention splits need peak at the widest panel.
        // Attention scratch depends only on the maximum number of selected slots.
        for (int width = 1; width <= std::min(max_width, envelope); ++width) {
            if (envelope < std::min(context, selected)) {
                peak = std::max(
                    peak, ops::qsa_selected_attention_workspace_bytes(width, 1, envelope, budget));
            }
            if (envelope > selected) {
                peak = std::max(peak,
                                ops::qsa_index_select_workspace_bytes(width, 1, envelope, budget));
            }
        }
        visible = envelope + 1;
    }
    return peak;
}

} // namespace

int qsa_prefill_envelope(int visible, int context, ops::QsaSelectBudget budget) {
    const int selected = ops::qsa_selected_capacity(budget);
    if (visible <= selected) {
        // Group short attention envelopes without activating index scoring.
        constexpr int step = kPagedKVPageSize;
        return std::min({context, selected, (visible + step - 1) / step * step});
    }
    return std::min(context, (visible + kQsaPrefillEnvelopeStep - 1) / kQsaPrefillEnvelopeStep *
                                 kQsaPrefillEnvelopeStep);
}

StateLayout plan_state(int lanes, int ple_slots, bool mtp) {
    if (lanes < 1 || lanes > kMaxLanes) throw std::invalid_argument("Qwen4: invalid lane count");
    LayoutBuilder l;
    StateLayout out;
    l.record(out.parts);
    out.gdn         = plan_linear_attention_state_pool(l, {.layers         = kGdnLayers,
                                                           .conv_channels  = kGdnConvChannels,
                                                           .conv_width     = kGdnConvKernel - 1,
                                                           .value_heads    = kGdnValueHeads,
                                                           .value_head_dim = kGdnHeadDim,
                                                           .key_head_dim   = kGdnHeadDim,
                                                           .slot_count     = lanes});
    out.ple_history = l.add_tensor(DType::BF16, {ops::kPleHistory, kPleChannels, lanes * ple_slots},
                                   256, "PLE history");
    out.tail_logits = l.add_tensor(DType::BF16, {kVocabRows, lanes}, 256, "retained tail logits");
    if (mtp)
        out.mtp_hidden = l.add_tensor(DType::BF16, {kHidden, ops::kHyperConnectionStreams, lanes},
                                      256, "committed MTP hidden");
    out.bytes = l.finish(256);
    return out;
}

std::size_t qsa_pool_bytes(int context, KvCacheFormat codec, int lanes, std::uint32_t pages,
                           int layers) {
    LayoutBuilder layout;
    static_cast<void>(plan_qsa_cache(layout, codec, context, pages, lanes, layers));
    return layout.finish(256);
}

ForwardLayout plan_forward(int max_chunk, ops::MoeActivationProfile profile, int qsa_context,
                           ops::QsaSelectBudget budget, int lanes, int verify_width, bool dense_a8,
                           bool mtp) {
    if (max_chunk < 1 || max_chunk > kMaxPrefillChunk) {
        throw std::invalid_argument("Qwen4 prefill: chunk outside [1, 16384]");
    }
    if (budget != ops::QsaSelectBudget::Blocks512 && budget != ops::QsaSelectBudget::Blocks1024 &&
        budget != ops::QsaSelectBudget::Blocks2048) {
        throw std::invalid_argument("Qwen4 QSA selection budget must be 512, 1024 or 2048 blocks");
    }
    if (qsa_context < 1 || qsa_context > kMaxContext) {
        throw std::invalid_argument("Qwen4 QSA prefill: invalid context");
    }
    const int verify_tokens = lanes * verify_width;
    const int t             = std::max(max_chunk, verify_tokens);
    // The rounded input of one lossy dense projection, live only around that projection.
    const auto encoded = [&](int columns) {
        return dense_a8 && max_chunk >= ops::kA8ProjectionMinTokens
                   ? ops::a8_projection_workspace_bytes(max_chunk, columns) + 256
                   : std::size_t{0};
    };
    WorkspaceLayoutBuilder work;
    std::vector<LayoutPart> phases;
    const auto phase = [&](const char* label) {
        phases.push_back({label, work.take_phase_peak()});
    };
    {
        auto scope = work.scope();
        static_cast<void>(
            work.alloc_bytes(ops::hyper_connection_read_workspace_bytes(kHyperConnection, t)));
    }
    phase("HC read");
    {
        auto scope = work.scope();
        static_cast<void>(allocate_gdn(work, t));
        static_cast<void>(work.alloc_bytes(
            std::max({ops::gdn_input_proj_conv_workspace_capacity_bytes(t) + encoded(kHidden),
                      ops::gated_delta_net_workspace_capacity_bytes(t, true, kGdnValueHeads),
                      encoded(kMixerOutputColumns)})));
    }
    phase("GDN mixer");
    {
        auto scope = work.scope();
        static_cast<void>(allocate_ple(work, t));
        static_cast<void>(work.alloc_bytes(ops::ple_inject_workspace_bytes(t)));
    }
    phase("PLE");
    {
        auto scope = work.scope();
        static_cast<void>(allocate_qsa(work, max_chunk, budget));
        static_cast<void>(work.alloc_bytes(std::max(
            qsa_scratch_capacity(max_chunk, qsa_context, budget), encoded(kMixerOutputColumns))));
    }
    phase("QSA prefill");
    // Attention split/skew and index slab counts change at compact-shape boundaries.
    // Adaptive capture can need more bytes for a narrower arm than at maximum K.
    for (int width = 1; width <= verify_width; ++width) {
        for (int rows = 1; rows <= lanes; ++rows) {
            auto scope = work.scope();
            static_cast<void>(allocate_qsa(work, width * rows, budget));
            static_cast<void>(work.alloc_bytes(std::max(
                ops::qsa_index_select_workspace_bytes(width, rows, qsa_context, budget),
                ops::qsa_selected_attention_workspace_bytes(width, rows, qsa_context, budget))));
        }
    }
    phase("QSA decode/verify");
    {
        auto scope = work.scope();
        static_cast<void>(allocate_moe(work, t));
        static_cast<void>(work.alloc_bytes(
            ops::moe_experts_workspace_capacity_bytes(kMoe, 1, max_chunk, profile)));
    }
    phase("MoE prefill");
    {
        auto scope = work.scope();
        static_cast<void>(allocate_moe(work, verify_tokens));
        static_cast<void>(work.alloc_bytes(ops::moe_experts_workspace_capacity_bytes(
            kMoe, 1, verify_tokens, ops::MoeActivationProfile::A16)));
    }
    phase("MoE decode/verify");
    if (mtp) {
        // History groups, then one draft step over the compact rows.
        const int group = std::min(t, std::max(kMtpHistoryColumns, verify_tokens));
        auto scope      = work.scope();
        static_cast<void>(allocate_mtp_stem(work, group));
        static_cast<void>(allocate_mtp_history(work, group));
        static_cast<void>(
            work.alloc_bytes(ops::hyper_connection_read_workspace_bytes(kHyperConnection, group)));
    }
    if (mtp) phase("MTP history");
    if (mtp) {
        auto scope = work.scope();
        static_cast<void>(allocate_mtp_stem(work, lanes));
        static_cast<void>(allocate_qsa(work, lanes, budget));
        static_cast<void>(allocate_moe(work, lanes));
        static_cast<void>(work.alloc_bytes(
            std::max({ops::hyper_connection_read_workspace_bytes(kHyperConnection, lanes),
                      ops::qsa_index_select_workspace_bytes(1, lanes, qsa_context, budget),
                      ops::qsa_selected_attention_workspace_bytes(1, lanes, qsa_context, budget),
                      ops::moe_experts_workspace_capacity_bytes(kMoe, 1, lanes,
                                                                ops::MoeActivationProfile::A16)})));
    }
    if (mtp) phase("MTP draft step");
    LayoutBuilder l;
    const auto buf = [&](DType type, std::initializer_list<std::int32_t> dims, const char* label) {
        return l.add_tensor(type, dims, 256, label);
    };
    const int group = std::min(t, kScoreLogitColumns);
    ForwardLayout out;
    l.record(out.parts);
    out.workspace_phases = std::move(phases);
    out.embedding_image  = l.add(ops::embedding_stage_capacity_bytes(QType::BF16_CTRL, kHidden, t),
                                 256, "embedding image");
    out.scratch          = l.add(work.peak_bytes(), 256, "forward workspace");
    out.ple_rows         = buf(DType::U8, {ops::kPleRecordBytes, kNgramHeads, t}, "PLE row panel");
    out.residual = buf(DType::BF16, {kHidden, ops::kHyperConnectionStreams, t}, "residual streams");
    out.input    = buf(DType::BF16, {kHidden, t}, "block input");
    out.output   = buf(DType::BF16, {kHidden, t}, "block output");
    out.write_scale = buf(DType::FP32, {ops::kHyperConnectionStreams, t}, "HC write scale");
    out.logits = buf(DType::BF16, {kVocabRows, std::max(group, verify_tokens)}, "logits group");
    out.score_targets     = buf(DType::I32, {t}, "score targets");
    out.score_logprobs    = buf(DType::FP32, {t}, "score log-probabilities");
    out.score_top_id      = buf(DType::I32, {1, group}, "score top id");
    out.score_top_logprob = buf(DType::FP32, {1, group}, "score top log-probability");
    out.score_enabled     = buf(DType::I32, {1}, "score row enabled");
    out.append_lane       = l.add(lanes * sizeof(ops::QsaAppendLane), 256, "QSA lane control");
    out.append_result     = l.add(lanes * sizeof(ops::QsaAppendResult), 256, "QSA append result");
    out.state_slots       = buf(DType::I32, {lanes}, "decode state slot selectors");
    out.qsa_slots         = buf(DType::I32, {t}, "QSA slots");
    out.qsa_positions     = buf(DType::I32, {t, 3}, "QSA positions");
    out.represented_k     = buf(DType::BF16, {kQsaHeadDim, kQsaKvHeads, t}, "represented QSA K");
    if (mtp) {
        out.mtp_k       = buf(DType::BF16, {kQsaKvDim, t}, "MTP key panel");
        out.mtp_v       = buf(DType::BF16, {kQsaKvDim, t}, "MTP value panel");
        out.mtp_index_k = buf(DType::BF16, {kQsaIndexHeadDim, t}, "MTP index key panel");
    }
    out.bytes = l.finish(256);
    return out;
}

} // namespace ninfer::targets::qwen4
