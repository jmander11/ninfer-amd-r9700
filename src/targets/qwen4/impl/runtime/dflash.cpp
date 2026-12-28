#include "ninfer/ops/draft_head_q4.h"
#include "targets/qwen4/impl/runtime/dflash.h"

#include "core/device.h"
#include "ninfer/ops/dflash2_path_select.h"
#include "ninfer/ops/dflash_linear.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/grouped_dynamic_conv.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/normalized_rope_kv_append.h"
#include "ninfer/ops/prepare_masked_block.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/swa.h"

#include <algorithm>

namespace ninfer::targets::qwen4 {
namespace {
constexpr int H = kHidden, D = kDflashHeadDim, Q = kDflashQueryHeads, V = kDflashKvHeads;
constexpr int I = kDflashIntermediate;

constexpr ops::SwaContextExecutionEnvelope swa_envelope(int context) {
    return {0, static_cast<std::uint32_t>(context)};
}

struct ContextScratch {
    Tensor projected, normalized, key, value;
};

template <class Arena>
ContextScratch context_scratch(Arena& a, int count) {
    return {a.alloc(DType::BF16, {H, count}), a.alloc(DType::BF16, {H, count}),
            a.alloc(DType::BF16, {D * V, count}), a.alloc(DType::BF16, {D * V, count})};
}

struct DraftScratch {
    Tensor ids, positions, residual, norm, prepared, dynamic, qkv, q, k, v, attention;
    Tensor delta, gate_up, mlp, hidden, logits;
};

template <class Arena>
DraftScratch draft_scratch(Arena& a, int width, int batch) {
    const int t = width * batch, drafts = (width - 1) * batch;
    return {a.alloc(DType::I32, {width, batch}),
            a.alloc(DType::I32, {width, batch}),
            a.alloc(DType::BF16, {H, width, batch}),
            a.alloc(DType::BF16, {H, width, batch}),
            a.alloc(DType::BF16, {H, width, batch}),
            a.alloc(DType::BF16, {H / 16, 2, width, batch}),
            a.alloc(DType::BF16, {D * (Q + 2 * V), t}),
            a.alloc(DType::BF16, {D, Q, t}),
            a.alloc(DType::BF16, {D, V, t}),
            a.alloc(DType::BF16, {D, V, t}),
            a.alloc(DType::BF16, {D, Q, width, batch}),
            a.alloc(DType::BF16, {H, width, batch}),
            a.alloc(DType::BF16, {2 * I, t}),
            a.alloc(DType::BF16, {I, t}),
            a.alloc(DType::BF16, {H, drafts}),
            a.alloc(DType::BF16, {kVocabRows, drafts})};
}

std::size_t workspace_bytes(int lanes, int context, int chunk, int width) {
    WorkspaceLayoutBuilder a;
    {
        auto scope      = a.scope();
        const int count = std::max(std::min(chunk, kDflashWindow), width * lanes);
        static_cast<void>(context_scratch(a, count));
        static_cast<void>(a.alloc_bytes(ops::dflash_linear_workspace_capacity_bytes(H, count)));
    }
    if (width > 1) {
        auto scope = a.scope();
        static_cast<void>(draft_scratch(a, width, lanes));
        static_cast<void>(a.alloc_bytes(std::max(
            {ops::dflash_linear_workspace_capacity_bytes(2 * I, width * lanes),
             ops::grouped_dynamic_conv_prepare_workspace_capacity_bytes(width, lanes),
             ops::causal_swa_workspace_capacity_bytes(swa_envelope(context), width, width, lanes),
             ops::dflash2_path_select_workspace_capacity_bytes(QType::NVFP4, H, 1, width - 1,
                                                               lanes)})));
    }
    return a.peak_bytes(256);
}

CyclicKVCacheLayout ring_layout(int lanes, std::size_t* bytes = nullptr) {
    LayoutBuilder l;
    auto plan = plan_cyclic_kv_cache(l, kDflashLayers, kDflashWindow, V, D, lanes);
    if (bytes) *bytes = l.finish(256);
    return plan;
}
} // namespace

Dflash::Dflash(const ModelView& model, int lanes, int context, int chunk, int width,
               hipStream_t stream)
    : model_(model), weights_(model.dflash.value()), stream_(stream), envelope_(context),
      ring_storage_([&] {
          std::size_t bytes;
          ring_layout(lanes, &bytes);
          return bytes;
      }()),
      ring_({ring_storage_.base(), ring_storage_.capacity()}, ring_layout(lanes)),
      work_(qwen4::workspace_bytes(lanes, context, chunk, width)) {
    HIP_CHECK(hipMemsetAsync(ring_storage_.base(), 0, ring_storage_.capacity(), stream_));
}

void Dflash::enable_low_bit_head(int bits) {
    const auto bytes    = ops::draft_head_q4_storage_bytes(model_.head, bits);
    draft_head_bits_    = bits;
    draft_head_         = DeviceBuffer(bytes);
    draft_head_scratch_ = DeviceBuffer(ops::draft_head_q4_scratch_bytes());
    ops::draft_head_q4_build(model_.head, {draft_head_.data(), bytes}, bits, stream_);
}

void Dflash::append(const Tensor& features, const Tensor& positions, const Tensor& counts,
                    const Tensor& lanes) {
    auto scope      = work_.scope();
    const int width = features.ne[1], batch = features.ne[2], t = width * batch;
    auto s = context_scratch(work_, t);
    ops::linear_packed_sequences(features.view({kDflashFeatures, t}), weights_.feature_projection,
                                 s.projected, work_, stream_, width);
    ops::rmsnorm(s.projected, weights_.context_norm, kRmsEpsilon, false, s.normalized, stream_);
    for (int i = 0; i < kDflashLayers; ++i) {
        const auto& w = weights_.layers[i];
        ops::linear_kv_projection(s.normalized, w.query_key_value, s.key, s.value, stream_, width);
        ops::normalized_rope_kv_append(
            s.key.view({D, V, width, batch}), s.value.view({D, V, width, batch}), w.key_norm,
            positions, counts, lanes, kRmsEpsilon, {0, static_cast<std::uint32_t>(width)},
            ring_.layer_view(i), stream_);
    }
}

void Dflash::propose(const Tensor& anchors, const Tensor& frontiers, const Tensor& valid,
                     const Tensor& lanes, const ops::SamplingConfig* configs, Tensor& drafts,
                     Tensor& selector_ids, Tensor& selector_q) {
    auto scope  = work_.scope();
    const int k = drafts.ne[0], batch = drafts.ne[1], width = k + 1, t = width * batch;
    auto s        = draft_scratch(work_, width, batch);
    auto residual = s.residual.view({H, t}), norm = s.norm.view({H, t}),
         delta          = s.delta.view({H, t});
    const auto prepared = s.prepared.view({H, t});
    ops::prepare_masked_block(anchors, frontiers, valid, kDflashMaskToken, s.ids, s.positions,
                              stream_);
    ops::embedding(s.ids.view({t}), model_.embedding, residual, stream_);
    ops::rmsnorm(residual, weights_.layers.front().input_norm, kRmsEpsilon, false, norm, stream_);
    for (int i = 0; i < kDflashLayers; ++i) {
        const auto& w = weights_.layers[i];
        ops::grouped_dynamic_conv_prepare(s.norm, w.attention_conv.base_kernel,
                                          w.attention_conv.kernel_projection, s.prepared, s.dynamic,
                                          work_, stream_);
        ops::linear_packed_sequences(prepared, w.query_key_value, s.qkv, work_, stream_, width);
        ops::qwen4_dflash_qkv_norm_rope(s.qkv, w.query_norm, w.key_norm, s.positions.view({t}),
                                        kRmsEpsilon, s.q, s.k, s.v, stream_);
        ops::causal_swa(s.q.view({D, Q, width, batch}), s.k.view({D, V, width, batch}),
                        s.v.view({D, V, width, batch}), s.positions, valid, lanes,
                        0.08838834764831845F, ring_.layer_view(i), swa_envelope(envelope_), work_,
                        s.attention, stream_);
        ops::linear_packed_sequences(s.attention.view({H, t}), w.attention_output, delta, work_,
                                     stream_, width);
        ops::grouped_dynamic_conv_finish_residual_rmsnorm(
            s.delta, w.attention_conv.base_kernel, s.dynamic, s.residual, w.post_attention_norm,
            kRmsEpsilon, s.norm, stream_);
        ops::grouped_dynamic_conv_prepare(s.norm, w.mlp_conv.base_kernel,
                                          w.mlp_conv.kernel_projection, s.prepared, s.dynamic,
                                          work_, stream_);
        ops::linear_packed_sequences(prepared, w.gate_up, s.gate_up, work_, stream_, width);
        ops::silu_mul(s.gate_up.slice(0, 0, I), s.gate_up.slice(0, I, I), s.mlp, stream_);
        ops::linear_packed_sequences(s.mlp, w.down, delta, work_, stream_, width);
        if (i + 1 < kDflashLayers) {
            ops::grouped_dynamic_conv_finish_residual_rmsnorm(
                s.delta, w.mlp_conv.base_kernel, s.dynamic, s.residual,
                weights_.layers[i + 1].input_norm, kRmsEpsilon, s.norm, stream_);
        } else {
            ops::grouped_dynamic_conv_finish(s.delta, w.mlp_conv.base_kernel, s.dynamic, s.residual,
                                             stream_);
        }
    }
    for (int row = 0; row < batch; ++row) {
        auto out = s.hidden.slice(1, row * k, k);
        ops::rmsnorm(residual.slice(1, row * width + 1, k), weights_.final_norm, kRmsEpsilon, false,
                     out, stream_);
    }
    if (draft_head_.data() && k * batch <= 16) {
        // Rows more than six below a column's largest logit hold under 0.3% of the candidates'
        // softmax mass each; they keep their approximate value.
        constexpr float margin = 6.0F;
        ops::draft_head_q4(
            s.hidden, model_.head,
            {draft_head_.data(), ops::draft_head_q4_storage_bytes(model_.head, draft_head_bits_)},
            draft_head_bits_, kTokenDomain, margin, s.logits,
            {draft_head_scratch_.data(), ops::draft_head_q4_scratch_bytes()}, stream_);
    } else {
        ops::linear(s.hidden, model_.head, s.logits, stream_);
    }
    ops::dflash2_path_select(s.logits.view({kVocabRows, k, batch}), s.hidden.view({H, k, batch}),
                             weights_.hidden_projection, weights_.predecessor_codebook,
                             weights_.successor_codebook, anchors, frontiers, configs, drafts,
                             work_, stream_, nullptr, &selector_ids, &selector_q);
}
} // namespace ninfer::targets::qwen4
