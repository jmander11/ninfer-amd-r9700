#include "targets/qwen4/impl/runtime/forward.h"

#include "core/device.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/moe_route.h"
#include "ninfer/ops/sigmoid_mul.h"
#include "ninfer/ops/token_logprobs.h"
#include "targets/qwen4/impl/runtime/resident_experts.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace ninfer::targets::qwen4 {
namespace {

struct AppendHostControl {
    ops::QsaAppendLane lane;
    ops::QsaAppendResult result;
};

bool invalid_input(int id) { return id < 0 || id >= kVocabRows; }
bool invalid_target(int id) { return id < 0 || id >= kTokenDomain; }

} // namespace

Forward::Forward(const ModelView& model, const ResidentExperts& experts, NgramTable& table,
                 State& state, int max_chunk, ops::MoeActivationProfile profile,
                 ops::QsaSelectBudget select_budget)
    : Forward(model, experts, table, state, max_chunk, profile, select_budget,
              plan_prefill_forward(max_chunk, profile,
                                   state.mode_ == State::Mode::Prefill ? state.context_ : 0,
                                   select_budget)) {}

Forward::Forward(const ModelView& model, const ResidentExperts& experts, NgramTable& table,
                 State& state, int max_chunk, ops::MoeActivationProfile profile,
                 ops::QsaSelectBudget select_budget, ForwardLayout layout)
    : model_(model), experts_(experts), state_(state), stream_(state.stream_), max_chunk_(max_chunk),
      profile_(profile), select_budget_(select_budget), layout_(layout), backing_(layout_.bytes),
      work_(layout_.scratch.bind(storage())), embedding_stage_(layout_.embedding_image.bytes),
      append_control_(sizeof(AppendHostControl)), feeder_(table, max_chunk, 1, 1), uploads_(max_chunk) {
    if (state.mode_ == State::Mode::Prefill) {
        positions_stage_.emplace(layout_.qsa_slots.region.bytes);
    }
    for (int layer = 0; layer < kLayers; ++layer) {
        model_.layers.at(static_cast<std::size_t>(layer)).experts.expert_table =
            experts.layer_table(layer);
    }
    reset();
}

Forward::~Forward() noexcept { (void)hipStreamSynchronize(stream_); }

void Forward::reset() {
    feeder_.cancel();
    feeder_.reset(0);
    state_.reset();
}

Tensor Forward::prefill(std::span<const std::int32_t> tokens) {
    if (state_.mode_ != State::Mode::Prefill || tokens.empty() ||
        std::ranges::any_of(tokens, invalid_input)) {
        throw std::invalid_argument(
            "Qwen4 prefill: expected nonempty embedding inputs and a full lane");
    }
    if (tokens.size() > static_cast<std::size_t>(state_.context_ - state_.position())) {
        throw std::out_of_range("Qwen4 prefill: context exhausted");
    }
    while (!tokens.empty()) {
        const auto t = std::min(tokens.size(), static_cast<std::size_t>(max_chunk_));
        run_chunk(tokens.first(t), nullptr, t == tokens.size());
        tokens = tokens.subspan(t);
    }
    return state_.tail_logits_.slice(0, 0, kTokenDomain);
}

std::vector<float> Forward::score(std::span<const std::int32_t> tokens) {
    if (state_.mode_ != State::Mode::Prefill || tokens.size() < 2) {
        throw std::invalid_argument("Qwen4 score: expected at least two tokens and a full lane");
    }
    const auto inputs = tokens.first(tokens.size() - 1);
    const auto targets = tokens.subspan(1);
    if (std::ranges::any_of(inputs, invalid_input)) {
        throw std::invalid_argument("Qwen4 score: input is outside the embedding vocabulary");
    }
    if (std::ranges::any_of(targets, invalid_target)) {
        throw std::invalid_argument("Qwen4 score: target is outside the scoring domain");
    }
    if (inputs.size() > static_cast<std::size_t>(state_.context_ - state_.position())) {
        throw std::out_of_range("Qwen4 score: context exhausted");
    }
    std::vector<float> result(inputs.size());
    for (std::size_t first = 0; first < result.size();) {
        const auto t = std::min(result.size() - first, static_cast<std::size_t>(max_chunk_));
        run_chunk(inputs.subspan(first, t), nullptr, false, targets.subspan(first, t),
                  std::span(result).subspan(first, t));
        first += t;
    }
    return result;
}

void Forward::trace_step(std::span<const std::int32_t> tokens, const PrefillTrace& trace) {
    if (state_.mode_ != State::Mode::TraceFirstThree || tokens.empty() ||
        tokens.size() > static_cast<std::size_t>(max_chunk_) ||
        std::ranges::any_of(tokens, invalid_input)) {
        throw std::invalid_argument("Qwen4 trace: expected one valid diagnostic chunk");
    }
    run_chunk(tokens, &trace, false);
}

void Forward::run_chunk(std::span<const std::int32_t> tokens, const PrefillTrace* trace,
                        bool retain_tail, std::span<const std::int32_t> targets,
                        std::span<float> logprobs) {
    if (!experts_.placed()) {
        throw std::logic_error("Qwen4 Forward requires completed resident expert placement");
    }
    const int first = state_.position();
    const int t = static_cast<int>(tokens.size());
    if (t > state_.context_ - first) {
        throw std::out_of_range("Qwen4 prefill: context exhausted");
    }
    try {
        state_.fund_append(first + t);
        feeder_.begin(0, tokens, t);
        const auto stage = ops::stage_embedding_rows(
            tokens, model_.embedding,
            {static_cast<std::byte*>(embedding_stage_.data()), embedding_stage_.size()});
        auto* embedding = layout_.embedding_image.bind(storage()).data;
        HIP_CHECK(hipMemcpyAsync(embedding, embedding_stage_.data(), stage.bytes,
                                 hipMemcpyHostToDevice, stream_));
        const auto staged = ops::staged_embedding(stage, model_.embedding, embedding);
        Chunk chunk{t, layout_.residual.bind(storage()).slice(2, 0, t),
                    layout_.input.bind(storage()).slice(1, 0, t),
                    layout_.output.bind(storage()).slice(1, 0, t),
                    layout_.write_scale.bind(storage()).slice(1, 0, t)};
        ops::embedding(staged.slots, staged.table, chunk.input, stream_);
        ops::hyper_connection_broadcast(chunk.input, chunk.residual, stream_);

        std::optional<QsaAppendBatch> append;
        ops::QsaAppendPanel panel{};
        auto* host = static_cast<AppendHostControl*>(append_control_.data());
        const auto count = static_cast<std::uint32_t>(t);
        if (trace == nullptr) {
            panel = {
                .slots = layout_.qsa_slots.bind(storage()).slice(0, 0, t),
                .positions = Tensor(layout_.qsa_positions.bind(storage()).data, DType::I32, {t, 3}),
                .lanes = static_cast<ops::QsaAppendLane*>(layout_.append_lane.bind(storage()).data),
                .results =
                    static_cast<ops::QsaAppendResult*>(layout_.append_result.bind(storage()).data)};
            const QsaAppendWorkspace work{.host_lanes = {&host->lane, 1},
                                          .host_results = {&host->result, 1},
                                          .panel = panel,
                                          .represented_k =
                                              layout_.represented_k.bind(storage()).slice(2, 0, t)};
            const QsaAppendRequest request{&*state_.qsa_lane_, count};
            append.emplace(state_.qsa_, std::span{&request, 1}, work);
            // Text uses the absolute logical slot for all three MRoPE axes.
            auto* positions = static_cast<std::int32_t*>(positions_stage_->data());
            for (int i = 0; i < t; ++i) positions[i] = first + i;
            const auto bytes = work.panel.slots.bytes();
            HIP_CHECK(hipMemcpyAsync(work.panel.slots.data, positions, bytes, hipMemcpyHostToDevice,
                                     stream_));
            for (int axis = 0; axis < 3; ++axis) {
                auto* dst = static_cast<std::byte*>(work.panel.positions.data) + bytes * axis;
                HIP_CHECK(hipMemcpyAsync(dst, positions, bytes, hipMemcpyHostToDevice, stream_));
            }
        }

        auto* qsa = append ? &*append : nullptr;
        const int max_visible = qsa ? qsa_prefill_envelope(first + t, state_.context_, select_budget_)
                                    : 0;
        enqueue_layers(chunk, 0, kPleLayer, {}, qsa, panel, max_visible, first, trace);
        // The asynchronous gather overlaps embedding and the pre-PLE layer. Ingress is
        // outside both enqueue segments; a replay can order the same fixed-address panel
        // before the second segment without capturing a host wait or a rotating frame.
        auto ple_rows = layout_.ple_rows.bind(storage()).slice(2, 0, t);
        uploads_.upload(feeder_, 0, ple_rows, stream_);
        static_cast<void>(feeder_.begin_part_forward(0)); // first, in-place slot for this lane
        enqueue_layers(chunk, kPleLayer, trace ? 3 : kLayers, ple_rows, qsa, panel, max_visible,
                       first, trace);
        if (append) append->enqueue_results();
        if (!targets.empty()) {
            score_chunk(chunk.residual, targets, logprobs);
        } else if (retain_tail) {
            const auto logits = head(chunk.residual, t - 1, 1);
            HIP_CHECK(hipMemcpyAsync(state_.tail_logits_.data, logits.data, logits.bytes(),
                                     hipMemcpyDeviceToDevice, stream_));
        }
        HIP_CHECK(hipStreamSynchronize(stream_));
        if (append) {
            append->finish(std::span{&count, 1});
            if (!state_.qsa_lane_->healthy()) {
                std::ostringstream message;
                message << "Qwen4 QSA append failed: start=" << first << " requested=" << count
                        << " returned=" << host->result.count << " status=0x" << std::hex
                        << host->result.status;
                throw std::runtime_error(message.str());
            }
        }
        feeder_.commit_prefill();
        if (trace != nullptr) state_.traced_tokens_ += t;
    } catch (...) {
        // GDN/PLE histories advance in-place. A failed chunk cannot resume from the old frontier.
        state_.healthy_ = false;
        feeder_.cancel();
        (void)hipStreamSynchronize(stream_);
        throw;
    }
}

void Forward::enqueue_layers(Chunk& c, int begin, int end, const Tensor& ple_rows,
                             QsaAppendBatch* qsa, const ops::QsaAppendPanel& panel, int max_visible,
                             int trace_first, const PrefillTrace* trace) {
    for (int layer = begin; layer < end; ++layer) {
        if (layer == kPleLayer) {
            ple(c, ple_rows);
            if (trace != nullptr && trace->after_ple) {
                trace->after_ple(c.residual, trace_first, stream_);
            }
        }
        const auto& weights = model_.layers.at(static_cast<std::size_t>(layer));
        ops::hyper_connection_read(c.residual, weights.mixer_connection, c.input, c.write_scale,
                                   work_, stream_);
        if (is_qsa_layer(layer)) {
            qsa_mixer(layer, c, *qsa, panel, max_visible);
        } else {
            gdn_mixer(layer, c);
        }
        ops::hyper_connection_inject(c.residual, c.output, c.write_scale, c.residual, stream_);
        moe(layer, c);
        if (trace != nullptr && trace->after_layer) {
            trace->after_layer(layer, c.residual, trace_first, stream_);
        }
    }
}

void Forward::ple(Chunk& c, const Tensor& rows) {
    auto scope = work_.scope();
    auto s = allocate_ple(work_, c.t);
    ops::ple_decode_rows(rows, s.embedding, stream_);
    ops::bf16_projection(s.embedding, model_.ple.key_projection, s.key, stream_);
    ops::bf16_projection(s.embedding, model_.ple.value_projection, s.value, stream_);
    const auto& w = model_.ple.inject;
    ops::ple_inject(c.residual, s.key, s.value, {w.norm_key, w.norm_query, w.norm_conv, w.conv},
                    state_.ple_history_, {}, state_.ple_slot_, work_, stream_);
}

void Forward::gdn_mixer(int layer, Chunk& c) {
    const auto index = static_cast<std::size_t>(gdn_index(layer));
    const auto& w = model_.gdn.at(index);
    auto scope = work_.scope();
    auto s = allocate_gdn(work_, c.t);
    auto history = state_.gdn_.conv_slot(static_cast<std::uint32_t>(index), 0);
    ops::gdn_input_proj_conv(c.input, w.query_key_value_z, w.convolution, history,
                            s.q, s.k, s.v, s.z, work_, stream_);
    ops::bf16_projection(c.input, w.gate_projection, s.gates, stream_);
    ops::gdn_gating_packed(s.gates, w.a_log, w.dt_bias, s.decay, s.beta, stream_);

    auto recurrent = state_.gdn_.recurrent_slot(static_cast<std::uint32_t>(index), 0);
    ops::gated_delta_net(s.q.view({kGdnHeadDim, kGdnKeyHeads, c.t}),
                         s.k.view({kGdnHeadDim, kGdnKeyHeads, c.t}),
                         s.v.view({kGdnHeadDim, kGdnValueHeads, c.t}), s.decay, s.beta,
                         1.0F / std::sqrt(static_cast<float>(kGdnHeadDim)), true, recurrent, s.core,
                         work_, stream_);
    ops::gated_rmsnorm(s.core, w.norm, s.z.view({kGdnHeadDim, kGdnValueHeads, c.t}),
                       ops::RmsNormGate::Sigmoid, kRmsEpsilon, s.normed, stream_);
    ops::linear(s.normed.view({kMixerOutputColumns, c.t}), w.output, c.output, stream_);
}

void Forward::qsa_mixer(int layer, Chunk& c, QsaAppendBatch& append,
                        const ops::QsaAppendPanel& panel, int max_visible_tokens) {
    const int index = qsa_index(layer);
    const auto& w = model_.qsa.at(static_cast<std::size_t>(index));
    auto scope = work_.scope();
    auto s = allocate_qsa(work_, c.t, select_budget_);
    ops::attn_input_proj(c.input, w.query_key_gate_value, s.q, s.gate, s.k, s.v, stream_);
    ops::bf16_projection(c.input, w.index_key, s.index_k, stream_);
    // The append Op owns core K's norm/RoPE/codec and seals the BF16 index key sidecar.
    append.append_layer(index, s.k.view({kQsaHeadDim, kQsaKvHeads, c.t, 1}),
                        s.v.view({kQsaHeadDim, kQsaKvHeads, c.t, 1}),
                        s.index_k.view({kQsaIndexHeadDim, c.t, 1}), w.key_norm, w.index_key_norm);
    ops::bf16_projection(c.input, w.index_query, s.index_q, stream_);
    {
        auto select = work_.scope();
        const auto bytes = ops::qsa_index_select_workspace_bytes(c.t, 1, max_visible_tokens,
                                                                 select_budget_);
        const auto scratch = bytes != 0 ? work_.alloc_bytes(bytes) : DeviceSpan{};
        append.select_layer(index,
                            s.index_q.view({kQsaIndexHeadDim, ops::kQsaIndexQueryHeads, c.t, 1}),
                            w.index_query_norm, max_visible_tokens, s.selected_ids,
                            s.selected_count, scratch, select_budget_);
    }
    const auto shape = {kQsaHeadDim, Geometry::qsa_query_heads, c.t, 1};
    enqueue_qsa_selected_attention(s.q.view(shape), w.query_norm, panel,
                                   append.pending_read(index, 0), max_visible_tokens,
                                   s.selected_ids, s.selected_count, s.attention.view(shape));
    ops::sigmoid_mul(s.gate, s.attention, stream_);
    ops::linear(s.attention, w.output, c.output, stream_);
}

void Forward::enqueue_qsa_selected_attention(const Tensor&, const Tensor&,
                                             const ops::QsaAppendPanel&,
                                             const QsaPendingLayerRead&, int, const Tensor&,
                                             const Tensor&, const Tensor&) {
    // S7c supplies the selected-attention Op and its workspace. No dense substitute or
    // publication is allowed; this chunk contains only provisional QSA bytes.
    throw std::runtime_error("QSA selected attention not yet available");
}

void Forward::moe(int layer, Chunk& c) {
    const auto& w = model_.layers.at(static_cast<std::size_t>(layer));
    ops::hyper_connection_read(c.residual, w.moe_connection, c.input, c.write_scale, work_,
                               stream_);
    auto scope = work_.scope();
    auto s = allocate_moe(work_, c.t);
    ops::bf16_projection(c.input, w.moe_control, s.control, stream_);
    ops::moe_route(s.control, s.expert_ids, s.route_weights, s.shared_scale, {}, 1, stream_);
    ops::moe_experts(c.input, s.expert_ids, s.route_weights, s.shared_scale, w.experts,
                     profile_, c.output, work_, stream_);
    ops::hyper_connection_inject(c.residual, c.output, c.write_scale, c.residual, stream_);
}

Tensor Forward::head(const Tensor& residual, int first, int count) {
    auto x = layout_.input.bind(storage()).slice(1, 0, count);
    auto logits = layout_.logits.bind(storage()).slice(1, 0, count);
    Tensor no_write;
    ops::hyper_connection_read(residual.slice(2, first, count), model_.final_connection, x,
                               no_write, work_, stream_);
    ops::linear(x, model_.head, logits, stream_);
    return logits;
}

void Forward::score_chunk(const Tensor& residual, std::span<const std::int32_t> targets,
                          std::span<float> logprobs) {
    const auto ids = layout_.score_targets.bind(storage());
    const auto probs = layout_.score_logprobs.bind(storage());
    const auto enabled = layout_.score_enabled.bind(storage());
    HIP_CHECK(hipMemcpyAsync(ids.data, targets.data(), targets.size_bytes(), hipMemcpyHostToDevice,
                             stream_));
    HIP_CHECK(hipMemsetAsync(enabled.data, 1, enabled.bytes(), stream_)); // any nonzero enables
    const int t = static_cast<int>(targets.size());
    for (int first = 0; first < t; first += kScoreLogitColumns) {
        const int width = std::min(kScoreLogitColumns, t - first);
        const auto logits = head(residual, first, width);
        auto output = probs.slice(0, first, width);
        auto top_id = layout_.score_top_id.bind(storage()).slice(1, 0, width);
        auto top_prob = layout_.score_top_logprob.bind(storage()).slice(1, 0, width);
        ops::token_logprobs(logits, ids.slice(0, first, width), enabled, nullptr, nullptr,
                            kTokenDomain, output, top_id, top_prob, stream_);
    }
    HIP_CHECK(hipMemcpyAsync(logprobs.data(), probs.data, logprobs.size_bytes(),
                             hipMemcpyDeviceToHost, stream_));
}

} // namespace ninfer::targets::qwen4
