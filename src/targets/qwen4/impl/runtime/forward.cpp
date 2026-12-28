#include "targets/qwen4/impl/runtime/forward.h"
#include "targets/qwen4/impl/runtime/expert_route_profile.h"

#include "core/device.h"
#include "ninfer/ops/a8_projection.h"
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
#include "ops/r9700/linear/fitq_dense.h"
#include "targets/qwen4/impl/runtime/resident_experts.h"
#include "targets/qwen4/impl/runtime/speculation.h"
#include "targets/qwen4/impl/runtime/stream_safety.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace ninfer::targets::qwen4 {
namespace {

bool invalid_token(int id) { return id < 0 || id >= kTokenDomain; }

} // namespace

Forward::Forward(const ModelView& model, const ResidentExperts& experts, State& state,
                 PleRowFeeder& feeder, int max_chunk, ops::MoeActivationProfile profile,
                 ops::QsaSelectBudget select_budget, ForwardLayout layout,
                 std::optional<int> draft_tokens, bool capture_proposal_q, bool calibrate,
                 bool adaptive_draft)
    : model_(model), experts_(experts), state_(state), feeder_(feeder), stream_(state.stream_),
      max_chunk_(max_chunk), profile_(profile), select_budget_(select_budget), layout_(layout),
      backing_(layout_.bytes), work_(layout_.scratch.bind(storage())),
      embedding_stage_(layout_.embedding_image.bytes), append_lanes_(layout_.append_lane.bytes),
      append_results_(layout_.append_result.bytes),
      positions_stage_(layout_.qsa_positions.region.bytes),
      decode_ingress_(state.lanes_ * 3 * sizeof(std::int32_t)),
      decode_ple_rows_(state.lanes_ * kNgramTokenBytes), uploads_(max_chunk),
      hc_chain_(ops::kHyperConnectionChainBytes) {
    if (model_.fitq_dense != nullptr) {
        const auto tokens = static_cast<unsigned>(std::max(max_chunk_, 128));
        fitq_scratch_     = DeviceBuffer(ops::r9700::linear::FitqDenseFile::scratch_bytes(tokens));
        model_.fitq_dense->bind_scratch({fitq_scratch_.data(), fitq_scratch_.size()}, tokens);
    }
    check_hip(hipMemsetAsync(hc_chain_.data(), 0, hc_chain_.size(), stream_),
              "clear Qwen4 hyper-connection counters");
    if (draft_tokens) {
        spec_ = std::make_unique<Speculation>(model_, state.lanes_, state.context_, max_chunk_,
                                              *draft_tokens + 1, stream_, capture_proposal_q,
                                              calibrate, adaptive_draft);
    }
    for (int layer = 0; layer < kLayers; ++layer) {
        model_.layers.at(static_cast<std::size_t>(layer)).experts.expert_table =
            experts.layer_table(layer);
    }
    if (model_.mtp) {
        // The MTP experts are dense device weights: their address table never changes.
        auto& m           = *model_.mtp;
        const auto base   = reinterpret_cast<std::uintptr_t>(m.expert_records.data);
        const auto record = m.expert_records.bytes / kMoeExperts;
        if (base % 256 != 0 || record % 256 != 0 || m.expert_records.bytes % kMoeExperts != 0)
            throw std::logic_error("Qwen4 MTP expert records are not 256-byte aligned");
        std::array<std::uint64_t, kMoeExperts> table{};
        for (std::size_t i = 0; i < table.size(); ++i) table[i] = base + i * record;
        mtp_expert_table_ = std::make_unique<DeviceBuffer>(sizeof(table));
        check_hip(hipMemcpy(mtp_expert_table_->data(), table.data(), sizeof(table),
                            hipMemcpyHostToDevice),
                  "upload Qwen4 MTP expert table");
        m.layer.experts.expert_table = Tensor(mtp_expert_table_->data(), DType::I64, {kMoeExperts});
    }
}

void Forward::mtp_stem(const Tensor& ids, const Weight& table, const Tensor& residual,
                       const Tensor& lead, const Tensor* lead_slots, int width, int first,
                       Tensor& out) {
    const auto& m = *model_.mtp;
    const int t   = out.ne[2];
    auto scope    = work_.scope();
    auto s        = allocate_mtp_stem(work_, t);
    ops::embedding(ids, table, s.embedding, stream_);
    ops::qwen4_mtp_embedding_norm(s.embedding, m.embedding_norm, kRmsEpsilon, s.normed_embedding,
                                  stream_);
    ops::linear(s.normed_embedding, m.embedding_projection, s.projected_embedding, stream_);
    ops::qwen4_mtp_hidden_norm(residual, lead, lead_slots, m.hidden_norm, width, first, kRmsEpsilon,
                               s.normed_hidden, stream_);
    // One projection for all four streams.
    auto streams = out.view({kHidden, ops::kHyperConnectionStreams * t});
    ops::linear(s.normed_hidden.view({kHidden, ops::kHyperConnectionStreams * t}),
                m.hidden_projection, streams, stream_);
    ops::qwen4_mtp_stem_add(out, s.projected_embedding, out, stream_);
}

void Forward::mtp_history(const Chunk& c, const Tensor& ids, const Weight& table,
                          const Tensor& lead, const Tensor* lead_slots, QsaAppendBatch& append) {
    const auto& m = *model_.mtp;
    const int t   = c.tokens();
    auto k        = layout_.mtp_k.bind(storage()).slice(1, 0, t);
    auto v        = layout_.mtp_v.bind(storage()).slice(1, 0, t);
    auto index_k  = layout_.mtp_index_k.bind(storage()).slice(1, 0, t);
    // Only K, V and the index key are stored: no attention readout, MoE or head.
    const int group = t <= kMtpHistoryColumns ? t : kMtpHistoryColumns;
    for (int first = 0; first < t; first += group) {
        const int n = std::min(group, t - first);
        auto scope  = work_.scope();
        auto s      = allocate_mtp_history(work_, n);
        mtp_stem(ids.slice(0, first, n), table, c.residual, lead, lead_slots, c.width, first,
                 s.residual);
        ops::hyper_connection_read(s.residual, m.layer.mixer_connection, s.input, s.write_scale,
                                   work_, stream_);
        auto k_part = k.slice(1, first, n), v_part = v.slice(1, first, n);
        auto index = index_k.slice(1, first, n);
        ops::attn_input_proj(s.input, m.attention.query_key_gate_value, s.q, s.gate, k_part, v_part,
                             stream_);
        ops::bf16_projection(s.input, m.attention.index_key, index, stream_);
    }
    const auto kv_shape = {kQsaHeadDim, kQsaKvHeads, c.width, c.rows};
    append.append_layer(kMtpQsaLayer, k.view(kv_shape), v.view(kv_shape),
                        index_k.view({kQsaIndexHeadDim, c.width, c.rows}), m.attention.key_norm,
                        m.attention.index_key_norm);
    mark("MTP history");
}

void Forward::retain_mtp_hidden(const Tensor& residual_column, int lane) {
    const auto dst = state_.mtp_hidden_.slice(2, lane, 1);
    check_hip(hipMemcpyAsync(dst.data, residual_column.data, dst.bytes(), hipMemcpyDeviceToDevice,
                             stream_),
              "retain Qwen4 MTP hidden");
}

Forward::~Forward() noexcept {
    drain_or_abort(stream_);
    if (model_.fitq_dense != nullptr) model_.fitq_dense->bind_scratch({}, 0);
}

Forward::Chunk Forward::chunk(int width, int rows, int prefill_lane) const {
    const int t = width * rows;
    return {width,
            rows,
            prefill_lane,
            layout_.residual.bind(storage()).slice(2, 0, t),
            layout_.input.bind(storage()).slice(1, 0, t),
            layout_.output.bind(storage()).slice(1, 0, t),
            layout_.write_scale.bind(storage()).slice(1, 0, t),
            {},
            {},
            {}};
}

Tensor Forward::state_slots(int rows) const {
    return layout_.state_slots.bind(storage()).slice(0, 0, rows);
}

QsaAppendWorkspace Forward::append_workspace(int width, int rows) const {
    return {.host_lanes   = {static_cast<ops::QsaAppendLane*>(append_lanes_.data()),
                             static_cast<std::size_t>(rows)},
            .host_results = {static_cast<ops::QsaAppendResult*>(append_results_.data()),
                             static_cast<std::size_t>(rows)},
            .panel = {.slots =
                          Tensor(layout_.qsa_slots.bind(storage()).data, DType::I32, {width, rows}),
                      .positions = Tensor(layout_.qsa_positions.bind(storage()).data, DType::I32,
                                          {width, 3, rows}),
                      .lanes     = static_cast<ops::QsaAppendLane*>(
                          layout_.append_lane.bind(storage()).data),
                      .results = static_cast<ops::QsaAppendResult*>(
                          layout_.append_result.bind(storage()).data)},
            .represented_k = Tensor(layout_.represented_k.bind(storage()).data, DType::BF16,
                                    {kQsaHeadDim, kQsaKvHeads, width, rows})};
}

void Forward::prefill_chunk(int lane, std::span<const std::int32_t> tokens, bool retain_tail) {
    if (tokens.empty() || tokens.size() > static_cast<std::size_t>(max_chunk_) ||
        std::ranges::any_of(tokens, invalid_token)) {
        throw std::invalid_argument(
            "Qwen4 prefill: expected one bounded, nonempty chunk of text tokens");
    }
    run_chunk(lane, tokens, nullptr, retain_tail);
}

std::vector<float> Forward::score(int lane, std::span<const std::int32_t> tokens,
                                  const PrefillTrace* trace, std::span<TokenId> argmax) {
    if (!argmax.empty() && argmax.size() + 1 != tokens.size()) {
        throw std::invalid_argument("Qwen4 score: invalid argmax output extent");
    }
    if (tokens.size() < 2) {
        throw std::invalid_argument("Qwen4 score: expected at least two tokens");
    }
    const auto inputs  = tokens.first(tokens.size() - 1);
    const auto targets = tokens.subspan(1);
    if (std::ranges::any_of(tokens, invalid_token)) {
        throw std::invalid_argument("Qwen4 score: token is outside the text domain");
    }
    if (inputs.size() > kMaxContext) throw std::out_of_range("Qwen4 score: context exhausted");
    state_.check_append(lane, static_cast<int>(inputs.size()));
    std::vector<float> result(inputs.size());
    for (std::size_t first = 0; first < result.size();) {
        const auto t = std::min(result.size() - first, static_cast<std::size_t>(max_chunk_));
        run_chunk(lane, inputs.subspan(first, t), trace, false, targets.subspan(first, t),
                  std::span(result).subspan(first, t),
                  argmax.empty() ? argmax : argmax.subspan(first, t));
        first += t;
    }
    return result;
}

void Forward::run_chunk(int lane, std::span<const std::int32_t> tokens, const PrefillTrace* trace,
                        bool retain_tail, std::span<const std::int32_t> targets,
                        std::span<float> logprobs, std::span<TokenId> argmax) {
    if (!experts_.placed()) {
        throw std::logic_error("Qwen4 Forward requires completed resident expert placement");
    }
    const int first = state_.position(lane);
    const int t     = static_cast<int>(tokens.size());
    state_.check_append(lane, t);
    auto& member         = state_.members_[lane];
    bool ingress_queued  = false;
    bool writes_possible = false;
    try {
        feeder_.begin(lane, tokens, t);
        const auto stage = ops::stage_embedding_rows(
            tokens, model_.embedding,
            {static_cast<std::byte*>(embedding_stage_.data()), embedding_stage_.size()});
        auto* embedding = layout_.embedding_image.bind(storage()).data;
        ingress_queued  = true;
        state_.materialize_append(lane, t);
        check_hip(hipMemcpyAsync(embedding, embedding_stage_.data(), stage.bytes,
                                 hipMemcpyHostToDevice, stream_),
                  "upload staged embedding");
        const auto staged = ops::staged_embedding(stage, model_.embedding, embedding);
        auto c            = chunk(t, 1, lane);
        c.writes_possible = &writes_possible;
        const int tap_count =
            spec_ && spec_->drafter && targets.empty() ? std::min(t, kDflashWindow) : 0;
        if (tap_count) {
            flush_prefill_taps(lane); // ordered before the suffix can advance the ring
            c.taps = spec_->feature_panel(tap_count);
        }
        ops::embedding(staged.slots, staged.table, c.input, stream_);
        ops::hyper_connection_broadcast(c.input, c.residual, stream_);

        const auto count  = static_cast<std::uint32_t>(t);
        const auto work   = append_workspace(t, 1);
        const auto& panel = work.panel;
        const QsaAppendRequest request{&*member.qsa, count};
        QsaAppendBatch append(*state_.qsa_, std::span{&request, 1}, work);
        // Text uses the absolute logical slot for all three MRoPE axes.
        auto* positions = static_cast<std::int32_t*>(positions_stage_.data());
        for (int i = 0; i < t; ++i) positions[i] = first + i;
        const auto bytes = panel.slots.bytes();
        check_hip(
            hipMemcpyAsync(panel.slots.data, positions, bytes, hipMemcpyHostToDevice, stream_),
            "upload prefill QSA slots");
        for (int axis = 0; axis < 3; ++axis) {
            auto* dst = static_cast<std::byte*>(panel.positions.data) + bytes * axis;
            check_hip(hipMemcpyAsync(dst, positions, bytes, hipMemcpyHostToDevice, stream_),
                      "upload prefill QSA positions");
        }

        check_hip(hipMemcpyAsync(state_slots(1).data, &lane, sizeof(lane), hipMemcpyHostToDevice,
                                 stream_),
                  "upload prefill lane index");
        const auto ple_slot = feeder_.committed_conv_slot(lane);
        if (spec_) {
            const auto dst = spec_->in(offsetof(Speculation::Ingress, ple), {1});
            check_hip(
                hipMemcpyAsync(dst.data, &ple_slot, dst.bytes(), hipMemcpyHostToDevice, stream_),
                "upload prefill PLE slot");
            c.ple_slots = dst;
        }
        const int max_visible = qsa_prefill_envelope(first + t, state_.context_, select_budget_);
        enqueue_layers(c, 0, kPleLayer, {}, &append, panel, max_visible, first, trace);
        // The asynchronous gather overlaps embedding and the pre-PLE layer. Ingress is
        // outside both enqueue segments; a replay can order the same fixed-address panel
        // before the second segment without capturing a host wait or a rotating frame.
        auto ple_rows = layout_.ple_rows.bind(storage()).slice(2, 0, t);
        uploads_.upload(feeder_, 0, ple_rows, stream_);
        static_cast<void>(feeder_.begin_part_forward(0));
        enqueue_layers(c, kPleLayer, kLayers, ple_rows, &append, panel, max_visible, first, trace);
        if (model_.mtp) {
            mtp_history(c, staged.slots, staged.table, state_.mtp_hidden_.slice(2, lane, 1),
                        nullptr, append);
            retain_mtp_hidden(c.residual.slice(2, t - 1, 1), lane);
        }
        append.enqueue_results();
        if (!targets.empty()) {
            score_chunk(c.residual, targets, logprobs, first, trace, argmax);
        } else if (retain_tail) {
            const auto logits = head(c.residual, t - 1, 1);
            check_hip(hipMemcpyAsync(state_.tail_logits_.slice(1, lane, 1).data, logits.data,
                                     logits.bytes(), hipMemcpyDeviceToDevice, stream_),
                      "retain prefill tail");
        }
        if (tap_count) append_prefill_taps(first + t - tap_count, tap_count);
        check_hip(hipStreamSynchronize(stream_), "complete Qwen4 prefill chunk");
        append.finish(std::span{&count, 1});
        if (!member.qsa->healthy()) {
            const auto& result = work.host_results.front();
            std::ostringstream message;
            message << "Qwen4 QSA append failed: start=" << first << " requested=" << count
                    << " returned=" << result.count << " status=0x" << std::hex << result.status;
            throw RequestError(RequestErrorKind::Unavailable, message.str());
        }
        feeder_.commit_prefill();
        member.tail_ready = retain_tail;
    } catch (...) {
        if (ingress_queued) drain_or_abort(stream_);
        // A worker/staging/ingress failure did not touch the old continuation. Once GDN
        // can have advanced in place the old image is no longer a valid retry point.
        if (writes_possible) member.healthy = false;
        feeder_.cancel();
        throw;
    }
}

void Forward::enqueue_decode(int rows, QsaAppendBatch& append, const ops::QsaAppendPanel& panel,
                             bool* writes_possible) {
    auto c            = chunk(1, rows, -1);
    c.writes_possible = writes_possible;
    const auto ids    = layout_.score_targets.bind(storage()).slice(0, 0, rows);
    ops::embedding(ids, model_.embedding, c.input, stream_);
    ops::hyper_connection_broadcast(c.input, c.residual, stream_);
    mark("embedding+broadcast");
    const auto ple_rows = layout_.ple_rows.bind(storage()).slice(2, 0, rows);
    enqueue_layers(c, 0, kLayers, ple_rows, &append, panel, state_.context_, 0, nullptr);
    if (model_.mtp) {
        const auto slots = state_slots(rows);
        mtp_history(c, ids, model_.embedding, state_.mtp_hidden_, &slots, append);
    }
    static_cast<void>(head(c.residual, 0, rows));
}

void Forward::capture_decode_graphs() {
    if (!decode_graphs_.empty()) throw std::logic_error("Qwen4 decode graphs already prepared");
    // Capture needs bound rows for descriptor validation, not mapped pages or initialized state.
    // No dummy operation is replayed, and no capture member is retained by the executable.
    std::array<std::optional<QsaLane>, kMaxLanes> capture_lanes;
    std::array<QsaAppendRequest, kMaxLanes> requests{};
    try {
        for (int row = 0; row < state_.lanes_; ++row) {
            auto& lane = capture_lanes[row].emplace(*state_.qsa_, 1);
            lane.bind_row(row);
            requests[row] = {&lane, 0};
        }
        const auto members = std::span(requests).first(state_.lanes_);
        if (spec_) {
            capture_spec_graphs(members);
        } else {
            for (int b = 1; b <= state_.lanes_; ++b) {
                const auto work = append_workspace(1, b);
                decode_graphs_.push_back(std::make_unique<QsaAppendGraph>(
                    *state_.qsa_, members.first(b), work,
                    [&](QsaAppendBatch& append) { enqueue_decode(b, append, work.panel); }));
            }
        }
        // The last companion selection upload may report OOM only at completion. Let the
        // capacity solver see that status before any bound lane enters its noexcept destructor.
        check_hip(hipStreamSynchronize(stream_), "complete Qwen4 decode graph upload");
    } catch (...) {
        drain_or_abort(stream_);
        throw;
    }
}

void Forward::clear_decode_graphs() {
    drain_or_abort(stream_);
    if (spec_) {
        for (auto& arm : spec_->graphs) arm.clear();
        for (auto& width : spec_->context_graphs) width.clear();
    }
    decode_graphs_.clear();
}

DecodeResult Forward::decode(std::span<const DecodeRow> rows, DecodeExecution execution,
                             DecodeTrace* trace, int bad_qsa_row, const DecodeEpilogue& epilogue) {
    if (!experts_.placed() || decode_graphs_.size() != static_cast<std::size_t>(state_.lanes_))
        throw std::logic_error("Qwen4: decode requires a prepared Program");
    if (rows.empty() || rows.size() > static_cast<std::size_t>(state_.lanes_))
        throw std::invalid_argument("Qwen4: invalid compact batch size");
    const int b = static_cast<int>(rows.size());
    auto* lanes = static_cast<std::int32_t*>(decode_ingress_.data());
    auto* ids   = lanes + b;
    std::array<bool, kMaxLanes> seen{};
    for (int i = 0; i < b; ++i) {
        const auto [lane, token] = rows[i];
        state_.check_append(lane, 1);
        if (seen[lane] || invalid_token(token))
            throw std::invalid_argument("Qwen4 decode: duplicate lane or invalid input token");
        seen[lane] = true;
        lanes[i]   = lane;
        ids[i]     = token;
    }

    const auto work   = append_workspace(1, b);
    const auto& panel = work.panel;
    auto* positions   = static_cast<std::int32_t*>(positions_stage_.data());
    auto* slots       = ids + b;
    std::array<QsaAppendRequest, kMaxLanes> requests{};
    auto host_rows = std::span(static_cast<std::uint8_t*>(decode_ple_rows_.data()),
                               rows.size() * kNgramTokenBytes);
    // Ordinary decode keeps one in-place PLE image at the lane index. The feeder's
    // speculative circular slot selectors are irrelevant to this W=1 transition.
    DecodeResult result{.logits = layout_.logits.bind(storage()).slice(1, 0, b)};
    const auto gather_start =
        trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto ple =
        feeder_.gather_proposals({lanes, rows.size()}, {ids, rows.size()}, 1, host_rows);
    if (trace)
        trace->gather_ms += std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - gather_start)
                                .count();
    std::array<PleRowFeeder::ProposalResolution, kMaxLanes> resolutions{};
    bool eager_writes_possible = false;
    std::optional<QsaAppendBatch> append;
    trace_ = trace;
    try {
        mark(nullptr);
        for (int i = 0; i < b; ++i) {
            state_.materialize_append(lanes[i], 1);
            slots[i] = state_.position(lanes[i]);
            std::fill_n(positions + 3 * i, 3, slots[i]);
            if (i == bad_qsa_row) slots[i] = -1; // private qualification: device row-status path
            requests[i] = {&state_.active(lanes[i]), 1};
        }
        append.emplace(*state_.qsa_, std::span(requests).first(b), work);
        const auto copy = [&](const Tensor& dst, const void* src) {
            check_hip(hipMemcpyAsync(dst.data, src, dst.bytes(), hipMemcpyHostToDevice, stream_),
                      "upload decode ingress");
        };
        copy(state_slots(b), lanes);
        copy(layout_.score_targets.bind(storage()).slice(0, 0, b), ids);
        copy(panel.slots, slots);
        copy(panel.positions, positions);
        copy(layout_.ple_rows.bind(storage()).slice(2, 0, b), host_rows.data());
        mark("decode ingress");
        if (execution == DecodeExecution::Graph)
            append->submit(*decode_graphs_[b - 1]);
        else
            enqueue_decode(b, *append, panel, &eager_writes_possible);
        feeder_.settle();
        for (int i = 0; i < b; ++i) {
            const auto src = result.logits.slice(1, i, 1);
            const auto dst = state_.tail_logits_.slice(1, lanes[i], 1);
            check_hip(
                hipMemcpyAsync(dst.data, src.data, src.bytes(), hipMemcpyDeviceToDevice, stream_),
                "retain decode tail");
            if (model_.mtp)
                retain_mtp_hidden(layout_.residual.bind(storage()).slice(2, i, 1), lanes[i]);
        }
        mark("tail copy");
        append->enqueue_results();
        mark("QSA completion/readback");
        if (epilogue) epilogue(result.logits);
        drain_or_abort(stream_);
        std::array<std::uint32_t, kMaxLanes> accept{};
        std::fill_n(accept.begin(), b, 1U);
        append->finish(std::span(accept).first(b));
        if (route_profile_) route_profile_->record(1, b);
        for (int i = 0; i < b; ++i) {
            const bool ok     = state_.healthy(lanes[i]);
            result.healthy[i] = state_.members_[lanes[i]].tail_ready = ok;
            resolutions[i]                                           = {ok ? 1 : 0, !ok};
        }
    } catch (...) {
        trace_ = nullptr;
        drain_or_abort(stream_);
        const bool unresolved_writes =
            eager_writes_possible || (append && append->writes_possible());
        append.reset();
        for (int i = 0; i < b; ++i) {
            if (unresolved_writes) state_.members_[lanes[i]].healthy = false;
            resolutions[i] = {0, unresolved_writes};
        }
        feeder_.resolve_decode(ple, std::span(resolutions).first(b));
        throw;
    }
    trace_ = nullptr;
    feeder_.resolve_decode(ple, std::span(resolutions).first(b));
    feeder_.settle();
    return result;
}

void Forward::enqueue_layers(Chunk& c, int begin, int end, const Tensor& ple_rows,
                             QsaAppendBatch* qsa, const ops::QsaAppendPanel& panel, int max_visible,
                             int trace_first, const PrefillTrace* trace) {
    for (int layer = begin; layer < end; ++layer) {
        if (layer == kPleLayer) {
            settle_inject(c); // PLE updates the residual itself
            ple(c, ple_rows);
            mark("PLE projections/inject");
            if (trace != nullptr && trace->after_ple) {
                trace->after_ple(c.residual, trace_first, stream_);
            }
        }
        const auto& weights = model_.layers.at(static_cast<std::size_t>(layer));
        connect(c, weights.mixer_connection);
        capture_tap(layer, c);
        if (is_qsa_layer(layer)) {
            qsa_mixer(layer, c, *qsa, panel, max_visible);
        } else {
            gdn_mixer(layer, c);
        }
        c.inject_pending = true;
        moe(layer, c);
        if (trace != nullptr) settle_inject(c);
        if (trace != nullptr && trace->after_layer) {
            trace->after_layer(layer, c.residual, trace_first, stream_);
        }
    }
    settle_inject(c); // the residual is complete at every segment boundary
}

void Forward::connect(Chunk& c, const ops::HyperConnectionWeights& weights) {
    if (c.inject_pending) {
        c.inject_pending = false;
        ops::hyper_connection_inject_read(c.residual, c.output, weights, c.input, c.write_scale,
                                          {hc_chain_.data(), hc_chain_.size()}, work_, stream_);
    } else {
        ops::hyper_connection_read(c.residual, weights, c.input, c.write_scale, work_, stream_);
    }
    mark("hyper-connection");
}

void Forward::settle_inject(Chunk& c) {
    if (!c.inject_pending) return;
    c.inject_pending = false;
    ops::hyper_connection_inject(c.residual, c.output, c.write_scale, c.residual, stream_);
    mark("hyper-connection");
}

void Forward::ple(Chunk& c, const Tensor& rows) {
    auto scope = work_.scope();
    auto s     = allocate_ple(work_, c.tokens());
    ops::ple_decode_rows(rows, s.embedding, stream_);
    ops::bf16_projection(s.embedding, model_.ple.key_projection, s.key, stream_);
    ops::bf16_projection(s.embedding, model_.ple.value_projection, s.value, stream_);
    const auto& w    = model_.ple.inject;
    auto residual    = c.residual.view({kHidden, ops::kHyperConnectionStreams, c.width, c.rows});
    const auto key   = s.key.view({kPleKeyRows, c.width, c.rows});
    const auto value = s.value.view({kPleValueRows, c.width, c.rows});
    const ops::PleWeights weights{w.norm_key, w.norm_query, w.norm_conv, w.conv};
    if (c.valid.data) {
        ops::ple_inject_snapshot(residual, key, value, weights, state_.ple_history_, c.valid,
                                 c.ple_slots, feeder_.conv_slots_per_lane(), work_, stream_);
    } else {
        ops::ple_inject(residual, key, value, weights, state_.ple_history_, {},
                        c.ple_slots.data ? c.ple_slots : state_slots(c.rows), work_, stream_);
    }
}

bool Forward::dense_a8(const Chunk& c) const {
    return dense_a8_ && !c.decode() && !c.valid.data && c.tokens() >= ops::kA8ProjectionMinTokens;
}

void Forward::mixer_output(Chunk& c, const Tensor& x, const Weight& w) {
    if (!dense_a8(c)) return ops::linear(x, w, c.output, stream_);
    auto encoded = work_.scope();
    ops::a8_projection(
        x, w, std::span{&c.output, 1U},
        work_.alloc_bytes(ops::a8_projection_workspace_bytes(c.tokens(), kMixerOutputColumns)),
        stream_);
}

void Forward::gdn_mixer(int layer, Chunk& c) {
    const auto index = static_cast<std::size_t>(gdn_index(layer));
    const auto& w    = model_.gdn.at(index);
    auto scope       = work_.scope();
    const int t      = c.tokens();
    auto s           = allocate_gdn(work_, t);
    const auto slots = state_slots(c.rows);
    GdnReplayRecordLayer record;
    if (c.valid.data) {
        record = spec_->record_bank(c.width).layer(static_cast<int>(index), c.rows);
        auto q = s.q.view({kGdnKeyDim, c.width, c.rows});
        auto k = s.k.view({kGdnKeyDim, c.width, c.rows});
        auto v = s.v.view({kGdnValueDim, c.width, c.rows});
        auto z = s.z.view({kGdnValueDim, c.width, c.rows});
        ops::gdn_input_proj_conv_record(c.input.view({kHidden, c.width, c.rows}),
                                        w.query_key_value_z, w.convolution, state_.gdn_.conv[index],
                                        c.valid, slots, record.conv, q, k, v, z, stream_);
    } else if (c.decode()) {
        auto q = s.q.view({kGdnKeyDim, 1, t});
        auto k = s.k.view({kGdnKeyDim, 1, t});
        auto v = s.v.view({kGdnValueDim, 1, t});
        auto z = s.z.view({kGdnValueDim, 1, t});
        if (c.writes_possible) *c.writes_possible = true;
        ops::gdn_input_proj_conv_snapshot(c.input.view({kHidden, 1, t}), w.query_key_value_z,
                                          w.convolution, state_.gdn_.conv[index], {}, slots, slots,
                                          q, k, v, z, work_, stream_);
    } else {
        auto history = state_.gdn_.conv_slot(static_cast<std::uint32_t>(index), c.prefill_lane);
        if (c.writes_possible) *c.writes_possible = true;
        auto encoded = work_.scope();
        ops::gdn_input_proj_conv(
            c.input, w.query_key_value_z, w.convolution, history, s.q, s.k, s.v, s.z, work_,
            stream_,
            dense_a8(c) ? work_.alloc_bytes(ops::a8_projection_workspace_bytes(t, kHidden))
                        : DeviceSpan{});
    }
    mark("GDN input projection/conv");
    ops::bf16_projection(c.input, w.gate_projection, s.gates, stream_);
    ops::gdn_gating_packed(s.gates, w.a_log, w.dt_bias, s.decay, s.beta, stream_);
    const auto q_shape = {kGdnHeadDim, kGdnKeyHeads, c.width, c.rows};
    const auto v_shape = {kGdnHeadDim, kGdnValueHeads, c.width, c.rows};
    const float scale  = 1.0F / std::sqrt(static_cast<float>(kGdnHeadDim));
    if (c.valid.data) {
        const auto gates = {kGdnValueHeads, c.width, c.rows};
        auto core        = s.core.view(v_shape);
        ops::gated_delta_net_replay_record(s.q.view(q_shape), s.k.view(q_shape), s.v.view(v_shape),
                                           s.decay.view(gates), s.beta.view(gates), scale,
                                           state_.gdn_.recurrent[index], c.valid, slots, record.key,
                                           record.value, record.gate, core, stream_);
    } else if (c.decode()) {
        const auto gates = {kGdnValueHeads, 1, t};
        auto core        = s.core.view(v_shape);
        ops::gated_delta_net_snapshot(s.q.view(q_shape), s.k.view(q_shape), s.v.view(v_shape),
                                      s.decay.view(gates), s.beta.view(gates), scale, true,
                                      state_.gdn_.recurrent[index], {}, slots, slots, core,
                                      stream_);
    } else {
        auto recurrent =
            state_.gdn_.recurrent_slot(static_cast<std::uint32_t>(index), c.prefill_lane);
        ops::gated_delta_net(s.q.view(q_shape), s.k.view(q_shape), s.v.view(v_shape), s.decay,
                             s.beta, scale, true, recurrent, s.core, work_, stream_);
    }
    ops::gated_rmsnorm(s.core, w.norm, s.z.view({kGdnHeadDim, kGdnValueHeads, t}),
                       ops::RmsNormGate::Sigmoid, kRmsEpsilon, s.normed, stream_);
    mark("GDN gates/recurrence/norm");
    mixer_output(c, s.normed.view({kMixerOutputColumns, t}), w.output);
    mark("GDN output projection");
}

void Forward::qsa_mixer(int layer, Chunk& c, QsaAppendBatch& append,
                        const ops::QsaAppendPanel& panel, int max_visible_tokens) {
    const int index = qsa_index(layer);
    const auto& w   = model_.qsa.at(static_cast<std::size_t>(index));
    auto scope      = work_.scope();
    auto s          = allocate_qsa(work_, c.tokens(), select_budget_);
    if (dense_a8(c)) {
        auto encoded = work_.scope();
        const Tensor outputs[]{s.q, s.k, s.gate, s.v};
        ops::a8_projection(
            c.input, w.query_key_gate_value, outputs,
            work_.alloc_bytes(ops::a8_projection_workspace_bytes(c.tokens(), kHidden)), stream_);
    } else {
        ops::attn_input_proj(c.input, w.query_key_gate_value, s.q, s.gate, s.k, s.v, stream_);
    }
    mark("QSA input projection");
    ops::bf16_projection(c.input, w.index_key, s.index_k, stream_);
    // The append Op owns core K's norm/RoPE/codec and seals the BF16 index key sidecar.
    const auto kv_shape = {kQsaHeadDim, kQsaKvHeads, c.width, c.rows};
    append.append_layer(index, s.k.view(kv_shape), s.v.view(kv_shape),
                        s.index_k.view({kQsaIndexHeadDim, c.width, c.rows}), w.key_norm,
                        w.index_key_norm);
    mark("QSA index key/append");
    const auto ids =
        s.selected_ids.view({ops::qsa_selected_capacity(select_budget_), c.width, c.rows});
    const auto counts = s.selected_count.view({c.width, c.rows});
    ops::bf16_projection(c.input, w.index_query, s.index_q, stream_);
    {
        auto select      = work_.scope();
        const auto bytes = ops::qsa_index_select_workspace_bytes(
            c.width, c.rows, max_visible_tokens, select_budget_);
        const auto scratch = bytes != 0 ? work_.alloc_bytes(bytes) : DeviceSpan{};
        append.select_layer(
            index, s.index_q.view({kQsaIndexHeadDim, ops::kQsaIndexQueryHeads, c.width, c.rows}),
            w.index_query_norm, max_visible_tokens, ids, counts, scratch, select_budget_,
            block_score_bf16_ ? ops::QsaBlockScore::Bf16 : ops::QsaBlockScore::Fp32);
    }
    mark("QSA index query/select");
    {
        auto attention     = work_.scope();
        const auto pending = append.pending_read(index, 0);
        if (!pending.valid_for(stream_)) throw std::logic_error("Qwen4 QSA attention: stale layer");
        const auto scratch = work_.alloc_bytes(ops::qsa_selected_attention_workspace_bytes(
            c.width, c.rows, max_visible_tokens, select_budget_));
        const auto shape   = {kQsaHeadDim, Geometry::qsa_query_heads, c.width, c.rows};
        ops::qsa_selected_attention(s.q.view(shape), w.query_norm, panel, pending.layer(),
                                    select_budget_, max_visible_tokens, ids, counts,
                                    s.attention.view(shape), scratch, stream_);
    }
    ops::sigmoid_mul(s.gate, s.attention, stream_);
    mark("QSA selected attention/gate");
    mixer_output(c, s.attention, w.output);
    mark("QSA output projection");
}

void Forward::moe(int layer, Chunk& c) {
    const auto& w = model_.layers.at(static_cast<std::size_t>(layer));
    connect(c, w.moe_connection);
    auto scope = work_.scope();
    auto s     = allocate_moe(work_, c.tokens());
    ops::bf16_projection(c.input, w.moe_control, s.control, stream_);
    ops::moe_route(s.control, s.expert_ids, s.route_weights, s.shared_scale, c.valid,
                   c.valid.data ? c.width : 1, stream_);
    mark("MoE router");
    if (c.decode() && route_profile_) route_profile_->enqueue(layer, s.expert_ids, stream_);
    ops::moe_experts(c.input, s.expert_ids, s.route_weights, s.shared_scale, w.experts,
                     c.decode() ? ops::MoeActivationProfile::A16 : profile_, c.output, work_,
                     stream_);
    mark("MoE routed+shared");
    c.inject_pending = true;
}

Tensor Forward::head(const Tensor& residual, int first, int count) {
    auto x      = layout_.input.bind(storage()).slice(1, 0, count);
    auto logits = layout_.logits.bind(storage()).slice(1, 0, count);
    Tensor no_write;
    ops::hyper_connection_read(residual.slice(2, first, count), model_.final_connection, x,
                               no_write, work_, stream_);
    mark("hyper-connection");
    ops::linear(x, model_.head, logits, stream_);
    mark("FP8 head");
    return logits;
}

void Forward::score_chunk(const Tensor& residual, std::span<const std::int32_t> targets,
                          std::span<float> logprobs, int position, const PrefillTrace* trace,
                          std::span<TokenId> argmax) {
    const auto ids     = layout_.score_targets.bind(storage());
    const auto probs   = layout_.score_logprobs.bind(storage());
    const auto enabled = layout_.score_enabled.bind(storage());
    check_hip(hipMemcpyAsync(ids.data, targets.data(), targets.size_bytes(), hipMemcpyHostToDevice,
                             stream_),
              "upload Qwen4 score labels");
    check_hip(hipMemsetAsync(enabled.data, 1, enabled.bytes(), stream_), "enable Qwen4 score rows");
    const int t = static_cast<int>(targets.size());
    for (int first = 0; first < t; first += kScoreLogitColumns) {
        const int width   = std::min(kScoreLogitColumns, t - first);
        const auto logits = head(residual, first, width);
        if (trace != nullptr && trace->logits) trace->logits(logits, position + first, stream_);
        auto output   = probs.slice(0, first, width);
        auto top_id   = layout_.score_top_id.bind(storage()).slice(1, 0, width);
        auto top_prob = layout_.score_top_logprob.bind(storage()).slice(1, 0, width);
        ops::token_logprobs(logits, ids.slice(0, first, width), enabled, nullptr, nullptr,
                            kTokenDomain, output, top_id, top_prob, stream_);
        if (!argmax.empty()) {
            check_hip(hipMemcpyAsync(argmax.data() + first, top_id.data, width * sizeof(TokenId),
                                     hipMemcpyDeviceToHost, stream_),
                      "read Qwen4 score argmax");
        }
    }
    check_hip(hipMemcpyAsync(logprobs.data(), probs.data, logprobs.size_bytes(),
                             hipMemcpyDeviceToHost, stream_),
              "read Qwen4 score logprobs");
}

} // namespace ninfer::targets::qwen4
