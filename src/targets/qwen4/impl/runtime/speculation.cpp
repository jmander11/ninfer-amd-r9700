#include "targets/qwen4/impl/runtime/speculation.h"

#include "core/device.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/token_logprobs.h"
#include "targets/qwen4/impl/runtime/expert_route_profile.h"
#include "targets/qwen4/impl/runtime/stream_safety.h"

#include <ninfer/targets/qwen3/frontend.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace ninfer::targets::qwen4 {
namespace {
GdnReplayRecordLayout plan_records(LayoutBuilder& l, int width, int lanes) {
    return plan_gdn_replay_records(l, {kGdnLayers, lanes, width, kGdnConvChannels, kGdnKeyHeads,
                                       kGdnValueHeads, kGdnHeadDim, kGdnHeadDim});
}
} // namespace

Forward::Speculation::Layout::Layout(int lanes, int width, int chunk) {
    LayoutBuilder l;
    const auto tensor = [&](DType type, std::initializer_list<std::int32_t> dims,
                            const char* name) { return l.add_tensor(type, dims, 256, name); };
    const int t = lanes * width, k = width - 1, prefill = std::min(chunk, kDflashWindow);
    in  = l.add(sizeof(Ingress), 256, "DFlash ingress");
    out = l.add(sizeof(Egress), 256, "DFlash egress");
    const auto scratch =
        std::max(ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, lanes),
                 k ? ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(kTokenDomain, k,
                                                                                    k, 1, lanes)
                   : std::size_t{0});
    work = l.add(scratch, 256, "DFlash acceptance workspace");
    if (k) {
        taps =
            tensor(DType::BF16, {kDflashFeatures, std::max(t, prefill)}, "DFlash next-mixer reads");
        saved_taps = tensor(DType::BF16, {kDflashFeatures, width, lanes}, "committed DFlash taps");
        context_taps      = tensor(DType::BF16, {kDflashFeatures, t}, "compact DFlash append");
        prefill_positions = tensor(DType::I32, {prefill}, "DFlash prefill positions");
        prefill_count     = tensor(DType::I32, {1}, "DFlash prefill count");
    }
    verify_ids = tensor(DType::I32, {t}, "DFlash verify IDs");
    target     = tensor(DType::I32, {t}, "DFlash target modes");
    masks      = tensor(DType::I32, {Words, width, lanes}, "DFlash hypothesis masks");
    lengths    = tensor(DType::I32, {lanes}, "DFlash acceptance lengths");
    anchors    = tensor(DType::I32, {lanes}, "DFlash acceptance anchors");
    if (k) {
        draft_ids    = tensor(DType::I32, {k * lanes}, "DFlash draft IDs");
        selector_ids = tensor(DType::I32, {Candidates, k * lanes}, "DFlash proposal support");
        selector_q   = tensor(DType::FP32, {Candidates, k * lanes}, "DFlash proposal probability");
    }
    LayoutBuilder bank;
    (void)plan_records(bank, width, lanes);
    records = l.add(bank.finish(256), 256, "DFlash GDN replay records");
    bytes   = l.finish(256);
}

Forward::Speculation::Speculation(const ModelView& model, int lanes, int context, int chunk, int w,
                                  hipStream_t stream, bool proposal_q, bool calibration,
                                  bool adaptive_draft)
    : max_width(w), calibrate(calibration), adaptive(adaptive_draft), layout(lanes, w, chunk),
      backing(layout.bytes), work(layout.work.bind(storage())), host_in(sizeof(Ingress)),
      host_out(sizeof(Egress)), host_drafts(lanes * w * sizeof(int)),
      host_ple(lanes * w * kNgramTokenBytes), host_masks(layout.masks.region.bytes),
      host_selection(lanes * sizeof(ops::SamplingConfig)),
      prefill_positions((std::min(chunk, kDflashWindow) + 1) * sizeof(int)) {
    if (!model.dflash) throw std::invalid_argument("Qwen4 DFlash requires the complete companion");
    for (int width = 1; width <= w; ++width) {
        if (width != 1 && width != w && !adaptive) continue;
        LayoutBuilder bank;
        records[width - 1].emplace(layout.records.bind(storage()),
                                   plan_records(bank, width, lanes));
    }
    if (w > 1) drafter.emplace(model, lanes, context, chunk, w, stream);
    if (proposal_q && w > 1) host_q.emplace(layout.selector_q.region.bytes);
    std::construct_at(static_cast<Ingress*>(host_in.data()));
    std::construct_at(static_cast<Egress*>(host_out.data()));
    std::uninitialized_value_construct_n(static_cast<ops::SamplingConfig*>(host_selection.data()),
                                         lanes);
    HIP_CHECK(hipMemsetAsync(backing.data(), 0, backing.size(), stream));
    HIP_CHECK(hipEventCreateWithFlags(&ids_ready, hipEventDisableTiming | hipEventBlockingSync));
}

Forward::Speculation::~Speculation() {
    for (auto& arm : graphs) arm.clear();
    for (auto& width : context_graphs) width.clear();
    (void)hipEventDestroy(ids_ready);
}

std::size_t Forward::dflash_state_bytes() const {
    return spec_ && spec_->drafter ? spec_->drafter->state_bytes() : 0;
}

std::size_t Forward::dflash_workspace_bytes() const {
    return spec_ ? spec_->layout.bytes + (spec_->drafter ? spec_->drafter->workspace_bytes() : 0)
                 : 0;
}

void Forward::enable_q4_draft_head() {
    if (spec_ && spec_->drafter) spec_->drafter->enable_q4_head();
}

void Forward::capture_tap(int layer, const Chunk& c) {
    if (!c.taps.data) return;
    for (int i = 0; i < kDflashLayers; ++i) {
        if (layer != kDflashFeatureLayers[i] + 1) continue;
        const int t          = c.taps.ne[1];
        constexpr auto bytes = kHidden * sizeof(std::uint16_t);
        auto* dst            = static_cast<std::byte*>(c.taps.data) + i * bytes;
        const auto src       = c.input.slice(1, c.tokens() - t, t);
        HIP_CHECK(hipMemcpy2DAsync(dst, kDflashLayers * bytes, src.data, bytes, bytes, t,
                                   hipMemcpyDeviceToDevice, stream_));
        break;
    }
}

void Forward::append_prefill_taps(int first, int count) {
    auto& s    = *spec_;
    auto* host = static_cast<int*>(s.prefill_positions.data());
    host[0]    = count;
    std::iota(host + 1, host + 1 + count, first);
    const auto pos =
        s.layout.prefill_positions.bind(s.storage()).slice(0, 0, count).view({count, 1});
    const auto n = s.layout.prefill_count.bind(s.storage());
    HIP_CHECK(hipMemcpyAsync(pos.data, host + 1, pos.bytes(), hipMemcpyHostToDevice, stream_));
    HIP_CHECK(hipMemcpyAsync(n.data, host, n.bytes(), hipMemcpyHostToDevice, stream_));
    s.drafter->append(s.feature_panel(count).view({kDflashFeatures, count, 1}), pos, n,
                      state_slots(1));
}

void Forward::flush_prefill_taps(int lane) {
    auto& member    = state_.members_[lane];
    const int count = member.draft_pending;
    if (!count) return;
    auto& s         = *spec_;
    auto& host      = *static_cast<Speculation::Ingress*>(s.host_in.data());
    host.pending[0] = count;
    host.lanes[0]   = lane;
    std::iota(host.pending_pos.begin(), host.pending_pos.begin() + count,
              state_.position(lane) - count);
    const auto pos   = s.in(offsetof(Speculation::Ingress, pending_pos), {count, 1});
    const auto n     = s.in(offsetof(Speculation::Ingress, pending), {1});
    const auto lanes = s.in(offsetof(Speculation::Ingress, lanes), {1});
    try {
        HIP_CHECK(hipMemcpyAsync(pos.data, host.pending_pos.data(), pos.bytes(),
                                 hipMemcpyHostToDevice, stream_));
        HIP_CHECK(
            hipMemcpyAsync(n.data, host.pending.data(), n.bytes(), hipMemcpyHostToDevice, stream_));
        HIP_CHECK(hipMemcpyAsync(lanes.data, host.lanes.data(), lanes.bytes(),
                                 hipMemcpyHostToDevice, stream_));
        const auto taps =
            s.layout.saved_taps.bind(s.storage()).slice(2, lane, 1).slice(1, 0, count);
        s.drafter->append(taps, pos, n, lanes);
        // The owning prefill chunk drains the stream on both success and failure.
        // Its separate prefill ingress does not overwrite this pinned input.
        member.draft_pending = 0;
    } catch (...) {
        member.healthy = false;
        throw;
    }
}

void Forward::enqueue_proposal(int w, int b) {
    using S              = Speculation;
    auto& s              = *spec_;
    const int k          = w - 1;
    const auto anchors   = s.in(offsetof(S::Ingress, anchors), {b});
    const auto frontiers = s.in(offsetof(S::Ingress, frontiers), {b});
    const auto valid     = s.in(offsetof(S::Ingress, valid), {b});
    const auto lanes     = s.in(offsetof(S::Ingress, lanes), {b});
    auto verify          = s.layout.verify_ids.bind(s.storage()).slice(0, 0, w * b).view({w, b});
    if (k) {
        auto drafts = s.layout.draft_ids.bind(s.storage()).slice(0, 0, k * b).view({k, b});
        auto ids =
            s.layout.selector_ids.bind(s.storage()).slice(1, 0, k * b).view({S::Candidates, k, b});
        auto q =
            s.layout.selector_q.bind(s.storage()).slice(1, 0, k * b).view({S::Candidates, k, b});
        s.drafter->propose(anchors, frontiers, valid, lanes, s.configs(), drafts, ids, q);
        ops::speculative_prepare_verify_ids(
            anchors, drafts, s.in(offsetof(S::Ingress, extents), {b}), verify, stream_);
        check_hip(hipMemcpyAsync(s.host_drafts.data(), verify.data, verify.bytes(),
                                 hipMemcpyDeviceToHost, stream_),
                  "capture DFlash proposal readback");
        check_hip(hipEventRecordWithFlags(s.ids_ready, stream_, hipEventRecordExternal),
                  "capture DFlash proposal fence");
    } else {
        check_hip(hipMemcpyAsync(verify.data, anchors.data, anchors.bytes(),
                                 hipMemcpyDeviceToDevice, stream_),
                  "capture DFlash root copy");
    }
    // This target prefix does not consume the page table or PLE rows. It runs while the
    // CPU gathers PLE rows for the exact verification IDs.
    static_assert(kPleLayer == 1 && !is_qsa_layer(0));
    auto c  = chunk(w, b, -1);
    c.valid = valid;
    ops::embedding(verify.view({w * b}), model_.embedding, c.input, stream_);
    ops::hyper_connection_broadcast(c.input, c.residual, stream_);
    enqueue_layers(c, 0, kPleLayer, {}, nullptr, {}, state_.context_, 0, nullptr);
}

void Forward::enqueue_verify(int w, int b, QsaAppendBatch& append,
                             const ops::QsaAppendPanel& panel) {
    using S     = Speculation;
    auto& s     = *spec_;
    const int t = w * b;
    auto c      = chunk(w, b, -1);
    c.valid     = s.in(offsetof(S::Ingress, valid), {b});
    c.ple_slots = s.in(offsetof(S::Ingress, ple), {b});
    if (s.drafter) c.taps = s.feature_panel(t);
    auto ple_rows = layout_.ple_rows.bind(storage()).slice(2, 0, t);
    check_hip(hipMemcpyAsync(ple_rows.data, s.host_ple.data(), ple_rows.bytes(),
                             hipMemcpyHostToDevice, stream_),
              "capture DFlash PLE rows");
    enqueue_layers(c, kPleLayer, kLayers, ple_rows, &append, panel, state_.context_, 0, nullptr);
    (void)head(c.residual, 0, t);
}

void Forward::enqueue_selection(int w, int b) {
    using S     = Speculation;
    auto& s     = *spec_;
    const int k = w - 1, t = w * b;
    const auto logits = layout_.logits.bind(storage()).slice(1, 0, t);
    const auto packed = logits.view({kVocabRows, w, b});
    auto status       = s.out(offsetof(S::Egress, status), DType::I32, {w, b});
    check_hip(hipMemsetAsync(status.data, 0, status.bytes(), stream_),
              "capture DFlash sampler status reset");
    auto tokens   = s.out(offsetof(S::Egress, tokens), DType::I32, {w, b});
    auto counts   = s.out(offsetof(S::Egress, counts), DType::I32, {b});
    auto accepted = s.out(offsetof(S::Egress, accepted), DType::I32, {b});
    auto lengths  = s.layout.lengths.bind(s.storage()).slice(0, 0, b);
    if (k) {
        auto target = s.layout.target.bind(s.storage()).slice(0, 0, t);
        ops::argmax(logits, target, kTokenDomain, s.configs(), w, stream_);
        auto anchors = s.layout.anchors.bind(s.storage()).slice(0, 0, b);
        auto ids =
            s.layout.selector_ids.bind(s.storage()).slice(1, 0, k * b).view({S::Candidates, k, b});
        auto q =
            s.layout.selector_q.bind(s.storage()).slice(1, 0, k * b).view({S::Candidates, k, b});
        auto calibration = s.out(offsetof(S::Egress, calibration), DType::FP32, {S::Grid, k, b});
        ops::speculative_accept_greedy_drafts(
            target.view({w, b}), packed,
            s.layout.draft_ids.bind(s.storage()).slice(0, 0, k * b).view({k, b}),
            s.in(offsetof(S::Ingress, extents), {b}), lengths, anchors, tokens, counts, accepted,
            kTokenDomain, s.configs(), s.work, stream_, &ids, &q,
            s.calibrate ? &calibration : nullptr);
        if (s.host_q) {
            check_hip(
                hipMemcpyAsync(s.host_q->data(), q.data, q.bytes(), hipMemcpyDeviceToHost, stream_),
                "capture DFlash selector readback");
        }
    } else {
        auto flat = tokens.view({b});
        ops::sample(logits, flat, kTokenDomain, s.configs(), lengths, ops::kSamplePurposeDecode,
                    s.work, stream_);
        const auto valid = s.in(offsetof(S::Ingress, valid), {b});
        check_hip(hipMemcpyAsync(counts.data, valid.data, counts.bytes(), hipMemcpyDeviceToDevice,
                                 stream_),
                  "capture DFlash root count");
        check_hip(hipMemsetAsync(accepted.data, 0, accepted.bytes(), stream_),
                  "capture DFlash root acceptance reset");
    }
    auto logprobs  = s.out(offsetof(S::Egress, logprobs), DType::FP32, {w, b});
    auto top       = s.out(offsetof(S::Egress, top_ids), DType::I32, {S::Top, w, b});
    auto top_probs = s.out(offsetof(S::Egress, top_probs), DType::FP32, {S::Top, w, b});
    ops::token_logprobs(packed, tokens, s.in(offsetof(S::Ingress, report), {b}), &counts, nullptr,
                        kTokenDomain, logprobs, top, top_probs, stream_);
    check_hip(hipMemcpyAsync(s.host_out.data(), s.layout.out.bind(s.storage()).data,
                             sizeof(S::Egress), hipMemcpyDeviceToHost, stream_),
              "capture DFlash verification readback");
}

void Forward::capture_spec_graphs(std::span<const QsaAppendRequest> members) {
    auto& s = *spec_;
    for (int b = 1; b <= state_.lanes_; ++b) {
        for (int w = 1; w <= s.max_width; ++w) {
            if (s.drafter) {
                using In      = Speculation::Ingress;
                auto& context = s.context_graphs[w - 1].emplace_back();
                DecodeGraphDefinition append;
                append.capture(stream_, [&] {
                    const auto taps = s.layout.context_taps.bind(s.storage()).slice(1, 0, w * b);
                    s.drafter->append(
                        taps.view({kDflashFeatures, w, b}), s.in(offsetof(In, pending_pos), {w, b}),
                        s.in(offsetof(In, pending), {b}), s.in(offsetof(In, lanes), {b}));
                });
                context.instantiate(append);
                context.upload(stream_);
            }
            if (!s.records[w - 1]) continue;
            auto& graphs = s.graphs[w - 1].emplace_back();
            DecodeGraphDefinition def;
            def.capture(stream_, [&] { enqueue_proposal(w, b); });
            graphs.proposal.instantiate(def);
            graphs.proposal.upload(stream_);
            const auto work        = append_workspace(w, b);
            graphs.verify_unmasked = std::make_unique<QsaAppendGraph>(
                *state_.qsa_, members.first(b), work, [&](QsaAppendBatch& a) {
                    enqueue_verify(w, b, a, work.panel);
                    enqueue_selection(w, b);
                });
            graphs.verify_masked = std::make_unique<QsaAppendGraph>(
                *state_.qsa_, members.first(b), work,
                [&](QsaAppendBatch& a) { enqueue_verify(w, b, a, work.panel); });
            DecodeGraphDefinition selection;
            selection.capture(stream_, [&] { enqueue_selection(w, b); });
            graphs.select_masked.instantiate(selection);
            graphs.select_masked.upload(stream_);
        }
    }
}

namespace {
constexpr auto kFullWord = ~std::uint32_t{0};
constexpr auto kLastWord = kFullWord >> ((32 - kTokenDomain % 32) % 32);

bool eligible_mask(std::span<const std::uint32_t> words, const ops::SamplingConfig& cfg) {
    for (std::size_t i = 0; i < words.size(); ++i) {
        auto word = words[i];
        for (int n = 0; n < cfg.suppressed_token_count; ++n) {
            const auto id = cfg.suppressed_tokens[n];
            if (id >= 0 && static_cast<std::size_t>(id / 32) == i)
                word &= ~(std::uint32_t{1} << (id % 32));
        }
        if (word) return true;
    }
    return false;
}
} // namespace

void Forward::upload_spec_masks(int w, std::span<const SpecRow> rows, std::span<const TokenId> ids,
                                std::span<int> safe) {
    using S       = Speculation;
    auto& s       = *spec_;
    auto* host    = static_cast<std::uint32_t*>(s.host_masks.data());
    auto* device  = static_cast<std::uint32_t*>(s.layout.masks.bind(s.storage()).data);
    auto* configs = static_cast<ops::SamplingConfig*>(s.host_selection.data());
    std::copy_n(s.input().configs.data(), rows.size(), configs);
    std::array<int, kDflashWidth> parents{};
    std::iota(parents.begin(), parents.end(), -1);
    constexpr auto bytes = S::Words * sizeof(std::uint32_t);
    std::array<int, S::Columns> uploaded{};
    int unique = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto* output = rows[i].output;
        if (!output || !output->has_token_masks()) continue;
        const int base         = static_cast<int>(i) * w;
        auto& cfg              = configs[i];
        auto* row_masks        = host + base * S::Words;
        const auto fill_prefix = [&](int n) {
            output->fill_token_masks(ids.subspan(base, n), std::span(parents).first(n),
                                     {row_masks, n * std::size_t{S::Words}});
        };
        // A later hypothesis can throw after overwriting earlier masks. Refill
        // the longest valid prefix; only a failed root fails the request.
        for (;;) {
            try {
                fill_prefix(safe[i]);
                break;
            } catch (const RequestError&) {
                if (--safe[i] == 0) {
                    s.errors[i] = std::current_exception();
                    break;
                }
            }
        }
        for (int col = 0; col < safe[i]; ++col) {
            auto words = std::span(row_masks + col * S::Words, S::Words);
            words.back() &= kLastWord;
            if (!eligible_mask(words, cfg)) {
                safe[i] = col;
                if (col == 0)
                    s.errors[i] = std::make_exception_ptr(
                        RequestError(RequestErrorKind::InvalidOutputConstraint,
                                     "Qwen4 output mask has no eligible token"));
            }
        }
        cfg.allowed_token_words         = nullptr;
        cfg.allowed_token_column_stride = 0;
        if (!safe[i]) continue;
        const auto same = [&](int a, int b) {
            return std::memcmp(host + a * S::Words, host + b * S::Words, bytes) == 0;
        };
        const auto unrestricted = [&](int column) {
            return std::all_of(host + column * S::Words, host + (column + 1) * S::Words - 1,
                               [](auto word) { return word == kFullWord; }) &&
                   host[(column + 1) * S::Words - 1] == kLastWord;
        };
        // When only a safe prefix exists, the tail needs unrestricted fallback
        // masks so the verifier can finish without licensing it for publication.
        bool broadcast = safe[i] == s.input().valid[i];
        for (int col = 1; col < safe[i] && broadcast; ++col) broadcast = same(base, base + col);
        if (broadcast && unrestricted(base)) continue;
        cfg.allowed_token_words = device + base * S::Words;
        if (!broadcast) cfg.allowed_token_column_stride = S::Words;
        std::size_t transferred = 0;
        for (int col = 0; col < (broadcast ? 1 : w); ++col) {
            const int slot = base + col;
            auto* dst      = device + slot * S::Words;
            if (col >= safe[i] || unrestricted(slot)) {
                HIP_CHECK(hipMemsetAsync(dst, 0xff, bytes, stream_));
                continue;
            }
            const auto end = uploaded.begin() + unique;
            const auto found =
                std::find_if(uploaded.begin(), end, [&](int prev) { return same(prev, slot); });
            if (found == end) {
                HIP_CHECK(hipMemcpyAsync(dst, host + slot * S::Words, bytes, hipMemcpyHostToDevice,
                                         stream_));
                uploaded[unique++] = slot;
                transferred += bytes;
            } else if (broadcast) {
                cfg.allowed_token_words = device + *found * S::Words;
            } else {
                HIP_CHECK(hipMemcpyAsync(dst, device + *found * S::Words, bytes,
                                         hipMemcpyDeviceToDevice, stream_));
            }
        }
        if (transferred) output->record_token_mask_upload(transferred);
    }
    HIP_CHECK(hipMemcpyAsync(s.in(offsetof(S::Ingress, configs), {1}).data, configs,
                             rows.size() * sizeof(*configs), hipMemcpyHostToDevice, stream_));
}

SpecResult Forward::speculate(std::span<const SpecRow> rows, int w,
                              std::span<const std::uint32_t> draft_caps, DeviceEventTimer* timer) {
    using S = Speculation;
    if (!spec_ || spec_->pending_rows || w < 1 || w > spec_->max_width || rows.empty() ||
        rows.size() > spec_->graphs[w - 1].size())
        throw std::logic_error("Qwen4: invalid speculative membership, width or unresolved round");
    auto& s     = *spec_;
    const int b = static_cast<int>(rows.size()), k = w - 1, t = w * b;
    auto& in  = s.input();
    auto& out = s.output();
    std::array<bool, kMaxLanes> seen{};
    std::array<QsaAppendRequest, kMaxLanes> requests{};
    int append_width = 0;
    for (int i = 0; i < b; ++i) {
        const auto& row = rows[i];
        state_.check_append(row.lane, 1);
        if (seen[row.lane] || row.anchor < 0 || row.anchor >= kTokenDomain || !row.output_room)
            throw std::invalid_argument("Qwen4: invalid speculative anchor or budget");
        seen[row.lane]   = true;
        const auto& lane = state_.members_[row.lane];
        in.lanes[i]      = row.lane;
        in.anchors[i]    = row.anchor;
        in.frontiers[i]  = state_.position(row.lane);
        in.pending[i]    = lane.draft_pending;
        append_width     = std::max(append_width, in.pending[i]);
        in.ple[i]        = feeder_.committed_conv_slot(row.lane);
        in.report[i]     = row.logprobs;
        in.configs[i]    = row.sampling;
        in.configs[i].nonfinite_logits =
            static_cast<std::uint32_t*>(s.out(offsetof(S::Egress, status), DType::I32, {t}).data) +
            i * w;
        in.extents[i] = static_cast<int>(std::min(static_cast<std::uint32_t>(k), draft_caps[i]));
        in.valid[i]   = in.extents[i] + 1;
        if (draft_caps[i] == 0) in.configs[i].allowed_token_column_stride = 0;
        s.errors[i] = nullptr;
    }
    const auto work   = append_workspace(w, b);
    const auto& panel = work.panel;
    auto* slots       = static_cast<int*>(positions_stage_.data());
    // One pinned panel stores slot positions; the same row is copied to each text RoPE axis.
    auto& graphs      = s.graphs[w - 1][b - 1];
    const auto upload = [&](const Tensor& dst, const void* src) {
        HIP_CHECK(hipMemcpyAsync(dst.data, src, dst.bytes(), hipMemcpyHostToDevice, stream_));
    };
    const bool masked = std::ranges::any_of(
        rows, [](const SpecRow& row) { return row.output && row.output->has_token_masks(); });
    std::array<int, kMaxLanes> safe = in.valid;
    float replay_ms                 = 0;
    try {
        upload(state_slots(b), in.lanes.data());
        for (int i = 0; i < b; ++i) {
            state_.materialize_append(in.lanes[i], in.valid[i]);
            requests[i] = {&state_.active(in.lanes[i]), static_cast<std::uint32_t>(in.valid[i])};
            std::iota(slots + i * w, slots + i * w + in.valid[i], in.frontiers[i]);
            std::fill(slots + i * w + in.valid[i], slots + (i + 1) * w, -1);
        }
        upload(panel.slots, slots);
        for (int i = 0; i < b; ++i) {
            for (int axis = 0; axis < 3; ++axis) {
                auto dest = panel.positions.slice(2, i, 1).slice(1, axis, 1);
                upload(dest, slots + i * w);
            }
        }
        std::array<int, kMaxLanes> lengths = in.frontiers;
        for (int i = 0; i < b && !k; ++i) ++lengths[i]; // same RNG position as ordinary decode
        upload(s.layout.lengths.bind(s.storage()).slice(0, 0, b), lengths.data());
        upload(s.layout.anchors.bind(s.storage()).slice(0, 0, b), in.anchors.data());
        if (timer) timer->start();
        if (append_width) {
            const auto packed = s.layout.context_taps.bind(s.storage());
            const auto saved  = s.layout.saved_taps.bind(s.storage());
            for (int i = 0; i < b; ++i) {
                if (!in.pending[i]) continue;
                const auto src = saved.slice(2, in.lanes[i], 1).slice(1, 0, in.pending[i]);
                HIP_CHECK(hipMemcpyAsync(packed.slice(1, i * append_width, in.pending[i]).data,
                                         src.data, src.bytes(), hipMemcpyDeviceToDevice, stream_));
                std::iota(in.pending_pos.begin() + i * append_width,
                          in.pending_pos.begin() + i * append_width + in.pending[i],
                          in.frontiers[i] - in.pending[i]);
            }
        }
        HIP_CHECK(hipMemcpyAsync(s.layout.in.bind(s.storage()).data, s.host_in.data(),
                                 sizeof(S::Ingress), hipMemcpyHostToDevice, stream_));
        s.append.emplace(*state_.qsa_, std::span(requests).first(b), work);
        s.append->stage_graph_ingress();
        if (append_width) s.context_graphs[append_width - 1][b - 1].launch(stream_);
        auto* staged_ids = static_cast<TokenId*>(s.host_drafts.data());
        if (!k) std::copy_n(in.anchors.data(), b, staged_ids);
        graphs.proposal.launch(stream_);
        if (k) check_hip(hipEventSynchronize(s.ids_ready), "read Qwen4 DFlash proposal IDs");
        const auto ids = std::span<const TokenId>(staged_ids, t);
        s.ple.emplace(feeder_.gather_proposals(std::span(in.lanes).first(b), ids, w,
                                               {static_cast<std::uint8_t*>(s.host_ple.data()),
                                                static_cast<std::size_t>(t) * kNgramTokenBytes},
                                               std::span(in.valid).first(b)));
        s.append->submit(masked ? *graphs.verify_masked : *graphs.verify_unmasked);
        if (masked) {
            // Matching uses the existing PLE handoff while graph B evaluates the target.
            // The stream orders selection after the head and the sparse mask uploads.
            upload_spec_masks(w, rows, ids, std::span(safe).first(b));
            graphs.select_masked.launch(stream_);
        }
        if (timer) timer->record_stop();
        feeder_.settle();
        s.append->enqueue_results();
        s.append->wait_results();
        // Only the previous, already published target prefix was appended. Keep its
        // pending descriptor on early failure; replaying that append is idempotent.
        if (s.drafter)
            for (int i = 0; i < b; ++i) state_.members_[in.lanes[i]].draft_pending = 0;
        if (timer) replay_ms = timer->elapsed_ms();
        if (route_profile_) route_profile_->record(w, b);
        for (int i = 0; i < b; ++i) {
            if (!s.append->row_complete(i)) {
                s.errors[i]   = std::make_exception_ptr(RequestError(
                    RequestErrorKind::Unavailable, "Qwen4 speculative QSA append failed"));
                s.licensed[i] = out.counts[i] = out.accepted[i] = 0;
                continue; // No sampler result is meaningful for this failed target row.
            }
            if (out.counts[i] < 1 || out.counts[i] > in.valid[i] ||
                out.accepted[i] != out.counts[i] - 1)
                throw std::logic_error("Qwen4 speculative sampler produced an invalid extent");
            s.licensed[i]       = s.errors[i] ? 0 : std::min(safe[i], out.counts[i]);
            const auto status   = std::span(out.status).subspan(i * w, in.valid[i]);
            const auto tokens   = std::span(out.tokens).subspan(i * w, s.licensed[i]);
            const auto logprobs = std::span(out.logprobs).subspan(i * w, s.licensed[i]);
            if (std::ranges::any_of(status, [](auto v) { return v != 0; }) ||
                std::ranges::any_of(tokens, [](auto id) { return id < 0 || id >= kTokenDomain; }) ||
                (in.report[i] &&
                 std::ranges::any_of(logprobs, [](float v) { return !std::isfinite(v); }))) {
                throw std::runtime_error(
                    "Qwen4 speculative sampler produced invalid logits or token");
            }
        }
    } catch (...) {
        drain_or_abort(stream_);
        const bool retire = s.append && s.append->writes_possible();
        s.append.reset();
        if (s.ple) {
            std::array<PleRowFeeder::ProposalResolution, kMaxLanes> discard{};
            for (int i = 0; i < b; ++i) discard[i].retire = retire;
            feeder_.resolve_proposals(*s.ple, std::span(discard).first(b));
            s.ple.reset();
        }
        throw;
    }
    s.pending_rows  = b;
    s.pending_width = w;
    const auto span = [](const auto& a, int n) { return std::span(a).first(n); };
    return {w,
            span(out.tokens, t),
            std::span(static_cast<const TokenId*>(s.host_drafts.data()), t),
            span(s.licensed, b),
            span(out.counts, b),
            span(out.accepted, b),
            span(in.extents, b),
            span(s.errors, b),
            span(out.calibration, s.calibrate ? b * k * S::Grid : 0),
            s.host_q ? std::span(static_cast<const float*>(s.host_q->data()), b * k * S::Candidates)
                     : std::span<const float>{},
            {span(out.logprobs, t), span(out.top_ids, t * S::Top), span(out.top_probs, t * S::Top)},
            replay_ms,
            append_width};
}

void Forward::resolve_speculation(std::span<const std::uint32_t> counts, bool settle) {
    if (!spec_ || !spec_->pending_rows ||
        counts.size() != static_cast<std::size_t>(spec_->pending_rows))
        throw std::logic_error("Qwen4: no matching speculative round");
    auto& s     = *spec_;
    auto& in    = s.input();
    const int b = s.pending_rows, w = s.pending_width;
    std::array<ops::GdnReplayFoldRow, kMaxLanes> fold{};
    std::array<PleRowFeeder::ProposalResolution, kMaxLanes> ple{};
    bool any_commit = false;
    for (int i = 0; i < b; ++i) {
        if (counts[i] > static_cast<std::uint32_t>(s.licensed[i]))
            throw std::logic_error("Qwen4: unlicensed speculative commit");
        const auto count = static_cast<int>(counts[i]);
        fold[i]          = {in.lanes[i], count};
        ple[i]           = {count, !s.append->row_complete(i)};
        any_commit |= count != 0;
    }
    if (any_commit) {
        ops::gdn_replay_fold(s.record_bank(w), state_.gdn_.all_layers_view(),
                             std::span(fold).first(b), stream_);
        for (int i = 0; i < b; ++i) {
            const int count = fold[i].commit_columns, lane = in.lanes[i];
            if (!count) continue;
            const auto logits = layout_.logits.bind(storage()).slice(1, i * w + count - 1, 1);
            HIP_CHECK(hipMemcpyAsync(state_.tail_logits_.slice(1, lane, 1).data, logits.data,
                                     logits.bytes(), hipMemcpyDeviceToDevice, stream_));
            if (s.drafter) {
                const auto src = s.feature_panel(w * b).slice(1, i * w, count);
                const auto dst = s.layout.saved_taps.bind(s.storage()).slice(2, lane, 1);
                HIP_CHECK(hipMemcpyAsync(dst.data, src.data, src.bytes(), hipMemcpyDeviceToDevice,
                                         stream_));
            }
        }
    }
    // Everything below is host bookkeeping, and the QSA results have their own fence.
    if (settle) check_hip(hipStreamSynchronize(stream_), "commit Qwen4 speculative prefix");
    s.append->finish(counts);
    feeder_.resolve_proposals(*s.ple, std::span(ple).first(b));
    std::array<int, kMaxLanes> next_lanes{}, next_tokens{};
    int next = 0;
    for (int i = 0; i < b; ++i) {
        auto& lane = state_.members_[in.lanes[i]];
        if (ple[i].retire) lane.healthy = lane.tail_ready = false;
        if (!counts[i]) continue;
        lane.tail_ready     = true;
        lane.draft_pending  = s.drafter ? static_cast<int>(counts[i]) : 0;
        next_lanes[next]    = in.lanes[i];
        next_tokens[next++] = s.output().tokens[i * w + counts[i] - 1];
    }
    s.pending_rows = 0;
    s.ple.reset();
    s.append.reset();
    if (next)
        feeder_.prefetch_anchors(std::span(next_lanes).first(next),
                                 std::span(next_tokens).first(next));
}

void Forward::abandon_speculation() {
    if (!spec_ || !spec_->pending_rows) return;
    auto& s = *spec_;
    drain_or_abort(stream_);
    s.append.reset();
    if (s.ple) {
        std::array<PleRowFeeder::ProposalResolution, kMaxLanes> rows{};
        for (int i = 0; i < s.pending_rows; ++i) rows[i].retire = true;
        feeder_.resolve_proposals(*s.ple, std::span(rows).first(s.pending_rows));
        s.ple.reset();
    }
    s.pending_rows = 0;
}

} // namespace ninfer::targets::qwen4
