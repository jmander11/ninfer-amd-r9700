#pragma once

#include "core/decode_graph.h"
#include "core/gdn_replay_records.h"
#include "ninfer/ops/p_less_proposal_calibration.h"
#include "ninfer/ops/speculative_round.h"
#include "ninfer/ops/token_logprobs.h"
#include "targets/qwen4/impl/runtime/dflash.h"
#include "targets/qwen4/impl/runtime/forward.h"

namespace ninfer::targets::qwen4 {

struct Forward::Speculation {
    static constexpr int Columns    = kDflashWidth * kMaxLanes;
    static constexpr int Candidates = 16, Words = (kTokenDomain + 31) / 32;
    static constexpr int Top  = ops::kMaximumTopLogprobs;
    static constexpr int Grid = ops::kPLessProposalCalibrationTemperatureCount;

    struct Ingress {
        std::array<int, kMaxLanes> lanes, anchors, frontiers, valid, extents, pending, ple, report;
        std::array<int, Columns> pending_pos;
        std::array<ops::SamplingConfig, kMaxLanes> configs;
    };

    struct Egress {
        std::array<int, kMaxLanes> counts, accepted;
        std::array<TokenId, Columns> tokens; // packed [W,B]
        std::array<std::uint32_t, Columns> status;
        std::array<float, Columns> logprobs;
        std::array<TokenId, Columns * Top> top_ids;
        std::array<float, Columns * Top> top_probs;
        std::array<float, Columns * Grid> calibration;
    };

    struct Layout {
        Layout(int lanes, int width, int chunk, bool mtp);
        LayoutRegion in, out, work, records;
        TensorRegion taps, saved_taps, context_taps, prefill_positions, prefill_count;
        TensorRegion verify_ids, target, draft_ids, selector_ids, selector_q, lengths, anchors,
            masks;
        // MTP draft chain: per-step single-column append panels and the carried residual.
        TensorRegion mtp_slots, mtp_positions, mtp_step_ids, mtp_represented_k, mtp_carry;
        LayoutRegion mtp_lanes, mtp_results;
        std::size_t bytes;
        // Memory report only: the regions, and what the replay record bank holds.
        std::vector<LayoutPart> parts, record_parts;
    };

    struct Graphs {
        DecodeGraphExecutable proposal;
        std::unique_ptr<QsaAppendGraph> verify_unmasked, verify_masked;
        DecodeGraphExecutable select_masked;
    };

    Speculation(const ModelView&, int lanes, int context, int chunk, int width, hipStream_t,
                bool proposal_q, bool calibrate, bool adaptive);
    const bool mtp; // the checkpoint's MTP layer drafts; no DFlash drafter
    ~Speculation();

    [[nodiscard]] DeviceSpan storage() const { return {backing.data(), backing.size()}; }

    [[nodiscard]] Ingress& input() { return *static_cast<Ingress*>(host_in.data()); }

    [[nodiscard]] Egress& output() { return *static_cast<Egress*>(host_out.data()); }

    [[nodiscard]] Tensor in(std::size_t off, std::initializer_list<std::int32_t> shape) const {
        return {static_cast<std::byte*>(layout.in.bind(storage()).data) + off, DType::I32, shape};
    }

    [[nodiscard]] Tensor out(std::size_t off, DType type,
                             std::initializer_list<std::int32_t> shape) const {
        return {static_cast<std::byte*>(layout.out.bind(storage()).data) + off, type, shape};
    }

    [[nodiscard]] const ops::SamplingConfig* configs() const {
        return reinterpret_cast<const ops::SamplingConfig*>(
            in(offsetof(Ingress, configs), {1}).data);
    }

    [[nodiscard]] Tensor feature_panel(int columns) const {
        return layout.taps.bind(storage()).slice(1, 0, columns);
    }

    const int max_width;
    const bool calibrate, adaptive;
    Layout layout;
    DeviceBuffer backing;
    std::optional<Dflash> drafter;
    DeviceBuffer mtp_head, mtp_head_scratch; // optional 4-bit copy of the head for MTP drafts

    // DFlash always records its proposal; MTP only when it draws from the 4-bit head.
    [[nodiscard]] bool records_proposal() const { return !mtp || mtp_head.data() != nullptr; }

    WorkspaceArena work;
    // Exact-width views alias one allocation: only the pending physical arm owns it.
    std::array<std::optional<GdnReplayRecords>, kDflashWidth> records;

    [[nodiscard]] GdnReplayRecords& record_bank(int width) { return *records[width - 1]; }

    PinnedHostBuffer host_in, host_out, host_drafts, host_ple, host_masks, host_selection,
        prefill_positions;
    std::optional<PinnedHostBuffer> host_q;
    std::array<std::vector<Graphs>, kDflashWidth> graphs;
    // Independent of the new arm: append only the previously committed tap panel.
    std::array<std::vector<DecodeGraphExecutable>, kDflashWidth> context_graphs;
    std::optional<QsaAppendBatch> append;
    std::optional<PleRowFeeder::ProposalBatch> ple;
    std::array<std::exception_ptr, kMaxLanes> errors;
    std::array<int, kMaxLanes> licensed{};
    hipEvent_t ids_ready = nullptr;
    int pending_rows = 0, pending_width = 0;
};

} // namespace ninfer::targets::qwen4
