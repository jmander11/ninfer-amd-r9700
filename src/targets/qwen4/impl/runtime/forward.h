#pragma once

#include "runtime/contract/types.h"
#include "runtime/generation/adaptive_draft.h"
#include "ninfer/ops/qwen4_mtp.h"
#include "ninfer/ops/sampling.h"
#include "targets/qwen4/impl/model_view.h"
#include "targets/qwen4/impl/runtime/ple_feeder_upload.h"
#include "targets/qwen4/impl/runtime/state.h"

#include <memory>

namespace ninfer {
class DeviceEventTimer;
}

namespace ninfer::targets::qwen3 {
class OutputSession;
}

namespace ninfer::targets::qwen4 {

class ResidentExperts;
class ExpertRouteProfile;

struct SpecRow {
    int lane;
    TokenId anchor;
    std::uint32_t output_room;
    ops::SamplingConfig sampling;
    const qwen3::OutputSession* output = nullptr;
    bool logprobs                      = false;
};

using DraftCandidates = std::array<runtime::AdaptiveDraftCandidate, kDflashWidth>;

struct SpecResult {
    int width;
    std::span<const TokenId> tokens;
    std::span<const TokenId> verified_inputs; // packed anchor + proposals, for state parity
    std::span<const int> counts, raw_counts, accepted, extents;
    std::span<const std::exception_ptr> errors;
    std::span<const float> calibration, proposal_q;
    runtime::RoundLogprobs logprobs;
    float replay_ms;
    int append_width;
    runtime::AdaptiveDraftChoice choice{};
};

// Borrowed device views. The observer may enqueue readback on the supplied stream.
struct PrefillTrace {
    std::function<void(int layer, const Tensor&, int first_position, hipStream_t)> after_layer;
    std::function<void(const Tensor&, int first_position, hipStream_t)> after_ple;
    std::function<void(const Tensor&, int first_position, hipStream_t)> logits;
};

struct DecodeRow {
    int lane;
    std::int32_t token;
};

struct DecodeResult {
    // BF16 [physical vocabulary, B]. Use only [0,kTokenDomain) in healthy rows.
    // Borrowed until the next forward. Retained per-lane copies are available in State.
    Tensor logits;
    std::array<bool, kMaxLanes> healthy{};
};
enum class DecodeExecution { Graph, EagerDiagnostic };
// Enqueues device consumers of the compact logits before the decode completion wait.
// Rows with failed QSA results are not licensed for publication.
using DecodeEpilogue = std::function<void(const Tensor& logits)>;

// Private qualification observer, absent from capture and uninstrumented replay.
struct DecodeTrace {
    double gather_ms = 0;
    std::function<void(const char*, hipStream_t)> mark;
};

// One shared ordered-stream layer schedule. Program owns all of its operands and the lifetime
// of the only QSA pool a submitted round may use.
class Forward {
public:
    Forward(const ModelView& model, const ResidentExperts& experts, State& state,
            PleRowFeeder& feeder, int max_chunk, ops::MoeActivationProfile profile,
            ops::QsaSelectBudget select_budget, ForwardLayout layout,
            std::optional<int> draft_tokens = {}, bool capture_proposal_q = false,
            bool calibrate = true, bool adaptive_draft = false);
    ~Forward() noexcept;
    Forward(const Forward&)            = delete;
    Forward& operator=(const Forward&) = delete;

    void capture_decode_graphs();
    void clear_decode_graphs(); // startup only, before rebinding a sizing probe's pool
    void prefill_chunk(int lane, std::span<const std::int32_t> tokens, bool retain_tail);
    [[nodiscard]] std::vector<float> score(int lane, std::span<const std::int32_t> tokens,
                                           const PrefillTrace* trace,
                                           std::span<std::int32_t> argmax = {});
    [[nodiscard]] DecodeResult decode(std::span<const DecodeRow> rows, DecodeExecution execution,
                                      DecodeTrace* trace = nullptr, int bad_qsa_row = -1,
                                      const DecodeEpilogue& epilogue = {});

    [[nodiscard]] SpecResult speculate(std::span<const SpecRow> rows, int width,
                                       std::span<const std::uint32_t> draft_caps,
                                       DeviceEventTimer* timer);
    // settle=false leaves the commit queued on the compute stream: the next round, and every
    // consumer that uses or is ordered after that stream, follows it.
    void resolve_speculation(std::span<const std::uint32_t> counts, bool settle = true);
    // Fatal shutdown/abort only: detach the owning transaction before any lane is closed.
    void abandon_speculation();
    [[nodiscard]] std::size_t dflash_state_bytes() const;
    [[nodiscard]] std::size_t dflash_workspace_bytes() const;

    [[nodiscard]] std::size_t fitq_scratch_bytes() const noexcept { return fitq_scratch_.size(); }

    // Memory report only: the speculation regions counted in the runtime figure, and the
    // device buffers that are not.
    void memory_parts(std::vector<LayoutPart>& runtime, std::vector<LayoutPart>& uncounted) const;

private:
    friend class ProgramParityAccess;
    friend class Program;
    void flush_prefill_taps(int lane);
    struct Speculation;
    void enable_low_bit_draft_head(int bits); // 4 or 2; no effect without a drafter
    int draft_head_bits_ = 0;
    void capture_spec_graphs(std::span<const QsaAppendRequest> members);
    void enqueue_proposal(int width, int rows);
    void enqueue_verify(int width, int rows, QsaAppendBatch& append,
                        const ops::QsaAppendPanel& panel);
    void enqueue_selection(int width, int rows);
    void upload_spec_masks(int width, std::span<const SpecRow>, std::span<const TokenId>,
                           std::span<int> safe);
    struct Chunk;
    void capture_tap(int layer, const Chunk& c);
    // With the MTP companion (model_.mtp). The stem pairs each token with the residual one
    // position earlier: `lead` supplies it for a row's first column (indexed through
    // lead_slots when given), the panel's own residual for the others.
    void mtp_stem(const Tensor& ids, const Weight& table, const Tensor& residual,
                  const Tensor& lead, const Tensor* lead_slots, int width, int first, Tensor& out);
    // Appends the MTP layer's K/V and index keys of every column of a finished trunk panel.
    void mtp_history(const Chunk& c, const Tensor& ids, const Weight& table, const Tensor& lead,
                     const Tensor* lead_slots, QsaAppendBatch& append);
    // K serial greedy draft steps from the lanes' committed residuals; drafts is I32 [K,B].
    void enqueue_mtp_drafts(const Tensor& anchors, const Tensor& frontiers, Tensor& drafts,
                            Tensor& selector_ids, Tensor& selector_q);
    void retain_mtp_hidden(const Tensor& residual_column, int lane);
    void append_prefill_taps(int first, int count);

    struct Chunk {
        int width, rows;
        int prefill_lane; // -1 selects compact decode
        Tensor residual, input, output, write_scale;
        Tensor valid, ple_slots, taps;
        bool* writes_possible = nullptr;
        bool inject_pending   = false; // output and write_scale still belong in the residual

        [[nodiscard]] int tokens() const { return width * rows; }

        [[nodiscard]] bool decode() const { return prefill_lane < 0; }
    };

    [[nodiscard]] Chunk chunk(int width, int rows, int prefill_lane) const;
    [[nodiscard]] QsaAppendWorkspace append_workspace(int width, int rows) const;
    void enqueue_decode(int rows, QsaAppendBatch& append, const ops::QsaAppendPanel& panel,
                        bool* writes_possible = nullptr);
    void run_chunk(int lane, std::span<const std::int32_t> tokens, const PrefillTrace* trace,
                   bool retain_tail, std::span<const std::int32_t> targets = {},
                   std::span<float> logprobs = {}, std::span<std::int32_t> argmax = {});
    void enqueue_layers(Chunk& chunk, int begin_layer, int end_layer, const Tensor& ple_rows,
                        QsaAppendBatch* qsa, const ops::QsaAppendPanel& panel,
                        int max_visible_tokens, int trace_first, const PrefillTrace* trace);
    void ple(Chunk& chunk, const Tensor& rows);
    [[nodiscard]] bool dense_a8(const Chunk& c) const;
    void mixer_output(Chunk& c, const Tensor& x, const Weight& w);
    void gdn_mixer(int layer, Chunk& chunk);
    void qsa_mixer(int layer, Chunk& chunk, QsaAppendBatch& append,
                   const ops::QsaAppendPanel& panel, int max_visible_tokens);
    void moe(int layer, Chunk& chunk);
    // Hyper-connection read of the next block, together with the previous block's inject.
    void connect(Chunk& chunk, const ops::HyperConnectionWeights& weights);
    void settle_inject(Chunk& chunk);
    Tensor head(const Tensor& residual, int first, int count);
    void score_chunk(const Tensor& residual, std::span<const std::int32_t> targets,
                     std::span<float> logprobs, int position, const PrefillTrace* trace,
                     std::span<std::int32_t> argmax);

    [[nodiscard]] DeviceSpan storage() const noexcept { return {backing_.data(), backing_.size()}; }

    [[nodiscard]] Tensor state_slots(int rows) const;

    void mark(const char* component) const {
        if (trace_ && trace_->mark) trace_->mark(component, stream_);
    }

    ModelView model_;
    const ResidentExperts& experts_;
    State& state_;
    PleRowFeeder& feeder_;
    hipStream_t stream_;
    int max_chunk_;
    ops::MoeActivationProfile profile_;
    bool dense_a8_         = false;
    bool block_score_bf16_ = false;
    ops::QsaSelectBudget select_budget_;
    ForwardLayout layout_;
    DeviceBuffer backing_;
    WorkspaceArena work_;
    PinnedHostBuffer embedding_stage_, append_lanes_, append_results_, positions_stage_;
    PinnedHostBuffer decode_ingress_, decode_ple_rows_;
    PleRowUploads uploads_;
    DeviceBuffer hc_chain_;
    DeviceBuffer fitq_scratch_; // for the model's FITQ dense matrices, lent to them
    std::unique_ptr<DeviceBuffer> mtp_expert_table_;
    std::unique_ptr<ExpertRouteProfile> route_profile_;
    std::vector<std::unique_ptr<QsaAppendGraph>> decode_graphs_;
    std::unique_ptr<Speculation> spec_;
    DecodeTrace* trace_ = nullptr;
};

} // namespace ninfer::targets::qwen4
