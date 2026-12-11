#pragma once

#include "targets/qwen4/impl/model_view.h"
#include "targets/qwen4/impl/runtime/ple_feeder_upload.h"
#include "targets/qwen4/impl/runtime/state.h"

#include <memory>

namespace ninfer::targets::qwen4 {

class ResidentExperts;

// Borrowed device views. The observer may enqueue readback on the supplied stream.
struct PrefillTrace {
    std::function<void(int layer, const Tensor&, int first_position, hipStream_t)> after_layer;
    std::function<void(const Tensor&, int first_position, hipStream_t)> after_ple;
    std::function<void(const Tensor&, int first_position, hipStream_t)> logits;
};

struct DecodeRow { int lane; std::int32_t token; };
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
            ops::QsaSelectBudget select_budget, ForwardLayout layout);
    ~Forward() noexcept;
    Forward(const Forward&) = delete;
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

private:
    struct Chunk {
        int width, rows;
        int prefill_lane; // -1 selects compact W=1 decode
        Tensor residual, input, output, write_scale;
        bool* writes_possible = nullptr;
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
                        QsaAppendBatch& qsa, const ops::QsaAppendPanel& panel, int max_visible_tokens,
                        int trace_first, const PrefillTrace* trace);
    void ple(Chunk& chunk, const Tensor& rows);
    void gdn_mixer(int layer, Chunk& chunk);
    void qsa_mixer(int layer, Chunk& chunk, QsaAppendBatch& append,
                   const ops::QsaAppendPanel& panel, int max_visible_tokens);
    void moe(int layer, Chunk& chunk);
    Tensor head(const Tensor& residual, int first, int count);
    void score_chunk(const Tensor& residual, std::span<const std::int32_t> targets,
                     std::span<float> logprobs, int position, const PrefillTrace* trace,
                     std::span<std::int32_t> argmax);
    [[nodiscard]] DeviceSpan storage() const noexcept { return {backing_.data(), backing_.size()}; }
    [[nodiscard]] Tensor state_slots(int rows) const;
    void mark(const char* component) const { if (trace_ && trace_->mark) trace_->mark(component, stream_); }

    ModelView model_;
    const ResidentExperts& experts_;
    State& state_;
    PleRowFeeder& feeder_;
    hipStream_t stream_;
    int max_chunk_;
    ops::MoeActivationProfile profile_;
    ops::QsaSelectBudget select_budget_;
    ForwardLayout layout_;
    DeviceBuffer backing_;
    WorkspaceArena work_;
    PinnedHostBuffer embedding_stage_, append_lanes_, append_results_, positions_stage_;
    PinnedHostBuffer decode_ingress_, decode_ple_rows_;
    PleRowUploads uploads_;
    std::vector<std::unique_ptr<QsaAppendGraph>> decode_graphs_;
    DecodeTrace* trace_ = nullptr;
};

} // namespace ninfer::targets::qwen4
