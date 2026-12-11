#pragma once

#include "targets/qwen4/impl/model_view.h"
#include "targets/qwen4/impl/runtime/ple_feeder_upload.h"
#include "targets/qwen4/impl/runtime/state.h"

namespace ninfer::targets::qwen4 {

class ResidentExperts;

// Views passed to the observer are borrowed until the next work on this stream. The observer
// may enqueue a copy here; the chunk synchronizes before returning. Logits are BF16
// [physical vocabulary, columns], before softmax; the scoring domain excludes padding.
struct PrefillTrace {
    std::function<void(int layer, const Tensor&, int first_position, hipStream_t)> after_layer;
    std::function<void(const Tensor&, int first_position, hipStream_t)> after_ple;
    std::function<void(const Tensor&, int first_position, hipStream_t)> logits;
};

// Synchronous whole-chunk prefill, bounded by the startup layout. State, weights, resident
// placement, n-gram table and the ordered stream outlive Forward.
class Forward {
public:
    Forward(const ModelView& model, const ResidentExperts& experts, NgramTable& table, State& state,
            int max_chunk, ops::MoeActivationProfile profile = ops::MoeActivationProfile::A16,
            ops::QsaSelectBudget select_budget = kQsaDefaultSelectBudget);
    ~Forward() noexcept;
    Forward(const Forward&) = delete;
    Forward& operator=(const Forward&) = delete;

    void reset();
    // Borrowed tail logits, restricted to the text token domain, until the next reset or run.
    [[nodiscard]] Tensor prefill(std::span<const std::int32_t> tokens);
    // Forward consumes tokens[0:-1]; each output is log P(tokens[i+1] | prefix through i).
    [[nodiscard]] std::vector<float> score(std::span<const std::int32_t> tokens,
                                           const PrefillTrace* trace = nullptr);

private:
    Forward(const ModelView& model, const ResidentExperts& experts, NgramTable& table,
            State& state, int max_chunk, ops::MoeActivationProfile profile,
            ops::QsaSelectBudget select_budget, ForwardLayout layout);
    struct Chunk {
        int t;
        Tensor residual, input, output, write_scale;
    };
    void run_chunk(std::span<const std::int32_t> tokens, const PrefillTrace* trace,
                   bool retain_tail, std::span<const std::int32_t> targets = {},
                   std::span<float> logprobs = {});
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
                     std::span<float> logprobs, int position, const PrefillTrace* trace);
    [[nodiscard]] DeviceSpan storage() const noexcept { return {backing_.data(), backing_.size()}; }

    ModelView model_; // non-owning views; replace routed-table bindings with the immutable slots
    const ResidentExperts& experts_;
    State& state_;
    hipStream_t stream_;
    int max_chunk_;
    ops::MoeActivationProfile profile_;
    ops::QsaSelectBudget select_budget_;
    ForwardLayout layout_;
    DeviceBuffer backing_;
    WorkspaceArena work_;
    PinnedHostBuffer embedding_stage_, append_control_, positions_stage_;
    PleRowFeeder feeder_;
    PleRowUploads uploads_;
};

} // namespace ninfer::targets::qwen4
