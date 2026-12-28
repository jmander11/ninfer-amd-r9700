#pragma once

#include "core/cyclic_kv_cache.h"
#include "ninfer/ops/sampling.h"
#include "targets/qwen4/impl/model_view.h"

namespace ninfer::targets::qwen4 {

// Five causal layers. The ring stores only committed target features; temporary proposal K/V
// lives in scratch. Committed verify taps are spliced into the ring at the next proposal.
class Dflash {
public:
    Dflash(const ModelView& model, int lanes, int context, int chunk, int width,
           hipStream_t stream);

    [[nodiscard]] std::size_t state_bytes() const { return ring_storage_.capacity(); }

    [[nodiscard]] std::size_t workspace_bytes() const { return work_.capacity(); }

    // Builds the 4-bit copy of the head; proposals of at most 16 columns then use it. Call
    // before any proposal graph is captured.
    void enable_low_bit_head(int bits);
    void append(const Tensor& features, const Tensor& positions, const Tensor& counts,
                const Tensor& lanes);
    void propose(const Tensor& anchors, const Tensor& frontiers, const Tensor& valid,
                 const Tensor& lanes, const ops::SamplingConfig* configs, Tensor& drafts,
                 Tensor& selector_ids, Tensor& selector_q);
private:
    friend class Program;
    friend class Forward;
    const ModelView& model_;
    const DflashWeights& weights_;
    hipStream_t stream_;
    int envelope_;
    DeviceArena ring_storage_;
    CyclicKVCache ring_;
    WorkspaceArena work_;
    DeviceBuffer draft_head_, draft_head_scratch_; // optional low-bit proposal head
    int draft_head_bits_ = 0;
};

} // namespace ninfer::targets::qwen4
