#pragma once

#include "targets/qwen4/impl/runtime/layouts.h"

#include <optional>

namespace ninfer::targets::qwen4 {

// Single ordered lane. The QSA allocation's frontier is authoritative for full-model chunks.
// Diagnostic three-layer runs have their own frontier and can never become continuations.
class State {
public:
    enum class Mode { Prefill, TraceFirstThree };

    State(int context, KvCacheFormat codec, hipStream_t stream, Mode mode = Mode::Prefill);
    ~State() noexcept;
    State(const State&) = delete;
    State& operator=(const State&) = delete;

    [[nodiscard]] int position() const;

private:
    friend class Forward;
    State(int context, hipStream_t stream, Mode mode, const StateLayout& layout);
    void reset();
    void fund_append(int count);

    int context_;
    hipStream_t stream_;
    Mode mode_;
    DeviceBuffer backing_;
    LinearAttentionStatePool gdn_;
    Tensor ple_history_, ple_slot_, tail_logits_;
    QsaCache qsa_;
    std::optional<QsaLane> qsa_lane_;
    int traced_tokens_ = 0;
    bool healthy_ = false;
};

} // namespace ninfer::targets::qwen4
