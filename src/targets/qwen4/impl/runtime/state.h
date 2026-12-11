#pragma once

#include "targets/qwen4/impl/runtime/layouts.h"

#include <optional>

namespace ninfer::targets::qwen4 {

// Single ordered lane. The QSA allocation's frontier is authoritative.
class State {
public:
    State(int context, KvCacheFormat codec, hipStream_t stream);
    ~State() noexcept;
    State(const State&) = delete;
    State& operator=(const State&) = delete;

    [[nodiscard]] int position() const;

private:
    friend class Forward;
    State(int context, hipStream_t stream, const StateLayout& layout);
    void reset();
    void fund_append(int count);

    int context_;
    hipStream_t stream_;
    DeviceBuffer backing_;
    LinearAttentionStatePool gdn_;
    Tensor ple_history_, ple_slot_, tail_logits_;
    QsaCache qsa_;
    std::optional<QsaLane> qsa_lane_;
    bool healthy_ = false;
};

} // namespace ninfer::targets::qwen4
