#include "targets/qwen4/impl/runtime/state.h"

#include "core/device.h"

#include <stdexcept>

namespace ninfer::targets::qwen4 {

namespace {
constexpr auto pages_for(int count) {
    return static_cast<std::uint32_t>((count + kPagedKVPageSize - 1) / kPagedKVPageSize);
}
} // namespace

State::State(int context, KvCacheFormat codec, hipStream_t stream, Mode mode)
    : State(context, stream, mode, plan_prefill_state(context, codec)) {}

State::State(int context, hipStream_t stream, Mode mode, const StateLayout& layout)
    : context_(context), stream_(stream), mode_(mode), backing_(layout.bytes),
      gdn_({backing_.data(), backing_.size()}, layout.gdn),
      ple_history_(layout.ple_history.bind({backing_.data(), backing_.size()})),
      ple_slot_(layout.ple_slot.bind({backing_.data(), backing_.size()})),
      tail_logits_(layout.tail_logits.bind({backing_.data(), backing_.size()})),
      qsa_({backing_.data(), backing_.size()}, layout.qsa, stream_) {}

State::~State() noexcept { (void)hipStreamSynchronize(stream_); }

void State::reset() {
    healthy_ = false;
    HIP_CHECK(hipStreamSynchronize(stream_));
    qsa_lane_.reset();
    if (mode_ == Mode::Prefill) {
        qsa_lane_.emplace(qsa_, pages_for(context_));
        qsa_lane_->bind_row(0);
    }
    gdn_.zero_slot(0, stream_);
    HIP_CHECK(hipMemsetAsync(ple_history_.data, 0, ple_history_.bytes(), stream_));
    HIP_CHECK(hipMemsetAsync(ple_slot_.data, 0, ple_slot_.bytes(), stream_));
    traced_tokens_ = 0;
    healthy_ = true;
}

int State::position() const {
    if (!healthy_) throw std::logic_error("Qwen4 prefill: reset required");
    return mode_ == Mode::Prefill ? static_cast<int>(qsa_lane_->frontier()) : traced_tokens_;
}

void State::fund_append(int end) {
    if (qsa_lane_) {
        const auto pages = pages_for(end);
        if (pages > qsa_lane_->page_ids().size()) qsa_lane_->materialize_pages(pages);
    }
}

} // namespace ninfer::targets::qwen4
