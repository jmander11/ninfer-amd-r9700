#include "targets/qwen4/impl/runtime/state.h"

#include "targets/qwen4/impl/runtime/stream_safety.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::targets::qwen4 {

State::State(int context, int lanes, hipStream_t stream, const StateLayout& layout)
    : context_(context), lanes_(lanes), stream_(stream), backing_(layout.bytes),
      gdn_({backing_.data(), backing_.size()}, layout.gdn),
      ple_history_(layout.ple_history.bind({backing_.data(), backing_.size()})),
      tail_logits_(layout.tail_logits.bind({backing_.data(), backing_.size()})),
      mtp_hidden_(layout.mtp_hidden.region.bytes
                      ? layout.mtp_hidden.bind({backing_.data(), backing_.size()})
                      : Tensor()) {}

State::~State() noexcept { drain_or_abort(stream_); }

void State::attach_pool(KvCacheFormat codec, std::uint32_t pages, int layers) {
    if (qsa_) throw std::logic_error("Qwen4 QSA pool already attached");
    LayoutBuilder layout;
    const auto qsa   = plan_qsa_cache(layout, codec, context_, pages, lanes_, layers);
    const auto bytes = layout.finish(256);
    void* storage    = nullptr;
    check_hip(hipMalloc(&storage, bytes), "allocate Qwen4 QSA sizing pool");
    qsa_backing_.p     = storage;
    qsa_backing_.bytes = bytes;
    qsa_.emplace(DeviceSpan{qsa_backing_.data(), qsa_backing_.size()}, qsa, stream_);
}

void State::detach_pool() {
    drain_or_abort(stream_);
    for (auto& lane : members_) lane.qsa.reset();
    qsa_.reset();
    qsa_backing_ = {};
}

std::size_t State::lane_index(int lane) const {
    if (lane < 0 || lane >= lanes_) throw std::out_of_range("Qwen4 lane index");
    return static_cast<std::size_t>(lane);
}

void State::open(int lane, int reserve_tokens, bool reset_state, std::uint32_t minimum_pages) {
    auto& member = members_[lane_index(lane)];
    if (member.qsa || !qsa_) throw std::logic_error("Qwen4: lane not available");
    if (reserve_tokens < 1 || reserve_tokens > context_)
        throw std::out_of_range("Qwen4: lane reservation outside context");
    member.qsa.emplace(*qsa_, std::max(pages_for_tokens(reserve_tokens), minimum_pages));
    try {
        member.qsa->bind_row(lane);
        if (reset_state) {
            gdn_.zero_slot(lane, stream_);
            auto history = ple_history_.slice(2, lane * (ple_history_.ne[2] / lanes_), 1);
            check_hip(hipMemsetAsync(history.data, 0, history.bytes(), stream_), "reset PLE lane");
            if (mtp_hidden_.data) {
                // Slot zero of the MTP layer pairs the first token with this zero state.
                auto hidden = mtp_hidden_.slice(2, lane, 1);
                check_hip(hipMemsetAsync(hidden.data, 0, hidden.bytes(), stream_),
                          "reset MTP lane");
            }
        }
    } catch (...) {
        drain_or_abort(stream_);
        member.qsa.reset();
        throw;
    }
    member.reserve_tokens = reserve_tokens;
    member.draft_pending  = 0;
    member.tail_ready     = false;
    member.healthy        = true;
}

void State::close(int lane) {
    auto& member = members_[lane_index(lane)];
    drain_or_abort(stream_);
    member.qsa.reset();
    member.healthy = member.tail_ready = false;
}

bool State::healthy(int lane) const {
    const auto& member = members_[lane_index(lane)];
    return member.qsa && member.healthy && member.qsa->healthy();
}

const QsaLane& State::active(int lane) const {
    if (!healthy(lane)) throw std::logic_error("Qwen4: lane is closed or retired");
    return *members_[lane_index(lane)].qsa;
}

QsaLane& State::active(int lane) {
    if (!healthy(lane)) throw std::logic_error("Qwen4: lane is closed or retired");
    return *members_[lane_index(lane)].qsa;
}

int State::position(int lane) const { return static_cast<int>(active(lane).frontier()); }

Tensor State::tail(int lane) const {
    if (!healthy(lane) || !members_[lane_index(lane)].tail_ready)
        throw std::logic_error("Qwen4: no tail logits at the committed frontier");
    return tail_logits_.slice(1, lane, 1).slice(0, 0, kTokenDomain);
}

void State::check_append(int lane, int count) const {
    if (count < 1 || count > members_[lane_index(lane)].reserve_tokens - position(lane))
        throw std::out_of_range("Qwen4: append exceeds the lane's reservation");
}

void State::materialize_append(int lane, int count) {
    auto& qsa        = active(lane);
    const auto pages = pages_for_tokens(qsa.frontier() + count);
    if (pages > qsa.page_ids().size()) qsa.materialize_pages(pages);
}

} // namespace ninfer::targets::qwen4
