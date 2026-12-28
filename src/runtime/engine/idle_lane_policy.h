#pragma once

#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <optional>

namespace ninfer::runtime {

// Boundary-owned recency; a copy or a failed expiry is not activity. Even an
// exempt lane's in-flight capture must settle, but must not evict that lane.
class IdleLanePolicy {
public:
    using Clock = std::chrono::steady_clock;

    explicit IdleLanePolicy(std::chrono::seconds timeout) : timeout_(timeout) {}

    void activity(std::uint32_t lane) {
        entries_.at(lane).reset();
        recheck_ = {};
    }

    void idle(std::uint32_t lane, Clock::time_point now) {
        if (timeout_.count()) entries_.at(lane) = Entry{now + timeout_, ++sequence_, std::nullopt};
        recheck_ = {};
    }

    void await_capture(std::uint32_t lane, Clock::time_point now) {
        if (auto& e = entries_.at(lane)) e->capture_poll = now + std::chrono::milliseconds(2);
    }

    void settled_capture(std::uint32_t lane) { entries_.at(lane).value().capture_poll.reset(); }

    void retry(std::uint32_t lane, Clock::time_point now) {
        settled_capture(lane);
        entries_[lane]->deadline = now + timeout_;
    }

    [[nodiscard]] bool can_expire(std::uint32_t lane, Clock::time_point now) const {
        return newest() != lane && entries_.at(lane)->deadline <= now;
    }

    [[nodiscard]] bool exempt(std::uint32_t lane) const { return newest() == lane; }

    [[nodiscard]] std::optional<Clock::time_point> deadline() const {
        if (auto lane = capturing()) return entries_[*lane]->capture_poll;
        const auto exempt_lane = newest();
        std::optional<Clock::time_point> next;
        for (std::uint32_t i = 0; i < entries_.size(); ++i) {
            if (!entries_[i] || i == exempt_lane) continue;
            const auto wake = std::max(entries_[i]->deadline, recheck_);
            if (!next || wake < *next) next = wake;
        }
        return next;
    }

    [[nodiscard]] std::optional<std::uint32_t> due(Clock::time_point now, bool pressure) {
        if (auto lane = capturing())
            return *entries_[*lane]->capture_poll <= now ? lane : std::nullopt;
        std::optional<std::uint32_t> oldest;
        const auto exempt_lane = newest();
        for (std::uint32_t i = 0; i < entries_.size(); ++i) {
            if (!entries_[i] || i == exempt_lane || entries_[i]->deadline > now) continue;
            if (!oldest || entries_[i]->sequence < entries_[*oldest]->sequence) oldest = i;
        }
        if (oldest && !pressure) {
            recheck_ = now + std::chrono::seconds(1);
            return std::nullopt;
        }
        return oldest;
    }

private:
    struct Entry {
        Clock::time_point deadline;
        std::uint64_t sequence;
        std::optional<Clock::time_point> capture_poll;
    };

    [[nodiscard]] std::optional<std::uint32_t> newest() const {
        std::optional<std::uint32_t> result;
        for (std::uint32_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i] && (!result || entries_[i]->sequence > entries_[*result]->sequence))
                result = i;
        }
        return result;
    }

    [[nodiscard]] std::optional<std::uint32_t> capturing() const {
        for (std::uint32_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i] && entries_[i]->capture_poll) return i;
        }
        return std::nullopt;
    }

    std::chrono::seconds timeout_;
    Clock::time_point recheck_{};
    std::uint64_t sequence_ = 0;
    std::array<std::optional<Entry>, kMaximumConcurrency> entries_{};
};

} // namespace ninfer::runtime
