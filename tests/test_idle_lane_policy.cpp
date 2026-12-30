#include "runtime/engine/idle_lane_policy.h"

#include <chrono>
#include <condition_variable>
#include <iostream>
#include <mutex>
#include <stdexcept>

using ninfer::runtime::IdleLanePolicy;
using namespace std::chrono_literals;

int main() try {
    using Clock = IdleLanePolicy::Clock;
    auto check  = [](bool ok) {
        if (!ok) throw std::runtime_error("idle policy ownership or deadline");
    };
    const auto now = Clock::now();
    IdleLanePolicy policy(3s);
    policy.idle(0, now);
    check(!policy.deadline()); // newest is exempt even after its deadline
    policy.idle(1, now);
    policy.idle(2, now);
    check(policy.due(now + 3s, true) == 0); // sequence breaks same-tick ties
    policy.retry(0, now + 3s);
    check(policy.due(now + 6s, true) == 0); // retry didn't touch recency
    policy.await_capture(0, now + 6s);
    policy.activity(1);
    policy.activity(2);
    check(policy.exempt(0) && policy.due(now + 7s, false) == 0); // complete a now-exempt capture
    policy.retry(0, now + 7s);
    check(!policy.deadline());
    policy.idle(1, now + 8s);
    check(!policy.due(now + 10s, false) && policy.deadline() == now + 11s);
    check(policy.due(now + 10s, true) == 0); // pressure reevaluated before next no-ingress poll

    IdleLanePolicy timer(1s);
    timer.idle(0, Clock::now());
    timer.idle(1, Clock::now());
    std::mutex mutex;
    std::condition_variable cv;
    std::unique_lock lock(mutex);
    check(!cv.wait_until(lock, *timer.deadline(), [] { return false; }));
    check(timer.due(Clock::now(), true) == 0);
    IdleLanePolicy disabled(0s);
    disabled.idle(0, now);
    disabled.idle(1, now);
    check(!disabled.deadline() && !disabled.due(now + 1s, true));
    return 0;
} catch (const std::exception& error) {

    std::cerr << error.what() << '\n';
    return 1;
}
