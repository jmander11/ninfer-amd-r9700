#include "targets/qwen4/impl/runtime/draft_round.h"

#include <iostream>

int main() {
    using namespace ninfer::runtime;
    using namespace ninfer::targets::qwen4;
    // Physical K7 may cover rows with room for 7, 2, 1, or no drafts. The root consumes one
    // output and one funded append slot regardless of which cap is tightest.
    if (draft_cap(8, 8, false) != 7 || draft_cap(8, 3, false) != 2 ||
        draft_cap(2, 8, false) != 1 || draft_cap(1, 8, false) != 0 ||
        draft_cap(8, 1, false) != 0 || draft_cap(8, 8, true) != 0) {
        std::cerr << "Qwen4 draft cap charged the root or raw one-shot mask incorrectly\n";
        return 1;
    }
    // In particular, matching every matcher-licensed token is not a full verifier walk.
    if (draft_walk(1, 1) != AdaptiveWalk::Complete || draft_walk(2, 2) != AdaptiveWalk::Complete ||
        draft_walk(2, 4) != AdaptiveWalk::Truncated || draft_walk(0, 4) != AdaptiveWalk::Cancelled ||
        draft_walk(0, 0) != AdaptiveWalk::Cancelled) {
        std::cerr << "Qwen4 acceptance observation admitted an incomplete walk\n";
        return 1;
    }
    if (draft_law(0, true) != AdaptiveDraftLaw::Greedy ||
        draft_law(1.5F, true) != AdaptiveDraftLaw::PLess ||
        draft_law(1.5F, false) != AdaptiveDraftLaw::Sampled) {
        std::cerr << "Qwen4 sampling laws did not select independent hazard evidence\n";
        return 1;
    }
}
