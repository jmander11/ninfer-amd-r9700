#pragma once

#include "runtime/generation/adaptive_draft.h"

namespace ninfer::targets::qwen4 {

[[nodiscard]] inline runtime::AdaptiveDraftLaw draft_law(float temperature, bool p_less) {
    if (temperature <= 0.0F) return runtime::AdaptiveDraftLaw::Greedy;
    return p_less ? runtime::AdaptiveDraftLaw::PLess : runtime::AdaptiveDraftLaw::Sampled;
}

// Both budgets include the already sampled root. Only a session-backed mask can describe
// the distribution after a hypothetical draft, even when there is room for more tokens.
[[nodiscard]] constexpr std::uint32_t draft_cap(std::uint32_t output_room, int state_room,
                                               bool root_only) {
    if (root_only || output_room <= 1 || state_room <= 1) return 0;
    return std::min(output_room - 1, static_cast<std::uint32_t>(state_room - 1));
}

[[nodiscard]] constexpr runtime::AdaptiveWalk draft_walk(std::uint32_t published, int raw_count) {
    if (published == 0) return runtime::AdaptiveWalk::Cancelled;
    return published == static_cast<std::uint32_t>(raw_count) ? runtime::AdaptiveWalk::Complete
                                                               : runtime::AdaptiveWalk::Truncated;
}

} // namespace ninfer::targets::qwen4
