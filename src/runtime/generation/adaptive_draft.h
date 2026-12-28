#pragma once

#include "ninfer/types.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace ninfer::runtime {

// Online policy for captured chain widths, ported from upstream's resident DFlash2 picker.
// Score one compact round by sum of expected published tokens / device seconds. The target
// supplies the arm inventory, funded extents, sampling laws, and settled round observations.
// No graph management, device probes, timing seeds, or switch penalty belong here.
inline constexpr std::uint32_t kAdaptiveMaxDraftTokens = 8;

enum class AdaptiveDraftLaw : std::uint8_t { Greedy, PLess, Sampled };

// Start fresh with the new request's law, even when reusing a prefix. Copy this value only
// when restoring the same live request at a settled frontier. Never store the Program's
// pooled hazards or timing model in a continuation.
struct AdaptiveDraftState {
    AdaptiveDraftLaw law = AdaptiveDraftLaw::Greedy;
    std::array<float, kAdaptiveMaxDraftTokens> hazard_failures{};
    std::array<float, kAdaptiveMaxDraftTokens> hazard_exposure{};
};

struct AdaptiveDraftRow {
    const AdaptiveDraftState* state;
    // Funded drafts, excluding the root. A row with cap zero still publishes its root.
    std::uint32_t cap;
};

enum class AdaptiveRoundRole : std::uint8_t { Selected, PoolProbe };
enum class AdaptiveWalk : std::uint8_t { Complete, Truncated, Cancelled };

struct AdaptiveDraftObservation {
    AdaptiveDraftState* state;
    std::uint32_t drafted;
    std::uint32_t accepted;
    // Complete means the raw verifier walk survived matcher licensing and final Engine
    // publication unchanged. A shorter proposal funded before launch can still walk to
    // completion; it can train the request but not the full-width pool.
    AdaptiveWalk walk;
};

namespace adaptive_detail {

inline constexpr std::size_t kWidths                    = kAdaptiveMaxDraftTokens + 1;
inline constexpr std::size_t kLaws                      = 3;
inline constexpr float kLocalDiscount                   = 1.0F - 2.0F / 33.0F;
inline constexpr float kPooledHazardPrior               = 0.35F;
inline constexpr float kPooledHazardTrials              = 16.0F;
inline constexpr float kBlockRatioPrior                 = 64.0F; // expected failures
inline constexpr float kCellPriorTrials                 = 256.0F;
inline constexpr float kCellDiscount                    = 1.0F - 1.0F / 8192.0F;
inline constexpr float kPooledDiscount                  = 1.0F - 1.0F / 1024.0F;
inline constexpr float kHazardInherit                   = 0.5F;
inline constexpr float kMaxHopRate                      = 0.995F;
inline constexpr std::uint32_t kExploreEvery            = 32;
inline constexpr float kExploreBand                     = 0.75F;
inline constexpr std::uint32_t kDominatedExploreDivisor = 8;

struct HopCell {
    float failures = 0.0F;
    float trials   = 0.0F;
};

using HopCells = std::array<HopCell, kAdaptiveMaxDraftTokens>;

struct LawHazards {
    HopCells pooled{};
    std::array<HopCells, kWidths> by_width{};
};

// Round-time evidence, per compact batch size and arm. Weighted centered sums
// use doubles so squared context lengths retain precision.
struct TimeCell {
    double weight       = 0.0;
    double mean_length  = 0.0;
    double mean_seconds = 0.0;
    double sxx          = 0.0;
    double sxy          = 0.0;
};

using TimeTable                              = std::array<TimeCell, kWidths>;
inline constexpr double kTimeDiscount        = 1.0 - 1.0 / 512.0;
inline constexpr double kTimeFreshWeight     = 0.25;
inline constexpr double kTimeMeasuredWeight  = 1.5;
inline constexpr double kTimeModelPriorError = 0.10;
inline constexpr double kTimeModelErrorDecay = 0.9;
inline constexpr double kTimeOptimismSigmas  = 2.0;
inline constexpr double kTimeOptimismFloor   = 0.5;

} // namespace adaptive_detail

// Program-wide estimates of hazards from eligible, thinned probes, not an unbiased
// workload-wide comparison. Pool eligibility requires a complete, full-width walk. Caps
// and truncation change which outcomes enter the pool, and thinning varies with context
// and batch shape even within one law. Workload-wide comparisons would need unthinned
// calibration on common support or adjustment for inclusion and outcome-dependent censoring.
struct AdaptiveHopRates {
    std::array<adaptive_detail::LawHazards, adaptive_detail::kLaws> by_law{};
    std::uint64_t decisions = 0;
};

struct AdaptiveRoundTimeModel {
    std::array<adaptive_detail::TimeTable, kMaximumConcurrency> by_batch{};
    // One relative-error pseudo-sample, not a device timing prior.
    double residual_sq_sum =
        adaptive_detail::kTimeModelPriorError * adaptive_detail::kTimeModelPriorError;
    double residual_weight     = 1.0;
    double drafter_seconds_sum = 0.0;
    double drafter_weight      = 0.0;
};

enum class AdaptiveTimingSample : std::uint8_t { Clean, KvCopyOverlap };
enum class AdaptiveTimeSource : std::uint8_t { Unknown, Modelled, Provisional, Measured };

struct AdaptiveTimeEstimate {
    // Both durations are finite and positive for any non-Unknown estimate.
    double seconds            = 0.0;
    double optimistic_seconds = 0.0; // denominator for the rate picker, not probe thinning
    AdaptiveTimeSource source = AdaptiveTimeSource::Unknown;
};

struct AdaptiveDraftChoice {
    std::uint32_t arm;
    AdaptiveRoundRole role = AdaptiveRoundRole::Selected;
    AdaptiveTimeEstimate timing{};
};

struct AdaptiveDraftCandidate {
    double tokens = 0.0;
    AdaptiveTimeEstimate time{};
};

namespace adaptive_detail {

[[nodiscard]] inline float pooled_hazard(const LawHazards& law, std::uint32_t hop) {
    const auto& pool = law.pooled[hop];
    return (pool.failures + kPooledHazardTrials * kPooledHazardPrior) /
           (pool.trials + kPooledHazardTrials);
}

// Across all hops of this block length, shrink the ratio of actual to expected failures to 1.
[[nodiscard]] inline float block_ratio(const LawHazards& law, std::uint32_t arm) {
    float failures = 0.0F;
    float expected = 0.0F;
    for (std::uint32_t hop = 0; hop < arm; ++hop) {
        const auto& cell = law.by_width[arm][hop];
        failures += cell.failures;
        expected += cell.trials * pooled_hazard(law, hop);
    }
    return (failures + kBlockRatioPrior) / (expected + kBlockRatioPrior);
}

[[nodiscard]] inline float hop_ratio(const HopCell& cell, float pooled, float block) {
    const float hazard =
        (cell.failures + kCellPriorTrials * (block * pooled)) / (cell.trials + kCellPriorTrials);
    return std::min(hazard, 1.0F) / pooled;
}

// Hop i is a trial only after all earlier hops have been accepted; reaching the end of
// the funded extent produces no further trial (in particular, no synthetic rejection).
[[nodiscard]] inline std::uint32_t reached(const AdaptiveDraftObservation& row) {
    return std::min(row.drafted, row.accepted + 1U);
}

inline void observe_local(const LawHazards& law, AdaptiveDraftObservation row, std::uint32_t arm) {
    auto& state = *row.state;
    for (std::uint32_t hop = 0; hop < kAdaptiveMaxDraftTokens; ++hop) {
        state.hazard_failures[hop] *= kLocalDiscount;
        state.hazard_exposure[hop] *= kLocalDiscount;
    }
    if (row.drafted == 0) { return; }
    const float block = block_ratio(law, arm);
    for (std::uint32_t hop = 0; hop < reached(row); ++hop) {
        state.hazard_failures[hop] += row.accepted > hop ? 0.0F : 1.0F;
        state.hazard_exposure[hop] +=
            hop_ratio(law.by_width[arm][hop], pooled_hazard(law, hop), block);
    }
}

inline void observe_pool(LawHazards& law, AdaptiveDraftObservation row, std::uint32_t arm) {
    for (auto& width : law.by_width) {
        for (auto& cell : width) {
            cell.failures *= kCellDiscount;
            cell.trials *= kCellDiscount;
        }
    }
    for (auto& cell : law.pooled) {
        cell.failures *= kPooledDiscount;
        cell.trials *= kPooledDiscount;
    }
    for (std::uint32_t hop = 0; hop < reached(row); ++hop) {
        const float failed = row.accepted > hop ? 0.0F : 1.0F;
        law.by_width[arm][hop].failures += failed;
        law.by_width[arm][hop].trials += 1.0F;
        law.pooled[hop].failures += failed;
        law.pooled[hop].trials += 1.0F;
    }
}

[[nodiscard]] inline double context_slope(const TimeTable& table) {
    double sxx = 0.0;
    double sxy = 0.0;
    for (const auto& cell : table) {
        if (cell.weight > kTimeMeasuredWeight) {
            sxx += cell.sxx;
            sxy += cell.sxy;
        }
    }
    return sxx > 1.0 ? sxy / sxx : 0.0;
}

[[nodiscard]] constexpr bool valid_time_dimensions(std::uint32_t rows, std::uint32_t arm) {
    return rows > 0 && rows <= kMaximumConcurrency && arm <= kAdaptiveMaxDraftTokens;
}

[[nodiscard]] inline bool finite_positive(double seconds) {
    return seconds > 0.0 && std::isfinite(seconds);
}

[[nodiscard]] inline double seconds_at(const TimeCell& cell, double slope, double length) {
    const double t = cell.mean_seconds + slope * (length - cell.mean_length);
    return t > 0.0 ? t : cell.mean_seconds;
}

[[nodiscard]] constexpr double verify_tokens(std::uint32_t arm) {
    return static_cast<double>(arm) + 1.0;
}

struct TimeLine {
    double intercept;
    double slope;

    [[nodiscard]] double at(double tokens) const { return intercept + slope * tokens; }
};

// Fit at the requested context through the fresh drafting cells, unweighted: the width fit's
// misfit dominates sampling error. Exclude the arm when judging a slow provisional sample.
[[nodiscard]] inline std::optional<TimeLine> own_line(const TimeTable& table, double length,
                                                      std::uint32_t exclude = 0) {
    double sum_v       = 0.0;
    double sum_t       = 0.0;
    double sum_vv      = 0.0;
    double sum_vt      = 0.0;
    double cells       = 0.0;
    const double slope = context_slope(table);
    for (std::uint32_t arm = 1; arm <= kAdaptiveMaxDraftTokens; ++arm) {
        const auto& cell = table[arm];
        if (arm == exclude || cell.weight < kTimeFreshWeight) { continue; }
        const double t = seconds_at(cell, slope, length);
        const double v = verify_tokens(arm);
        sum_v += v;
        sum_t += t;
        sum_vv += v * v;
        sum_vt += v * t;
        cells += 1.0;
    }
    if (cells < 2.0) { return std::nullopt; }
    const double width_slope = (sum_vt - sum_v * sum_t / cells) / (sum_vv - sum_v * sum_v / cells);
    return TimeLine{.intercept = (sum_t - width_slope * sum_v) / cells, .slope = width_slope};
}

[[nodiscard]] inline double modelled_seconds(const AdaptiveRoundTimeModel& model,
                                             std::uint32_t rows, std::uint32_t arm, double length) {
    const auto& own = model.by_batch[rows - 1];
    const double v  = verify_tokens(arm);
    double t        = 0.0;
    if (const auto line = own_line(own, length)) {
        t = line->at(v);
    } else {
        std::optional<TimeLine> near;
        double scale = 0.0;
        for (std::uint32_t d = 1; d < kMaximumConcurrency && !near; ++d) {
            // Prefer the larger C on ties. Transfer at equal total verify columns.
            for (const auto other : {rows + d, rows > d ? rows - d : 0U}) {
                if (other == 0 || other > kMaximumConcurrency) { continue; }
                near = own_line(model.by_batch[other - 1], length);
                if (near) {
                    scale = static_cast<double>(rows) / static_cast<double>(other);
                    break;
                }
            }
        }
        if (!near) { return 0.0; }
        t = near->at(v * scale);
        // With no own line, at most one fresh drafting cell can anchor the transfer.
        for (std::uint32_t k = 1; k <= kAdaptiveMaxDraftTokens; ++k) {
            if (own[k].weight >= kTimeFreshWeight) {
                t += seconds_at(own[k], context_slope(own), length) -
                     near->at(verify_tokens(k) * scale);
                break;
            }
        }
    }
    if (arm == 0 && model.drafter_weight > 0.0) {
        t -= model.drafter_seconds_sum / model.drafter_weight;
    }
    return t;
}

[[nodiscard]] inline std::uint64_t explore_hash(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

} // namespace adaptive_detail

// Sum the survival probabilities of the funded prefix plus one published token. Use the
// arm's hazard even for a clipped row. Local exposure stores the H/P ratio in force when
// each trial was observed; moving the global pool never rescales existing evidence.
[[nodiscard]] inline float adaptive_expected_tokens(const AdaptiveHopRates& rates,
                                                    const AdaptiveDraftState& state,
                                                    std::uint32_t arm, std::uint32_t cap) {
    using namespace adaptive_detail;
    assert(arm <= kAdaptiveMaxDraftTokens);
    const auto extent = std::min(arm, cap);
    if (extent == 0) { return 1.0F; }
    const auto& law   = rates.by_law[static_cast<std::size_t>(state.law)];
    const float block = block_ratio(law, arm);
    float e           = 1.0F;
    float survival    = 1.0F;
    float prior = 1.0F; // one expected failure at the pooled hazard, with inherited adjustment
    for (std::uint32_t hop = 0; hop < extent; ++hop) {
        const float pooled = pooled_hazard(law, hop);
        const float theta =
            (state.hazard_failures[hop] + prior) / (state.hazard_exposure[hop] + 1.0F / pooled);
        const float ratio = hop_ratio(law.by_width[arm][hop], pooled, block);
        survival *= std::clamp(1.0F - theta * ratio, 0.0F, kMaxHopRate);
        e += survival;
        prior = 1.0F + kHazardInherit * (theta / pooled - 1.0F);
    }
    return e;
}

// Settle acceptance separately from timing. Discard truncated/cancelled observations; a
// completed K0 (or root-only row) ages local evidence without adding a trial. Local exposure
// is independent of settlement order: every row uses the same pre-update H/P. The global
// pool still discounts per eligible row, so later observations carry more weight.
inline void adaptive_observe_draft_round(AdaptiveHopRates& rates, const AdaptiveDraftChoice& choice,
                                         std::span<const AdaptiveDraftObservation> rows) {
    using namespace adaptive_detail;
    assert(choice.arm <= kAdaptiveMaxDraftTokens);
    for (const auto& row : rows) {
        if (row.walk != AdaptiveWalk::Complete) { continue; }
        assert(row.state != nullptr && row.accepted <= row.drafted && row.drafted <= choice.arm);
        observe_local(rates.by_law[static_cast<std::size_t>(row.state->law)], row, choice.arm);
    }
    if (choice.role != AdaptiveRoundRole::PoolProbe || choice.arm == 0) { return; }
    for (const auto& row : rows) {
        if (row.walk != AdaptiveWalk::Complete || row.drafted != choice.arm) { continue; }
        observe_pool(rates.by_law[static_cast<std::size_t>(row.state->law)], row, choice.arm);
    }
}

[[nodiscard]] inline AdaptiveTimeEstimate adaptive_round_time(const AdaptiveRoundTimeModel& model,
                                                              std::uint32_t rows, std::uint32_t arm,
                                                              std::uint32_t length_tokens) {
    using namespace adaptive_detail;
    if (!valid_time_dimensions(rows, arm)) { return {}; }
    const double length = static_cast<double>(length_tokens);
    const auto& table   = model.by_batch[rows - 1];
    const auto& cell    = table[arm];
    if (cell.weight >= kTimeFreshWeight) {
        const double seconds = seconds_at(cell, context_slope(table), length);
        if (!finite_positive(seconds)) { return {}; }
        if (cell.weight >= kTimeMeasuredWeight) {
            return {seconds, seconds, AdaptiveTimeSource::Measured};
        }
        double optimistic = seconds;
        if (arm > 0) {
            if (const auto line = own_line(table, length, arm)) {
                const double t = line->at(verify_tokens(arm));
                if (finite_positive(t)) { optimistic = std::min(seconds, t); }
            }
        }
        return {seconds, optimistic, AdaptiveTimeSource::Provisional};
    }
    const double t = modelled_seconds(model, rows, arm, length);
    if (!finite_positive(t)) { return {}; }
    const double sigma      = std::sqrt(model.residual_sq_sum / model.residual_weight);
    const double optimism   = std::max(1.0 - kTimeOptimismSigmas * sigma, kTimeOptimismFloor);
    const double optimistic = t * optimism;
    if (!finite_positive(optimistic)) { return {}; }
    return {t, optimistic, AdaptiveTimeSource::Modelled};
}

// Feed clean device seconds with the original launch batch size and arm, at the same context
// statistic used for selection, even for K0 or if no row publishes. Copy-overlapped rounds
// do not age/confirm a timing cell, teach the model's error, or estimate the drafter cost.
inline void adaptive_observe_round_time(AdaptiveRoundTimeModel& model, std::uint32_t rows,
                                        std::uint32_t arm, float seconds,
                                        std::uint32_t length_tokens, AdaptiveTimingSample sample) {
    using namespace adaptive_detail;
    if (sample == AdaptiveTimingSample::KvCopyOverlap || !valid_time_dimensions(rows, arm) ||
        !finite_positive(seconds)) {
        return;
    }
    const auto before     = adaptive_round_time(model, rows, arm, length_tokens);
    const double measured = static_cast<double>(seconds);
    if (before.source == AdaptiveTimeSource::Modelled) {
        const double residual = measured / before.seconds - 1.0;
        model.residual_sq_sum = kTimeModelErrorDecay * model.residual_sq_sum + residual * residual;
        model.residual_weight = kTimeModelErrorDecay * model.residual_weight + 1.0;
    }
    const double length = static_cast<double>(length_tokens);
    auto& table         = model.by_batch[rows - 1];
    if (arm == 0) {
        if (const auto line = own_line(table, length)) {
            model.drafter_seconds_sum = kTimeModelErrorDecay * model.drafter_seconds_sum +
                                        line->at(verify_tokens(0)) - measured;
            model.drafter_weight      = kTimeModelErrorDecay * model.drafter_weight + 1.0;
        }
    }
    for (auto& cell : table) {
        cell.weight *= kTimeDiscount;
        cell.sxx *= kTimeDiscount;
        cell.sxy *= kTimeDiscount;
    }
    auto& cell = table[arm];
    if (cell.weight < kTimeFreshWeight) {
        cell = {.weight = 1.0, .mean_length = length, .mean_seconds = measured};
    } else if (cell.weight < kTimeMeasuredWeight) {
        // One sample's worth of evidence: keep the faster sample after context adjustment.
        if (measured < seconds_at(cell, context_slope(table), length)) {
            cell.mean_length  = length;
            cell.mean_seconds = measured;
        }
        cell.weight = 2.0;
        cell.sxx    = 0.0;
        cell.sxy    = 0.0;
    } else {
        // Exponentially weighted Welford update on the discounted weight.
        cell.weight += 1.0;
        const double dl = length - cell.mean_length;
        const double dt = measured - cell.mean_seconds;
        cell.mean_length += dl / cell.weight;
        cell.mean_seconds += dt / cell.weight;
        cell.sxx += dl * (length - cell.mean_length);
        cell.sxy += dl * (measured - cell.mean_seconds);
    }
}

// `arms` is the target's sorted, distinct captured chain widths for this C, starting with K0
// and ending at or below kAdaptiveMaxDraftTokens. Rows are the actual compact batch (nonempty,
// with nonnull request states). Keep the returned choice with the pending round; only an
// executed PoolProbe can train the pool. A caller forcing a width must mark it Selected.
[[nodiscard]] inline AdaptiveDraftChoice
adaptive_pick_draft(AdaptiveHopRates& rates, const AdaptiveRoundTimeModel& time,
                    std::span<const std::uint32_t> arms, std::span<const AdaptiveDraftRow> rows,
                    std::uint32_t length_tokens, std::span<AdaptiveDraftCandidate> trace = {}) {
    using namespace adaptive_detail;
    assert(!arms.empty() && arms.front() == 0 && arms.back() <= kAdaptiveMaxDraftTokens);
    assert(!rows.empty() && rows.size() <= kMaximumConcurrency);
    std::uint32_t cap = 0;
    for (const auto& row : rows) { cap = std::max(cap, row.cap); }
    const auto end   = std::upper_bound(arms.begin(), arms.end(), cap);
    arms             = arms.first(static_cast<std::size_t>(end - arms.begin()));
    const auto count = static_cast<std::uint32_t>(rows.size());
    assert(trace.empty() || trace.size() > arms.back());
    std::array<AdaptiveTimeEstimate, kWidths> times{};
    std::array<double, kWidths> yields{};
    for (const auto arm : arms) {
        if (arm >= kWidths)
            break; // The release compiler cannot infer this bound from the sorted span.
        times[arm] = adaptive_round_time(time, count, arm, length_tokens);
        for (const auto& row : rows)
            yields[arm] += adaptive_expected_tokens(rates, *row.state, arm, row.cap);
        if (!trace.empty()) trace[arm] = {yields[arm], times[arm]};
    }

    // Uniform override, independent of the selected arm and request posterior. Thin known
    // dominated arms using only law, caps, global hazards and point timing. Unknowns are never
    // thinned. Evaluate the neutral rates only on an actual probe draw.
    if (arms.size() > 1) {
        const auto hash = explore_hash(rates.decisions++);
        if (hash % kExploreEvery == 0) {
            const auto drawn = arms[(hash >> 32) % arms.size()];
            if (times[drawn].source == AdaptiveTimeSource::Unknown ||
                (hash >> 16) % kDominatedExploreDivisor == 0) {
                return {drawn, AdaptiveRoundRole::PoolProbe, times[drawn]};
            }
            const auto neutral_rate = [&](std::uint32_t arm) {
                double tokens = 0.0;
                for (const auto& row : rows) {
                    const AdaptiveDraftState neutral{.law = row.state->law};
                    tokens += adaptive_expected_tokens(rates, neutral, arm, row.cap);
                }
                return tokens / times[arm].seconds;
            };
            const double drawn_rate = neutral_rate(drawn);
            double best_rate        = drawn_rate;
            for (const auto arm : arms) {
                if (arm != drawn && times[arm].source != AdaptiveTimeSource::Unknown) {
                    best_rate = std::max(best_rate, neutral_rate(arm));
                }
            }
            if (drawn_rate >= kExploreBand * best_rate) {
                return {drawn, AdaptiveRoundRole::PoolProbe, times[drawn]};
            }
        }
    }

    const auto selected = [&](std::uint32_t arm) {
        return AdaptiveDraftChoice{arm, AdaptiveRoundRole::Selected, times[arm]};
    };
    const auto unknown = [&](std::uint32_t arm) {
        return times[arm].source == AdaptiveTimeSource::Unknown;
    };
    // Bootstrap the line at the smallest positive width and the ceiling, then any remaining
    // Unknown (normally only when there is still no fit). Otherwise maximize published rate.
    if (arms.size() > 1) {
        if (unknown(arms[1])) { return selected(arms[1]); }
        if (unknown(arms.back())) { return selected(arms.back()); }
    }
    for (const auto arm : arms) {
        if (unknown(arm)) { return selected(arm); }
    }
    std::uint32_t best = 0;
    double best_rate   = -1.0;
    for (const auto arm : arms) {
        const double rate = yields[arm] / times[arm].optimistic_seconds;
        if (rate > best_rate) { // sorted order keeps the smaller width on a tie
            best      = arm;
            best_rate = rate;
        }
    }
    return selected(best);
}

} // namespace ninfer::runtime
