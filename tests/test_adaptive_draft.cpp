#include "runtime/generation/adaptive_draft.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <string_view>

namespace {

namespace rt = ninfer::runtime;
using rt::AdaptiveDraftLaw;
using rt::AdaptiveRoundRole;
using rt::AdaptiveTimeSource;
using rt::AdaptiveTimingSample;
using rt::AdaptiveWalk;

constexpr std::uint32_t kLength = 512;
int failures                    = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void expect_near(double got, double want, double tolerance, std::string_view message) {
    if (std::abs(got - want) <= tolerance) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << " (got " << got << ", expected " << want << ")\n";
}

void time_round(rt::AdaptiveRoundTimeModel& model, std::uint32_t arm, float seconds,
                std::uint32_t rows = 1, std::uint32_t length = kLength) {
    rt::adaptive_observe_round_time(model, rows, arm, seconds, length, AdaptiveTimingSample::Clean);
}

void plant_time(rt::AdaptiveRoundTimeModel& model, std::uint32_t arm, float seconds,
                std::uint32_t rows = 1, std::uint32_t length = kLength) {
    time_round(model, arm, seconds, rows, length);
    time_round(model, arm, seconds, rows, length);
}

void observe(rt::AdaptiveHopRates& pool, rt::AdaptiveDraftState& state, std::uint32_t arm,
             std::uint32_t drafted, std::uint32_t accepted,
             AdaptiveRoundRole role = AdaptiveRoundRole::Selected) {
    const rt::AdaptiveDraftObservation observations[] = {
        {&state, drafted, accepted, AdaptiveWalk::Complete}};
    rt::adaptive_observe_draft_round(pool, {.arm = arm, .role = role}, observations);
}

// Ignore the occasional override when checking the deterministic rate decision.
rt::AdaptiveDraftChoice selected(rt::AdaptiveHopRates& pool, const rt::AdaptiveRoundTimeModel& time,
                                 std::span<const std::uint32_t> arms,
                                 std::span<const rt::AdaptiveDraftRow> rows,
                                 std::uint32_t length = kLength) {
    for (;;) {
        const auto choice = rt::adaptive_pick_draft(pool, time, arms, rows, length);
        if (choice.role == AdaptiveRoundRole::Selected) { return choice; }
    }
}

void test_cold_bootstrap_then_rate_argmax() {
    constexpr std::uint32_t arms[] = {0, 1, 2, 3, 4, 5, 6, 7};
    // Synthetic timings, with a cheaper root-only round and a linear drafting pass.
    constexpr float seconds[] = {0.006F, 0.008F, 0.009F, 0.010F, 0.011F, 0.012F, 0.013F, 0.014F};
    rt::AdaptiveRoundTimeModel time;
    rt::AdaptiveHopRates pool;
    const rt::AdaptiveDraftState request{.law = AdaptiveDraftLaw::PLess};
    const rt::AdaptiveDraftRow rows[] = {{&request, 7}};
    for (const auto arm : {1U, 7U}) {
        const auto choice = rt::adaptive_pick_draft(pool, time, arms, rows, kLength);
        expect(choice.arm == arm && choice.role == AdaptiveRoundRole::Selected &&
                   choice.timing.source == AdaptiveTimeSource::Unknown,
               "cold K1 and ceiling bracket the width fit");
        time_round(time, choice.arm, seconds[choice.arm]);
    }
    expect(rt::adaptive_round_time(time, 1, 0, kLength).source == AdaptiveTimeSource::Modelled &&
               rt::adaptive_round_time(time, 1, 3, kLength).source == AdaptiveTimeSource::Modelled,
           "two bracket samples model the other widths including K0");
    // Independent closed form with no acceptance evidence: sum_{j=0}^K 0.65^j.
    std::uint32_t best = 0;
    double best_rate   = 0.0;
    for (const auto arm : arms) {
        const double rate =
            (1.0 - std::pow(0.65, static_cast<double>(arm) + 1.0)) / (0.35 * seconds[arm]);
        if (rate > best_rate) {
            best_rate = rate;
            best      = arm;
        }
    }
    for (int i = 0; i < 64; ++i) {
        const auto choice = selected(pool, time, arms, rows);
        if (i >= 12) { expect(choice.arm == best, "the rate picker settles on the true argmax"); }
        time_round(time, choice.arm, seconds[choice.arm]);
    }
    // No incumbent penalty: a 0.3 ms shift flips this near tie once the timing tracks it.
    // Use another batch size for a distinct set of measured widths.
    rt::AdaptiveDraftRow pair[]             = {{&request, 3}, {&request, 3}};
    constexpr std::uint32_t near_tie_arms[] = {0, 2, 3};
    plant_time(time, 0, 0.009F, 2);
    plant_time(time, 2, 0.009F, 2);
    plant_time(time, 3, 0.010F, 2);
    expect(selected(pool, time, near_tie_arms, pair).arm == 3, "K3 wins a near tie");
    for (int i = 0; i < 1500; ++i) { time_round(time, 3, 0.0103F, 2); }
    plant_time(time, 0, 0.009F, 2);
    plant_time(time, 2, 0.009F, 2);
    expect(selected(pool, time, near_tie_arms, pair).arm == 2,
           "forgetting tracks the level shift; no 1 ms penalty holds the old arm");
}

void test_context_and_nearest_batch_transfer() {
    rt::AdaptiveRoundTimeModel time;
    plant_time(time, 1, 0.014F, 8);
    plant_time(time, 4, 0.020F, 8);
    time_round(time, 1, 0.020F, 8, 1'000'512);
    // C8 shares a 6 ns/token slope, so at L=500512 both K cells move up by 3 ms.
    expect_near(rt::adaptive_round_time(time, 8, 4, 500'512).seconds, 0.023, 1e-7,
                "a context slope learned on K1 also moves K4");
    const auto transfer = rt::adaptive_round_time(time, 7, 3, 500'512);
    // Evaluate C8's 0.013 + 0.002*v at v=7*(3+1)/8.
    expect(transfer.source == AdaptiveTimeSource::Modelled, "new C borrows the nearest width fit");
    expect_near(transfer.seconds, 0.020, 1e-7, "transfer uses equal total verify tokens and L");
    expect_near(transfer.optimistic_seconds, 0.016, 1e-7, "initial residual gives a 20% band");
    plant_time(time, 1, 0.0136F, 6);
    plant_time(time, 4, 0.018F, 6);
    expect_near(rt::adaptive_round_time(time, 7, 3, 500'512).seconds, 0.020, 1e-7,
                "transfer prefers the larger C when two fits are equally close");
    time_round(time, 3, 0.027F, 7, 500'512);
    const auto anchored = rt::adaptive_round_time(time, 7, 2, 500'512);
    expect_near(anchored.seconds, 0.02525, 1e-7, "one local cell shifts the borrowed fit");
    expect(anchored.optimistic_seconds < 0.8F * anchored.seconds,
           "a large measured model residual widens the optimism band");
    // K0 teaches the difference between the drafting line extrapolated to v=1 and the
    // actual one-token round. It is not itself a point in the drafting line.
    time_round(time, 0, 0.010F, 8, kLength);
    expect_near(rt::adaptive_round_time(time, 7, 0, 500'512).seconds, 0.01975, 1e-7,
                "borrowed K0 subtracts the separately measured drafter pass");
}

void test_provisional_expired_and_copy_overlapped_timing() {
    rt::AdaptiveRoundTimeModel time;
    for (const auto arm : {0U, 7U}) {
        rt::adaptive_observe_round_time(time, 1, arm, 0.060F, kLength,
                                        AdaptiveTimingSample::KvCopyOverlap);
        expect(rt::adaptive_round_time(time, 1, arm, kLength).source == AdaptiveTimeSource::Unknown,
               "overlapped replays do not create timing cells, even at K0");
    }
    plant_time(time, 1, 0.010F);
    plant_time(time, 3, 0.012F);
    time_round(time, 5, 0.040F);
    rt::adaptive_observe_round_time(time, 1, 5, 0.060F, kLength,
                                    AdaptiveTimingSample::KvCopyOverlap);
    const auto slow = rt::adaptive_round_time(time, 1, 5, kLength);
    expect(slow.source == AdaptiveTimeSource::Provisional, "overlap cannot confirm a cell");
    expect_near(slow.seconds, 0.040, 1e-7, "one slow round is the provisional point estimate");
    expect_near(slow.optimistic_seconds, 0.014, 1e-7, "provisional cell uses the faster own fit");
    time_round(time, 5, 0.014F);
    const auto confirmed = rt::adaptive_round_time(time, 1, 5, kLength);
    expect(confirmed.source == AdaptiveTimeSource::Measured, "second clean sample confirms a cell");
    expect_near(confirmed.seconds, 0.014, 1e-7, "confirmation keeps the smaller sample");

    time_round(time, 7, 0.050F);
    std::uint32_t elapsed = 0;
    for (; elapsed < 800; ++elapsed) {
        if (rt::adaptive_round_time(time, 1, 7, kLength).source == AdaptiveTimeSource::Modelled) {
            break;
        }
        time_round(time, 1, 0.010F);
        time_round(time, 3, 0.012F, 2); // a different C must not age C1's observations
        time_round(time, 3, 0.012F);
    }
    expect(elapsed >= 345 && elapsed <= 365,
           "one timing sample expires after ~710 rounds at its C");
    expect_near(rt::adaptive_round_time(time, 1, 7, kLength).seconds, 0.016, 1e-7,
                "expired timing falls back to the fit");
    time_round(time, 7, 0.015F);
    const auto restarted = rt::adaptive_round_time(time, 1, 7, kLength);
    expect(restarted.source == AdaptiveTimeSource::Provisional, "an expired cell starts anew");
    expect_near(restarted.seconds, 0.015, 1e-7, "a stale delay does not enter the new timing");
}

void test_extreme_timing_estimates_and_rates() {
    constexpr float d = std::numeric_limits<float>::denorm_min();
    rt::AdaptiveRoundTimeModel tiny;
    plant_time(tiny, 1, d);
    plant_time(tiny, 3, 2.0F * d);
    // Extrapolating one column back from K1 gives half the smallest float subnormal.
    const auto root = rt::adaptive_round_time(tiny, 1, 0, kLength);
    expect(root.source == AdaptiveTimeSource::Modelled, "K0 has a positive fit below float range");
    expect_near(root.seconds / d, 0.5, 1e-12, "K0's extrapolated timing does not round to zero");
    expect_near(root.optimistic_seconds / d, 0.4, 1e-12, "the optimism band also stays positive");
    time_round(tiny, 0, 2.0F * d);
    expect_near(tiny.residual_sq_sum, 9.009, 1e-12,
                "the relative error (2d / 0.5d - 1) does not poison the timing model");
    constexpr std::uint32_t arms[] = {0, 1, 3};
    rt::AdaptiveHopRates pool;
    const rt::AdaptiveDraftState request;
    const rt::AdaptiveDraftRow rows[] = {{&request, 3}};
    expect(selected(pool, tiny, arms, rows).arm == 1,
           "rates above float range are compared rather than tied at infinity");

    constexpr float large = std::numeric_limits<float>::max();
    rt::AdaptiveRoundTimeModel huge;
    plant_time(huge, 1, large / 8.0F);
    plant_time(huge, 3, large);
    const auto wide = rt::adaptive_round_time(huge, 1, 5, kLength);
    expect(wide.source == AdaptiveTimeSource::Modelled, "a finite fit can exceed float range");
    expect_near(wide.seconds / large, 1.875, 1e-12, "the extrapolated estimate stays finite");
    expect_near(wide.optimistic_seconds / large, 1.5, 1e-12,
                "the optimistic estimate stays finite as well");
    expect(rt::adaptive_round_time(huge, 1, 0, kLength).source == AdaptiveTimeSource::Unknown,
           "a negative fit is not a scorable timing estimate");
}

void test_invalid_timing_observations() {
    rt::AdaptiveRoundTimeModel time;
    time_round(time, 1, 0.010F);
    const auto invalid_dimensions = [&](std::uint32_t rows, std::uint32_t arm) {
        time_round(time, arm, 0.001F, rows);
        const auto estimate = rt::adaptive_round_time(time, rows, arm, kLength);
        expect(estimate.source == AdaptiveTimeSource::Unknown,
               "invalid timing dimensions return Unknown");
    };
    invalid_dimensions(0, 1);
    invalid_dimensions(ninfer::kMaximumConcurrency + 1, 1);
    invalid_dimensions(1, rt::kAdaptiveMaxDraftTokens + 1);
    for (const float seconds : {0.0F, -0.001F, std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()}) {
        time_round(time, 1, seconds);
    }
    const auto unchanged = rt::adaptive_round_time(time, 1, 1, kLength);
    expect(unchanged.source == AdaptiveTimeSource::Provisional,
           "invalid observations cannot confirm an existing sample");
    expect_near(unchanged.seconds, 0.010, 1e-8, "invalid observations leave the timing unchanged");
}

void test_clipped_rows_and_k0_escape() {
    rt::AdaptiveHopRates pool;
    rt::AdaptiveRoundTimeModel time;
    rt::AdaptiveDraftState request;
    constexpr std::uint32_t arms[] = {0, 1, 2, 3};
    plant_time(time, 0, 0.009F, 2);
    plant_time(time, 1, 0.010F, 2);
    plant_time(time, 2, 0.0121F, 2);
    plant_time(time, 3, 0.040F, 2);
    rt::AdaptiveDraftRow pair[] = {{&request, 3}, {&request, 3}};
    expect(selected(pool, time, arms, pair).arm == 2, "unclipped yields justify K2");
    pair[1].cap = 1;
    expect(selected(pool, time, arms, pair).arm == 1, "clip yield per row, not physical seconds");
    pair[1].cap = 0;
    expect_near(rt::adaptive_expected_tokens(pool, request, 3, 0), 1.0, 0.0,
                "a zero-cap row contributes its root under wider arms");
    pair[0].cap = 0;
    expect(rt::adaptive_pick_draft(pool, time, arms, pair, kLength).arm == 0,
           "all rows at zero budget can launch only K0");

    // Rejections force K0. Its rounds must then age the request evidence without training the
    // pool, until an arm with drafts is again preferred. This is an exploitation decision, not
    // escape by random probe alone.
    for (int i = 0; i < 80; ++i) { observe(pool, request, 1, 1, 0); }
    pair[0].cap = pair[1].cap = 1;
    expect(selected(pool, time, arms, pair).arm == 0, "K0 wins when drafting does not repay time");
    std::uint32_t after = 0;
    for (int i = 0; i < 160 && after == 0; ++i) {
        observe(pool, request, 0, 0, 0, AdaptiveRoundRole::PoolProbe);
        after = selected(pool, time, arms, pair).arm;
    }
    expect(after == 1, "completed K0 rounds relax evidence back toward the prior");
}

constexpr double kColdTwoHopYield = 1.0 + 0.65 + 0.65 * 0.65;

void test_local_hazard_prediction() {
    rt::AdaptiveHopRates pool;
    rt::AdaptiveDraftState request{.law = AdaptiveDraftLaw::PLess};
    expect_near(rt::adaptive_expected_tokens(pool, request, 5, 2), kColdTwoHopYield, 1e-6,
                "cold yield is one plus the survival of each funded hop");

    observe(pool, request, 5, 2, 2, AdaptiveRoundRole::PoolProbe);
    const double theta0 = 1.0 / (1.0 + 1.0 / 0.35);
    const double theta1 = (1.0 + 0.5 * (theta0 / 0.35 - 1.0)) / (1.0 + 1.0 / 0.35);
    const double local  = 1.0 + (1.0 - theta0) + (1.0 - theta0) * (1.0 - theta1);
    expect_near(rt::adaptive_expected_tokens(pool, request, 5, 2), local, 1e-6,
                "a completed short proposal still trains the request with inherited priors");
    expect(request.hazard_exposure[2] == 0.0F, "all accepted is not a rejection after the extent");
}

void test_pool_training_requires_a_full_completed_probe() {
    rt::AdaptiveHopRates pool;
    rt::AdaptiveDraftState request{.law = AdaptiveDraftLaw::PLess};
    const rt::AdaptiveDraftState fresh{.law = AdaptiveDraftLaw::PLess};
    const auto prediction = [&](std::uint32_t cap) {
        return rt::adaptive_expected_tokens(pool, fresh, 5, cap);
    };
    // Seed beyond the prior, so an excluded observation that only discounts evidence is visible.
    for (int i = 0; i < 32; ++i) { observe(pool, request, 5, 5, 1, AdaptiveRoundRole::PoolProbe); }
    const auto before_one = prediction(1);
    const auto before_two = prediction(2);
    expect(before_one > 1.65F && before_two != static_cast<float>(kColdTwoHopYield),
           "probes seed the first two hops with non-prior evidence");
    const auto expect_unchanged = [&](std::string_view message) {
        expect(prediction(1) == before_one && prediction(2) == before_two, message);
    };
    observe(pool, request, 0, 0, 0, AdaptiveRoundRole::PoolProbe);
    expect_unchanged("a K0 probe neither trains nor discounts the pool");
    observe(pool, request, 5, 5, 0, AdaptiveRoundRole::Selected);
    expect_unchanged("a selected round neither trains nor discounts the pool");
    observe(pool, request, 5, 2, 2, AdaptiveRoundRole::PoolProbe);
    expect_unchanged("a clipped probe neither trains nor discounts the pool");

    const auto local_before = request;
    const rt::AdaptiveDraftChoice probe{.arm = 5, .role = AdaptiveRoundRole::PoolProbe};
    const rt::AdaptiveDraftObservation truncated{&request, 5, 0, AdaptiveWalk::Truncated};
    rt::adaptive_observe_draft_round(pool, probe, std::span(&truncated, 1));
    expect_unchanged("a truncated probe neither trains nor discounts the pool");
    expect(request.hazard_failures == local_before.hazard_failures &&
               request.hazard_exposure == local_before.hazard_exposure,
           "matcher/budget truncation does not update local evidence");
    const rt::AdaptiveDraftObservation cancelled{&request, 5, 5, AdaptiveWalk::Cancelled};
    rt::adaptive_observe_draft_round(pool, probe, std::span(&cancelled, 1));
    expect_unchanged("a cancelled probe neither trains nor discounts the pool");
    expect(request.hazard_failures == local_before.hazard_failures &&
               request.hazard_exposure == local_before.hazard_exposure,
           "cancellation does not update local evidence");

    observe(pool, request, 5, 5, 0, AdaptiveRoundRole::PoolProbe);
    expect(prediction(1) < before_one, "a full-width completed probe can update the pool");
    for (int i = 0; i < 250; ++i) { observe(pool, request, 5, 5, 0, AdaptiveRoundRole::PoolProbe); }
    expect(prediction(2) < rt::adaptive_expected_tokens(pool, fresh, 2, 2),
           "a clipped K5 row still uses the learned K5 block hazard instead of K2's");
    for (const auto law : {AdaptiveDraftLaw::Greedy, AdaptiveDraftLaw::Sampled}) {
        const rt::AdaptiveDraftState other{.law = law};
        expect_near(rt::adaptive_expected_tokens(pool, other, 5, 2), kColdTwoHopYield, 1e-6,
                    "p-less probes do not move other laws' hazards");
    }
}

void test_settlement_order_affects_only_the_pool() {
    rt::AdaptiveHopRates success_first;
    rt::AdaptiveDraftState seed{.law = AdaptiveDraftLaw::PLess};
    observe(success_first, seed, 1, 1, 0, AdaptiveRoundRole::PoolProbe);
    auto failure_first = success_first;
    const rt::AdaptiveDraftState neutral{.law = AdaptiveDraftLaw::PLess};
    auto success          = neutral;
    auto failure          = neutral;
    auto reversed_success = neutral;
    auto reversed_failure = neutral;
    // A neutral prediction is 1 + (1 - H), before any rows settle. The one seed failure gives P.
    const double hazard = 2.0 - rt::adaptive_expected_tokens(success_first, neutral, 1, 1);
    const double pooled = (1.0 + 16.0 * 0.35) / 17.0;
    const rt::AdaptiveDraftChoice probe{.arm = 1, .role = AdaptiveRoundRole::PoolProbe};
    const rt::AdaptiveDraftObservation forward[] = {{&success, 1, 1, AdaptiveWalk::Complete},
                                                    {&failure, 1, 0, AdaptiveWalk::Complete}};
    const rt::AdaptiveDraftObservation reverse[] = {
        {&reversed_failure, 1, 0, AdaptiveWalk::Complete},
        {&reversed_success, 1, 1, AdaptiveWalk::Complete}};
    rt::adaptive_observe_draft_round(success_first, probe, forward);
    rt::adaptive_observe_draft_round(failure_first, probe, reverse);
    expect_near(success.hazard_exposure[0], hazard / pooled, 1e-6,
                "exposure is H/P before settlement");
    expect(success.hazard_exposure == failure.hazard_exposure &&
               success.hazard_exposure == reversed_success.hazard_exposure &&
               failure.hazard_exposure == reversed_failure.hazard_exposure,
           "mixed outcomes use the pre-update pool regardless of row order");
    expect(success.hazard_failures[0] == 0.0F && failure.hazard_failures[0] == 1.0F &&
               success.hazard_failures == reversed_success.hazard_failures &&
               failure.hazard_failures == reversed_failure.hazard_failures,
           "each row records its own outcome regardless of row order");
    expect(rt::adaptive_expected_tokens(success_first, neutral, 1, 1) <
               rt::adaptive_expected_tokens(failure_first, neutral, 1, 1),
           "the pool discounts per row, so a later failure lowers its yield more");
}

void test_probe_draw_is_content_neutral() {
    constexpr std::uint32_t arms[] = {0, 1};
    rt::AdaptiveRoundTimeModel time;
    plant_time(time, 0, 0.010F);
    plant_time(time, 1, 0.016F);
    rt::AdaptiveHopRates pool;
    rt::AdaptiveDraftState poor{.law = AdaptiveDraftLaw::PLess};
    for (int i = 0; i < 200; ++i) { observe(pool, poor, 1, 1, 0, AdaptiveRoundRole::Selected); }
    const rt::AdaptiveDraftState fresh{.law = AdaptiveDraftLaw::PLess};
    const rt::AdaptiveDraftRow fresh_rows[] = {{&fresh, 1}};
    const rt::AdaptiveDraftRow poor_rows[]  = {{&poor, 1}};
    const double cutoff  = 0.75 / rt::adaptive_round_time(time, 1, 0, kLength).seconds;
    const double seconds = rt::adaptive_round_time(time, 1, 1, kLength).seconds;
    expect(rt::adaptive_expected_tokens(pool, fresh, 1, 1) / seconds > cutoff &&
               rt::adaptive_expected_tokens(pool, poor, 1, 1) / seconds < cutoff,
           "with a cold law pool, the local K1 rates straddle the thinning cutoff");
    auto poor_pool = pool;
    bool paired    = true;
    int fresh_k1   = 0;
    for (int i = 0; i < 4096; ++i) {
        const auto a = rt::adaptive_pick_draft(pool, time, arms, fresh_rows, kLength);
        const auto b = rt::adaptive_pick_draft(poor_pool, time, arms, poor_rows, kLength);
        paired       = paired && a.role == b.role &&
                       (a.role != AdaptiveRoundRole::PoolProbe || a.arm == b.arm);
        if (a.role == AdaptiveRoundRole::PoolProbe && a.arm == 1) { ++fresh_k1; }
    }
    expect(fresh_k1 > 0 && paired, "probe draws and thinning ignore request-local evidence");
}

void test_probe_draw_is_law_conditioned() {
    constexpr std::uint32_t arms[] = {0, 1, 2};
    rt::AdaptiveRoundTimeModel time;
    plant_time(time, 0, 0.010F);
    plant_time(time, 1, 0.016F);
    plant_time(time, 2, 0.080F);
    rt::AdaptiveHopRates pool;
    rt::AdaptiveDraftState seed{.law = AdaptiveDraftLaw::PLess};
    for (int i = 0; i < 200; ++i) { observe(pool, seed, 1, 1, 0, AdaptiveRoundRole::PoolProbe); }
    const rt::AdaptiveDraftState fresh{.law = AdaptiveDraftLaw::PLess};
    const rt::AdaptiveDraftState greedy;
    const rt::AdaptiveDraftRow p_less_rows[] = {{&fresh, 2}};
    const rt::AdaptiveDraftRow greedy_rows[] = {{&greedy, 2}};
    const rt::AdaptiveDraftRow capped_rows[] = {{&greedy, 1}};
    auto greedy_pool                         = pool;
    auto capped_pool                         = pool;
    std::array<std::uint32_t, 3> p_less_draws{}, greedy_draws{}, capped_draws{};
    const auto tally = [](const auto& choice, auto& draws) {
        if (choice.role == AdaptiveRoundRole::PoolProbe) { ++draws[choice.arm]; }
    };
    for (int i = 0; i < 96'000; ++i) {
        tally(rt::adaptive_pick_draft(pool, time, arms, p_less_rows, kLength), p_less_draws);
        tally(rt::adaptive_pick_draft(greedy_pool, time, arms, greedy_rows, kLength), greedy_draws);
        tally(rt::adaptive_pick_draft(capped_pool, time, arms, capped_rows, kLength), capped_draws);
    }
    expect(greedy_draws[0] > 850 && greedy_draws[0] < 1150 && greedy_draws[1] > 850 &&
               greedy_draws[1] < 1150,
           "competitive arms draw uniformly at one opportunity in 32, including K0");
    expect(greedy_draws[2] > 70 && greedy_draws[2] < 180,
           "a dominated arm has an eighth of its usual probe opportunities");
    expect(p_less_draws[0] == greedy_draws[0] && p_less_draws[1] > 70 && p_less_draws[1] < 180,
           "only the law trained on first-hop rejections thins K1");
    expect(capped_draws[0] > 1300 && capped_draws[1] > 1300 && capped_draws[2] == 0,
           "probe draw stays within the budget even when excluded widths are captured");

    // With only K1 timed there is no width fit; the same K2 draw must never be thinned.
    rt::AdaptiveRoundTimeModel partial_time;
    plant_time(partial_time, 1, 0.016F);
    rt::AdaptiveHopRates partial_pool;
    std::array<std::uint32_t, 3> unknown_draws{};
    for (int i = 0; i < 96'000; ++i) {
        tally(rt::adaptive_pick_draft(partial_pool, partial_time, arms, greedy_rows, kLength),
              unknown_draws);
    }
    expect(unknown_draws[2] > 850 && unknown_draws[2] < 1150, "an Unknown arm is not thinned");
}

} // namespace

int main() {
    test_cold_bootstrap_then_rate_argmax();
    test_context_and_nearest_batch_transfer();
    test_provisional_expired_and_copy_overlapped_timing();
    test_extreme_timing_estimates_and_rates();
    test_invalid_timing_observations();
    test_clipped_rows_and_k0_escape();
    test_local_hazard_prediction();
    test_pool_training_requires_a_full_completed_probe();
    test_settlement_order_affects_only_the_pool();
    test_probe_draw_is_content_neutral();
    test_probe_draw_is_law_conditioned();
    if (failures != 0) { return 1; }
    std::cout << "Shared adaptive draft policy checks passed\n";
    return 0;
}
