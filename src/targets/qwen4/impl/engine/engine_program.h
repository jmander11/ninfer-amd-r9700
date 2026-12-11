#pragma once

#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "targets/qwen4/impl/runtime/program.h"

#include <ninfer/targets/qwen3/frontend.h>

namespace ninfer::targets::qwen4 {

struct RequestBasePlan {
    runtime::RequestPlanSummary resources;
    runtime::ResolvedExecutionOptions execution;
    [[nodiscard]] const auto& summary() const noexcept { return resources; }
};

struct RequestPlan : RequestBasePlan {};

// Cold inference: every request owns a complete reservation until it settles.
// Model input is already licensed before Program sees it; next-token sampling is tentative.
class EngineProgram {
public:
    static constexpr bool cold_only = true;
    EngineProgram(DeviceContext&, const ModelView&, const ExpertRecordSource&,
                  const NgramHashConstants&, const std::filesystem::path&, ProgramOptions,
                  std::size_t dense_device_bytes, const artifact::LoadProgress*);
    ~EngineProgram();

    [[nodiscard]] RequestBasePlan plan_request_base(const qwen3::PreparedPrompt&,
                                      const runtime::ResolvedExecutionOptions&) const;
    [[nodiscard]] RequestPlan plan_request_for_lane(std::uint32_t, const qwen3::PreparedPrompt&,
                                                     const RequestBasePlan&) const;
    [[nodiscard]] runtime::AdmissionResources admission_capacity() const;
    [[nodiscard]] bool can_admit_lane(std::uint32_t, const RequestPlan&) const;
    [[nodiscard]] static constexpr std::uint32_t mixed_forward() noexcept { return 0; }
    [[nodiscard]] static constexpr bool chunked_execution_enabled() noexcept { return false; }

    runtime::PrefillStepResult start_prefill_lane(std::uint32_t, qwen3::PreparedPrompt&&,
        RequestPlan&&, runtime::TransientRegion, qwen3::OutputSession*, bool);
    runtime::PrefillStepResult advance_prefill_lane(std::uint32_t, bool);
    void resolve_prefill_lane(std::uint32_t, bool terminal);
    runtime::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t>,
                                                std::span<const runtime::RoundBudget>);
    void resolve_pending_batch(std::span<const std::uint32_t>, std::span<const std::uint32_t>,
        std::span<const std::uint8_t>, std::span<const std::uint8_t>, std::span<const std::uint8_t>);
    void abort_lane(std::uint32_t) noexcept;
    void set_suppressed_tokens_lane(std::uint32_t, std::span<const TokenId>);
    void clear_suppressed_tokens_lane(std::uint32_t lane) { set_suppressed_tokens_lane(lane, {}); }
    void set_typical_cycle_reasoning_lane(std::uint32_t, bool);
    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t) const;
    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t) const;

    static void validate_score_options(const ScoreOptions&);
    ScoreResult score(qwen3::PreparedPrompt&&, RequestPlan&&, runtime::TransientRegion,
                      const ScoreOptions&);
    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] runtime::KvCapacityResolution capacity_resolution(KvCapacityMode) const;
    [[nodiscard]] runtime::KvGpuSnapshot kv_gpu_snapshot() const;
    void reset_memory_peaks() noexcept {}

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::targets::qwen4
