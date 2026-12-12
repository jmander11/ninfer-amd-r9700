#pragma once

#include "runtime/contract/transient_region.h"
#include "runtime/contract/types.h"
#include "targets/qwen4/impl/runtime/program.h"
#include "targets/qwen3/impl/runtime/kv_ram_snapshot.h"
#include "targets/qwen3/impl/runtime/kv_disk_snapshot.h"

#include <ninfer/targets/qwen3/prepared_prompt.h>

#include <ninfer/targets/qwen3/frontend.h>

namespace ninfer::targets::qwen4 {

struct RequestBasePlan {
    runtime::RequestPlanSummary resources;
    runtime::ResolvedExecutionOptions execution;
    std::shared_ptr<const std::vector<std::uint64_t>> hashes;

    [[nodiscard]] const auto& summary() const noexcept { return resources; }
};

struct RequestPlan : RequestBasePlan {
    std::optional<std::uint32_t> source_lane;
    std::optional<qwen3::RewriteCheckpointSpec> rewrite;

    [[nodiscard]] bool captures_rollback() const noexcept {
        return hashes && execution.cache_write && resources.reusable_prompt_tokens != 0 &&
               resources.reusable_prompt_tokens < resources.prompt_tokens;
    }
};

struct DiskArtifactIdentity {
    std::string model, weights, tensors, frontend;
};

// Exact resident, retained RAM/disk and live RAM continuation ownership.
class EngineProgram {
public:
    static constexpr bool exact_continuation_admission = true;
    EngineProgram(DeviceContext&, const ModelView&, const ExpertRecordSource&,
                  const NgramHashConstants&, const std::filesystem::path&, ProgramOptions,
                  std::size_t dense_device_bytes, const artifact::LoadProgress*,
                  DiskArtifactIdentity);
    ~EngineProgram();

    [[nodiscard]] RequestBasePlan plan_request_base(const qwen3::PreparedPrompt&,
                                                    const runtime::ResolvedExecutionOptions&) const;
    [[nodiscard]] RequestPlan plan_request_for_lane(std::uint32_t, const qwen3::PreparedPrompt&,
                                                    const RequestBasePlan&) const;
    [[nodiscard]] runtime::AdmissionResources admission_capacity() const;
    [[nodiscard]] bool can_admit_lane(std::uint32_t, const RequestPlan&) const;
    [[nodiscard]] bool can_admit_lane_after_retained_eviction(std::uint32_t,
                                                              const RequestPlan&) const;
    [[nodiscard]] bool can_admit_lane_after_releasing(std::uint32_t, const RequestPlan&,
                                                      std::span<const std::uint32_t>) const;
    [[nodiscard]] bool kv_fits_after_releasing(std::uint32_t, const runtime::AdmissionResources&,
                                               std::span<const std::uint32_t>) const;
    [[nodiscard]] bool has_retained_lane(std::uint32_t) const noexcept;
    [[nodiscard]] bool retained_lane_cache_writable(std::uint32_t) const noexcept;
    [[nodiscard]] bool retained_lane_precedes(std::uint32_t, std::uint32_t) const noexcept;
    [[nodiscard]] bool retained_lane_extended_by(std::uint32_t, const RequestPlan&) const;
    bool retain_reusable_lane(std::uint32_t);
    bool revert_cancelled_prefill_lane(std::uint32_t);
    void evict_retained_lane(std::uint32_t);
    void retire_lane(std::uint32_t);
    void mark_turn_closed(std::uint32_t);
    bool copy_reusable_prompt(std::uint32_t, std::uint32_t, std::vector<TokenId>&,
                              std::uint32_t&) const;
    void fork_retained_lane(std::uint32_t destination, std::uint32_t source, const RequestPlan&);

    [[nodiscard]] RequestPlan plan_ram_reuse(const qwen3::PreparedPrompt&,
                                             const RequestBasePlan&) const;
    [[nodiscard]] std::uint64_t kv_ram_index_version() const noexcept;
    [[nodiscard]] qwen3::detail::KvRamSnapshot kv_ram_snapshot() const noexcept;
    [[nodiscard]] qwen3::detail::KvRamCopySeconds harvest_kv_ram_copy_seconds();
    bool capture_retained_lane(std::uint32_t, std::uint64_t*, bool, bool*,
                               std::span<const std::uint64_t>);
    bool preserve_retained_lane(std::uint32_t, std::uint64_t&, bool, bool&);
    void retarget_plan_to_ram(RequestPlan&, std::uint64_t);
    void claim_ram_entry(std::uint64_t);
    void release_ram_entry(std::uint64_t);
    void discard_ram_capture(std::uint64_t);
    void restore_ram_entry(std::uint32_t, std::uint64_t, const RequestPlan&);
    void finish_ram_restore(std::uint64_t, runtime::CacheReadIntent);
    [[nodiscard]] bool ram_restore_ready(std::uint64_t) const;
    [[nodiscard]] bool kv_ram_copies_ready() const;
    [[nodiscard]] bool kv_copies_ready() const;
    [[nodiscard]] bool kv_ram_reclaim_pending() const;
    [[nodiscard]] bool direct_spill_holds_lane(std::uint32_t) const;
    [[nodiscard]] RequestPlan plan_disk_reuse(const qwen3::PreparedPrompt&,
                                              const RequestBasePlan&) const;
    [[nodiscard]] std::uint64_t kv_disk_index_version() const;
    [[nodiscard]] std::optional<qwen3::detail::KvDiskSnapshot> try_kv_disk_snapshot() const;
    [[nodiscard]] qwen3::detail::KvDiskCopySeconds harvest_kv_disk_copy_seconds();
    bool claim_disk_entry(std::uint64_t, std::uint32_t, std::uint64_t, std::uint64_t, std::uint32_t,
                          PrefixReusePath, std::uint64_t);
    void release_disk_entry(std::uint64_t);
    void consume_disk_entry(std::uint64_t);
    void invalidate_disk_entry(std::uint64_t);
    void prefetch_disk_plan(std::uint64_t, const RequestPlan&);
    [[nodiscard]] bool disk_restore_ready(std::uint64_t) const;
    void restore_disk_entry(std::uint32_t, std::uint64_t, const RequestPlan&);
    void pump_disk_restore();
    [[nodiscard]] bool kv_disk_restore_failed() const;
    [[nodiscard]] std::uint64_t pending_disk_restore_ticket() const;
    void wait_kv_disk_copies();
    void cancel_disk_restore();
    void begin_copy_hold_cancel();
    void set_cache_idle(bool);
    [[nodiscard]] std::optional<std::chrono::steady_clock::time_point> idle_lane_deadline() const;
    [[nodiscard]] std::optional<std::uint32_t> expire_idle_lane();
    void wait_kv_ram_copies();
    void wait_kv_ram_copies_on_compute();
    void synchronize_all();
    void shutdown_kv_tiers(const LoadProgress&);
    [[nodiscard]] bool copy_hold_cancel_settled() const;

    [[nodiscard]] static constexpr std::uint32_t mixed_forward() noexcept { return 0; }

    [[nodiscard]] bool chunked_execution_enabled() const noexcept;
    [[nodiscard]] runtime::AdmissionResources
    completion_resources(const RequestBasePlan&, std::uint32_t prompt_bound) const;
    [[nodiscard]] runtime::ExecutionWindow plan_window(std::uint32_t lane,
                                                       std::uint32_t output_tokens) const;
    [[nodiscard]] runtime::ExecutionWindow plan_suspended_window(std::uint64_t owner,
                                                                 std::uint32_t output_tokens) const;
    bool shrink_window(std::uint32_t lane, const runtime::ExecutionWindow&);
    bool grant_window(std::uint32_t lane, const runtime::ExecutionWindow&);
    bool reserve_suspension_credit(std::uint64_t owner, std::size_t bytes);
    void release_suspension_credit(std::uint64_t owner);
    bool start_suspend(std::uint32_t lane, std::uint64_t owner);
    [[nodiscard]] bool suspension_ready(std::uint64_t owner) const;
    void finish_suspend(std::uint32_t lane, std::uint64_t owner);
    bool start_resume(std::uint32_t lane, std::uint64_t owner, const runtime::ExecutionWindow&);
    [[nodiscard]] bool resume_ready(std::uint64_t owner) const;
    void finish_resume(std::uint32_t lane, std::uint64_t owner);
    void discard_suspended(std::uint64_t owner);

    runtime::PrefillStepResult start_prefill_lane(std::uint32_t, qwen3::PreparedPrompt&&,
                                                  RequestPlan&&, runtime::TransientRegion,
                                                  qwen3::OutputSession*, bool,
                                                  std::uint64_t request_id = 0);
    void trace_request_outcome(std::uint64_t request, std::optional<FinishReason>,
                               std::size_t generated) noexcept;
    runtime::PrefillStepResult advance_prefill_lane(std::uint32_t, bool);
    void resolve_prefill_lane(std::uint32_t, bool terminal);
    runtime::BatchedGeneratedRound decode_batch(std::span<const std::uint32_t>,
                                                std::span<const runtime::RoundBudget>);
    void resolve_pending_batch(std::span<const std::uint32_t>, std::span<const std::uint32_t>,
                               std::span<const std::uint8_t>, std::span<const std::uint8_t>,
                               std::span<const std::uint8_t>);
    void abort_lane(std::uint32_t) noexcept;
    void set_suppressed_tokens_lane(std::uint32_t, std::span<const TokenId>);

    void clear_suppressed_tokens_lane(std::uint32_t lane) { set_suppressed_tokens_lane(lane, {}); }

    void set_typical_cycle_reasoning_lane(std::uint32_t, bool);
    [[nodiscard]] GenerationTimings generation_timings_lane(std::uint32_t) const;
    [[nodiscard]] SpeculativeStats speculative_stats_lane(std::uint32_t) const;
    [[nodiscard]] runtime::AdaptiveDraftState adaptive_draft_evidence_lane(std::uint32_t) const;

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
