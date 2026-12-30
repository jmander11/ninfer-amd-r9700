#pragma once

#include "artifact/materializer.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "targets/qwen4/impl/load/expert_record_source.h"
#include "targets/qwen4/impl/runtime/expert_residency.h"

#include <bitset>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace ninfer::targets::qwen4 {

inline constexpr std::size_t kExpertBankBytes = kExpertRecordCount * kExpertRecordBytes;

enum class ExpertTailPolicy { RequireAllResident, AllowMappedTail };

struct ResidentExpertOptions {
    std::size_t reserved_vram_bytes = 0;
    ExpertTailPolicy policy         = ExpertTailPolicy::RequireAllResident;
    // A test-only ceiling on the automatic budget, not a required number of bytes.
    std::optional<std::size_t> diagnostic_cap_bytes = std::nullopt;
    // An explicit Program budget must fit (even before rounding to whole records).
    // Mutually exclusive with the diagnostic cap.
    std::optional<std::size_t> program_budget_bytes = std::nullopt;
    // Additional host commitments not yet allocated (resident n-grams, RAM/SSD tiers).
    std::uint64_t future_host_bytes = 0;
    std::size_t future_pinned_bytes = 0;
};

struct ResidentExpertPlan {
    std::bitset<kExpertRecordCount> tail; // layer-major
    std::size_t resident_bytes = 0;
    std::size_t tail_bytes     = 0;
};

// Plan from free VRAM after caller-owned allocations. Whole slots only; overflow goes to the
// coldest experts (ascending supplied prior, then index). used_bytes, if not empty, gives each
// record's resident size (ExpertRecordRange); a tail record always keeps a whole slot.
// No HIP calls. place() refines this plan with actual mapping and slab costs.
[[nodiscard]] ResidentExpertPlan
plan_resident_experts(std::size_t free_vram_bytes, const ResidentExpertOptions& options,
                      std::span<const std::uint32_t> prior,
                      std::span<const std::uint32_t> used_bytes = {});

// Owns the routed records (packed to their used sizes) and an I64 table holding their U64
// address bits. Dense binding
// already supplies each layer's FP32 [3,256] multipliers and shared expert. Those stay in the
// LoadedModel: set each bank's expert_table to the corresponding layer_table() here.
// Single-owner, not thread-safe. Program must keep this owner alive longer than its graphs
// and all views of the bank, and settle consumers before releasing it. DeviceContext and
// LoadedModel must outlive Program, including its teardown.
class ResidentExperts {
public:
    explicit ResidentExperts(DeviceContext& device);
    ResidentExperts(const ResidentExperts&)            = delete;
    ResidentExperts& operator=(const ResidentExperts&) = delete;

    // The address is stable even before place(), for graph capture only. Do not execute an Op
    // reading this view until place() returns. Settle all consumers before destroying the owner.
    [[nodiscard]] Tensor layer_table(std::int32_t layer) const;

    [[nodiscard]] bool placed() const noexcept { return state_ == State::Placed; }

    // Resolve measured AMD VRAM/GTT costs before streaming once into fixed slots. Return the
    // actual plan. Progress may abort the pass before commit; completion is a best-effort
    // notification only. Recursive and repeated placement are rejected.
    ResidentExpertPlan place(const ExpertRecordSource& source, const ResidentExpertOptions& options,
                             std::span<const std::uint32_t> prior,
                             const artifact::LoadProgress* progress = nullptr);

private:
    enum class State { Empty, Placing, Placed };

    ResidentExpertPlan place_records(const ExpertRecordSource& source,
                                     const ResidentExpertOptions& options,
                                     std::span<const std::uint32_t> prior,
                                     const artifact::LoadProgress* progress);

    DeviceContext& device_;
    DeviceBuffer table_;
    DeviceBuffer resident_;
    MappedExpertTail tail_;
    State state_ = State::Empty;
};

} // namespace ninfer::targets::qwen4
