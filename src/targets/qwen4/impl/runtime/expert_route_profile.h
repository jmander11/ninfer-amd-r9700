#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "targets/qwen4/impl/config.h"

#include <array>
#include <bitset>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <span>

namespace ninfer::targets::qwen4 {

struct ResidentExpertPlan;

// Graphs copy only compact route IDs to fixed addresses, before the MoE workspace is reused.
// At the existing target completion wait the ordered-stream owner counts one job per unique
// (layer, expert). Disabled Programs allocate neither the staging nor the counters.
class ExpertRouteProfile {
public:
    explicit ExpertRouteProfile(const std::filesystem::path& stem);
    ~ExpertRouteProfile() noexcept;
    void start(const ResidentExpertPlan& placement);
    void enqueue(int layer, const Tensor& ids, hipStream_t stream);
    void record(int width, int lanes) noexcept;

private:
    static constexpr int kStride = kMaxLanes * kDflashWidth * kMoe.top_k;
    void snapshot(const char* event);
    void check_output();
    void report_failure() noexcept;

    std::string stem_;
    std::ofstream file_;
    PinnedHostBuffer ids_{kLayers * kStride * sizeof(std::int32_t)};
    std::array<std::array<std::uint64_t, kMoeExperts>, kLayers> counts_{};
    std::bitset<kLayers * kMoeExperts> mapped_;
    std::uint64_t rounds_ = 0, hits_ = 0, misses_ = 0;
    std::chrono::steady_clock::time_point next_snapshot_;
    bool started_ = false;
    bool failed_  = false;
};

} // namespace ninfer::targets::qwen4
