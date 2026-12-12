#pragma once

#include "targets/qwen4/impl/runtime/forward.h"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <span>
#include <thread>
#include <variant>

namespace ninfer::targets::qwen4 {

struct SpeculationLogRow {
    std::uint64_t request = 0, batch = 0;
    int k = 0, extent = 0;
    runtime::AdaptiveDraftLaw sampler = runtime::AdaptiveDraftLaw::Greedy;
    std::uint32_t raw_accepted = 0, accepted = 0, published = 0;
    float draft_temperature = 0;
    bool full_walk          = false;
    std::array<float, kDflashMaxK> top1{};
    runtime::AdaptiveDraftState prior;
};

struct SpeculationLogBatch {
    DraftCandidates candidates{};
    std::uint64_t batch = 0;
    int lanes = 0, k = 0, append_width = 0, max_context = 0;
    float verify_ms       = 0;
    double host_decode_ms = 0, host_commit_ms = 0;
    runtime::AdaptiveTimingSample timing_sample = runtime::AdaptiveTimingSample::Clean;
    runtime::AdaptiveDraftChoice choice{};
};

struct SpeculationLogOutcome {
    std::uint64_t request;
    std::optional<FinishReason> finish;
    std::size_t generated;
};

// One Engine producer, one file writer. A full batch is dropped together rather than
// holding the decode/publication thread behind a slow sink.
class SpeculationLog {
public:
    SpeculationLog(const std::filesystem::path& path, int ceiling, bool adaptive);
    ~SpeculationLog();
    void submit(std::span<const SpeculationLogRow> rows,
                const SpeculationLogBatch& timing) noexcept;
    void outcome(const SpeculationLogOutcome& result) noexcept;
private:
    void run();
    [[nodiscard]] bool reserve(std::uint64_t write, std::size_t slots) const noexcept;
    void publish(std::uint64_t write) noexcept;
    void begin_record(const char* event);
    void report_failure() noexcept;

    static constexpr std::uint64_t kStop = std::uint64_t{1} << 63;
    using Entry = std::variant<SpeculationLogRow, SpeculationLogBatch, SpeculationLogOutcome>;
    std::string path_, session_;
    std::ofstream file_;
    std::array<Entry, 4096> queue_;
    alignas(64) std::atomic<std::uint64_t> written_{0};
    alignas(64) std::atomic<std::uint64_t> read_{0};
    std::uint64_t dropped_batches_ = 0, dropped_outcomes_ = 0;
    bool failed_ = false; // writer, then destructor after join
    std::thread writer_;
};

} // namespace ninfer::targets::qwen4
