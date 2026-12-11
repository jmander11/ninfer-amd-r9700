#pragma once

#include "targets/qwen4/impl/config.h"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <span>
#include <thread>

namespace ninfer::targets::qwen4 {

struct SpeculationLogRow {
    std::uint64_t request = 0, batch = 0;
    int lanes = 0, k = 0, extent = 0, sampler = 0;
    std::uint32_t accepted = 0, published = 0;
    float draft_temperature = 0;
    std::array<float, kDflashMaxK> top1{};
};

// One Engine producer, one file writer. A full batch is dropped together rather than
// holding the decode/publication thread behind a slow sink.
class SpeculationLog {
public:
    explicit SpeculationLog(const std::filesystem::path& path);
    ~SpeculationLog();
    void submit(std::span<const SpeculationLogRow> rows) noexcept;
private:
    void run();
    static constexpr std::uint64_t kStop = std::uint64_t{1} << 63;
    std::ofstream file_;
    std::array<SpeculationLogRow, 4096> queue_;
    alignas(64) std::atomic<std::uint64_t> written_{0};
    alignas(64) std::atomic<std::uint64_t> read_{0};
    std::uint64_t dropped_ = 0;
    std::thread writer_;
};

} // namespace ninfer::targets::qwen4
