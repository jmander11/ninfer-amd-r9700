#include "targets/qwen4/impl/runtime/speculation_log.h"

#include <stdexcept>

namespace ninfer::targets::qwen4 {

SpeculationLog::SpeculationLog(const std::filesystem::path& path) : file_(path, std::ios::app) {
    if (!file_) throw std::runtime_error("cannot open Qwen4 --speculation-log: " + path.string());
    writer_ = std::thread([this] { run(); });
}

SpeculationLog::~SpeculationLog() {
    written_.fetch_or(kStop, std::memory_order_release);
    written_.notify_one();
    writer_.join();
    file_ << "{\"dropped_batches\":" << dropped_ << "}\n";
}

void SpeculationLog::submit(std::span<const SpeculationLogRow> rows) noexcept {
    auto write = written_.load(std::memory_order_relaxed);
    if (write - read_.load(std::memory_order_acquire) + rows.size() > queue_.size()) {
        ++dropped_;
        return;
    }
    for (const auto& row : rows) queue_[write++ % queue_.size()] = row;
    written_.store(write, std::memory_order_release);
    written_.notify_one();
}

void SpeculationLog::run() {
    std::uint64_t read = 0;
    for (;;) {
        const auto state = written_.load(std::memory_order_acquire);
        while (read != (state & ~kStop)) {
            const auto row = queue_[read++ % queue_.size()];
            read_.store(read, std::memory_order_release);
            file_ << "{\"request\":" << row.request << ",\"batch\":" << row.batch
                  << ",\"concurrency\":" << row.lanes << ",\"k\":" << row.k
                  << ",\"extent\":" << row.extent << ",\"accepted\":" << row.accepted
                  << ",\"published\":" << row.published << ",\"sampler\":" << row.sampler
                  << ",\"draft_temperature\":" << row.draft_temperature << ",\"top1_q\":[";
            for (int i = 0; i < row.extent; ++i) {
                if (i) file_ << ',';
                file_ << row.top1[i];
            }
            file_ << "]}\n";
        }
        if (state & kStop) return;
        written_.wait(state, std::memory_order_acquire);
    }
}

} // namespace ninfer::targets::qwen4
