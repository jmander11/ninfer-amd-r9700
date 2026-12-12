#include "targets/qwen4/impl/runtime/speculation_log.h"

#include <stdexcept>

namespace ninfer::targets::qwen4 {
namespace {
const char* time_source_name(runtime::AdaptiveTimeSource source) noexcept {
    switch (source) {
    case runtime::AdaptiveTimeSource::Measured: return "measured";
    case runtime::AdaptiveTimeSource::Provisional: return "provisional";
    case runtime::AdaptiveTimeSource::Modelled: return "modelled";
    case runtime::AdaptiveTimeSource::Unknown: return "unknown";
    }
    return "unknown";
}
} // namespace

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

void SpeculationLog::submit(std::span<const SpeculationLogRow> rows, const SpeculationLogBatch& timings) noexcept {
    auto write = written_.load(std::memory_order_relaxed);
    if (write - read_.load(std::memory_order_acquire) + rows.size() > queue_.size()) {
        ++dropped_;
        return;
    }
    for (std::size_t i = 0; i < rows.size(); ++i)
        queue_[write++ % queue_.size()] = {rows[i], i == 0 ? std::optional(timings) : std::nullopt};
    written_.store(write, std::memory_order_release);
    written_.notify_one();
}

void SpeculationLog::run() {
    std::uint64_t read = 0;
    for (;;) {
        const auto state = written_.load(std::memory_order_acquire);
        while (read != (state & ~kStop)) {
            const auto [row, timings] = queue_[read++ % queue_.size()];
            read_.store(read, std::memory_order_release);
            file_ << "{\"request\":" << row.request << ",\"batch\":" << row.batch
                  << ",\"concurrency\":" << row.lanes << ",\"k\":" << row.k
                  << ",\"extent\":" << row.extent << ",\"accepted\":" << row.accepted
                  << ",\"published\":" << row.published << ",\"sampler\":" << row.sampler
                  << ",\"full_walk\":" << (row.full_walk ? "true" : "false")
                  << ",\"explored\":" << (row.explored ? "true" : "false")
                  << ",\"time_source\":\"" << time_source_name(row.time_source) << '"'
                  << ",\"replay_ms\":" << row.replay_ms
                  << ",\"draft_temperature\":" << row.draft_temperature << ",\"top1_q\":[";
            for (int i = 0; i < row.extent; ++i) {
                if (i) file_ << ',';
                file_ << row.top1[i];
            }
            file_ << ']';
            if (timings) {
                file_ << ",\"timings\":{\"append_width\":" << timings->append_width << ",\"candidates\":[";
                bool comma = false;
                for (std::size_t k = 0; k < timings->candidates.size(); ++k) {
                    const auto& c = timings->candidates[k];
                    if (c.tokens == 0) continue;
                    if (comma) file_ << ',';
                    comma = true;
                    file_ << '[' << k << ',' << c.tokens << ',' << 1000 * c.time.seconds << ','
                          << 1000 * c.time.optimistic_seconds << ",\"" << time_source_name(c.time.source) << "\"]";
                }
                file_ << "]}";
            }
            file_ << "}\n";
        }
        if (state & kStop) return;
        written_.wait(state, std::memory_order_acquire);
    }
}

} // namespace ninfer::targets::qwen4
