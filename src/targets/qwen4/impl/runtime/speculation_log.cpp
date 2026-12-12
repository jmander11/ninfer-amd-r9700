#include "targets/qwen4/impl/runtime/speculation_log.h"

#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
#include <unistd.h>

namespace ninfer::targets::qwen4 {
namespace {
const char* time_source_name(runtime::AdaptiveTimeSource source) noexcept {
    switch (source) {
    case runtime::AdaptiveTimeSource::Measured:
        return "measured";
    case runtime::AdaptiveTimeSource::Provisional:
        return "provisional";
    case runtime::AdaptiveTimeSource::Modelled:
        return "modelled";
    case runtime::AdaptiveTimeSource::Unknown:
        return "unknown";
    }
    return "unknown";
}

const char* sampler_name(runtime::AdaptiveDraftLaw sampler) noexcept {
    switch (sampler) {
    case runtime::AdaptiveDraftLaw::Greedy:
        return "greedy";
    case runtime::AdaptiveDraftLaw::PLess:
        return "p-less";
    case runtime::AdaptiveDraftLaw::Sampled:
        return "sampled";
    }
    return "unknown";
}

const char* outcome_name(std::optional<FinishReason> finish) noexcept {
    if (!finish) return "error";
    switch (*finish) {
    case FinishReason::None:
        return "none";
    case FinishReason::OutputLimit:
        return "output_limit";
    case FinishReason::ContextCapacity:
        return "context_capacity";
    case FinishReason::StopToken:
        return "stop_token";
    case FinishReason::StopString:
        return "stop_string";
    case FinishReason::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

void array(std::ostream& file, std::span<const float> values) {
    file << '[';
    for (std::size_t i = 0; i < values.size(); ++i) file << (i ? "," : "") << values[i];
    file << ']';
}
} // namespace

SpeculationLog::SpeculationLog(const std::filesystem::path& path, int ceiling, bool adaptive)
    : path_(path.string()),
      session_(std::to_string(::getpid()) + "-" +
               std::to_string(std::chrono::system_clock::now().time_since_epoch().count())),
      file_(path, std::ios::app) {
    begin_record("session_start");
    file_ << ",\"version\":1,\"target\":\"qwen4_35b_a3b\",\"ceiling\":" << ceiling
          << ",\"adaptive\":" << std::boolalpha << adaptive << "}\n"
          << std::flush;
    if (!file_) throw std::runtime_error("cannot write Qwen4 --speculation-log: " + path_);
    writer_ = std::thread([this] { run(); });
}

SpeculationLog::~SpeculationLog() {
    written_.fetch_or(kStop, std::memory_order_release);
    written_.notify_one();
    writer_.join();
    if (!failed_) {
        begin_record("drops");
        file_ << ",\"batches\":" << dropped_batches_ << ",\"outcomes\":" << dropped_outcomes_
              << "}\n";
        begin_record("session_end");
        file_ << "}\n" << std::flush;
        if (!file_) report_failure();
    }
}

void SpeculationLog::begin_record(const char* event) {
    file_ << "{\"event\":\"" << event << "\",\"session\":\"" << session_ << '"';
}

bool SpeculationLog::reserve(std::uint64_t write, std::size_t slots) const noexcept {
    return write - read_.load(std::memory_order_acquire) + slots <= queue_.size();
}

void SpeculationLog::publish(std::uint64_t write) noexcept {
    written_.store(write, std::memory_order_release);
    written_.notify_one();
}

void SpeculationLog::submit(std::span<const SpeculationLogRow> rows,
                            const SpeculationLogBatch& timing) noexcept {
    auto write = written_.load(std::memory_order_relaxed);
    if (!reserve(write, rows.size() + 1)) {
        ++dropped_batches_;
        return;
    }
    queue_[write++ % queue_.size()] = timing;
    for (const auto& row : rows) queue_[write++ % queue_.size()] = row;
    publish(write);
}

void SpeculationLog::outcome(const SpeculationLogOutcome& result) noexcept {
    auto write = written_.load(std::memory_order_relaxed);
    if (!reserve(write, 1)) {
        ++dropped_outcomes_;
        return;
    }
    queue_[write++ % queue_.size()] = result;
    publish(write);
}

void SpeculationLog::report_failure() noexcept {
    failed_ = true;
    std::fprintf(stderr, "Qwen4 speculation log write failure: %s\n", path_.c_str());
}

void SpeculationLog::run() {
    std::uint64_t read = 0;
    for (;;) {
        const auto state = written_.load(std::memory_order_acquire);
        while (read != (state & ~kStop)) {
            const Entry entry = queue_[read++ % queue_.size()];
            read_.store(read, std::memory_order_release);
            std::visit(
                [this](const auto& v) {
                    using T = std::decay_t<decltype(v)>;
                    if constexpr (std::is_same_v<T, SpeculationLogRow>) {
                        begin_record("row");
                        file_ << ",\"request\":" << v.request << ",\"batch\":" << v.batch
                              << ",\"extent\":" << v.extent
                              << ",\"raw_accepted\":" << v.raw_accepted
                              << ",\"accepted\":" << v.accepted << ",\"published\":" << v.published
                              << ",\"sampler\":\"" << sampler_name(v.sampler) << '"'
                              << ",\"full_walk\":" << v.full_walk
                              << ",\"draft_temperature\":" << v.draft_temperature << ",\"top1_q\":";
                        array(file_, std::span(v.top1).first(v.k));
                        file_ << ",\"prior_hazard_failures\":";
                        array(file_, std::span(v.prior.hazard_failures).first(kDflashMaxK));
                        file_ << ",\"prior_hazard_exposure\":";
                        array(file_, std::span(v.prior.hazard_exposure).first(kDflashMaxK));
                    } else if constexpr (std::is_same_v<T, SpeculationLogBatch>) {
                        begin_record("timing");
                        file_ << ",\"batch\":" << v.batch << ",\"concurrency\":" << v.lanes
                              << ",\"k\":" << v.k << ",\"append_width\":" << v.append_width
                              << ",\"max_context\":" << v.max_context
                              << ",\"verify_ms\":" << v.verify_ms
                              << ",\"host_decode_ms\":" << v.host_decode_ms
                              << ",\"host_commit_ms\":" << v.host_commit_ms << ",\"copy_overlap\":"
                              << (v.timing_sample == runtime::AdaptiveTimingSample::KvCopyOverlap)
                              << ",\"explored\":"
                              << (v.choice.role == runtime::AdaptiveRoundRole::PoolProbe)
                              << ",\"time_source\":\"" << time_source_name(v.choice.timing.source)
                              << '"' << ",\"candidates\":[";
                        bool comma = false;
                        for (std::size_t k = 0; k < v.candidates.size(); ++k) {
                            const auto& c = v.candidates[k];
                            if (c.tokens == 0) continue;
                            if (comma) file_ << ',';
                            comma = true;
                            file_ << '[' << k << ',' << c.tokens << ',' << 1000 * c.time.seconds
                                  << ',' << 1000 * c.time.optimistic_seconds << ",\""
                                  << time_source_name(c.time.source) << "\"]";
                        }
                        file_ << ']';
                    } else {
                        begin_record("request_outcome");
                        file_ << ",\"request\":" << v.request << ",\"finish\":\""
                              << outcome_name(v.finish) << "\",\"generated\":" << v.generated;
                    }
                    file_ << "}\n";
                },
                entry);
            if (!file_) {
                report_failure();
                return;
            }
        }
        if (state & kStop) return;
        written_.wait(state, std::memory_order_acquire);
    }
}

} // namespace ninfer::targets::qwen4
