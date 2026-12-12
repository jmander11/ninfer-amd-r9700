#include "targets/qwen4/impl/runtime/expert_route_profile.h"

#include "targets/qwen4/impl/runtime/resident_experts.h"
#include "targets/qwen4/impl/runtime/stream_safety.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <system_error>

namespace ninfer::targets::qwen4 {
namespace {
constexpr auto kPeriod = std::chrono::seconds(15);
}

ExpertRouteProfile::ExpertRouteProfile(const std::filesystem::path& stem) : stem_(stem.string()) {}

void ExpertRouteProfile::start(const ResidentExpertPlan& placement) {
    stem_ += ".XXXXXX";
    if (::mkdtemp(stem_.data()) == nullptr) {
        throw std::system_error(errno, std::generic_category(),
                                "reserve expert route profile " + stem_);
    }
    file_.open(std::filesystem::path(stem_) / "routes.jsonl");
    mapped_ = placement.tail;
    snapshot("startup");
    started_       = true;
    next_snapshot_ = std::chrono::steady_clock::now() + kPeriod;
    std::fprintf(stderr, "Qwen4 expert route profile: %s/routes.jsonl\n", stem_.c_str());
}

ExpertRouteProfile::~ExpertRouteProfile() noexcept {
    if (!started_ || failed_) return;
    try {
        snapshot("shutdown");
    } catch (...) { report_failure(); }
}

void ExpertRouteProfile::enqueue(int layer, const Tensor& ids, hipStream_t stream) {
    auto* dst = static_cast<std::int32_t*>(ids_.data()) + layer * kStride;
    check_hip(hipMemcpyAsync(dst, ids.data, ids.bytes(), hipMemcpyDeviceToHost, stream),
              "copy Qwen4 expert route IDs");
}

void ExpertRouteProfile::record(int width, int lanes) noexcept {
    if (failed_) return;
    try {
        const auto* data   = static_cast<const std::int32_t*>(ids_.data());
        std::uint64_t jobs = 0, mapped_jobs = 0;
        file_ << "{\"event\":\"round\",\"round\":" << ++rounds_ << ",\"lanes\":" << lanes
              << ",\"width\":" << width << ",\"experts\":[";
        for (int layer = 0; layer < kLayers; ++layer) {
            // The Op mirrors the last valid route in padding columns; padding cannot add a job.
            std::bitset<kMoeExperts> seen;
            if (layer) file_ << ',';
            file_ << '[';
            bool comma = false;
            for (int i = 0; i < lanes * width * kMoe.top_k; ++i) {
                const auto expert = static_cast<std::size_t>(data[layer * kStride + i]);
                if (seen.test(expert)) continue;
                seen.set(expert);
                ++counts_[layer][expert];
                ++jobs;
                mapped_jobs += mapped_.test(layer * kMoeExperts + expert);
                if (comma) file_ << ',';
                file_ << expert;
                comma = true;
            }
            file_ << ']';
        }
        hits_ += jobs - mapped_jobs;
        misses_ += mapped_jobs;
        file_ << "],\"jobs\":" << jobs << ",\"vram_hits\":" << jobs - mapped_jobs
              << ",\"mapped_tail_misses\":" << mapped_jobs
              << ",\"mapped_tail_logical_bytes\":" << mapped_jobs * kExpertRecordBytes << "}\n";
        if (!file_) check_output();
        const auto now = std::chrono::steady_clock::now();
        if (rounds_ % 128 == 0 || now >= next_snapshot_) {
            snapshot("periodic");
            next_snapshot_ = now + kPeriod;
        }
    } catch (...) { report_failure(); }
}

void ExpertRouteProfile::snapshot(const char* event) {
    file_ << "{\"event\":\"" << event << "\",\"version\":1,\"target\":\"qwen4_35b_a3b\""
          << ",\"rounds\":" << rounds_ << ",\"vram_hits\":" << hits_
          << ",\"mapped_tail_misses\":" << misses_ << ",\"mapped_tail_experts\":" << mapped_.count()
          << ",\"mapped_tail_logical_bytes\":" << misses_ * kExpertRecordBytes;
    if (!started_) {
        file_ << ",\"record_bytes\":" << kExpertRecordBytes << ",\"mapped_experts_by_layer\":[";
        for (int layer = 0; layer < kLayers; ++layer) {
            if (layer) file_ << ',';
            file_ << '[';
            bool comma = false;
            for (int expert = 0; expert < kMoeExperts; ++expert) {
                if (!mapped_.test(layer * kMoeExperts + expert)) continue;
                if (comma) file_ << ',';
                file_ << expert;
                comma = true;
            }
            file_ << ']';
        }
        file_ << ']';
    }
    file_ << ",\"counts\":[";
    for (int layer = 0; layer < kLayers; ++layer) {
        if (layer) file_ << ',';
        file_ << '[';
        for (int expert = 0; expert < kMoeExperts; ++expert) {
            if (expert) file_ << ',';
            file_ << counts_[layer][expert];
        }
        file_ << ']';
    }
    file_ << "]}\n" << std::flush;
    check_output();
}

void ExpertRouteProfile::check_output() {
    if (!file_) throw std::runtime_error("cannot write Qwen4 expert route profile: " + stem_);
}

void ExpertRouteProfile::report_failure() noexcept {
    failed_ = true;
    std::fprintf(stderr,
                 "Qwen4 expert route profile stopped: invalid route data or write failure in %s\n",
                 stem_.c_str());
}

} // namespace ninfer::targets::qwen4
