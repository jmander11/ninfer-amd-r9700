#pragma once

#include "artifact/materializer.h"
#include "ops/r9700/linear/fitq_dense.h"
#include "targets/qwen4/impl/load/expert_record_source.h"
#include "targets/qwen4/impl/model_view.h"

#include <ninfer/targets/qwen3/frontend_resources.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen4_35b_a3b {

inline constexpr std::string_view kModelId   = "qwen4-35b-a3b";
inline constexpr std::string_view kWeightsId = "nvfp4-fp8";

// Owns all dense storage (device except for the mapped BF16 embedding). Closes the complete
// inventory before allocation, including a disabled companion, without touching the routed bank.
// The Reader only needs to live through construction; the opened file must remain immutable
// for later routed-record streaming. No runtime repacking occurs.
class LoadedModel {
public:
    LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                artifact::LoadProgress* progress = nullptr, bool enable_dflash = true,
                bool enable_mtp = false);

    LoadedModel(const LoadedModel&)            = delete;
    LoadedModel& operator=(const LoadedModel&) = delete;

    [[nodiscard]] const qwen4::ModelView& view() const noexcept { return view_; }

    [[nodiscard]] const qwen4::NgramHashConstants& ngram_constants() const noexcept {
        return ngram_;
    }

    [[nodiscard]] const qwen4::ExpertRecordRange& expert_records() const& noexcept {
        return experts_;
    }

    const qwen4::ExpertRecordRange& expert_records() const&& = delete;

    [[nodiscard]] const qwen3::FrontendResources& frontend_resources() const noexcept {
        return frontend_;
    }

    [[nodiscard]] const artifact::MaterializationStats& materialization_stats() const noexcept {
        return dense_.stats();
    }

    // The routed bank is not included.
    [[nodiscard]] std::size_t device_weight_bytes() const noexcept;

    // Files whose weights are used instead of the artifact's: the routed records come first.
    [[nodiscard]] std::span<const std::filesystem::path> weight_files() const noexcept {
        return weight_files_;
    }

private:
    artifact::MaterializedArtifact dense_;
    qwen4::ExpertRecordRange experts_;
    DeviceBuffer fitq_side_; // FITQ 2.0 side file, when NINFER_FITQ_EXPERTS names one
    DeviceBuffer fitq_mtp_side_, fitq_mtp_records_; // the MTP layer's, when PREFIX.mtp.* exist
    std::unique_ptr<ops::r9700::linear::FitqDenseFile> fitq_dense_; // when PREFIX.dense exists
    std::vector<std::filesystem::path> weight_files_;
    qwen4::ModelView view_{};
    qwen4::NgramHashConstants ngram_{};
    qwen3::FrontendResources frontend_;
};

} // namespace ninfer::targets::qwen4_35b_a3b
