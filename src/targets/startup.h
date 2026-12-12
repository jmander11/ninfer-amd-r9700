#pragma once

#include "artifact/reader.h"
#include "targets/identity.h"

#include <chrono>

namespace ninfer {
class Engine;
struct EngineOptions;

namespace targets {

// A host-only inspection owns the open artifact until Engine construction. The CLI
// uses its identity for defaults without reopening the file or parsing its directory again.
class TargetStartup {
public:
    explicit TargetStartup(const std::filesystem::path& path);

    [[nodiscard]] TargetKind kind() const noexcept { return kind_; }

    // Discovery only. The Qwen4 binder validates the complete namespace in either mode.
    [[nodiscard]] bool has_qwen4_dflash_companion() const {
        return kind_ == TargetKind::Qwen4_35B_A3B &&
               reader_.find("dflash/feature_projection") != nullptr;
    }

    [[nodiscard]] const artifact::Reader& reader() const noexcept { return reader_; }

    [[nodiscard]] double inspection_seconds() const noexcept { return inspection_seconds_; }

    [[nodiscard]] Engine start(EngineOptions options) &&;

private:
    friend class ninfer::Engine;
    TargetStartup(const std::filesystem::path& path, std::chrono::steady_clock::time_point started);
    artifact::Reader reader_;
    TargetKind kind_;
    double inspection_seconds_;
};

} // namespace targets
} // namespace ninfer
