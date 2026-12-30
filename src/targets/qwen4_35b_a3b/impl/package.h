#pragma once

#include "runtime/contract/types.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include <ninfer/targets/qwen3/frontend.h>

namespace ninfer::targets::qwen4 {
class EngineProgram;
struct RequestBasePlan;
struct RequestPlan;
} // namespace ninfer::targets::qwen4

namespace ninfer::targets::qwen4_35b_a3b {

struct Package {
    static constexpr std::string_view target_key = "qwen4_35b_a3b";
    using Program                                = qwen4::EngineProgram;
    using RequestBasePlan                        = qwen4::RequestBasePlan;
    using RequestPlan                            = qwen4::RequestPlan;

    static void validate_identity(const artifact::ArtifactIdentity& identity);
    static void validate_options(const EngineOptions& options);
    static constexpr auto sampling_defaults = qwen3::kQwen4SamplingDefaults;
};

struct Instance {
    using Package = qwen4_35b_a3b::Package;

    struct Loaded {
        Loaded(const artifact::Reader& reader, DeviceContext& device,
               artifact::LoadProgress* progress, bool enable_dflash, bool enable_mtp = false);
        LoadedModel model;
        qwen3::Frontend frontend;
    };

    Instance(std::unique_ptr<Loaded> loaded, DeviceContext& device, const EngineOptions& options,
             const artifact::LoadProgress* progress, const artifact::Reader&);
    ~Instance();

    std::unique_ptr<Loaded> loaded;
    std::unique_ptr<Package::Program> program;
    const std::uint32_t capacity;
    runtime::KvCapacityResolution kv_capacity_resolution;
};

} // namespace ninfer::targets::qwen4_35b_a3b
