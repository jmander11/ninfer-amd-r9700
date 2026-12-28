#include "targets/registry.h"
#include "targets/startup.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "runtime/engine/kv_capacity.h"
#include "targets/qwen4/impl/engine/engine_program.h"

#include <chrono>
#include <cstdint>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninfer::targets {
namespace {

using Clock = std::chrono::steady_clock;

void validate_options(const EngineOptions& options) {
    if (options.artifact_path.empty()) {
        throw std::invalid_argument("Engine artifact_path must not be empty");
    }
    if (options.artifact_path.extension() != ".ninfer") {
        throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
    }
    if (options.max_context == 0) {
        throw std::invalid_argument("Engine max_context must be nonzero");
    }
    switch (options.kv_capacity.mode) {
    case KvCapacityMode::Explicit:
        if (options.kv_capacity.explicit_tokens == 0) {
            throw std::invalid_argument("Engine explicit kv_capacity must be nonzero");
        }
        if (options.kv_capacity.automatic_headroom_bytes != 0) {
            throw std::invalid_argument(
                "Engine explicit kv_capacity must not carry automatic headroom");
        }
        break;
    case KvCapacityMode::Automatic:
        if (options.kv_capacity.explicit_tokens != 0) {
            throw std::invalid_argument(
                "Engine automatic kv_capacity must not carry explicit tokens");
        }
        break;
    default:
        throw std::invalid_argument("Engine kv_capacity mode is invalid");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("Engine max_concurrency must be in [1,16]");
    }
    if (options.max_pending_requests == 0 || options.pending_timeout_ms == 0) {
        throw std::invalid_argument("Engine pending request capacity and timeout must be nonzero");
    }
    validate_kv_system_prompt_options(options.kv_ram_capacity_bytes, options.kv_ram_system_prompts);
    validate_kv_disk_options(options.kv_ram_capacity_bytes, options.kv_disk_capacity_bytes,
                             options.kv_disk_location);
}

artifact::LoadProgress artifact_progress(const LoadProgress& progress) {
    return artifact::LoadProgress{.callback = progress.callback};
}

std::size_t runtime_bytes_after_planned_weights(const DeviceContext& device,
                                                std::uint64_t weight_bytes) {
    const std::size_t free_bytes = device.available_vram();
    if (weight_bytes > free_bytes) {
        throw std::invalid_argument("model weights require " + std::to_string(weight_bytes) +
                                    " bytes of device memory, but only " +
                                    std::to_string(free_bytes) +
                                    " bytes are free before loading weights");
    }
    return free_bytes - static_cast<std::size_t>(weight_bytes);
}

// Automatic sizing claims nearly all free device memory, so memory taken by another process
// between sizing and allocation (or before startup) surfaces here. Name the knob that fixes it.
template <class Fn>
decltype(auto) with_automatic_headroom_hint(const KvCapacityPolicy& policy, Fn&& fn) {
    if (policy.mode != KvCapacityMode::Automatic) { return fn(); }
    try {
        return fn();
    } catch (const PinnedHostAllocationError&) {
        // Host/GTT exhaustion is independent of automatic VRAM KV sizing.
        throw;
    } catch (const std::exception& error) {
        throw std::runtime_error(
            std::string(error.what()) + " (automatic KV capacity left " +
            std::to_string(policy.automatic_headroom_bytes / (1024ULL * 1024ULL)) +
            " MiB of device memory free; if a desktop or another process also uses this GPU, "
            "raise --kv-capacity-headroom or set --kv-capacity N)");
    }
}

template <class Target, class Loaded, class Instance>
ConstructedTarget construct_registered(const EngineOptions& options, DeviceContext& device,
                                       artifact::Reader& reader, Clock::time_point load_start,
                                       std::string_view target_key) {
    const auto& identity                          = reader.identity();
    const auto weights_profile                    = Target::resolve_weights(identity);
    const ModelSamplingDefaults sampling_defaults = Target::sampling_defaults(identity.model_id);

    artifact::Binder binder(reader);
    EngineOptions planned = options;
    planned.model_id      = identity.model_id;
    planned.weights_id    = identity.weights_id;
    auto load_plan        = Target::plan_load(binder, planned, weights_profile);
    if (options.kv_disk_capacity_bytes != 0) {
        planned.artifact_tensor_identity = load_plan.cache_tensor_identity(reader);
    }
    auto sequence_planner = Target::make_sequence_planner(device, planned, weights_profile);
    const runtime::SequenceCapacityCurve curve = sequence_planner.capacity_curve();
    const std::size_t preflight_runtime_bytes  = runtime_bytes_after_planned_weights(
        device, load_plan.materialization().device_capacity_bytes);
    with_automatic_headroom_hint(options.kv_capacity, [&] {
        (void)runtime::resolve_kv_capacity(options.kv_capacity, curve, preflight_runtime_bytes);
    });

    std::future<std::unique_ptr<HostPinnedArena>> kv_ram_future;
    if (options.kv_ram_capacity_bytes != 0) {
        const int device_index      = device.device;
        const std::size_t ram_bytes = options.kv_ram_capacity_bytes;
        kv_ram_future               = std::async(std::launch::async, [device_index, ram_bytes] {
            HIP_CHECK(hipSetDevice(device_index));
            return std::make_unique<HostPinnedArena>(ram_bytes);
        });
    }

    auto progress     = artifact_progress(options.load_progress);
    auto materialized = artifact::materialize(reader, load_plan.materialization(), device,
                                              progress.callback ? &progress : nullptr);
    const artifact::MaterializationStats stats = materialized.stats();

    auto model = Target::construct_loaded_model(std::move(load_plan), std::move(materialized));
    device.synchronize();
    // Driver-backed pinned host memory consumes physical GPU page-table storage. Complete it
    // before sizing so its actual residency is already included in available VRAM.
    std::unique_ptr<HostPinnedArena> kv_ram_arena;
    if (kv_ram_future.valid()) { kv_ram_arena = kv_ram_future.get(); }
    runtime::KvCapacityResolution capacity_resolution =
        with_automatic_headroom_hint(options.kv_capacity, [&] {
            return runtime::resolve_kv_capacity(options.kv_capacity, curve,
                                                device.available_vram());
        });
    auto sequence_plan = std::move(sequence_planner).finalize(capacity_resolution.main_page_groups);
    if (sequence_plan.device_reservation_bytes() != capacity_resolution.runtime_reservation_bytes ||
        sequence_plan.kv_capacity() != capacity_resolution.resolved_tokens) {
        throw std::logic_error("resolved KV capacity does not match the finalized target plan");
    }
    auto loaded   = std::make_unique<Loaded>(std::move(model));
    auto instance = with_automatic_headroom_hint(options.kv_capacity, [&] {
        auto constructed =
            std::make_unique<Instance>(std::move(loaded), capacity_resolution,
                                       std::move(sequence_plan), device, std::move(kv_ram_arena));
        device.synchronize();
        return constructed;
    });
    instance->kv_capacity_resolution.available_after_startup_bytes = device.available_vram();

    LoadSummary summary;
    summary.target               = std::string(target_key);
    summary.model_id             = identity.model_id;
    summary.weights_id           = identity.weights_id;
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - load_start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.file_bytes;
    summary.host_to_device_bytes = stats.h2d_bytes;
    summary.mapped_host_bytes    = stats.mapped_host_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.tensor_count         = stats.tensor_count;
    summary.resource_count       = stats.resource_count;
    return ConstructedTarget{.active            = ActiveTarget(std::move(instance)),
                             .load              = std::move(summary),
                             .sampling_defaults = sampling_defaults};
}

} // namespace

LoadedQwen3_8_27B::LoadedQwen3_8_27B(
    std::unique_ptr<qwen3_8_27b::Package::LoadedModel> stable_model)
    : model(std::move(stable_model)), frontend(qwen3_8_27b::Package::make_frontend(*model)) {}

LoadedQwen3_8_27B::~LoadedQwen3_8_27B() = default;

Qwen3_8_27BInstance::Qwen3_8_27BInstance(std::unique_ptr<LoadedQwen3_8_27B> stable_loaded,
                                         runtime::KvCapacityResolution resolution,
                                         Qwen3_8_27BInstance::Package::SequencePlan sequence_plan,
                                         DeviceContext& device,
                                         std::unique_ptr<HostPinnedArena> kv_ram_arena)
    : loaded(std::move(stable_loaded)), kv_capacity_resolution(resolution),
      request_memory(device, sequence_plan.request_transient_capacity_bytes()),
      capacity(sequence_plan.capacity()),
      program(Package::create_program(*loaded->model, std::move(sequence_plan), device,
                                      std::move(kv_ram_arena))) {}

Qwen3_8_27BInstance::~Qwen3_8_27BInstance() = default;

TargetKind resolve_target(const artifact::ArtifactIdentity& identity) {
    if (identity.model_id == qwen3_8_27b::Package::model_id) {
        (void)qwen3_8_27b::Package::resolve_weights(identity);
        return TargetKind::Qwen3_8_27B;
    }
    if (identity.model_id == qwen4_35b_a3b::kModelId) {
        qwen4_35b_a3b::Package::validate_identity(identity);
        return TargetKind::Qwen4_35B_A3B;
    }
    throw std::runtime_error("artifact identity '" + identity.model_id + "/" + identity.weights_id +
                             "' has no registered target for this device");
}

TargetStartup::TargetStartup(const std::filesystem::path& path)
    : TargetStartup(path, Clock::now()) {}

TargetStartup::TargetStartup(const std::filesystem::path& path, Clock::time_point started)
    : reader_([&]() -> const std::filesystem::path& {
          if (path.extension() != ".ninfer") {
              throw std::invalid_argument("NInfer accepts only .ninfer artifacts");
          }
          return path;
      }()),
      kind_(resolve_target(reader_.identity())),
      inspection_seconds_(std::chrono::duration<double>(Clock::now() - started).count()) {}

void validate_target_startup(const EngineOptions& options, TargetKind kind) {
    validate_options(options);
    if (kind == TargetKind::Qwen4_35B_A3B) {
        qwen4_35b_a3b::Package::validate_options(options);
    } else {
        const auto& q = options.qwen4;
        if (!q.ngram_table.empty() || !q.speculation_log.empty() ||
            !q.expert_route_profile.empty() || q.ngram_ram_capacity_mib || q.qsa_select_budget ||
            q.expert_prefill_activation || q.dense_prefill_activation || q.prefill_block_score ||
            q.draft_head || q.prefix_checkpoint_memory || q.gdn_state ||
            q.idle_lane_timeout_seconds || q.idle_kv_headroom_tokens) {
            throw std::invalid_argument(
                "n-gram, QSA, expert prefill, speculation log and idle lane options require Qwen4");
        }
    }
}

ConstructedTarget construct_target(const EngineOptions& options, DeviceContext& device,
                                   artifact::Reader& reader, TargetKind kind) {
    const auto load_start = Clock::now();
    if (kind == TargetKind::Qwen3_8_27B) {
        return construct_registered<qwen3_8_27b::Package, LoadedQwen3_8_27B, Qwen3_8_27BInstance>(
            options, device, reader, load_start, qwen3_8_27b::Package::target_key);
    }
    using qwen4_35b_a3b::Instance;
    auto progress     = artifact_progress(options.load_progress);
    const bool dflash = options.speculative.backend == SpeculativeBackend::DFlash;
    const bool mtp    = options.speculative.backend == SpeculativeBackend::Mtp;
    auto loaded       = std::make_unique<Instance::Loaded>(reader, device, &progress, dflash, mtp);
    if (dflash && !loaded->model.view().dflash) {
        throw std::invalid_argument("Qwen4 --spec dflash requires a complete DFlash2 companion");
    }
    const auto stats = loaded->model.materialization_stats();
    auto instance =
        std::make_unique<Instance>(std::move(loaded), device, options, &progress, reader);
    device.synchronize();
    const auto& identity = reader.identity();
    LoadSummary summary;
    summary.target               = qwen4_35b_a3b::Package::target_key;
    summary.model_id             = identity.model_id;
    summary.weights_id           = identity.weights_id;
    summary.load_seconds         = std::chrono::duration<double>(Clock::now() - load_start).count();
    summary.upload_seconds       = stats.upload_seconds;
    summary.artifact_bytes_read  = stats.file_bytes + qwen4::kExpertBankBytes;
    const auto memory            = instance->program->memory_summary();
    summary.host_to_device_bytes = stats.h2d_bytes + memory.resident_expert_bytes;
    summary.mapped_host_bytes    = stats.mapped_host_bytes + memory.mapped_host_expert_bytes;
    summary.peak_staging_bytes   = stats.peak_staging_bytes;
    summary.tensor_count         = stats.tensor_count + 1; // routed bank is streamed separately
    summary.resource_count       = stats.resource_count;
    return {ActiveTarget(std::move(instance)), std::move(summary),
            qwen4_35b_a3b::Package::sampling_defaults};
}

} // namespace ninfer::targets
