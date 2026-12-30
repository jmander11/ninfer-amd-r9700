#include "targets/qwen4_35b_a3b/impl/package.h"

#include "targets/qwen4_35b_a3b/impl/expert_placement_prior.h"

#include "artifact/reader.h"
#include "core/diagnostic_path.h"
#include "targets/qwen3/impl/frontend/digest.h"
#include "targets/qwen4/impl/engine/engine_program.h"

#include <cmath>
#include <limits>

namespace ninfer::targets::qwen4_35b_a3b {

static_assert(kExpertRouteCounts.size() == qwen4::kExpertRecordCount);

namespace {
constexpr auto kMiB = 1ULL << 20;

qwen4::ProgramOptions program_options(const EngineOptions& o) {
    qwen4::ProgramOptions p;
    p.context_tokens  = static_cast<int>(o.max_context);
    p.lanes           = static_cast<int>(o.max_concurrency);
    p.prefill_chunk   = static_cast<int>(o.prefill_chunk);
    p.codec           = o.kv_cache_format;
    p.ngram_ram_bytes = o.qwen4.ngram_ram_capacity_mib.value_or(0) * kMiB;
    p.select_budget   = static_cast<ops::QsaSelectBudget>(o.qwen4.qsa_select_budget.value_or(512));
    p.prefill_activation   = o.qwen4.expert_prefill_activation == ExpertPrefillActivation::A8
                                 ? ops::MoeActivationProfile::A8
                                 : ops::MoeActivationProfile::A16;
    p.dense_prefill_a8     = o.qwen4.dense_prefill_activation == ExpertPrefillActivation::A8;
    p.block_score_bf16     = o.qwen4.prefill_block_score == BlockScorePrecision::BF16;
    p.draft_head_bits      = o.qwen4.draft_head == DraftHead::Q4   ? 4
                             : o.qwen4.draft_head == DraftHead::Q2 ? 2
                                                                   : 0;
    p.headroom_bytes       = o.kv_capacity.automatic_headroom_bytes;
    p.expert_route_profile = o.qwen4.expert_route_profile;
    p.retain_prefixes      = true;
    p.host_checkpoints     = o.qwen4.prefix_checkpoint_memory != PrefixCheckpointMemory::Device;
    p.gdn_state_bf16       = o.qwen4.gdn_state == GdnStateFormat::BF16;
    p.reserve_kv_ram_bytes = o.kv_ram_capacity_bytes;
    p.system_prompt_limit  = o.kv_ram_system_prompts;
    p.disk_capacity        = o.kv_disk_capacity_bytes;
    p.disk_location        = o.kv_disk_location;
    p.disk_compress        = o.kv_disk_compress;
    p.idle_timeout         = std::chrono::seconds(
        o.qwen4.idle_lane_timeout_seconds.value_or(o.kv_ram_capacity_bytes ? 30 : 0));
    p.idle_headroom_tokens = o.qwen4.idle_kv_headroom_tokens.value_or(200000);
    if (o.speculative.backend == SpeculativeBackend::Mtp) {
        p.mtp          = true;
        p.draft_tokens = static_cast<int>(o.speculative.draft_tokens);
    }
    if (o.speculative.backend == SpeculativeBackend::DFlash) {
        p.draft_tokens      = static_cast<int>(o.speculative.draft_tokens);
        p.adaptive_draft    = o.speculative.adaptive_draft;
        p.draft_temperature = o.speculative.dflash_p_less_draft_temperature;
        p.speculation_log   = o.qwen4.speculation_log;
    }
    if (o.kv_capacity.mode == KvCapacityMode::Explicit) {
        p.kv_capacity_tokens = static_cast<int>(o.kv_capacity.explicit_tokens);
    }
    return p;
}

qwen4::DiskArtifactIdentity disk_identity(const artifact::Reader& reader, const LoadedModel& model,
                                          const EngineOptions& o) {
    if (!o.kv_disk_capacity_bytes) return {};
    std::vector<artifact::TensorContentSelection> tensors;
    std::string frontend;
    const auto files = model.weight_files();
    for (const auto& object : reader.objects()) {
        const auto name = artifact::object_name(object);
        if (std::holds_alternative<artifact::TensorDescriptor>(object)) {
            const bool used =
                name.starts_with("dflash/")
                    ? o.speculative.backend == SpeculativeBackend::DFlash
                    : !name.starts_with("mtp/") || o.speculative.backend == SpeculativeBackend::Mtp;
            // The files hold every routed record, also of the layers that keep the artifact's.
            const bool replaced = !files.empty() && name == "text/routed_experts/records";
            if (used && !replaced) tensors.push_back({name, std::nullopt});
        } else if (name.starts_with("frontend/")) {
            const auto bytes = reader.payload(object).data;
            using namespace qwen3::frontend_internal;
            frontend += std::string(name) + ":" +
                        sha256_hex(sha256(std::string_view(
                            reinterpret_cast<const char*>(bytes.data()), bytes.size()))) +
                        ";";
        }
    }
    auto weights = reader.tensor_content_identity(tensors);
    if (!files.empty()) weights += "/" + artifact::Reader::file_content_identity(files);
    return {reader.identity().model_id, reader.identity().weights_id, std::move(weights),
            std::move(frontend)};
}
} // namespace

void Package::validate_identity(const artifact::ArtifactIdentity& id) {
    if (id.model_id != kModelId || id.weights_id != kWeightsId) {
        throw std::invalid_argument("unregistered Qwen4 artifact identity '" + id.model_id + "/" +
                                    id.weights_id + "'; expected qwen4-35b-a3b/nvfp4-fp8");
    }
}

void Package::validate_options(const EngineOptions& o) {
    const auto& spec  = o.speculative;
    const bool dflash = spec.backend == SpeculativeBackend::DFlash;
    const bool mtp    = spec.backend == SpeculativeBackend::Mtp;
    if (mtp &&
        (spec.draft_tokens < 1 || spec.draft_tokens > qwen4::kMtpMaxK || spec.adaptive_draft)) {
        throw std::invalid_argument("Qwen4 --spec mtp takes fixed K in [1,5]");
    }
    if (mtp && spec.dflash_p_less_draft_temperature) {
        throw std::invalid_argument(
            "Qwen4 --dflash-p-less-draft-temperature requires --spec dflash: MTP drafts for "
            "p-less requests are greedy");
    }
    if ((!dflash && !mtp &&
         (spec.backend != SpeculativeBackend::None || spec.draft_tokens ||
          spec.dflash_p_less_draft_temperature || !o.qwen4.speculation_log.empty())) ||
        (mtp && !o.qwen4.speculation_log.empty()) || spec.draft_tokens > qwen4::kDflashMaxK ||
        spec.proposal_head != ProposalHead::Full || spec.dflash_verify_width != 0 ||
        (spec.adaptive_draft && spec.draft_tokens == 0)) {
        throw std::invalid_argument(
            "Qwen4 supports --spec none or full-head DFlash with fixed K in [0,7] "
            "or adaptive ceiling in [1,7]");
    }
    if (o.qwen4.draft_head.value_or(DraftHead::Full) != DraftHead::Full && !dflash && !mtp)
        throw std::invalid_argument(
            "Qwen4 --draft-head q4|q2 requires --spec dflash or --spec mtp");
    if (spec.dflash_p_less_draft_temperature &&
        (!std::isfinite(*spec.dflash_p_less_draft_temperature) ||
         *spec.dflash_p_less_draft_temperature < 0 || *spec.dflash_p_less_draft_temperature > 2)) {
        throw std::invalid_argument("Qwen4 --dflash-p-less-draft-temperature must be in [0,2]");
    }
    if (o.kv_cache_format != KvCacheFormat::Nvfp4 && o.kv_cache_format != KvCacheFormat::TqK4V3)
        throw std::invalid_argument("Qwen4 --kv-cache must be nvfp4 or tq-k4-v3");
    if (NINFER_R9700_KV_VALUE_GROUP != 16)
        throw std::invalid_argument("Qwen4 requires NINFER_R9700_KV_VALUE_GROUP=16");
    if (o.max_context == 0 || o.max_context > qwen4::kMaxContext)
        throw std::invalid_argument("Qwen4 max_context must be in [1,1048576]");
    if (o.max_concurrency == 0 || o.max_concurrency > qwen4::kMaxLanes)
        throw std::invalid_argument("Qwen4 max_concurrency must be in [1,16]");
    if (dflash && o.max_concurrency > static_cast<std::int32_t>(kDFlashMaximumConcurrency))
        throw std::invalid_argument("Qwen4 DFlash takes max_concurrency in [1,12]");
    if (mtp && o.max_concurrency * (spec.draft_tokens + 1) > qwen4::kVerifyMaxColumns)
        throw std::invalid_argument(
            "Qwen4 --spec mtp: concurrency x (draft tokens + 1) must not exceed 96");
    if (o.prefill_chunk == 0 || o.prefill_chunk > qwen4::kMaxPrefillChunk)
        throw std::invalid_argument("Qwen4 --prefill-chunk must be in [1,16384]");
    if (o.enable_vision || !o.use_device_graph || o.mixed_forward.value_or(0) != 0 ||
        o.mixed_forward_rounds != 1 || !o.context_checkpoint_marks.empty() ||
        o.context_checkpoint_ladder_keep != 0) {
        throw std::invalid_argument("Qwen4 requires device graphs and does not support Vision, "
                                    "mixed forward or context checkpoints");
    }
    validate_kv_system_prompt_options(o.kv_ram_capacity_bytes, o.kv_ram_system_prompts);
    validate_kv_disk_options(o.kv_ram_capacity_bytes, o.kv_disk_capacity_bytes, o.kv_disk_location);
    if (!o.kv_disk_capacity_bytes && o.kv_disk_compress != KvDiskCompress::Off)
        throw std::invalid_argument("Qwen4 disk compression requires the KV disk tier");
    const auto idle_timeout =
        o.qwen4.idle_lane_timeout_seconds.value_or(o.kv_ram_capacity_bytes ? 30 : 0);
    if (idle_timeout && !o.kv_ram_capacity_bytes)
        throw std::invalid_argument("--kv-idle-timeout requires --kv-ram-capacity");
    if (o.qwen4.idle_kv_headroom_tokens && !idle_timeout)
        throw std::invalid_argument("--kv-idle-headroom requires an enabled --kv-idle-timeout");
    const auto one = pages_for_tokens(o.max_context);
    if (o.kv_capacity.mode == KvCapacityMode::Explicit) {
        const auto tokens = o.kv_capacity.explicit_tokens;
        if (tokens < o.max_context || tokens > one * o.max_concurrency * kPagedKVPageSize ||
            pages_for_tokens(tokens) < o.max_concurrency) {
            throw std::invalid_argument("Qwen4 --kv-capacity must cover one context and at least "
                                        "one page per lane, up to C x rounded context");
        }
    }
    const auto& q = o.qwen4;
    if (q.qsa_select_budget && *q.qsa_select_budget != 512 && *q.qsa_select_budget != 1024 &&
        *q.qsa_select_budget != 2048) {
        throw std::invalid_argument("Qwen4 --qsa-select-budget must be 512, 1024 or 2048 blocks");
    }
    if (q.expert_prefill_activation &&
        *q.expert_prefill_activation != ExpertPrefillActivation::A16 &&
        *q.expert_prefill_activation != ExpertPrefillActivation::A8) {
        throw std::invalid_argument("Qwen4 --expert-prefill-activation must be a16 or a8");
    }
    if (q.ngram_ram_capacity_mib &&
        *q.ngram_ram_capacity_mib > std::numeric_limits<std::size_t>::max() / kMiB) {
        throw std::invalid_argument("Qwen4 --ngram-ram-capacity is too large");
    }
    reject_diagnostic_alias(q.speculation_log, o.artifact_path, "--speculation-log",
                            "model artifact");
    reject_diagnostic_alias(q.speculation_log, q.ngram_table, "--speculation-log", "n-gram table");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(q.ngram_table, ec)) {
        throw std::invalid_argument("Qwen4 requires a readable --ngram-table file: " +
                                    q.ngram_table.string());
    }
}

Instance::Loaded::Loaded(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress, bool enable_dflash, bool enable_mtp)
    : model(reader, device, progress, enable_dflash, enable_mtp),
      frontend(qwen3::make_frontend(model.frontend_resources(), false)) {}

Instance::Instance(std::unique_ptr<Loaded> model, DeviceContext& device, const EngineOptions& o,
                   const artifact::LoadProgress* progress, const artifact::Reader& reader)
    : loaded(std::move(model)),
      program(std::make_unique<Package::Program>(
          device, loaded->model.view(), qwen4::ExpertRecordSource(loaded->model.expert_records()),
          kExpertRouteCounts, loaded->model.ngram_constants(), o.qwen4.ngram_table,
          program_options(o), loaded->model.device_weight_bytes(), progress,
          disk_identity(reader, loaded->model, o))),
      capacity(o.max_context),
      kv_capacity_resolution(program->capacity_resolution(o.kv_capacity.mode)) {}

Instance::~Instance() = default;

} // namespace ninfer::targets::qwen4_35b_a3b
