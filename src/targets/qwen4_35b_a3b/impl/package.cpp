#include "targets/qwen4_35b_a3b/impl/package.h"

#include "artifact/reader.h"
#include "targets/qwen4/impl/engine/engine_program.h"

#include <cmath>
#include <limits>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
constexpr auto kMiB = 1ULL << 20;

qwen4::ProgramOptions program_options(const EngineOptions& o) {
    qwen4::ProgramOptions p;
    p.context_tokens = static_cast<int>(o.max_context);
    p.lanes = static_cast<int>(o.max_concurrency);
    p.prefill_chunk = static_cast<int>(o.prefill_chunk);
    p.codec = o.kv_cache_format;
    p.ngram_ram_bytes = o.qwen4.ngram_ram_capacity_mib.value_or(0) * kMiB;
    p.select_budget = static_cast<ops::QsaSelectBudget>(o.qwen4.qsa_select_budget.value_or(512));
    p.prefill_activation = o.qwen4.expert_prefill_activation == ExpertPrefillActivation::A8
        ? ops::MoeActivationProfile::A8 : ops::MoeActivationProfile::A16;
    p.headroom_bytes = o.kv_capacity.automatic_headroom_bytes;
    p.retain_prefixes = true;
    p.reserve_kv_ram_bytes = o.kv_ram_capacity_bytes;
    p.system_prompt_limit = o.kv_ram_system_prompts;
    if (o.speculative.backend == SpeculativeBackend::DFlash) {
        p.draft_tokens = static_cast<int>(o.speculative.draft_tokens);
        p.adaptive_draft = o.speculative.adaptive_draft;
        p.draft_temperature = o.speculative.dflash_p_less_draft_temperature;
        p.speculation_log = o.qwen4.speculation_log;
    }
    if (o.kv_capacity.mode == KvCapacityMode::Explicit) {
        p.kv_capacity_tokens = static_cast<int>(o.kv_capacity.explicit_tokens);
    }
    return p;
}
} // namespace

void Package::validate_identity(const artifact::ArtifactIdentity& id) {
    if (id.model_id != kModelId || id.weights_id != kWeightsId) {
        throw std::invalid_argument("unregistered Qwen4 artifact identity '" + id.model_id + "/" +
                                    id.weights_id + "'; expected qwen4-35b-a3b/nvfp4-fp8");
    }
}

void Package::validate_options(const EngineOptions& o) {
    const auto& spec = o.speculative;
    const bool dflash = spec.backend == SpeculativeBackend::DFlash;
    if ((!dflash && (spec.backend != SpeculativeBackend::None || spec.draft_tokens ||
                     spec.dflash_p_less_draft_temperature || !o.qwen4.speculation_log.empty())) ||
        spec.draft_tokens > qwen4::kDflashMaxK || spec.proposal_head != ProposalHead::Full ||
        spec.dflash_verify_width != 0 || (spec.adaptive_draft && spec.draft_tokens == 0)) {
        throw std::invalid_argument("Qwen4 supports --spec none or full-head DFlash with fixed K in [0,7] "
                                    "or adaptive ceiling in [1,7]");
    }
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
        throw std::invalid_argument("Qwen4 max_concurrency must be in [1,12]");
    if (o.prefill_chunk == 0 || o.prefill_chunk > qwen4::kMaxPrefillChunk)
        throw std::invalid_argument("Qwen4 --prefill-chunk must be in [1,16384]");
    if (o.enable_vision || !o.use_device_graph || o.mixed_forward.value_or(0) != 0 ||
        o.mixed_forward_rounds != 1 || !o.context_checkpoint_marks.empty() ||
        o.context_checkpoint_ladder_keep != 0) {
        throw std::invalid_argument("Qwen4 requires device graphs and does not support Vision, "
                                    "mixed forward or context checkpoints");
    }
    validate_kv_system_prompt_options(o.kv_ram_capacity_bytes, o.kv_ram_system_prompts);
    if (o.kv_disk_capacity_bytes || !o.kv_disk_location.empty() || o.kv_disk_compress != KvDiskCompress::Off) {
        throw std::invalid_argument("Qwen4 does not support the KV disk tier");
    }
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
    if (q.expert_prefill_activation && *q.expert_prefill_activation != ExpertPrefillActivation::A16 &&
        *q.expert_prefill_activation != ExpertPrefillActivation::A8) {
        throw std::invalid_argument("Qwen4 --expert-prefill-activation must be a16 or a8");
    }
    if (q.ngram_ram_capacity_mib && *q.ngram_ram_capacity_mib >
            std::numeric_limits<std::size_t>::max() / kMiB) {
        throw std::invalid_argument("Qwen4 --ngram-ram-capacity is too large");
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(q.ngram_table, ec)) {
        throw std::invalid_argument("Qwen4 requires a readable --ngram-table file: " +
                                    q.ngram_table.string());
    }
}

Instance::Loaded::Loaded(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress, bool enable_dflash)
    : model(reader, device, progress, enable_dflash),
      frontend(qwen3::make_frontend(model.frontend_resources(), false)) {}

Instance::Instance(std::unique_ptr<Loaded> model, DeviceContext& device, const EngineOptions& o,
                   const artifact::LoadProgress* progress)
    : loaded(std::move(model)),
      program(std::make_unique<Package::Program>(device, loaded->model.view(),
          qwen4::ExpertRecordSource(loaded->model.expert_records()),
          loaded->model.ngram_constants(), o.qwen4.ngram_table,
          program_options(o), loaded->model.materialization_stats().device_capacity_bytes, progress)),
      capacity(o.max_context), kv_capacity_resolution(program->capacity_resolution(o.kv_capacity.mode)) {}

Instance::~Instance() = default;

} // namespace ninfer::targets::qwen4_35b_a3b
