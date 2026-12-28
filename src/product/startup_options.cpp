#include "product/startup_options.h"

#include "product/speculative_options.h"
#include "targets/registry.h"
#include "targets/startup.h"

#include <charconv>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::product {
namespace {

template <class UInt>
UInt parse_unsigned(std::string_view value, std::string_view flag) {
    UInt result{};
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (error != std::errc{} || end != value.data() + value.size()) {
        throw std::invalid_argument(std::string(flag) +
                                    " requires an unsigned integer: " + std::string(value));
    }
    return result;
}

} // namespace

std::uint32_t parse_startup_u32(std::string_view value, std::string_view flag) {
    return parse_unsigned<std::uint32_t>(value, flag);
}

bool parse_qwen4_startup_flag(Qwen4Options& options, std::string_view flag, int& index, int argc,
                              char** argv) {
    if (flag != "--ngram-table" && flag != "--ngram-ram-capacity" &&
        flag != "--qsa-select-budget" && flag != "--expert-prefill-activation" &&
        flag != "--dense-prefill-activation" && flag != "--prefill-block-score" &&
        flag != "--draft-head" && flag != "--prefix-checkpoint-memory" && flag != "--gdn-state" &&
        flag != "--speculation-log" && flag != "--expert-route-profile" &&
        flag != "--kv-idle-timeout" && flag != "--kv-idle-headroom") {
        return false;
    }
    if (++index >= argc || !*argv[index]) {
        throw std::invalid_argument(std::string(flag) + " requires a nonempty value");
    }
    const std::string_view value(argv[index]);
    if (flag == "--ngram-table") {
        options.ngram_table = value;
    } else if (flag == "--speculation-log") {
        options.speculation_log = value;
    } else if (flag == "--expert-route-profile") {
        options.expert_route_profile = value;
    } else if (flag == "--ngram-ram-capacity") {
        options.ngram_ram_capacity_mib =
            value == "off" ? 0 : parse_unsigned<std::uint64_t>(value, flag);
    } else if (flag == "--qsa-select-budget") {
        options.qsa_select_budget = parse_startup_u32(value, flag);
    } else if (flag == "--kv-idle-timeout") {
        options.idle_lane_timeout_seconds = parse_startup_u32(value, flag);
    } else if (flag == "--kv-idle-headroom") {
        options.idle_kv_headroom_tokens = parse_startup_u32(value, flag);
    } else if (flag == "--draft-head") {
        if (value != "full" && value != "q4" && value != "q2")
            throw std::invalid_argument("--draft-head must be full, q4 or q2");
        options.draft_head = value == "q4"   ? DraftHead::Q4
                             : value == "q2" ? DraftHead::Q2
                                             : DraftHead::Full;
    } else if (flag == "--prefix-checkpoint-memory") {
        if (value != "device" && value != "host")
            throw std::invalid_argument("--prefix-checkpoint-memory must be device or host");
        options.prefix_checkpoint_memory =
            value == "host" ? PrefixCheckpointMemory::Host : PrefixCheckpointMemory::Device;
    } else if (flag == "--gdn-state") {
        if (value != "fp32" && value != "bf16")
            throw std::invalid_argument("--gdn-state must be fp32 or bf16");
        options.gdn_state = value == "bf16" ? GdnStateFormat::BF16 : GdnStateFormat::FP32;
    } else if (flag == "--prefill-block-score") {
        if (value != "fp32" && value != "bf16")
            throw std::invalid_argument("--prefill-block-score must be fp32 or bf16");
        options.prefill_block_score =
            value == "bf16" ? BlockScorePrecision::BF16 : BlockScorePrecision::FP32;
    } else if (value == "a16" || value == "a8") {
        (flag == "--dense-prefill-activation" ? options.dense_prefill_activation
                                              : options.expert_prefill_activation) =
            value == "a16" ? ExpertPrefillActivation::A16 : ExpertPrefillActivation::A8;
    } else {
        throw std::invalid_argument(std::string(flag) + " must be a16 or a8");
    }
    return true;
}

void parse_startup_spec(SpeculativeOptions& options, StartupFlags& flags, std::string_view value) {
    if (value == "auto") {
        flags.spec = StartupFlags::SpecSelection::Auto;
    } else {
        flags.spec      = StartupFlags::SpecSelection::Explicit;
        options.backend = parse_speculative_backend(value);
    }
}

void resolve_startup_options(EngineOptions& options, const StartupFlags& flags,
                             targets::TargetKind target, bool companion_present, StartupUse use) {
    using SpecSelection = StartupFlags::SpecSelection;
    const bool qwen4    = target == targets::TargetKind::Qwen4_35B_A3B;
    if (flags.kv_headroom_mib) {
        if (options.kv_capacity.mode != KvCapacityMode::Automatic) {
            throw std::invalid_argument("--kv-capacity-headroom requires --kv-capacity auto");
        }
        constexpr std::uint64_t mib = 1ULL << 20;
        if (*flags.kv_headroom_mib > std::numeric_limits<std::size_t>::max() / mib) {
            throw std::invalid_argument("--kv-capacity-headroom is too large");
        }
        options.kv_capacity.automatic_headroom_bytes =
            static_cast<std::size_t>(*flags.kv_headroom_mib * mib);
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    validate_kv_system_prompt_options(options.kv_ram_capacity_bytes, options.kv_ram_system_prompts);
    validate_kv_disk_options(options.kv_ram_capacity_bytes, options.kv_disk_capacity_bytes,
                             options.kv_disk_location);
    auto& spec = options.speculative;
    if (use == StartupUse::Scoring && !options.qwen4.expert_route_profile.empty()) {
        throw std::invalid_argument("--expert-route-profile requires generation");
    }
    if (qwen4) {
        if (flags.verify_width_explicit ||
            (flags.proposal_head_explicit && spec.proposal_head != ProposalHead::Full)) {
            throw std::invalid_argument(
                "Qwen4 requires the full DFlash head and does not expose verify width");
        }
        if (flags.spec != SpecSelection::Explicit) {
            spec.backend =
                companion_present ? SpeculativeBackend::DFlash : SpeculativeBackend::None;
        }
        if (spec.backend == SpeculativeBackend::Mtp) {
            // Greedy one-hot drafts from the checkpoint's MTP layer; fixed K only.
            if (!flags.draft_tokens_explicit) { spec.draft_tokens = 3; }
            if (spec.draft_tokens == 0 || spec.draft_tokens > kMaximumMtpDraftTokens ||
                spec.adaptive_draft || flags.proposal_head_explicit ||
                !options.qwen4.speculation_log.empty()) {
                throw std::invalid_argument(
                    "Qwen4 --spec mtp takes fixed --draft-tokens in [1,5] and no DFlash options");
            }
            if (spec.dflash_p_less_draft_temperature) {
                throw std::invalid_argument(
                    "--dflash-p-less-draft-temperature requires --spec dflash: Qwen4 MTP drafts "
                    "for p-less requests are greedy");
            }
        } else if (spec.backend == SpeculativeBackend::DFlash) {
            if (!companion_present) {
                throw std::invalid_argument(
                    "Qwen4 --spec dflash requires an artifact with a DFlash2 companion");
            }
            if (!flags.draft_tokens_explicit) { spec.draft_tokens = kMaximumDFlashDraftTokens; }
            if (!flags.adaptive_draft_explicit) {
                spec.adaptive_draft = !flags.draft_tokens_explicit;
            }
            if (spec.draft_tokens > kMaximumDFlashDraftTokens ||
                (spec.adaptive_draft && spec.draft_tokens == 0)) {
                throw std::invalid_argument(
                    "Qwen4 DFlash requires fixed K in [0,7] or adaptive ceiling in [1,7]");
            }
        } else if (spec.backend != SpeculativeBackend::None || flags.draft_tokens_explicit ||
                   flags.adaptive_draft_explicit || flags.proposal_head_explicit ||
                   spec.dflash_p_less_draft_temperature || !options.qwen4.speculation_log.empty()) {
            throw std::invalid_argument("Qwen4 draft options require --spec dflash or --spec mtp");
        }
        options.mixed_forward = options.mixed_forward.value_or(0);
    } else {
        if (flags.spec == SpecSelection::Auto) {
            throw std::invalid_argument("--spec auto applies only to Qwen4");
        }
        if (use == StartupUse::Generation &&
            (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0 ||
             options.prefill_chunk > kMaximumPrefillChunk)) {
            throw std::invalid_argument("--prefill-chunk must be a multiple of 128 in [128,8192]");
        }
        if (use == StartupUse::Generation) {
            resolve_speculative_cli_options(spec, flags.draft_tokens_explicit,
                                            flags.adaptive_draft_explicit,
                                            flags.proposal_head_explicit);
        } else {
            validate_speculative_cli_options(spec);
        }
    }
}

void validate_startup_artifact(const targets::TargetStartup& artifact,
                               const EngineOptions& options) {
    targets::validate_target_startup(options, artifact.kind());
}

} // namespace ninfer::product
