#include "options.h"
#include "product/speculative_options.h"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace ninfer::cli {
namespace {

std::uint64_t parse_u64(const char* text, std::string_view label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

std::uint32_t parse_u32(const char* text, std::string_view label, bool allow_zero = false) {
    const std::uint64_t value = parse_u64(text, label);
    if ((!allow_zero && value == 0) || value > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<std::uint32_t>(value);
}

int parse_device(const char* text) {
    const std::uint64_t value = parse_u64(text, "device");
    if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid device: ") + text);
    }
    return static_cast<int>(value);
}

float parse_float(const char* text, std::string_view label, float minimum, float maximum) {
    errno              = 0;
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (errno == ERANGE || end == text || *end != '\0' || !std::isfinite(value) ||
        value < static_cast<double>(minimum) || value > static_cast<double>(maximum)) {
        throw std::invalid_argument("invalid " + std::string(label) + ": " + text);
    }
    return static_cast<float>(value);
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    return KvCapacityPolicy::explicit_capacity(parse_u32(text, "kv-capacity"));
}

std::size_t parse_kv_ram_capacity_bytes(const char* text) {
    if (text == nullptr || std::string_view(text) == "off") { return 0; }
    const std::uint64_t mib = parse_u64(text, "kv-ram-capacity");
    if (mib == 0) {
        throw std::invalid_argument("--kv-ram-capacity must be off or a positive MiB integer");
    }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    if (mib > std::numeric_limits<std::uint64_t>::max() / kMiB) {
        throw std::invalid_argument("--kv-ram-capacity overflows 64-bit bytes");
    }
    const std::uint64_t bytes = mib * kMiB;
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("--kv-ram-capacity overflows size_t");
    }
    return static_cast<std::size_t>(bytes);
}

std::size_t parse_kv_disk_capacity_bytes(const char* text) {
    if (text == nullptr || std::string_view(text) == "off") { return 0; }
    const std::uint64_t mib = parse_u64(text, "kv-disk-capacity");
    if (mib == 0) {
        throw std::invalid_argument("--kv-disk-capacity must be off or a positive MiB integer");
    }
    constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    if (mib > std::numeric_limits<std::uint64_t>::max() / kMiB) {
        throw std::invalid_argument("--kv-disk-capacity overflows 64-bit bytes");
    }
    const std::uint64_t bytes = mib * kMiB;
    if (bytes > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("--kv-disk-capacity overflows size_t");
    }
    return static_cast<std::size_t>(bytes);
}

KvCacheFormat parse_kv_cache(const char* text) {
    if (std::string_view(text) == "fp8-int4") { return KvCacheFormat::Fp8KInt4V; }
    if (std::string_view(text) == "nvfp4") { return KvCacheFormat::Nvfp4; }
    if (std::string_view(text) == "tq-k4-v3") { return KvCacheFormat::TqK4V3; }
    throw std::invalid_argument("--kv-cache must be fp8-int4, nvfp4 or tq-k4-v3");
}

KvDiskCompress parse_kv_disk_compress(const char* text) {
    if (text == nullptr || std::string_view(text) == "off") { return KvDiskCompress::Off; }
    if (std::string_view(text) == "zstd") { return KvDiskCompress::Zstd; }
    throw std::invalid_argument("--kv-disk-compress must be off or zstd");
}

ReasoningEffort parse_reasoning_effort(std::string_view text) {
    if (text == "low") { return ReasoningEffort::Low; }
    if (text == "medium") { return ReasoningEffort::Medium; }
    if (text == "xhigh") { return ReasoningEffort::XHigh; }
    throw std::invalid_argument("invalid reasoning-effort: " + std::string(text));
}

} // namespace

std::string usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.ninfer> (--prompt <text>|--messages <messages.json>)\n"
           "       [--max-context N] [--kv-cache fp8-int4|nvfp4|tq-k4-v3] [--kv-capacity N|auto]\n"
           "       [--kv-capacity-headroom MiB]\n"
           "       [--kv-ram-capacity off|N] [--kv-ram-system-prompts N] [--kv-disk-capacity "
           "off|N] [--kv-disk-location PATH]\n"
           "       [--kv-disk-compress off|zstd] [--prefill-chunk N] [--max-new N]\n"
           "       [--device N]\n"
           "       [--spec none|mtp|dflash] [--draft-tokens N]\n"
           "       [--adaptive-draft|--no-adaptive-draft] [--dflash-verify-width N] "
           "[--lm-head-draft|--no-lm-head-draft]\n"
           "       [--dflash-p-less-draft-temperature T]\n"
           "       [--temperature F] [--top-p F] [--top-k N] [--min-p F]\n"
           "       [--presence-penalty F] [--frequency-penalty F] [--seed N] [--greedy]\n"
           "       [--no-p-less-sampling]\n"
           "       [--stop-token-id N]... [--stop <text>]... [--reasoning-stop <text>]...\n"
           "       [--json-object | --json-schema FILE | --grammar FILE | --regex PATTERN | "
           "--choice TEXT ...]\n"
           "       [--raw-output] [--print-token-ids] [--no-thinking] [--thinking-token-budget N]\n"
           "       [--reasoning-effort low|medium|xhigh] [--vision]\n"
           "       [--no-device-graph] [--capture-context-checkpoint]\n"
           "       [--context-checkpoints off|on|a,b,c]\n"
           "\n"
           "Streams answer content to stdout and reasoning plus diagnostics to stderr.\n"
           "Structured message content accepts text, image/image_url, and video/video_url parts;\n"
           "media sources may be local paths, HTTP(S) URLs, or base64 data URIs.\n"
           "--vision enables image/video input and loads the fixed Vision GPU allocations.\n"
           "Qwen4 requires --ngram-table FILE. Optional: --ngram-ram-capacity MiB,\n"
           "--qsa-select-budget 512|1024|2048, --expert-prefill-activation a16|a8,\n"
           "--prefill-chunk 1..16384. Qwen4 uses nvfp4 or tq-k4-v3.\n"
           "Qwen4 bundles with DFlash default to adaptive K0..7; --spec none disables it.\n"
           "--draft-tokens 0..7 selects a fixed K, or a ceiling (1..7) with --adaptive-draft.\n"
           "--speculation-log FILE records numeric Qwen4 DFlash round data.\n"
           "Qwen4 KV RAM: --kv-idle-timeout SECONDS (30, 0 disables),\n"
           "--kv-idle-headroom TOKENS (200000, rounded up to whole extents).\n"
           "--kv-cache selects the growing Text/MTP KV codec: nvfp4 (default), fp8-int4\n"
           "(opt-in), or tq-k4-v3 (opt-in rotated 4-bit K / 3-bit V). NVFP4 and TQ require\n"
           "a G16 build; with a G32 evaluation build select --kv-cache fp8-int4 explicitly.\n"
           "--kv-capacity auto sizes the KV pool from all free GPU memory except\n"
           "--kv-capacity-headroom MiB (default " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           "); raise it when other processes, such as a desktop, share the GPU.\n"
           "--kv-ram-capacity sets pinned host KV prefix-cache capacity in MiB (default off).\n"
           "--kv-ram-system-prompts N retains up to N system prefixes in that budget (default 0).\n"
           "--kv-disk-capacity sets SSD KV prefix-cache capacity in MiB of allocated pack "
           "extents (default off).\n"
           "--kv-disk-location is required iff --kv-disk-capacity is enabled.\n"
           "--kv-disk-compress applies zstd-1 to new continuation-state writes (default off).\n"
           "--context-checkpoints defaults to off (no automatic prefill ladder); on selects marks "
           "24576,36864,53248,77824,102400,151552 and a comma list sets custom marks (both "
           "require --spec mtp or dflash).\n"
           "--capture-context-checkpoint pins the current resume frontier on an exact-hit "
           "(no-op on a fresh one-shot run).\n"
           "On Qwen3.8-27B, --prefill-chunk accepts multiples of 128 in [128,8192] and the native "
           "context ceiling is 262144 tokens. Qwen4 has a 1048576-token logical ceiling, subject to memory.\n"
           "On Qwen3.8-27B, speculation defaults to DFlash with the optimized draft head and "
           "adaptive drafting up to 7 tokens; "
           "--spec none disables speculation, --no-lm-head-draft selects the full head, and "
           "--no-adaptive-draft fixes the draft length.\n"
           "P-less sampling is enabled by default and uses temperature (default 1.5) and seed "
           "only; top-p, top-k, min-p, and penalties are ignored.\n"
           "--no-p-less-sampling opts into the registered production sampler.\n";
}

Options parse_options(int argc, char** argv, targets::TargetKind target, bool qwen4_companion_present) {
    const bool qwen4 = target == targets::TargetKind::Qwen4_35B_A3B;
    Options options;
    if (argc >= 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument(".ninfer model path is required"); }
    options.artifact_path        = argv[1];
    bool spec_explicit           = false;
    bool draft_tokens_explicit   = false;
    bool proposal_head_explicit  = false;
    bool adaptive_draft_explicit = false;
    bool kv_capacity_explicit    = false;
    std::optional<std::uint64_t> kv_capacity_headroom_mib;

    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto value = [&](std::string_view flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };

        if (arg == "--prompt") {
            options.prompt = value(arg);
        } else if (arg == "--messages") {
            options.messages_path = value(arg);
        } else if (arg == "--json-object") {
            options.json_object = true;
        } else if (arg == "--json-schema") {
            options.json_schema_path = value(arg);
        } else if (arg == "--regex") {
            options.output_regex = value(arg);
        } else if (arg == "--choice") {
            options.output_choices.emplace_back(value(arg));
        } else if (arg == "--grammar") {
            options.grammar_path = value(arg);
        } else if (arg == "--max-new") {
            options.max_new = parse_u32(value(arg), "max-new");
        } else if (arg == "--max-context") {
            options.max_context = parse_u32(value(arg), "max-context");
        } else if (arg == "--kv-cache") {
            options.kv_cache_format = parse_kv_cache(value(arg));
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(value(arg));
            kv_capacity_explicit = true;
        } else if (arg == "--kv-capacity-headroom") {
            kv_capacity_headroom_mib = parse_u64(value(arg), "kv-capacity-headroom");
        } else if (arg == "--kv-ram-capacity") {
            options.kv_ram_capacity_bytes = parse_kv_ram_capacity_bytes(value(arg));
        } else if (arg == "--kv-ram-system-prompts") {
            options.kv_ram_system_prompts = parse_u32(value(arg), "kv-ram-system-prompts", true);
        } else if (arg == "--kv-disk-capacity") {
            options.kv_disk_capacity_bytes = parse_kv_disk_capacity_bytes(value(arg));
        } else if (arg == "--kv-disk-location") {
            options.kv_disk_location = value(arg);
        } else if (arg == "--kv-disk-compress") {
            options.kv_disk_compress = parse_kv_disk_compress(value(arg));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = parse_u32(value(arg), "prefill-chunk");
        } else if (arg == "--ngram-table") {
            options.qwen4.ngram_table = value(arg);
        } else if (arg == "--speculation-log") {
            options.qwen4.speculation_log = value(arg);
        } else if (arg == "--ngram-ram-capacity") {
            options.qwen4.ngram_ram_capacity_mib = parse_u64(value(arg), "ngram-ram-capacity");
        } else if (arg == "--kv-idle-timeout") {
            options.qwen4.idle_lane_timeout_seconds = parse_u32(value(arg), "kv-idle-timeout", true);
        } else if (arg == "--kv-idle-headroom") {
            options.qwen4.idle_kv_headroom_tokens = parse_u32(value(arg), "kv-idle-headroom", true);
        } else if (arg == "--qsa-select-budget") {
            options.qwen4.qsa_select_budget = parse_u32(value(arg), "qsa-select-budget");
        } else if (arg == "--expert-prefill-activation") {
            const std::string_view activation = value(arg);
            if (activation == "a16") options.qwen4.expert_prefill_activation = ExpertPrefillActivation::A16;
            else if (activation == "a8") options.qwen4.expert_prefill_activation = ExpertPrefillActivation::A8;
            else throw std::invalid_argument("--expert-prefill-activation must be a16 or a8");
        } else if (arg == "--device") {
            options.device = parse_device(value(arg));
        } else if (arg == "--spec") {
            spec_explicit = true;
            options.speculative.backend = product::parse_speculative_backend(value(arg));
        } else if (arg == "--draft-tokens") {
            draft_tokens_explicit            = true;
            options.speculative.draft_tokens = parse_u32(value(arg), "draft-tokens", qwen4);
        } else if (arg == "--adaptive-draft") {
            options.speculative.adaptive_draft = true;
            adaptive_draft_explicit            = true;
        } else if (arg == "--no-adaptive-draft") {
            options.speculative.adaptive_draft = false;
            adaptive_draft_explicit            = true;
        } else if (arg == "--dflash-p-less-draft-temperature") {
            options.speculative.dflash_p_less_draft_temperature =
                parse_float(value(arg), "dflash-p-less-draft-temperature", 0.0F, 2.0F);
        } else if (arg == "--dflash-verify-width") {
            options.speculative.dflash_verify_width = parse_u32(value(arg), "dflash-verify-width");
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
            proposal_head_explicit            = true;
        } else if (arg == "--no-lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Full;
            proposal_head_explicit            = true;
        } else if (arg == "--thinking-token-budget") {
            options.thinking_token_budget = parse_u32(value(arg), "thinking-token-budget");
        } else if (arg == "--raw-output") {
            options.raw_output = true;
        } else if (arg == "--print-token-ids") {
            options.print_token_ids = true;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--reasoning-effort") {
            options.reasoning_effort = parse_reasoning_effort(value(arg));
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--no-device-graph") {
            options.use_device_graph = false;
        } else if (arg == "--capture-context-checkpoint") {
            options.capture_context_checkpoint = true;
        } else if (arg == "--context-checkpoints") {
            options.context_checkpoint_marks = parse_context_checkpoint_marks_flag(value(arg));
        } else if (arg == "--stop-token-id") {
            const std::uint32_t token = parse_u32(value(arg), "stop-token-id", true);
            if (token > static_cast<std::uint32_t>(std::numeric_limits<TokenId>::max())) {
                throw std::invalid_argument("--stop-token-id exceeds the token domain");
            }
            options.stop_token_ids.push_back(static_cast<TokenId>(token));
        } else if (arg == "--stop" || arg == "--reasoning-stop") {
            std::string text = value(arg);
            if (text.empty()) {
                throw std::invalid_argument(std::string(arg) + " must not be empty");
            }
            options.stop_strings.push_back(StopString{
                .text    = std::move(text),
                .channel = arg == "--stop" ? OutputChannel::Content : OutputChannel::Reasoning,
            });
        } else if (arg == "--temperature") {
            options.sampling.temperature = parse_float(value(arg), "temperature", 0.0F, 2.0F);
        } else if (arg == "--top-p") {
            options.sampling.top_p = parse_float(value(arg), "top-p", 0.0F, 1.0F);
        } else if (arg == "--top-k") {
            const std::uint32_t top_k = parse_u32(value(arg), "top-k", true);
            if (top_k > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
                throw std::invalid_argument("--top-k exceeds INT32_MAX");
            }
            options.sampling.top_k = static_cast<std::int32_t>(top_k);
        } else if (arg == "--min-p") {
            options.sampling.min_p = parse_float(value(arg), "min-p", 0.0F, 1.0F);
        } else if (arg == "--presence-penalty") {
            options.sampling.presence_penalty =
                parse_float(value(arg), "presence-penalty", -2.0F, 2.0F);
        } else if (arg == "--frequency-penalty") {
            options.sampling.frequency_penalty =
                parse_float(value(arg), "frequency-penalty", -2.0F, 2.0F);
        } else if (arg == "--seed") {
            options.sampling.seed = parse_u64(value(arg), "seed");
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--no-p-less-sampling") {
            options.sampling.p_less = false;
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }

    if (!kv_capacity_explicit) {
        options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
    }
    if (kv_capacity_headroom_mib) {
        if (options.kv_capacity.mode != KvCapacityMode::Automatic) {
            throw std::invalid_argument("--kv-capacity-headroom requires --kv-capacity auto");
        }
        constexpr std::uint64_t mib = 1024ULL * 1024ULL;
        if (*kv_capacity_headroom_mib > std::numeric_limits<std::size_t>::max() / mib) {
            throw std::invalid_argument("--kv-capacity-headroom is too large");
        }
        options.kv_capacity.automatic_headroom_bytes =
            static_cast<std::size_t>(*kv_capacity_headroom_mib * mib);
    }

    if (static_cast<int>(options.json_object) +
            static_cast<int>(!options.json_schema_path.empty()) +
            static_cast<int>(!options.grammar_path.empty()) +
            static_cast<int>(options.output_regex.has_value()) +
            static_cast<int>(!options.output_choices.empty()) >
        1) {
        throw std::invalid_argument(
            "select only one of --json-object, --json-schema, --grammar, --regex or --choice");
    }
    const bool has_prompt   = !options.prompt.empty();
    const bool has_messages = !options.messages_path.empty();
    if (has_prompt == has_messages) {
        throw std::invalid_argument("pass exactly one of --prompt or --messages");
    }
    if (!qwen4 && (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0 ||
                   options.prefill_chunk > ninfer::kMaximumPrefillChunk)) {
        throw std::invalid_argument("--prefill-chunk must be a multiple of 128 in [128,8192]");
    }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    validate_kv_system_prompt_options(options.kv_ram_capacity_bytes, options.kv_ram_system_prompts);
    validate_kv_disk_options(options.kv_ram_capacity_bytes, options.kv_disk_capacity_bytes,
                             options.kv_disk_location);
    if (qwen4) {
        product::resolve_qwen4_speculative_options(options.speculative, qwen4_companion_present,
            spec_explicit, draft_tokens_explicit, adaptive_draft_explicit, proposal_head_explicit);
    } else {
        product::resolve_speculative_cli_options(options.speculative, draft_tokens_explicit,
                                                 adaptive_draft_explicit, proposal_head_explicit);
    }
    if (options.thinking_token_budget && (!options.enable_thinking || options.raw_output)) {
        throw std::invalid_argument("--thinking-token-budget requires thinking and parsed output");
    }
    if (!options.enable_thinking && options.reasoning_effort) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (options.greedy) { options.sampling.temperature = 0.0F; }
    return options;
}

} // namespace ninfer::cli
