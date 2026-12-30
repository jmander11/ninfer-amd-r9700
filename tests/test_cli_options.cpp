#include "cli/options.h"
#include "targets/registry.h"

#include <algorithm>
#include <array>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ninfer::cli::Options
parse(std::vector<std::string> arguments,
      ninfer::targets::TargetKind target = ninfer::targets::TargetKind::Qwen3_8_27B,
      bool companion                     = false) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return ninfer::cli::parse_options(static_cast<int>(argv.size()), argv.data(), target,
                                      companion);
}

int qwen4_startup_matrix() {
    using namespace ninfer;
    using targets::TargetKind;
    const auto q4  = TargetKind::Qwen4_35B_A3B;
    const auto cli = [&](bool companion, std::initializer_list<std::string> args) {
        std::vector<std::string> tokens{"ninfer", "qwen4.ninfer",  "--prompt",
                                        "hi",     "--ngram-table", __FILE__};
        tokens.insert(tokens.end(), args);
        auto result = parse(std::move(tokens), q4, companion);
        targets::validate_target_startup(result, q4);
        return result;
    };
    const auto rejects = [&](bool companion, std::initializer_list<std::string> args,
                             std::string_view expected) {
        try {
            (void)cli(companion, args);
        } catch (const std::invalid_argument& e) {
            return std::string_view(e.what()).find(expected) != std::string_view::npos;
        }
        return false;
    };
    int errors = 0;
#if NINFER_R9700_KV_VALUE_GROUP == 32
    for (const auto* codec : {"nvfp4", "tq-k4-v3"}) {
        errors += check(rejects(false, {"--kv-cache", codec}, "NINFER_R9700_KV_VALUE_GROUP=16"),
                        "Qwen4 accepted a G32 build");
    }
#else
    for (const bool bundle : {false, true}) {
        for (const auto selection : {"default", "auto", "none"}) {
            const auto o      = selection == std::string_view("default")
                                    ? cli(bundle, {})
                                    : cli(bundle, {"--spec", selection});
            const bool dflash = bundle && selection != std::string_view("none");
            errors += check(o.speculative.backend == (dflash ? SpeculativeBackend::DFlash
                                                             : SpeculativeBackend::None) &&
                                o.speculative.adaptive_draft == dflash &&
                                o.speculative.draft_tokens == (dflash ? 7u : 0u) &&
                                o.speculative.proposal_head == ProposalHead::Full &&
                                o.speculative.dflash_verify_width == 0,
                            "Qwen4 omitted/auto/none did not resolve against companion presence");
        }
    }
    for (const auto* k : {"0", "4", "7"}) {
        const auto o = cli(true, {"--spec", "dflash", "--draft-tokens", k, "--no-lm-head-draft"});
        errors += check(!o.speculative.adaptive_draft &&
                            o.speculative.draft_tokens == unsigned(std::stoi(k)),
                        "Qwen4 explicit K was not fixed, including K0");
    }
    const auto adaptive =
        cli(true, {"--spec", "dflash", "--draft-tokens", "4", "--adaptive-draft"});
    const auto fixed_default = cli(true, {"--no-adaptive-draft"});
    errors += check(adaptive.speculative.adaptive_draft && adaptive.speculative.draft_tokens == 4 &&
                        !fixed_default.speculative.adaptive_draft &&
                        fixed_default.speculative.draft_tokens == 7,
                    "Qwen4 explicit adaptive ceiling or fixed default width was lost");
    const auto c2 =
        cli(false, {"--max-context", "64", "--max-concurrency", "2", "--kv-cache", "tq-k4-v3"});
    errors +=
        check(c2.kv_capacity.explicit_tokens == 128 && c2.kv_cache_format == KvCacheFormat::TqK4V3,
              "Qwen4 CLI omitted pool must fund a page per lane");
    const auto ram = cli(false, {"--ngram-ram-capacity", "4294967296", "--kv-ram-capacity", "32",
                                 "--kv-idle-timeout", "2", "--kv-idle-headroom", "128"});
    errors += check(ram.qwen4.ngram_ram_capacity_mib == (1ULL << 32) &&
                        ram.qwen4.idle_lane_timeout_seconds == 2 &&
                        ram.qwen4.idle_kv_headroom_tokens == 128,
                    "Qwen4 64-bit n-gram MiB or RAM idle options were lost");
    errors += check(
        rejects(true, {"--spec", "dflash", "--draft-tokens", "0", "--adaptive-draft"},
                "adaptive ceiling") &&
            rejects(true, {"--spec", "none", "--draft-tokens", "0"}, "require --spec dflash") &&
            rejects(false, {"--kv-cache", "fp8-int4"}, "nvfp4 or tq-k4-v3") &&
            rejects(false, {"--max-context", "64", "--max-concurrency", "2", "--kv-capacity", "64"},
                    "one page per lane") &&
            rejects(false, {"--ngram-ram-capacity", "17592186044416"}, "too large") &&
            rejects(false, {"--ngram-ram-capacity", "18446744073709551616"}, "unsigned integer") &&
            rejects(false, {"--kv-idle-timeout", "1"}, "requires --kv-ram-capacity") &&
            rejects(
                false,
                {"--kv-ram-capacity", "32", "--kv-idle-timeout", "0", "--kv-idle-headroom", "256"},
                "requires an enabled --kv-idle-timeout") &&
            rejects(false, {"--kv-disk-compress", "zstd"}, "requires the KV disk tier") &&
            rejects(false, {"--kv-disk-capacity", "32", "--kv-disk-location", "disk"},
                    "requires --kv-ram-capacity") &&
            rejects(false, {"--kv-capacity", "auto", "--kv-capacity-headroom", "17592186044416"},
                    "too large") &&
            rejects(false, {"--kv-ram-system-prompts", "2"}, "requires --kv-ram-capacity"),
        "Qwen4 accepted an invalid K, pool, codec, MiB size, or tier combination");
#endif
    errors += check(
        rejects(false, {"--spec", "dflash"}, "requires an artifact with a DFlash2 companion") &&
            rejects(true, {"--lm-head-draft"}, "full DFlash head") &&
            rejects(true, {"--dflash-verify-width", "8"}, "does not expose verify width") &&
            rejects(true, {"--spec", "mtp", "--draft-tokens", "6"}, "fixed --draft-tokens") &&
            rejects(true, {"--spec", "mtp", "--adaptive-draft"}, "fixed --draft-tokens") &&
            rejects(true, {"--spec", "mtp", "--dflash-p-less-draft-temperature", "0.4"},
                    "requires --spec dflash") &&
            rejects(false, {"--draft-head", "q4"}, "requires --spec dflash or --spec mtp") &&
            rejects(true, {"--spec", "none", "--draft-head", "q4"}, "requires --spec dflash"),
        "Qwen4 accepted missing companion or an unsupported head/width");
    errors += check(
        !cli(false, {}).qwen4.prefix_checkpoint_memory &&
            cli(false, {"--prefix-checkpoint-memory", "host"}).qwen4.prefix_checkpoint_memory ==
                PrefixCheckpointMemory::Host &&
            cli(false, {"--prefix-checkpoint-memory", "device"}).qwen4.prefix_checkpoint_memory ==
                PrefixCheckpointMemory::Device &&
            rejects(false, {"--prefix-checkpoint-memory", "ram"}, "must be device or host"),
        "Qwen4 --prefix-checkpoint-memory did not parse as device or host");
    errors +=
        check(!cli(false, {}).qwen4.gdn_state &&
                  cli(false, {"--gdn-state", "fp32"}).qwen4.gdn_state == GdnStateFormat::FP32 &&
                  cli(false, {"--gdn-state", "bf16"}).qwen4.gdn_state == GdnStateFormat::BF16 &&
                  rejects(false, {"--gdn-state", "fp16"}, "must be fp32 or bf16"),
              "Qwen4 --gdn-state did not parse as fp32 or bf16");
    const auto mtp    = cli(true, {"--spec", "mtp"});
    const auto mtp_k5 = cli(false, {"--spec", "mtp", "--draft-tokens", "5", "--draft-head", "q4"});
    errors += check(mtp.speculative.backend == SpeculativeBackend::Mtp &&
                        mtp.speculative.draft_tokens == 3 && !mtp.speculative.adaptive_draft &&
                        mtp_k5.speculative.draft_tokens == 5 &&
                        mtp_k5.qwen4.draft_head == DraftHead::Q4 &&
                        cli(true, {"--draft-head", "q4"}).qwen4.draft_head == DraftHead::Q4 &&
                        cli(true, {"--draft-head", "q2"}).qwen4.draft_head == DraftHead::Q2,
                    "Qwen4 MTP did not resolve to fixed K");
    return errors;
}

} // namespace

int main() {
    int failures = qwen4_startup_matrix();
    const auto capped =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--thinking-token-budget", "8192"});
    failures += check(capped.thinking_token_budget == 8192, "CLI reasoning cap missing");
    for (const char* value : {"0", "-1", "1.5", "4294967296"}) {
        bool rejected = false;
        try {
            (void)parse(
                {"ninfer", "model.ninfer", "--prompt", "hi", "--thinking-token-budget", value});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "CLI accepted invalid reasoning cap");
    }
    for (const char* flag : {"--no-thinking", "--raw-output"}) {
        bool rejected = false;
        try {
            (void)parse(
                {"ninfer", "model.ninfer", "--prompt", "hi", "--thinking-token-budget", "1", flag});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "CLI accepted contradictory reasoning cap");
    }
    const auto system_cache = parse({"ninfer", "model.ninfer", "--prompt", "hi",
                                     "--kv-ram-capacity", "1024", "--kv-ram-system-prompts", "3"});
    failures += check(system_cache.kv_ram_system_prompts == 3 &&
                          system_cache.kv_ram_capacity_bytes == 1024ULL * 1024ULL * 1024ULL,
                      "system prompt count did not use the RAM byte budget");
    const auto system_off =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--kv-ram-system-prompts", "0"});
    failures += check(system_off.kv_ram_system_prompts == 0, "zero did not disable system caching");
    for (const char* count : {"1", "-1", "4294967296"}) {
        bool rejected = false;
        try {
            (void)parse(
                {"ninfer", "model.ninfer", "--prompt", "hi", "--kv-ram-system-prompts", count});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "system prompt limit accepted missing RAM or invalid count");
    }
    const auto constrained =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--json-schema", "schema.json"});
    failures +=
        check(constrained.json_schema_path == "schema.json", "JSON schema file was not parsed");
    const auto grammar =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--grammar", "answer.ebnf"});
    failures += check(grammar.grammar_path == "answer.ebnf", "grammar file was not parsed");
    bool conflict_rejected = false;
    try {
        (void)parse({"ninfer", "model.ninfer", "--prompt", "hi", "--json-object", "--grammar",
                     "answer.ebnf"});
    } catch (const std::invalid_argument&) { conflict_rejected = true; }
    failures += check(conflict_rejected, "CLI accepted competing output constraints");


    const auto choices =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--choice", "", "--choice", "a|b"});
    failures += check(choices.output_choices == std::vector<std::string>{"", "a|b"},
                      "CLI changed literal choices");
    const auto regex = parse({"ninfer", "model.ninfer", "--prompt", "hi", "--regex", "[A-Z]+"});
    failures += check(regex.output_regex == "[A-Z]+", "CLI changed regex source");
    for (const std::string flag : {"--grammar", "--json-schema", "--regex"}) {
        bool conflict = false;
        try {
            (void)parse(
                {"ninfer", "model.ninfer", "--prompt", "hi", "--choice", "yes", flag, "value"});
        } catch (const std::invalid_argument&) { conflict = true; }
        failures += check(conflict, "CLI accepted conflicting choice constraint");
    }

    const auto default_spec = parse({"ninfer", "model.ninfer", "--prompt", "hi"});
    failures += check(default_spec.speculative.backend == ninfer::SpeculativeBackend::DFlash &&
                          default_spec.speculative.draft_tokens == 7 &&
                          default_spec.speculative.adaptive_draft &&
                          default_spec.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                      "defaults must enable DFlash, adaptive K7, and the optimized head");
    const auto no_spec = parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "none"});
    failures +=
        check(no_spec.speculative.backend == ninfer::SpeculativeBackend::None &&
                  no_spec.speculative.draft_tokens == 0 && !no_spec.speculative.adaptive_draft &&
                  no_spec.speculative.proposal_head == ninfer::ProposalHead::Full,
              "--spec none retained speculative allocations");
    const auto full_head =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--no-lm-head-draft"});
    failures += check(full_head.speculative.proposal_head == ninfer::ProposalHead::Full,
                      "--no-lm-head-draft did not select the full proposal head");
    const auto optimized_head = parse(
        {"ninfer", "model.ninfer", "--prompt", "hi", "--no-lm-head-draft", "--lm-head-draft"});
    failures += check(optimized_head.speculative.proposal_head == ninfer::ProposalHead::Optimized,
                      "last proposal-head option did not win");
    const auto mtp =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "mtp", "--draft-tokens", "3"});
    failures += check(mtp.speculative.backend == ninfer::SpeculativeBackend::Mtp &&
                          mtp.speculative.draft_tokens == 3 && !mtp.speculative.adaptive_draft &&
                          mtp.speculative.proposal_head == ninfer::ProposalHead::Full,
                      "DFlash defaults leaked into MTP");
    bool stray_spec_options_rejected = false;
    try {
        (void)parse(
            {"ninfer", "model.ninfer", "--prompt", "hi", "--lm-head-draft", "--spec", "none"});
    } catch (const std::invalid_argument&) { stray_spec_options_rejected = true; }
    failures +=
        check(stray_spec_options_rejected, "--spec none accepted an enabled speculative head");

    const auto dflash_defaults =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "dflash"});
    failures += check(dflash_defaults.speculative.draft_tokens == 7 &&
                          dflash_defaults.speculative.adaptive_draft,
                      "DFlash must default to adaptive drafting with a maximum of seven");
    const auto fixed_dflash = parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "dflash",
                                     "--draft-tokens", "5", "--no-adaptive-draft"});
    failures += check(fixed_dflash.speculative.draft_tokens == 5 &&
                          !fixed_dflash.speculative.adaptive_draft,
                      "explicit fixed DFlash length was not preserved");
    const auto adaptive_override = parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec",
                                          "dflash", "--no-adaptive-draft", "--adaptive-draft"});
    failures += check(adaptive_override.speculative.adaptive_draft,
                      "last adaptive-draft option did not win");
    bool zero_drafts_rejected = false;
    try {
        (void)parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "dflash",
                     "--draft-tokens", "0"});
    } catch (const std::invalid_argument&) { zero_drafts_rejected = true; }
    failures += check(zero_drafts_rejected, "explicit zero drafts silently selected the default");

    const ninfer::cli::Options defaults = parse({"ninfer", "model.ninfer", "--prompt", "hi"});
    failures += check(defaults.kv_cache_format == ninfer::KvCacheFormat::Nvfp4,
                      "CLI must default to NVFP4");
    failures +=
        check(parse({"ninfer", "model.ninfer", "--prompt", "hi", "--kv-cache", "fp8-int4"})
                          .kv_cache_format == ninfer::KvCacheFormat::Fp8KInt4V &&
                  parse({"ninfer", "model.ninfer", "--prompt", "hi", "--kv-cache", "tq-k4-v3"})
                          .kv_cache_format == ninfer::KvCacheFormat::TqK4V3,
              "CLI must retain both opt-in codecs");
    failures += check(defaults.prefill_chunk == ninfer::kDefaultPrefillChunk,
                      "CLI prefill chunk diverges from the product default");

    const ninfer::cli::Options pin =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--capture-context-checkpoint"});
    failures += check(pin.capture_context_checkpoint,
                      "--capture-context-checkpoint did not set the request pin");
    failures += check(pin.context_checkpoint_marks.empty(),
                      "omitted --context-checkpoints did not leave the ladder off");

    const ninfer::cli::Options off =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--context-checkpoints", "off"});
    failures +=
        check(off.context_checkpoint_marks.empty(), "--context-checkpoints off enabled the ladder");

    const ninfer::cli::Options on =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--context-checkpoints", "on"});
    failures += check(
        std::ranges::equal(on.context_checkpoint_marks, ninfer::kStandardContextCheckpointMarks),
        "--context-checkpoints on did not select the standard ladder");

    const ninfer::cli::Options custom =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--context-checkpoints", "8192,16384"});
    failures += check(custom.context_checkpoint_marks == std::vector<std::uint32_t>{8192u, 16384u},
                      "--context-checkpoints custom list was not parsed");

    failures += check(ninfer::cli::usage_text("ninfer").find("--capture-context-checkpoint") !=
                          std::string::npos,
                      "CLI help omits --capture-context-checkpoint");
    failures +=
        check(ninfer::cli::usage_text("ninfer").find("--no-p-less-sampling") != std::string::npos,
              "CLI help omits --no-p-less-sampling");

    failures += check(defaults.sampling.p_less, "CLI did not enable p-less by default");
    failures += check(!defaults.speculative.dflash_p_less_draft_temperature.has_value(),
                      "CLI p-less draft temperature is pinned by default");
    const ninfer::cli::Options greedy_drafts =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "dflash", "--draft-tokens",
               "5", "--dflash-p-less-draft-temperature", "0"});
    failures += check(greedy_drafts.speculative.dflash_p_less_draft_temperature == 0.0F,
                      "--dflash-p-less-draft-temperature did not set SpeculativeOptions");
    const ninfer::cli::Options production = parse(
        {"ninfer", "model.ninfer", "--prompt", "hi", "--no-p-less-sampling", "--top-p", "0.5"});
    failures += check(!production.sampling.p_less && production.sampling.top_p == 0.5F,
                      "--no-p-less-sampling did not opt into the production sampler");

    const ninfer::cli::Options dflash_vision =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "dflash", "--draft-tokens",
               "3", "--vision"});
    failures += check(dflash_vision.enable_vision &&
                          dflash_vision.speculative.backend == ninfer::SpeculativeBackend::DFlash,
                      "CLI did not accept DFlash and Vision together");

    const ninfer::cli::Options eager =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--no-device-graph"});
    failures +=
        check(!eager.use_device_graph, "--no-device-graph did not disable Device Graph decode");
    failures +=
        check(ninfer::cli::usage_text("ninfer").find("--no-device-graph") != std::string::npos,
              "CLI help omits --no-device-graph");
    const std::string help = ninfer::cli::usage_text("ninfer");
    failures += check(help.find("--kv-capacity") != std::string::npos &&
                          help.find("--kv-ram-capacity") != std::string::npos,
                      "CLI help omits the fixed-cache capacity controls");

    const ninfer::cli::Options headroom =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--kv-capacity", "auto",
               "--kv-capacity-headroom", "512"});
    failures +=
        check(headroom.kv_capacity.mode == ninfer::KvCapacityMode::Automatic &&
                  headroom.kv_capacity.automatic_headroom_bytes == 512ULL * 1024ULL * 1024ULL,
              "--kv-capacity-headroom did not set automatic headroom in MiB");
    bool headroom_rejected = false;
    try {
        (void)parse({"ninfer", "model.ninfer", "--prompt", "hi", "--kv-capacity-headroom", "512"});
    } catch (const std::invalid_argument&) { headroom_rejected = true; }
    failures += check(headroom_rejected, "--kv-capacity-headroom without auto was accepted");

    const ninfer::cli::Options mtp_vision =
        parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "mtp", "--draft-tokens", "3",
               "--vision"});
    failures += check(mtp_vision.enable_vision &&
                          mtp_vision.speculative.backend == ninfer::SpeculativeBackend::Mtp,
                      "MTP and Vision were not accepted together");

    bool dflash_vision_rejected = false;
    try {
        (void)parse({"ninfer", "model.ninfer", "--prompt", "hi", "--spec", "dflash",
                     "--draft-tokens", "11", "--vision"});
    } catch (const std::invalid_argument&) { dflash_vision_rejected = true; }
    failures += check(dflash_vision_rejected, "DFlash accepted draft length above seven");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
