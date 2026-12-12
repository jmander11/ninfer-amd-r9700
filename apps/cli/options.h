#pragma once

#include "ninfer/types.h"
#include "targets/identity.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ninfer::cli {

struct Options : EngineOptions {
    Options() { speculative.backend = SpeculativeBackend::DFlash; }

    bool help_requested = false;

    std::string prompt;
    std::filesystem::path messages_path;
    std::filesystem::path json_schema_path;
    std::filesystem::path grammar_path;
    bool json_object = false;
    std::optional<std::string> output_regex;
    std::vector<std::string> output_choices;

    std::uint32_t max_new           = 128;
    bool allow_prefix_reuse         = true;
    bool capture_context_checkpoint = false;

    std::optional<std::uint32_t> thinking_token_budget;
    bool raw_output      = false;
    bool print_token_ids = false;
    bool enable_thinking = true;
    std::optional<ReasoningEffort> reasoning_effort;

    std::vector<TokenId> stop_token_ids;
    std::vector<StopString> stop_strings;

    // Omitted fields are resolved from the loaded model and rendered prompt mode by Engine.
    SamplingOverrides sampling;
    bool greedy = false;
};

[[nodiscard]] Options parse_options(int argc, char** argv,
                                    targets::TargetKind target   = targets::TargetKind::Qwen3_8_27B,
                                    bool qwen4_companion_present = false);
[[nodiscard]] std::string usage_text(const char* argv0);

} // namespace ninfer::cli
