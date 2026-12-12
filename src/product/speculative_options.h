#pragma once

#include "ninfer/types.h"
#include "targets/identity.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::product {

inline constexpr std::uint32_t kMaximumMtpDraftTokens    = 5;
inline constexpr std::uint32_t kMaximumDFlashDraftTokens = 7;

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "none") { return SpeculativeBackend::None; }
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    }
    return "unknown";
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full ||
            options.dflash_verify_width != 0 || options.adaptive_draft) {
            throw std::invalid_argument("--draft-tokens, --lm-head-draft, --dflash-verify-width, "
                                        "and --adaptive-draft require "
                                        "--spec mtp|dflash");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (options.draft_tokens == 0 || options.draft_tokens > kMaximumMtpDraftTokens) {
            throw std::invalid_argument("--spec mtp requires --draft-tokens in [1,5]");
        }
        if (options.dflash_verify_width != 0) {
            throw std::invalid_argument("--dflash-verify-width requires --spec dflash");
        }
        return;
    case SpeculativeBackend::DFlash:
        if (options.draft_tokens == 0 || options.draft_tokens > kMaximumDFlashDraftTokens) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,7]");
        }
        if (options.dflash_verify_width != 0 &&
            options.dflash_verify_width != options.draft_tokens + 1) {
            throw std::invalid_argument("DFlash2 requires chain --dflash-verify-width K+1");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

// Product-only auto selection; direct EngineOptions continue to select the backend explicitly.
inline void resolve_qwen4_speculative_options(SpeculativeOptions& options, bool companion_present,
                                              bool backend_explicit, bool draft_tokens_explicit,
                                              bool adaptive_explicit, bool head_explicit) {
    if (!backend_explicit) {
        options.backend = companion_present ? SpeculativeBackend::DFlash : SpeculativeBackend::None;
    }
    if (options.backend == SpeculativeBackend::DFlash) {
        if (!draft_tokens_explicit) options.draft_tokens = kMaximumDFlashDraftTokens;
        if (!adaptive_explicit) options.adaptive_draft = !draft_tokens_explicit;
        if (options.draft_tokens > kMaximumDFlashDraftTokens ||
            (options.adaptive_draft && options.draft_tokens == 0) ||
            (head_explicit && options.proposal_head != ProposalHead::Full) || options.dflash_verify_width) {
            throw std::invalid_argument("Qwen4 DFlash requires the full head and fixed K in [0,7] "
                                        "or adaptive ceiling in [1,7]; verify width is not configurable");
        }
        options.proposal_head = ProposalHead::Full;
        return;
    }
    if (options.backend != SpeculativeBackend::None || draft_tokens_explicit || adaptive_explicit ||
        head_explicit || options.dflash_verify_width || options.dflash_p_less_draft_temperature) {
        throw std::invalid_argument("Qwen4 draft options require --spec dflash; MTP is not supported");
    }
    options = {};
}

// Resolve CLI/server defaults after backend selection; none omits speculative allocations.
inline void resolve_speculative_cli_options(SpeculativeOptions& options, bool draft_tokens_explicit,
                                            bool adaptive_draft_explicit,
                                            bool proposal_head_explicit) {
    if (options.backend == SpeculativeBackend::DFlash) {
        if (!draft_tokens_explicit) { options.draft_tokens = kMaximumDFlashDraftTokens; }
        if (!adaptive_draft_explicit) { options.adaptive_draft = true; }
        if (!proposal_head_explicit) { options.proposal_head = ProposalHead::Optimized; }
    } else if (options.backend == SpeculativeBackend::None && adaptive_draft_explicit) {
        throw std::invalid_argument(
            "--adaptive-draft and --no-adaptive-draft require --spec mtp|dflash");
    }
    validate_speculative_cli_options(options);
}

} // namespace ninfer::product
