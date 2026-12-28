#pragma once

#include "ninfer/types.h"
#include "targets/identity.h"

#include <optional>
#include <string_view>

namespace ninfer::targets {
class TargetStartup;
}

namespace ninfer::product {

struct StartupFlags {
    enum class SpecSelection { Default, Auto, Explicit };
    SpecSelection spec           = SpecSelection::Default;
    bool draft_tokens_explicit   = false;
    bool adaptive_draft_explicit = false;
    bool proposal_head_explicit  = false;
    bool verify_width_explicit   = false;
    std::optional<std::uint64_t> kv_headroom_mib;
};

enum class StartupUse { Generation, Scoring };

// Consumes one Qwen4-only flag and its value, otherwise leaves the index unchanged.
bool parse_qwen4_startup_flag(Qwen4Options& options, std::string_view flag, int& index, int argc,
                              char** argv);
void parse_startup_spec(SpeculativeOptions& options, StartupFlags& flags, std::string_view value);
[[nodiscard]] std::uint32_t parse_startup_u32(std::string_view value, std::string_view flag);

void resolve_startup_options(EngineOptions& options, const StartupFlags& flags,
                             targets::TargetKind target, bool companion_present,
                             StartupUse use = StartupUse::Generation);

// Preflight the inspected artifact and the resolved options before opening device resources.
void validate_startup_artifact(const targets::TargetStartup& artifact,
                               const EngineOptions& options);

inline constexpr std::string_view kQwen4StartupHelp =
    "Qwen4 requires --ngram-table FILE and supports --ngram-ram-capacity off|MiB,\n"
    "--qsa-select-budget 512|1024|2048, --expert-prefill-activation a16|a8,\n"
    "--dense-prefill-activation a16|a8 (a8: lossy, chunks of 1024+ tokens),\n"
    "--prefill-block-score fp32|bf16 (bf16: lossy block selection in prefill),\n"
    "--draft-head full|q4|q2 (4-bit or 2-bit head for DFlash and MTP proposals, in rounds of\n"
    "at most 16 draft columns; 243 or 122 MiB more VRAM),\n"
    "--prefix-checkpoint-memory host|device (host: the two prefix checkpoint images of each\n"
    "request slot are kept in pinned host memory instead of VRAM; same results),\n"
    "--gdn-state fp32|bf16 (bf16: lossy 16-bit storage of the GDN recurrent state; halves it\n"
    "and takes about 30 MiB off every prefix checkpoint and cached state image),\n"
    "--spec mtp --draft-tokens 1..5 (the checkpoint's MTP layer; needs the mtp/ companion),\n"
    "--prefill-chunk 1..16384, concurrency 1..16 (1..12 with DFlash), --kv-cache nvfp4|tq-k4-v3.\n"
    "Qwen4 --spec auto (default) selects adaptive full-head DFlash up to K7 if present,\n"
    "otherwise none. --spec none disables it; --spec dflash --draft-tokens 0..7 fixes K\n"
    "unless --adaptive-draft sets a positive ceiling. --speculation-log FILE traces DFlash.\n"
    "--expert-route-profile STEM records distinct decode/verify expert jobs and placement.\n"
    "Qwen4 RAM idle expiry: --kv-idle-timeout SECONDS (30 with RAM, 0 disables),\n"
    "--kv-idle-headroom TOKENS (200000, rounded to whole extents).\n";

} // namespace ninfer::product
