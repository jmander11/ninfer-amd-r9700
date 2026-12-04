#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::serve {

// Protocol default when the client omits max_tokens. Engine independently
// clamps the request to its effective context capacity.
inline constexpr int kDefaultMaxTokens                    = 8192;
inline constexpr std::size_t kDefaultMaxRequestBytes      = 384ULL << 20;
inline constexpr std::size_t kDefaultResponseStoreRecords = 1024;
inline constexpr std::size_t kDefaultResponseStoreBytes   = 256ULL << 20;

struct ServeOptions {
    bool help_requested      = false;
    bool generation_recovery = true;
    std::string artifact_path;
    std::string host = "127.0.0.1";
    int port         = 8080;
    std::string api_key;                          // empty => no auth
    std::optional<std::string> model_id_override; // unset => artifact identity.model_id
    std::string request_log_jsonl;                // empty => structured request logging disabled
    std::uint32_t max_context          = 8192;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::automatic();
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 300000;
    std::uint32_t prefill_chunk        = kDefaultPrefillChunk;
    std::optional<std::uint32_t> mixed_forward; // unset => automatic (Engine resolves)
    std::uint32_t mixed_forward_rounds  = 1;
    std::size_t kv_ram_capacity_bytes   = 0;
    std::uint32_t kv_ram_system_prompts = 0;
    std::size_t kv_disk_capacity_bytes  = 0;
    std::filesystem::path kv_disk_location;
    KvDiskCompress kv_disk_compress     = KvDiskCompress::Off;
    KvCacheFormat kv_cache_format       = KvCacheFormat::Nvfp4;
    std::uint32_t log_stats_interval_ms = 5000; // 0 disables periodic Engine throughput logs
    std::size_t max_request_bytes       = kDefaultMaxRequestBytes;
    std::string response_store_location;
    std::size_t response_store_max_records = kDefaultResponseStoreRecords;
    std::size_t response_store_max_bytes   = kDefaultResponseStoreBytes;
    int device                             = 0;
    SpeculativeOptions speculative{.backend = SpeculativeBackend::DFlash};
    bool enable_vision      = false;
    bool use_device_graph   = true;
    bool allow_prefix_reuse = true;
    std::optional<std::vector<std::uint32_t>> context_checkpoint_marks;
    std::uint32_t context_checkpoint_ladder_keep = 0;
    bool enable_thinking =
        true; // default thinking mode for the generation prompt (--no-thinking opts out)
    std::optional<ReasoningEffort> default_reasoning_effort; // unset => artifact template default
    bool preserve_thinking = false;
    std::optional<std::uint32_t> default_thinking_token_budget; // unset => unlimited
    std::string system_prepend;
    int default_max_tokens = kDefaultMaxTokens;
    bool enable_cors       = false; // send permissive CORS headers for browser UIs
    // Process-level explicit overrides layered between registered model/mode defaults and request
    // fields. An omitted seed is replaced per request with a fresh random seed.
    SamplingOverrides sampling_overrides;
    bool greedy = false; // --greedy: force temperature 0 (exact argmax)

    // Exact process argv for the server-start record. Secret-bearing option values are redacted
    // while parsing; this is provenance only and never affects execution.
    std::vector<std::string> startup_argv;
};

ServeOptions parse_serve_options(int argc, char** argv);
std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id);
std::string serve_usage_text(const char* argv0);

} // namespace ninfer::serve
