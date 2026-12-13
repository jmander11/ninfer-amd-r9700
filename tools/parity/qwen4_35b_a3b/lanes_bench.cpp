#include "ninfer/engine.h"
#include "product/speculative_options.h"
#include "product/startup_options.h"
#include "targets/startup.h"

#include "../../r9700/qualification_device_guard.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr std::string_view kUsage =
    "Usage: ninfer-qwen4-parity lanes-bench --artifact FILE --ngram-table FILE\n"
    "       --tokens FILE.i32 --prompt-tokens N --decode-tokens N --out DIR\n"
    "       [--lanes C,...] [--prompt-offset N] [--prefill-chunk N] [--max-context N]\n"
    "       [--kv-cache nvfp4|tq-k4-v3] [--spec auto|none|dflash] [--draft-tokens 0..7]\n"
    "       [--sampler greedy|p-less] [--temperature T] [--seed N] [--speculation-log]\n"
    "       [--kv-capacity auto|N] [--allow-drain]\n"
    "Input is a little-endian int32 stream, with consecutive non-overlapping prompts.\n"
    "Each C records lane-major generated IDs, occupancy, phase timings and optional DFlash "
    "trace.\n";

struct Options {
    EngineOptions engine;
    product::StartupFlags startup;
    std::filesystem::path stream;
    std::filesystem::path out;
    std::uint32_t prompt = 0;
    std::uint32_t decode = 0;
    std::uint32_t offset = 0; // measured in whole prompts
    std::uint64_t seed   = 0;
    std::vector<std::uint32_t> lanes{1};
    std::optional<float> temperature;
    bool greedy      = true;
    bool allow_drain = false;
    bool trace       = false;
};

Options parse_lanes_bench(int argc, char** argv) {
    Options o;
    o.engine.kv_capacity = KvCapacityPolicy::automatic();
    o.engine.max_context = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        const auto value = [&]() -> std::string_view {
            if (++i >= argc) {
                throw std::invalid_argument(std::string(arg) + " requires a value");
            }
            return argv[i];
        };
        const auto count = [&] { return product::parse_startup_u32(value(), arg); };
        if (arg == "--artifact") {
            o.engine.artifact_path = value();
        } else if (arg == "--tokens") {
            o.stream = value();
        } else if (arg == "--out") {
            o.out = value();
        } else if (arg == "--prompt-tokens") {
            o.prompt = count();
        } else if (arg == "--decode-tokens") {
            o.decode = count();
        } else if (arg == "--prompt-offset") {
            o.offset = count();
        } else if (arg == "--lanes") {
            auto list = value();
            o.lanes.clear();
            for (;;) {
                const auto comma = list.find(',');
                const auto c     = product::parse_startup_u32(list.substr(0, comma), arg);
                if (c < 1 || c > 12 || std::ranges::find(o.lanes, c) != o.lanes.end()) {
                    throw std::invalid_argument("--lanes requires distinct counts in [1,12]");
                }
                o.lanes.push_back(c);
                if (comma == std::string_view::npos) break;
                list.remove_prefix(comma + 1);
            }
        } else if (arg == "--max-context") {
            o.engine.max_context = count();
        } else if (arg == "--kv-capacity") {
            const auto pool = value();
            o.engine.kv_capacity =
                pool == "auto"
                    ? KvCapacityPolicy::automatic()
                    : KvCapacityPolicy::explicit_capacity(product::parse_startup_u32(pool, arg));
        } else if (arg == "--allow-drain") {
            o.allow_drain = true;
        } else if (arg == "--speculation-log") {
            o.trace = true;
        } else if (arg == "--prefill-chunk") {
            o.engine.prefill_chunk = count();
        } else if (arg == "--spec") {
            product::parse_startup_spec(o.engine.speculative, o.startup, value());
        } else if (arg == "--draft-tokens") {
            o.startup.draft_tokens_explicit   = true;
            o.engine.speculative.draft_tokens = count();
        } else if (arg == "--adaptive-draft" || arg == "--no-adaptive-draft") {
            o.startup.adaptive_draft_explicit   = true;
            o.engine.speculative.adaptive_draft = arg == "--adaptive-draft";
        } else if (arg == "--kv-cache") {
            const auto codec = value();
            if (codec == "tq-k4-v3") {
                o.engine.kv_cache_format = KvCacheFormat::TqK4V3;
            } else if (codec == "nvfp4") {
                o.engine.kv_cache_format = KvCacheFormat::Nvfp4;
            } else {
                throw std::invalid_argument("--kv-cache must be nvfp4 or tq-k4-v3");
            }
        } else if (arg == "--sampler") {
            const auto sampler = value();
            if (sampler != "greedy" && sampler != "p-less") {
                throw std::invalid_argument("--sampler must be greedy or p-less");
            }
            o.greedy = sampler == "greedy";
        } else if (arg == "--temperature") {
            const auto text = value();
            float temperature;
            const auto [end, ec] =
                std::from_chars(text.data(), text.data() + text.size(), temperature);
            if (ec != std::errc{} || end != text.data() + text.size() ||
                !std::isfinite(temperature)) {
                throw std::invalid_argument("--temperature requires a finite number");
            }
            o.temperature = temperature;
        } else if (arg == "--seed") {
            const auto seed      = value();
            const auto [end, ec] = std::from_chars(seed.data(), seed.data() + seed.size(), o.seed);
            if (ec != std::errc{} || end != seed.data() + seed.size()) {
                throw std::invalid_argument("--seed requires a uint64 integer");
            }
        } else if (!product::parse_qwen4_startup_flag(o.engine.qwen4, arg, i, argc, argv)) {
            throw std::invalid_argument("unknown argument: " + std::string(arg));
        }
    }
    const auto lifetime = std::uint64_t{o.prompt} + o.decode + 2;
    if (o.engine.artifact_path.empty() || o.stream.empty() || o.out.empty() || !o.prompt ||
        o.decode < 2 || lifetime > 1048576 ||
        o.seed > std::numeric_limits<std::uint64_t>::max() - (std::ranges::max(o.lanes) - 1)) {
        throw std::invalid_argument("lanes-bench needs named inputs, a positive prompt, at least "
                                    "two output tokens, and a valid context, lane count and seed");
    }
    if (!o.temperature) o.temperature = o.greedy ? 0.0F : 1.5F;
    if (o.greedy ? *o.temperature != 0 : *o.temperature <= 0 || *o.temperature > 2) {
        throw std::invalid_argument("--temperature must be zero for greedy or in (0,2] for p-less");
    }
    return o;
}

std::vector<std::vector<TokenId>> read_prompts(const Options& o) {
    std::ifstream in(o.stream, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open token input: " + o.stream.string()); }
    const auto offset = std::uint64_t{o.offset} * o.prompt * sizeof(TokenId);
    in.seekg(static_cast<std::streamoff>(offset));
    std::vector<std::vector<TokenId>> prompts(o.engine.max_concurrency);
    for (auto& prompt : prompts) {
        prompt.resize(o.prompt);
        if (!in.read(reinterpret_cast<char*>(prompt.data()),
                     static_cast<std::streamsize>(prompt.size() * sizeof(TokenId)))) {
            throw std::runtime_error("token input does not contain all requested prompts");
        }
    }
    return prompts;
}

json measure(Options o, std::uint32_t lanes, const std::filesystem::path& output) {
    o.engine.max_concurrency = lanes;
    const auto lifetime      = o.prompt + o.decode + 2;
    if (!o.engine.max_context) {
        if (o.engine.kv_capacity.mode == KvCapacityMode::Explicit) {
            constexpr std::uint32_t page = 64;
            const auto pages =
                (std::uint64_t{o.engine.kv_capacity.explicit_tokens} + page - 1) / page;
            o.engine.max_context = static_cast<std::uint32_t>(
                std::min<std::uint64_t>(1048576, (pages + lanes - 1) / lanes * page));
        } else {
            o.engine.max_context = lifetime;
        }
    }
    if (o.engine.max_context < lifetime) {
        throw std::invalid_argument("lane context cannot hold the requested prompt and output");
    }
    if (o.trace) o.engine.qwen4.speculation_log = output / "speculation.jsonl";
    targets::TargetStartup artifact(o.engine.artifact_path);
    if (artifact.kind() != targets::TargetKind::Qwen4_35B_A3B) {
        throw std::invalid_argument("lanes-bench requires a Qwen4-35B-A3B artifact");
    }
    product::resolve_startup_options(o.engine, o.startup, artifact.kind(),
                                     artifact.has_qwen4_dflash_companion());
    product::validate_startup_artifact(artifact, o.engine);
    auto prompts = read_prompts(o);
    std::optional<r9700_qualification::DeviceGuard> guard;
    if (std::getenv("NINFER_R9700_PCI_BUS_ID")) guard.emplace();
    Engine engine = std::move(artifact).start(o.engine);
    if (guard) guard->check("engine-before-timing", engine.options().device);
    std::vector<GenerationHandle> handles;
    handles.reserve(prompts.size());
    const auto started = Clock::now();
    for (std::size_t row = 0; row < prompts.size(); ++row) {
        RequestOptions request;
        request.execution.requested_output_tokens = o.decode;
        request.execution.sampling.p_less         = true;
        request.execution.sampling.temperature    = *o.temperature;
        request.execution.sampling.seed           = o.seed + row;
        request.execution.allow_prefix_reuse      = false;
        request.execution.cache_write             = false;
        request.stop.include_model_defaults       = false;
        request.output.raw                        = true;
        handles.push_back(
            engine.submit(engine.prepare_tokens(std::move(prompts[row]), false), request));
    }
    auto completed = std::async(std::launch::async, [handles = std::move(handles)]() mutable {
        std::vector<GenerationResult> results;
        for (auto& handle : handles) { results.push_back(handle.wait()); }
        return results;
    });
    const auto expected_prefill = std::uint64_t{o.prompt} * o.engine.max_concurrency;
    while (engine.runtime_stats().computed_prefill_tokens < expected_prefill &&
           completed.wait_for(std::chrono::microseconds(100)) != std::future_status::ready) {}
    const auto begin        = engine.runtime_stats();
    const auto decode_start = Clock::now();
    auto rows               = completed.get();
    const auto finished     = Clock::now();
    if (guard) guard->check("engine-after-timing", engine.options().device);
    const auto end             = engine.runtime_stats();
    const auto measured        = end.committed_decode_tokens - begin.committed_decode_tokens;
    const auto interval_rounds = end.decode_rounds - begin.decode_rounds;
    const auto row_rounds      = end.decode_row_rounds - begin.decode_row_rounds;
    // The initial running snapshot's counters are sampled independently. Prove full-width
    // work using the settled end counters instead: every partial round in the whole run spends
    // at least one missing-row credit, so partial rounds in this suffix cannot exceed that sum.
    const auto missing_rows = lanes * end.decode_rounds - end.decode_row_rounds;
    const auto full_rounds_min =
        interval_rounds > missing_rows ? interval_rounds - missing_rows : 0;
    const bool c_wide    = interval_rounds && full_rounds_min == interval_rounds;
    const double total   = std::chrono::duration<double>(finished - started).count();
    const double decode  = std::chrono::duration<double>(finished - decode_start).count();
    std::uint64_t rounds = 0, fallback = 0, drafted = 0, accepted = 0;
    std::array<std::uint64_t, 7> positions{};
    std::array<std::uint64_t, 8> arms{};
    std::ofstream tokens(output / "tokens.i32", std::ios::binary);
    json lane_log = json::array();
    for (auto& row : rows) {
        if (row.finish_reason != FinishReason::OutputLimit ||
            row.generated_token_ids.size() != o.decode) {
            throw std::runtime_error("lanes-bench did not reach the requested output length");
        }
        tokens.write(
            reinterpret_cast<const char*>(row.generated_token_ids.data()),
            static_cast<std::streamsize>(row.generated_token_ids.size() * sizeof(TokenId)));
        lane_log.push_back({{"ttft_s", row.timings.first_token_seconds},
                            {"total_s", row.timings.total_seconds},
                            {"output_tokens", row.generated_token_ids.size()}});
        const auto& s = row.speculative;
        rounds += s.rounds;
        fallback += s.fallback_steps;
        drafted += s.drafted_tokens;
        accepted += s.accepted_tokens;
        for (std::size_t i = 0; i < s.accepted_per_position.size(); ++i) {
            positions.at(i) += s.accepted_per_position[i];
        }
        for (std::size_t i = 0; i < s.rounds_per_draft.size(); ++i) {
            arms.at(i) += s.rounds_per_draft[i];
        }
    }
    tokens.close();
    if (!tokens) throw std::runtime_error("cannot write tokens.i32");
    const auto memory = engine.memory_summary();
    const json report{
        {"mode", "lanes-bench"},
        {"artifact", o.engine.artifact_path.string()},
        {"ngram_table", o.engine.qwen4.ngram_table.string()},
        {"input_tokens", o.stream.string()},
        {"prompt_offset", o.offset},
        {"prompt_tokens_per_lane", o.prompt},
        {"output_tokens_per_lane", o.decode},
        {"lanes", o.engine.max_concurrency},
        {"lane_context", o.engine.max_context},
        {"kv_capacity_tokens", memory.kv_capacity},
        {"resident_expert_bytes", memory.resident_expert_bytes},
        {"mapped_host_expert_bytes", memory.mapped_host_expert_bytes},
        {"prefill_chunk", o.engine.prefill_chunk},
        {"qsa_select_budget", o.engine.qwen4.qsa_select_budget.value_or(512)},
        {"expert_prefill_activation",
         o.engine.qwen4.expert_prefill_activation == ExpertPrefillActivation::A8 ? "a8" : "a16"},
        {"ngram_ram_capacity_mib", o.engine.qwen4.ngram_ram_capacity_mib.value_or(0)},
        {"kv_format", kv_cache_format_name(o.engine.kv_cache_format)},
        {"spec", product::speculative_backend_name(o.engine.speculative.backend)},
        {"adaptive_draft", o.engine.speculative.adaptive_draft},
        {"draft_tokens", o.engine.speculative.draft_tokens},
        {"sampler", o.greedy ? "greedy" : "p-less"},
        {"temperature", *o.temperature},
        {"base_seed", o.seed},
        {"decode_tokens", measured},
        {"decode_rounds", interval_rounds},
        {"sampled_decode_row_rounds", row_rounds},
        {"total_decode_rounds", end.decode_rounds},
        {"total_decode_row_rounds", end.decode_row_rounds},
        {"mean_decode_lanes", end.decode_rounds
                                  ? json(double(end.decode_row_rounds) / double(end.decode_rounds))
                                  : json(nullptr)},
        {"full_width_rounds_lower_bound", full_rounds_min},
        {"interval", !measured         ? "empty"
                     : c_wide          ? "c-wide"
                     : full_rounds_min ? "overlap-and-drain"
                                       : "pressure-or-drain"},
        {"decode_seconds", measured ? json(decode) : json(nullptr)},
        {"decode_tok_s", measured ? json(static_cast<double>(measured) / decode) : json(nullptr)},
        {"total_seconds", total},
        {"end_to_end_tok_s", static_cast<double>(o.decode) * rows.size() / total},
        {"rounds", rounds},
        {"fallback_steps", fallback},
        {"drafted", drafted},
        {"accepted", accepted},
        {"accepted_per_position", positions},
        {"rounds_per_draft", arms},
        {"requests", lane_log},
    };
    return report;
}

int lanes_bench(const Options& o) {
    if (!std::filesystem::create_directory(o.out)) {
        throw std::invalid_argument("--out must name a new directory");
    }
    json all       = json::array();
    bool qualified = true;
    for (const auto c : o.lanes) {
        const auto output = o.out / ("c" + std::to_string(c));
        std::filesystem::create_directory(output);
        auto report = measure(o, c, output);
        std::ofstream log(output / "run.json");
        if (!(log << report.dump(2) << '\n')) throw std::runtime_error("cannot write run.json");
        qualified &= report["decode_tokens"] != 0 && report["decode_rounds"] != 0 &&
                     report["full_width_rounds_lower_bound"] != 0;
        std::cerr << "C=" << c << ' ' << report["interval"].get<std::string>() << ": "
                  << report["decode_tokens"] << " tokens in " << report["decode_rounds"]
                  << " rounds, " << report["decode_tok_s"] << " tok/s (decode/drain)\n";
        all.push_back(std::move(report));
    }
    std::ofstream out(o.out / "lanes_bench.json");
    if (!(out << all.dump(2) << '\n')) throw std::runtime_error("cannot write lanes_bench.json");
    if (!qualified && !o.allow_drain) {
        throw std::runtime_error(
            "no qualifying C-wide work for at least one C; see occupancy report");
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << kUsage;
            return 0;
        }
        if (argc < 2 || std::string_view(argv[1]) != "lanes-bench") {
            throw std::invalid_argument("select the lanes-bench mode");
        }
        return lanes_bench(parse_lanes_bench(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "ninfer-qwen4-parity: " << e.what() << '\n' << kUsage;
        return 1;
    }
}
