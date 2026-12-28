#include "artifact/reader.h"
#include "ninfer/engine.h"
#include "product/prompt_input/prompt_input.h"
#include "product/speculative_options.h"
#include "product/startup_options.h"
#include "targets/startup.h"
#include "ops/r9700/linear/r9700_q4_activation_profile.h"
#include "ops/r9700/linear/r9700_w8_activation_profile.h"
#include "ops/r9700/kv/r9700_attention_profile.h"
#include <ninfer/targets/qwen3/frontend_resources.h>
#include "targets/qwen3/impl/runtime/r9700_cache_profile.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

ninfer::ScoreSchedule parse_schedule(std::string_view text) {
    if (text == "prefill") { return ninfer::ScoreSchedule::Prefill; }
    if (text == "decode") { return ninfer::ScoreSchedule::Decode; }
    throw std::invalid_argument("--schedule must be prefill or decode");
}

std::optional<std::uint32_t> parse_skip(std::string_view text) {
    if (text == "half") { return std::nullopt; }
    const unsigned long value = std::stoul(std::string(text));
    if (value > 2147483647ul) { throw std::invalid_argument("--skip is out of range"); }
    return static_cast<std::uint32_t>(value);
}

std::vector<ninfer::TokenId> load_ids(const std::string& path, std::uint32_t limit) {
    std::ifstream input(path);
    if (!input) { throw std::runtime_error("failed to open corpus ids: " + path); }
    std::vector<ninfer::TokenId> ids;
    std::string word;
    while (input >> word) {
        char* end                 = nullptr;
        const unsigned long value = std::strtoul(word.c_str(), &end, 10);
        if (end == word.c_str() || *end != '\0' || value > 2147483647ul) {
            throw std::invalid_argument("invalid corpus token id: " + word);
        }
        ids.push_back(static_cast<ninfer::TokenId>(value));
        if (limit > 0 && ids.size() >= limit) { break; }
    }
    if (ids.size() < 2) {
        throw std::invalid_argument("corpus must contain at least two token ids");
    }
    return ids;
}

std::string json_escape(std::string_view text) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') {
            out << '\\' << static_cast<char>(c);
        } else if (c < 0x20) {
            out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c)
                << std::dec;
        } else {
            out << static_cast<char>(c);
        }
    }
    out << '"';
    return out.str();
}

template <typename T>
void write_sidecar(const std::string& json_path, std::string_view suffix,
                   const std::vector<T>& values) {
    if (json_path.empty() || json_path == "-") { return; }
    const auto dot = json_path.rfind('.');
    const std::string path =
        (dot == std::string::npos ? json_path : json_path.substr(0, dot)) + std::string(suffix);
    std::ofstream output(path, std::ios::binary);
    if (!output) { throw std::runtime_error("failed to write score sidecar: " + path); }
    output.write(reinterpret_cast<const char*>(values.data()),
                 static_cast<std::streamsize>(values.size() * sizeof(T)));
    if (!output) { throw std::runtime_error("failed to write score sidecar: " + path); }
}

void write_cell_json(const std::string& path, const std::string& scheme, const std::string& weights,
                     const ninfer::LoadSummary& load, const ninfer::EngineOptions& options,
                     const ninfer::ScoreResult& score) {
    std::ostringstream body;
    body << std::setprecision(17);
    body << "{\n"
         << "  \"scheme\": " << json_escape(scheme) << ",\n"
         << "  \"weights\": " << json_escape(weights) << ",\n"
         << "  \"model_id\": " << json_escape(load.model_id) << ",\n"
         << "  \"weights_id\": " << json_escape(load.weights_id) << ",\n"
         << "  \"kv_format\": \"" << ninfer::kv_cache_format_name(options.kv_cache_format)
         << "\",\n";
    if (load.target == "qwen4_35b_a3b") {
        body << "  \"qsa_select_budget\": " << options.qwen4.qsa_select_budget.value_or(512)
             << ",\n  \"expert_prefill_activation\": \""
             << (options.qwen4.expert_prefill_activation == ninfer::ExpertPrefillActivation::A8
                     ? "a8"
                     : "a16")
             << "\",\n  \"dense_prefill_activation\": \""
             << (options.qwen4.dense_prefill_activation == ninfer::ExpertPrefillActivation::A8
                     ? "a8"
                     : "a16")
             << "\",\n  \"prefill_block_score\": \""
             << (options.qwen4.prefill_block_score == ninfer::BlockScorePrecision::BF16 ? "bf16"
                                                                                        : "fp32")
             << "\",\n  \"gdn_state\": \""
             << (options.qwen4.gdn_state == ninfer::GdnStateFormat::BF16 ? "bf16" : "fp32")
             << "\",\n  \"ngram_table\": " << json_escape(options.qwen4.ngram_table.string())
             << ",\n  \"ngram_ram_capacity_mib\": "
             << options.qwen4.ngram_ram_capacity_mib.value_or(0) << ",\n  \"adaptive_draft\": "
             << (options.speculative.adaptive_draft ? "true" : "false") << ",\n";
    } else {
        body << "  \"kv_value_group\": " << ninfer::targets::qwen3::detail::kR9700TextKVValueGroup
             << ",\n"
             << "  \"kv_plane_layouts\": {\"key\": \""
             << ninfer::targets::qwen3::detail::kR9700TextKVKeyPlaneLayoutName
             << "\", \"value\": \""
             << ninfer::targets::qwen3::detail::kR9700TextKVValuePlaneLayoutName
             << "\", \"value_scale\": \""
             << ninfer::targets::qwen3::detail::kR9700TextKVValueScalePlaneLayoutName << "\"},\n"
             << "  \"q4_activation_bits\": " << ninfer::ops::r9700::linear::kQ4ActivationBits
             << ",\n"
             << "  \"q4_activation_profile\": \""
             << ninfer::ops::r9700::linear::kQ4ActivationProfile << "\",\n"
             << "  \"q4_prefill_gate_up_a4\": "
             << (ninfer::ops::r9700::linear::kQ4PrefillGateUpA4 ? "true" : "false") << ",\n"
             << "  \"q4_prefill_cta_profile\": \""
             << ninfer::ops::r9700::linear::kQ4PrefillCtaProfile << "\",\n"
             << "  \"w8_activation_bits\": " << ninfer::ops::r9700::linear::kW8ActivationBits
             << ",\n"
             << "  \"split512_enabled\": "
             << (ninfer::ops::r9700::kv::kFp8QkWmmaDecode ? "true" : "false") << ",\n"
             << "  \"decode_attention_profile\": \"packed-t1to6-split512-t4tree-v1\",\n"
             << "  \"packed_decode_min_context\": "
             << ninfer::ops::r9700::kv::kPackedDecodeMinimumContext << ",\n"
             << "  \"split512_min_context\": " << ninfer::ops::r9700::kv::kSplit512MinimumContext
             << ",\n"
#if defined(NINFER_R9700_XATTENTION_QUALIFICATION)
             << "  \"xattention_qualification\": true,\n"
             << "  \"xattention_profile\": \"b128-s" << NINFER_R9700_XATTENTION_STRIDE << "-tau"
             << NINFER_R9700_XATTENTION_TAU_PERMILLE << "\",\n"
             << "  \"xattention_find_block\": 128,\n"
             << "  \"xattention_stride\": " << NINFER_R9700_XATTENTION_STRIDE << ",\n"
             << "  \"xattention_tau_permille\": " << NINFER_R9700_XATTENTION_TAU_PERMILLE << ",\n"
#else
             << "  \"xattention_qualification\": false,\n"
#endif
            ;
    }
    body << "  \"schedule\": " << json_escape(ninfer::score_schedule_name(score.schedule)) << ",\n"
         << "  \"spec\": "
         << json_escape(ninfer::product::speculative_backend_name(options.speculative.backend))
         << ",\n"
         << "  \"draft_tokens\": " << options.speculative.draft_tokens << ",\n"
         << "  \"device_graph\": " << (options.use_device_graph ? "true" : "false") << ",\n"
         << "  \"prefill_chunk\": " << options.prefill_chunk << ",\n"
         << "  \"skip_tokens\": " << score.skip_tokens << ",\n"
         << "  \"prompt_tokens\": " << score.prompt_tokens << ",\n"
         << "  \"tokens_scored\": " << score.tokens_scored << ",\n"
         << "  \"argmax_tokens\": " << score.argmax_token_ids.size() << ",\n"
         << "  \"non_finite\": " << score.non_finite << ",\n"
         << "  \"terrible_tokens\": " << score.terrible_tokens << ",\n"
         << "  \"terrible_nll\": " << ninfer::kScoreTerribleNll << ",\n"
         << "  \"sum_nll\": " << score.sum_nll << ",\n"
         << "  \"mean_nll\": " << score.mean_nll << ",\n"
         << "  \"max_nll\": " << score.max_nll << ",\n"
         << "  \"ppl\": " << score.perplexity << ",\n"
         << "  \"score_seconds\": " << score.score_seconds << "\n"
         << "}\n";
    if (path.empty() || path == "-") {
        std::cout << body.str();
        return;
    }
    std::ofstream output(path);
    if (!output) { throw std::runtime_error("failed to write cell json: " + path); }
    output << body.str();
    write_sidecar(path, ".nllf32", score.token_nlls);
    write_sidecar(path, ".argmaxi32", score.argmax_token_ids);
}

std::string load_resource(const ninfer::artifact::Reader& reader, std::string_view name) {
    const ninfer::artifact::PayloadSpan span = reader.payload(name);
    return std::string(reinterpret_cast<const char*>(span.data.data()), span.data.size());
}

std::string read_text_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("failed to open text file: " + path); }
    std::ostringstream body;
    body << input.rdbuf();
    return body.str();
}

void encode_text_file(const ninfer::artifact::Reader& reader, const std::string& text_path,
                      const std::string& out_ids, std::uint32_t limit) {
    using namespace ninfer::targets::qwen3;
    const auto frontend = make_frontend(
        {
            .tokenizer_json           = load_resource(reader, "frontend/tokenizer.json"),
            .tokenizer_config_json    = load_resource(reader, "frontend/tokenizer_config.json"),
            .chat_template_jinja      = load_resource(reader, "frontend/chat_template.jinja"),
            .generation_config_json   = load_resource(reader, "frontend/generation_config.json"),
            .preprocessor_config_json = load_resource(reader, "frontend/preprocessor_config.json"),
            .video_preprocessor_config_json =
                load_resource(reader, "frontend/video_preprocessor_config.json"),
        },
        false);
    const auto encoded = frontend.encode_text(read_text_file(text_path));
    const std::size_t count =
        limit == 0 ? encoded.size() : std::min(encoded.size(), static_cast<std::size_t>(limit));
    if (count < 2) { throw std::invalid_argument("encoded text produced fewer than two tokens"); }
    std::ofstream output(out_ids);
    if (!output) { throw std::runtime_error("failed to write ids: " + out_ids); }
    for (std::size_t i = 0; i < count; ++i) {
        if (i != 0) { output << ' '; }
        output << encoded[i];
    }
    output << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string weights;
        std::string ids_path;
        std::string messages_path;
        std::string text_path;
        std::string scheme = "r9700";
        std::string out_json;
        ninfer::ScoreOptions score_options;
        ninfer::EngineOptions options;
        options.max_context = 4096;
        ninfer::product::StartupFlags startup;
        std::uint32_t tokens    = 0;
        bool help               = false;
        bool encode             = false;
        bool enable_thinking    = false;
        bool score_last_message = false;
        bool skip_set           = false;
        std::string_view scoring_only;

        struct NumericOption {
            std::uint32_t& dest;
            std::string_view flag, value;
        };

        std::vector<NumericOption> numerics;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            auto value = [&](const char* flag) -> const char* {
                if (i + 1 >= argc) {
                    throw std::invalid_argument(std::string(flag) + " requires a value");
                }
                return argv[++i];
            };
            auto number = [&](std::uint32_t& dest) {
                numerics.push_back({dest, arg, value(arg.data())});
            };
            if (arg != "--weights" && arg != "--ids" && arg != "--encode" && arg != "--text" &&
                arg != "--tokens" && arg != "--help" && arg != "-h") {
                scoring_only = arg;
            }
            if (arg == "-h" || arg == "--help") {
                help = true;
            } else if (arg == "--weights") {
                weights = value("--weights");
            } else if (arg == "--ids") {
                ids_path = value("--ids");
            } else if (arg == "--messages") {
                messages_path = value("--messages");
            } else if (arg == "--encode") {
                encode = true;
            } else if (arg == "--text") {
                text_path = value("--text");
            } else if (arg == "--scheme") {
                scheme = value("--scheme");
            } else if (arg == "--schedule") {
                score_options.schedule = parse_schedule(value("--schedule"));
            } else if (arg == "--skip") {
                score_options.skip_tokens = parse_skip(value("--skip"));
                skip_set                  = true;
            } else if (arg == "--spec") {
                ninfer::product::parse_startup_spec(options.speculative, startup, value("--spec"));
            } else if (arg == "--draft-tokens") {
                startup.draft_tokens_explicit = true;
                number(options.speculative.draft_tokens);
            } else if (arg == "--adaptive-draft" || arg == "--no-adaptive-draft") {
                startup.adaptive_draft_explicit    = true;
                options.speculative.adaptive_draft = arg == "--adaptive-draft";
            } else if (arg == "--dflash-verify-width") {
                startup.verify_width_explicit = true;
                number(options.speculative.dflash_verify_width);
            } else if (arg == "--device-graph" || arg == "--no-device-graph") {
                options.use_device_graph = arg == "--device-graph";
            } else if (arg == "--tokens") {
                number(tokens);
            } else if (arg == "--kv-cache") {
                const std::string selected = value("--kv-cache");
                if (selected == "nvfp4") {
                    options.kv_cache_format = ninfer::KvCacheFormat::Nvfp4;
                } else if (selected == "tq-k4-v3") {
                    options.kv_cache_format = ninfer::KvCacheFormat::TqK4V3;
                } else if (selected == "fp8-int4") {
                    options.kv_cache_format = ninfer::KvCacheFormat::Fp8KInt4V;
                } else {
                    throw std::invalid_argument("--kv-cache must be fp8-int4, nvfp4 or tq-k4-v3");
                }
            } else if (arg == "--max-context") {
                number(options.max_context);
            } else if (arg == "--prefill-chunk") {
                number(options.prefill_chunk);
            } else if (arg == "--device") {
                options.device = std::stoi(value("--device"));
            } else if (arg == "--out-json") {
                out_json = value("--out-json");
            } else if (arg == "--vision") {
                options.enable_vision = true;
            } else if (arg == "--thinking") {
                enable_thinking = true;
            } else if (arg == "--no-thinking") {
                enable_thinking = false;
            } else if (arg == "--score-last-message") {
                score_last_message = true;
            } else if (!ninfer::product::parse_qwen4_startup_flag(options.qwen4, arg, i, argc,
                                                                  argv)) {
                throw std::invalid_argument("unknown argument: " + std::string(arg));
            }
        }
        if (help) {
            std::cout
                << "Usage: ninfer-ppl --weights <artifact.ninfer> --ids <corpus.ids> [options]\n"
                << "       ninfer-ppl --weights <artifact.ninfer> --messages <messages.json> "
                   "[--vision] [options]\n"
                << "       ninfer-ppl --encode --weights <artifact.ninfer> --text <file> --ids "
                   "<out.ids>\n"
                << "  --scheme <name>             cell name (default: r9700)\n"
                << "  --schedule <prefill|decode> default prefill (causal Text attention)\n"
                << "  --skip <half|n>             warmup tokens not scored (default: half)\n"
                << "  --spec <none|mtp|dflash>    select a speculative backend (decode score: "
                   "mtp;\n"
                << "                              DFlash is prefill-only teacher-force)\n"
                << "  --draft-tokens <n>          required with --spec mtp|dflash\n"
                << "  --dflash-verify-width <n>   optional DFlash chain width K+1\n"
                << "  --device-graph / --no-device-graph  default: graphs on (production decode)\n"
                << "  --tokens <n>                score/encode the first n ids (default: all)\n"
                << "  --kv-cache <fp8-int4|nvfp4|tq-k4-v3> growing KV codec (default: nvfp4)\n"
                << "  --max-context <n>           message-input context ceiling (default: 4096)\n"
                << "  --prefill-chunk <n>         default " << ninfer::kDefaultPrefillChunk << "\n"
                << "  --device <id>\n"
                << "  --vision                    enable image/video parts in --messages\n"
                << "  --thinking / --no-thinking message template mode (default: no-thinking)\n"
                << "  --score-last-message        score only the final assistant message\n"
                << "  --out-json <path|->\n"
                << "Qwen4 scores with --schedule prefill only; --encode does not need a row "
                   "table.\n"
                << "  --ngram-table FILE          required for Qwen4 scoring\n"
                << "  --ngram-ram-capacity off|MiB  optional Qwen4 table subset\n"
                << "  --qsa-select-budget 512|1024|2048 (Qwen4 default: 512)\n"
                << "  --expert-prefill-activation a16|a8 (Qwen4 default: a16)\n"
                << "  --dense-prefill-activation a16|a8 (Qwen4 default: a16)\n"
                << "  --prefill-block-score fp32|bf16 (Qwen4 default: fp32)\n"
                << "  --spec auto                 Qwen4 default: adaptive K7 if bundled, else "
                   "none\n"
                << "  --adaptive-draft / --no-adaptive-draft  override Qwen4 DFlash picker\n";
            return 0;
        }
        if (weights.empty()) { throw std::invalid_argument("--weights is required"); }
        ninfer::targets::TargetStartup artifact(weights);
        const bool qwen4 = artifact.kind() == ninfer::targets::TargetKind::Qwen4_35B_A3B;
        for (const auto& [dest, flag, value] : numerics) {
            dest = qwen4 ? ninfer::product::parse_startup_u32(value, flag)
                         : static_cast<std::uint32_t>(std::stoul(std::string(value)));
        }
        if (encode) {
            if (text_path.empty() || ids_path.empty()) {
                throw std::invalid_argument("--encode requires --text and --ids");
            }
            if (!scoring_only.empty()) {
                throw std::invalid_argument(std::string(scoring_only) +
                                            " does not apply to --encode");
            }
            encode_text_file(artifact.reader(), text_path, ids_path, tokens);
            return 0;
        }
        if (!text_path.empty()) { throw std::invalid_argument("--text requires --encode"); }
        if (startup.adaptive_draft_explicit && !qwen4) {
            throw std::invalid_argument(
                "ninfer-ppl --adaptive-draft/--no-adaptive-draft apply only to Qwen4");
        }
        if (ids_path.empty() == messages_path.empty()) {
            throw std::invalid_argument("exactly one of --ids or --messages is required");
        }
        if (!messages_path.empty() && tokens != 0) {
            throw std::invalid_argument("--tokens applies only to --ids input");
        }
        if (score_last_message && messages_path.empty()) {
            throw std::invalid_argument("--score-last-message requires --messages");
        }
        if (score_last_message && skip_set) {
            throw std::invalid_argument("--score-last-message and --skip are mutually exclusive");
        }

        std::vector<ninfer::TokenId> ids;
        if (!ids_path.empty()) { ids = load_ids(ids_path, tokens); }
        options.artifact_path = weights;
        if (!ids.empty()) { options.max_context = static_cast<std::uint32_t>(ids.size()); }
        options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(options.max_context);
        ninfer::product::resolve_startup_options(options, startup, artifact.kind(),
                                                 artifact.has_qwen4_dflash_companion(),
                                                 ninfer::product::StartupUse::Scoring);
        if (score_options.schedule == ninfer::ScoreSchedule::Decode &&
            (artifact.kind() == ninfer::targets::TargetKind::Qwen4_35B_A3B ||
             options.speculative.backend == ninfer::SpeculativeBackend::DFlash)) {
            throw std::invalid_argument(
                "ninfer-ppl does not teacher-force Qwen4 or DFlash decode; use --schedule prefill");
        }
        ninfer::product::validate_startup_artifact(artifact, options);
        auto engine = std::move(artifact).start(std::move(options));
        ninfer::PreparedPrompt prompt;
        if (messages_path.empty()) {
            prompt = engine.prepare_tokens(std::move(ids), false);
        } else {
            ninfer::PromptInput input = ninfer::product::prompt_from_messages(
                messages_path, enable_thinking, engine.options().enable_vision);
            if (score_last_message) {
                if (input.messages.size() < 2 ||
                    input.messages.back().role != ninfer::ChatRole::Assistant) {
                    throw std::invalid_argument(
                        "--score-last-message requires a final assistant message with history");
                }
                input.options.add_generation_prompt = false;
            }
            prompt = engine.prepare(std::move(input));
            if (score_last_message) {
                const auto boundary = prompt.summary().final_assistant_token_begin;
                if (!boundary || *boundary == 0 || *boundary >= prompt.summary().prompt_tokens) {
                    throw std::logic_error("prepared assistant scoring boundary is invalid");
                }
                // Target i+1 is scored by teacher-forced input i.
                score_options.skip_tokens = *boundary - 1;
            }
        }
        const ninfer::ScoreResult score = engine.score(std::move(prompt), score_options);
        write_cell_json(out_json, scheme, weights, engine.load_summary(), engine.options(), score);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ninfer-ppl: " << error.what() << '\n';
        return 1;
    }
}
