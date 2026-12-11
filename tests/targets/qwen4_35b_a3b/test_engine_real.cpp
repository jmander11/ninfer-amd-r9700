#include "ninfer/engine.h"
#include "ninfer/ops/qsa.h"
#include "targets/qwen4/impl/config.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <ranges>
#include <stdexcept>
#include <utility>

namespace {
std::atomic<bool> inject_qsa_failure{false};
std::atomic<bool> inject_sampler_failure{false};
std::atomic<std::size_t> scripted_position{0};
std::vector<ninfer::TokenId> scripted_samples;
// Sampler readback ABI: IDs and status first, then selected and alternative logprobs.
constexpr auto kLanes = ninfer::targets::qwen4::kMaxLanes;
constexpr auto kSamplerBytes = kLanes * (sizeof(ninfer::TokenId) + sizeof(std::uint32_t) +
    sizeof(float) + ninfer::kMaximumTopLogprobs * (sizeof(ninfer::TokenId) + sizeof(float)));
bool poison_sampler = false;
}

extern "C" hipError_t __real_hipMemcpyAsync(void*, const void*, std::size_t, hipMemcpyKind, hipStream_t);
extern "C" hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, std::size_t size,
                                           hipMemcpyKind kind, hipStream_t stream) {
    using Result = ninfer::ops::QsaAppendResult;
    // After a four-row graph has run, simulate a failed status only for its second row.
    if (kind == hipMemcpyDeviceToHost && size == 4 * sizeof(Result)) {
        if (inject_qsa_failure.exchange(false)) {
            auto* status = const_cast<std::byte*>(static_cast<const std::byte*>(src)) +
                           sizeof(Result) + offsetof(Result, status);
            const auto error = hipMemsetAsync(status, 1, sizeof(Result::status), stream);
            if (error != hipSuccess) return error;
        }
        poison_sampler = inject_sampler_failure.exchange(false);
    } else if (kind == hipMemcpyDeviceToHost && size == kSamplerBytes) {
        auto* base = const_cast<std::byte*>(static_cast<const std::byte*>(src));
        if (std::exchange(poison_sampler, false)) {
            auto* status = base + (kLanes + 1) * sizeof(ninfer::TokenId);
            const auto error = hipMemsetD32Async(status, 1, 1, stream);
            if (error != hipSuccess) return error;
        }
        if (!scripted_samples.empty()) {
            const auto i = scripted_position.fetch_add(1);
            if (i >= scripted_samples.size()) return hipErrorInvalidValue;
            const auto error = hipMemsetD32Async(base, scripted_samples[i], 1, stream);
            if (error != hipSuccess) return error;
        }
    }
    return __real_hipMemcpyAsync(dst, src, size, kind, stream);
}

namespace {
using namespace ninfer;

void check(bool condition, const char* error) {
    if (!condition) throw std::runtime_error(error);
}

PromptInput chat(const char* text, bool thinking = false) {
    PromptInput input;
    input.options.enable_thinking = thinking;
    input.messages.push_back({.parts = {{.text = text}}});
    return input;
}

RequestOptions request(std::uint32_t n, bool greedy = true) {
    RequestOptions out;
    out.execution.requested_output_tokens = n;
    out.execution.sampling.p_less = false;
    if (greedy) out.execution.sampling.temperature = 0.0F;
    return out;
}

template <class T>
std::vector<T> read_panel(const std::filesystem::path& path) {
    const auto bytes = std::filesystem::file_size(path);
    check(bytes > 0 && bytes % sizeof(T) == 0, "bad panel size");
    std::vector<T> out(bytes / sizeof(T));
    std::ifstream stream(path, std::ios::binary);
    check(static_cast<bool>(stream.read(reinterpret_cast<char*>(out.data()), bytes)), "bad panel read");
    return out;
}

std::vector<TokenId> read_s8_top1(const std::filesystem::path& path, std::size_t positions) {
    std::ifstream stream(path, std::ios::binary);
    std::array<unsigned char, 10> prefix{};
    stream.read(reinterpret_cast<char*>(prefix.data()), prefix.size());
    constexpr std::array<unsigned char, 8> magic{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    check(stream && std::ranges::equal(magic, std::span(prefix).first(8)), "expected S8a NPY v1 panel");
    std::string header(prefix[8] + 256 * prefix[9], '\0');
    stream.read(header.data(), header.size());
    check(stream && header.find("'<i4'") != std::string::npos &&
          header.find("'fortran_order': False") != std::string::npos &&
          header.find("(" + std::to_string(positions) + ", 64)") != std::string::npos,
          "bad S8a top-k panel header");
    std::vector<TokenId> top1;
    std::array<TokenId, 64> ids{};
    for (std::size_t i = 0; i < positions; ++i) {
        check(static_cast<bool>(stream.read(reinterpret_cast<char*>(ids.data()), sizeof(ids))),
              "truncated S8a top-k panel");
        top1.push_back(ids.front());
    }
    return top1;
}

struct CancelAfterDelta : OutputSink {
    void publish(OutputDelta delta) override { if (!delta.text.empty()) ++deltas; }
    int deltas = 0;
};

void smoke(Engine& engine, const std::filesystem::path& s8) {
    const auto defaults = engine.sampling_defaults();
    check(defaults.thinking.temperature == 1.0F && defaults.thinking.top_p == 0.95F &&
          defaults.thinking.presence_penalty == 0.0F && defaults.non_thinking.temperature == 0.7F &&
          defaults.non_thinking.top_k == 20 && defaults.non_thinking.top_p == 0.8F &&
          defaults.non_thinking.presence_penalty == 1.5F, "wrong checkpoint presets");
    auto greedy = request(8);
    greedy.output.top_logprobs = 5;
    const auto result = engine.generate(engine.prepare(chat("What is the capital of France? Answer in one word.")), greedy);
    check(result.content == "Paris" && result.finish_reason == FinishReason::StopToken,
          "wrong greedy answer or stop");
    check(result.content_logprobs.size() == 1 && result.content_logprobs.front().top_count == 5 &&
          result.content_logprobs.front().token == result.generated_token_ids.front() &&
          result.content_logprobs.front().top[0].token == result.content_logprobs.front().token &&
          std::isfinite(result.content_logprobs.front().logprob), "missing or misaligned logprobs");

    auto sampled = request(8, false);
    sampled.execution.sampling.seed = 832;
    auto draw = engine.submit(engine.prepare(chat("Name a color.")), sampled, OutputDelivery::TerminalOnly);
    check(draw.resolved_sampling().temperature == 0.7F && draw.resolved_sampling().presence_penalty == 1.5F,
          "non-thinking preset not applied");
    const auto first = draw.wait();
    const auto again = engine.generate(engine.prepare(chat("Name a color.")), sampled);
    check(!first.generated_token_ids.empty() && first.generated_token_ids == again.generated_token_ids,
          "seeded sampling is not repeatable across cold lanes");

    auto p_less = request(8, false);
    p_less.execution.sampling.p_less = true;
    auto typical = engine.submit(engine.prepare(chat("What is 2 + 3?", true)), p_less,
                                 OutputDelivery::TerminalOnly);
    check(typical.resolved_sampling().temperature == 1.5F && typical.resolved_sampling().p_less &&
          !typical.wait().generated_token_ids.empty(), "p-less sampling failed");

    auto constrained = chat("Reply with red or blue.");
    constrained.options.output_constraint = OutputConstraint{.kind = OutputConstraintKind::Choice,
                                                               .choices = {"red", "blue"}};
    const auto choice = engine.generate(engine.prepare(std::move(constrained)), request(8));
    check((choice.content == "red" || choice.content == "blue") && choice.constraint.mask_calls > 0,
          "compiled output mask did not constrain generation");

    auto prefix = read_panel<TokenId>(s8 / "input/prose.i32");
    prefix.resize(32);
    auto raw = request(6);
    raw.output.raw = true;
    raw.stop.include_model_defaults = false;
    const auto raw_result = engine.generate(engine.prepare_tokens(std::move(prefix)), raw);
    check(raw_result.generated_token_ids.size() == 6 && raw_result.finish_reason == FinishReason::OutputLimit,
          "raw prompt did not reach its exact budget");

    std::vector<PreparedPrompt> panels;
    for (const auto* name : {"prose", "code", "chat"}) {
        panels.push_back(engine.prepare_tokens(read_panel<TokenId>(s8 / "input" / (std::string(name) + ".i32"))));
    }
    const auto scores = engine.score_many(std::move(panels),
                                          {{.skip_tokens = 0}, {.skip_tokens = 0}, {.skip_tokens = 17}});
    std::size_t i = 0;
    for (const auto* name : {"prose", "code", "chat"}) {
        const auto nll = read_panel<float>(s8 / name / "one/nll.f32");
        const auto top1 = read_s8_top1(s8 / name / "one/topk_ids.npy", nll.size() + 1);
        const auto skip = i == 2 ? 17U : 0U;
        const auto& score = scores[i++];
        check(score.skip_tokens == skip && score.token_nlls.size() == nll.size() - skip &&
              score.non_finite == 0, "teacher-forced panel extent differs from S8a");
        check(std::ranges::equal(score.argmax_token_ids, std::span(top1).subspan(skip, nll.size() - skip)),
              "teacher-forced argmax IDs differ from the corresponding S8a positions");
        float max_abs = 0;
        for (std::size_t p = skip; p < nll.size(); ++p)
            max_abs = std::max(max_abs, std::abs(score.token_nlls[p - skip] - nll[p]));
        std::cout << name << " skip=" << skip << " scored=" << score.token_nlls.size()
                  << " mean_nll=" << score.mean_nll << " max_abs_from_s8a=" << max_abs << '\n';
        check(max_abs < 2e-5F, "teacher-forced NLL differs from S8a");
    }

    std::array<GenerationHandle, 4> handles;
    constexpr const char* prompts[]{"List 30 blue things.", "List 30 red things.",
                                    "List 30 green things.", "List 30 yellow things."};
    auto tracked = request(24);
    tracked.output.raw = true;
    tracked.output.top_logprobs = 5;
    const auto reference_start = engine.runtime_stats();
    for (std::size_t row = 0; row < handles.size(); ++row) {
        auto opts = row == 2 ? tracked : request(2);
        opts.execution.requested_output_tokens = 2;
        handles[row] = engine.submit(engine.prepare(chat(prompts[row])), opts);
    }
    GenerationResult compact_reference;
    for (std::size_t row = 0; row < handles.size(); ++row) {
        auto reference_row = handles[row].wait();
        if (row == 2) compact_reference = std::move(reference_row);
    }
    const auto before = engine.runtime_stats();
    check(before.decode_rounds - reference_start.decode_rounds == 1 &&
          before.decode_row_rounds - reference_start.decode_row_rounds == 4 &&
          compact_reference.content_logprobs.size() == 2, "missing matched C4 decode reference");
    inject_qsa_failure = true;
    for (std::size_t row = 0; row < handles.size(); ++row) {
        auto opts = row == 2 ? tracked : request(row == 3 ? 128 : 24);
        handles[row] = engine.submit(engine.prepare(chat(prompts[row])), opts,
                                     row == 3 ? OutputDelivery::Streaming : OutputDelivery::TerminalOnly);
    }
    CancelAfterDelta sink;
    const auto cancelled = handles.back().wait(&sink, CancellationView([&] { return sink.deltas >= 3; }));
    check(cancelled.finish_reason == FinishReason::Cancelled && !cancelled.generated_token_ids.empty() &&
          cancelled.generated_token_ids.size() < 128, "active cancellation failed");
    check(!inject_qsa_failure, "test did not execute a four-row decode");
    bool row_failed = false;
    try { (void)handles[1].wait(); }
    catch (const RequestError& e) { row_failed = std::string_view(e.what()).find("QSA append failed") != std::string_view::npos; }
    check(row_failed, "QSA failure did not retire exactly the failed row");
    for (const std::size_t row : {0, 2}) {
        const auto concurrent = handles[row].wait();
        const auto solo = engine.generate(engine.prepare(chat(prompts[row])), row == 2 ? tracked : request(24));
        // Batch-specific BF16 math can change a near-tied draw later in these sequences.
        const auto ids = std::span(concurrent.generated_token_ids);
        const auto reference = std::span(solo.generated_token_ids);
        check(ids.size() == 24 && reference.size() >= 8 && std::ranges::equal(ids.first(8), reference.first(8)),
              "cancellation/row failure changed another row's stable prefix or budget");
        if (row == 2) {
            check(concurrent.content_logprobs.size() == ids.size() && solo.content_logprobs.size() >= 8,
                  "missing logprobs from the surviving row");
            for (std::size_t p = 1; p < 8; ++p) { // decode, not the prefill sample
                const auto& compact = concurrent.content_logprobs[p];
                const auto& single = solo.content_logprobs[p];
                check(compact.token == ids[p] && compact.token == single.token &&
                      compact.top_count == 5 && single.top_count == 5 && compact.top[0].token == compact.token &&
                      std::abs(compact.logprob - single.logprob) < 0.3F,
                      "decode logprobs after row failure do not match the surviving lane");
            }
            // Compare all ranks on the fault-injected round to the same C4 arithmetic route.
            const auto& actual = concurrent.content_logprobs[1];
            const auto& expected = compact_reference.content_logprobs[1];
            check(actual.token == expected.token && actual.top_count == expected.top_count &&
                  std::abs(actual.logprob - expected.logprob) < 2e-5F, "C4 fault changed peer logprob");
            for (std::size_t rank = 0; rank < expected.top_count; ++rank) {
                check(actual.top[rank].token == expected.top[rank].token &&
                      std::abs(actual.top[rank].logprob - expected.top[rank].logprob) < 2e-5F,
                      "C4 fault changed peer ranked logprobs");
            }
        }
    }
    const auto after = engine.runtime_stats();
    check(after.decode_row_rounds - before.decode_row_rounds > after.decode_rounds - before.decode_rounds &&
          after.gpu_kv_main_entitled_pages == 0 && after.gpu_kv_main_mapped_pages == 0 &&
          engine.available(), "compact decode or settled lane release missing");
    std::cout << "greedy/sampled/p-less/structured/raw/logprobs and C4 row failure/cancellation passed; cancelled after "
              << cancelled.generated_token_ids.size() << " tokens\n";
}
void fatal_sampler_failure(Engine& engine) {
    const auto committed_before = engine.runtime_stats().committed_decode_tokens;
    std::array<GenerationHandle, 4> handles;
    std::array<PreparedPrompt, 4> prompts;
    for (auto& prompt : prompts) prompt = engine.prepare(chat("List 30 green things."));
    inject_sampler_failure = true;
    for (std::size_t row = 0; row < handles.size(); ++row) {
        handles[row] = engine.submit(std::move(prompts[row]), request(16));
    }
    for (auto& handle : handles) {
        bool failed = false;
        try { (void)handle.wait(); }
        catch (const std::runtime_error& e) {
            failed = std::string_view(e.what()).find("sampler produced invalid logits or token") != std::string_view::npos;
        }
        check(failed, "sampler integrity error did not fail every request");
    }
    check(!inject_sampler_failure && !engine.available() &&
          engine.runtime_stats().committed_decode_tokens == committed_before,
          "sampler failure published a round or left the Engine available");
    std::cout << "sampler integrity failure is Engine-fatal before decode publication\n";
}

void retry_twice(Engine& engine) {
    auto input = chat("Find the current status.", true);
    input.options.tool_jsons = {R"({"type":"function","function":{"name":"status","parameters":{"type":"object","properties":{}}}})"};
    const auto word_prompt = engine.prepare(chat(" hello"));
    const auto word = std::ranges::find_if(word_prompt.token_ids(), [&](TokenId id) {
        return engine.token_bytes(id) == " hello";
    });
    check(word != word_prompt.token_ids().end(), "missing fixture reasoning word");
    constexpr int reasoning_tokens = 144; // enough funded output to pay for each splice
    std::string reasoning;
    for (int i = 0; i < reasoning_tokens; ++i) reasoning += " hello";
    for (const auto* id : {"first", "second"}) {
        input.messages.push_back({.role = ChatRole::Assistant, .reasoning_content = reasoning,
                                  .tool_calls = {{.id = id, .name = "status", .arguments_json = "{}"}}});
        input.messages.push_back({.role = ChatRole::Tool, .parts = {{.text = "unchanged"}}, .tool_call_id = id});
    }
    auto prepared = engine.prepare(input);
    const auto ids = prepared.token_ids();
    const auto close = std::ranges::find(ids | std::views::reverse, 248059).base();
    check(close != ids.begin(), "missing tool close fixture");
    const auto open = std::ranges::find(std::ranges::subrange(ids.begin(), close) | std::views::reverse, 248058).base();
    check(open != ids.begin(), "missing tool open fixture");
    std::vector<TokenId> attempt(reasoning_tokens, *word);
    attempt.push_back(248069); // </think>
    attempt.insert(attempt.end(), open - 1, close);
    attempt.push_back(248046); // <|im_end|>, model stop allows recovery
    scripted_samples = attempt;
    scripted_samples.insert(scripted_samples.end(), attempt.begin(), attempt.end());
    scripted_samples.push_back(248069);
    scripted_samples.push_back(*word);
    scripted_samples.push_back(248046);
    auto opts = request(static_cast<std::uint32_t>(scripted_samples.size() + 64));
    const auto result = engine.generate(std::move(prepared), opts);
    const auto expected_samples = scripted_samples.size();
    scripted_samples.clear();
    check(scripted_position == expected_samples && result.finish_reason == FinishReason::StopToken &&
          result.recovery.attempts == 2 && result.recovery.prefill_samples == 2 &&
          result.recovery.discarded_tool_calls == 2 && result.tool_calls.empty() &&
          result.content.find("hello") != std::string::npos,
          "two cold retries did not discard the duplicate calls and publish the replacement");
    std::cout << "duplicate tool cycle recovered with two cold re-prefills\n";
}

std::array<PreparedPrompt, 2> prepare_foreign(const char* artifact) {
    EngineOptions opts;
    opts.artifact_path = artifact;
    opts.max_context = 768;
    opts.kv_capacity = KvCapacityPolicy::explicit_capacity(768);
    Engine producer(opts);
    auto input = chat("Reply with red or blue.");
    input.options.output_constraint = OutputConstraint{.kind = OutputConstraintKind::Choice,
                                                       .choices = {"red", "blue"}};
    return {producer.prepare(input), producer.prepare(std::move(input))};
}

void reject_foreign(Engine& engine, std::array<PreparedPrompt, 2> foreign) {
    const auto rejects = [](auto fn) {
        try { fn(); }
        catch (const std::invalid_argument& e) {
            return std::string_view(e.what()).find("different target frontend") != std::string_view::npos;
        }
        return false;
    };
    check(rejects([&] { (void)engine.submit(std::move(foreign[0]), request(0)); }),
          "zero-output submit accepted a foreign prepared prompt");
    check(rejects([&] { (void)engine.score(std::move(foreign[1])); }),
          "scoring accepted a foreign prepared prompt");
    std::cout << "foreign prepared prompts rejected after producer Engine teardown\n";
}

void bench_decode(Engine& engine, const std::filesystem::path& s8, std::uint32_t lanes) {
    auto ids = read_panel<TokenId>(s8 / "input/prose.i32");
    ids.resize(64);
    for (int run = 0; run < 4; ++run) {
        const auto before = engine.runtime_stats();
        auto opts = request(run == 0 ? 16 : 96);
        opts.output.raw = true;
        opts.stop.include_model_defaults = false;
        std::vector<GenerationHandle> handles;
        for (std::uint32_t i = 0; i < lanes; ++i)
            handles.push_back(engine.submit(engine.prepare_tokens(ids), opts, OutputDelivery::TerminalOnly));
        double seconds = 0;
        for (auto& handle : handles) {
            const auto result = handle.wait();
            check(result.generated_token_ids.size() == opts.execution.requested_output_tokens,
                  "decode benchmark did not reach the exact budget");
            seconds = std::max(seconds, result.timings.decode_seconds);
        }
        const auto after = engine.runtime_stats();
        const auto rounds = after.decode_rounds - before.decode_rounds;
        const auto rows = after.decode_row_rounds - before.decode_row_rounds;
        std::cout << "C" << lanes << " run=" << run << " rounds=" << rounds << " rows=" << rows
                  << " mean_width=" << double(rows) / rounds << " decode_tok/s=" << rows / seconds << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    if (argc < 4 || argc > 6) {
        std::cerr << "usage: ninfer_qwen4_engine_real_test MODEL TABLE S8A_DIR "
                     "[--tq|--retry-twice|--foreign MODEL27B|--bench-c1|--bench-c4|--bench-c12]\n";
        return 2;
    }
    try {
        EngineOptions o;
        o.artifact_path = argv[1];
        o.qwen4.ngram_table = argv[2];
        o.max_context = 768;
        o.prefill_chunk = 512;
        o.max_concurrency = 4;
        o.kv_capacity = KvCapacityPolicy::automatic();
        const std::string_view mode = argc >= 5 ? argv[4] : "";
        if (mode == "--retry-twice") {
            o.max_context = 2048;
            o.max_concurrency = 1;
            o.kv_capacity = KvCapacityPolicy::explicit_capacity(2048);
            Engine engine(o);
            check(engine.memory_summary().kv_capacity_headroom_bytes == 0, "explicit capacity charged automatic headroom");
            retry_twice(engine);
            return 0;
        }
        if (mode == "--bench-c1" || mode == "--bench-c4" || mode == "--bench-c12") {
            o.max_concurrency = mode == "--bench-c1" ? 1 : mode == "--bench-c4" ? 4 : 12;
            Engine engine(o);
            bench_decode(engine, argv[3], o.max_concurrency);
            return 0;
        }
        std::array<PreparedPrompt, 2> foreign;
        if (mode == "--foreign" && argc == 6) foreign = prepare_foreign(argv[5]);
        else check(argc <= 5 && (mode.empty() || mode == "--tq"), "unknown test mode");
        if (mode == "--tq") o.kv_cache_format = KvCacheFormat::TqK4V3;
        Engine engine(o);
        const auto mem = engine.memory_summary();
        check(engine.load_summary().model_id == "qwen4-35b-a3b" && mem.full_context_lanes == 4 &&
              mem.kv_capacity == 3072 && mem.resident_expert_bytes == 18119393280ULL &&
              mem.mapped_host_expert_bytes == 0, "wrong loaded identity or auto capacity");
        check(mem.available_after_weights_bytes == mem.runtime_reservation_bytes + mem.planned_slack_bytes &&
              mem.runtime_reservation_bytes == mem.sequence.capacity_bytes + mem.workspace.capacity_bytes +
                                               mem.device_graph_observed_bytes + mem.device_graph_allowance_bytes &&
              mem.available_after_startup_bytes >= mem.kv_capacity_headroom_bytes,
              "startup capacity components do not reconcile");
        if (mode != "--tq") {
            if (foreign.front()) reject_foreign(engine, std::move(foreign));
            smoke(engine, argv[3]);
            fatal_sampler_failure(engine);
        } else {
            const auto result = engine.generate(engine.prepare(chat("What is the capital of France? Answer in one word.")), request(8));
            check(result.content == "Paris", "TQ generation failed");
            std::cout << "TQ generation passed\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
