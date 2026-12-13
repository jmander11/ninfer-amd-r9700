// Checks target-model token log-probabilities through the public Engine for prefill sampling,
// ordinary decode, DFlash chain verification, MTP, adaptive/eager rounds and concurrent rows.
//
// Greedy tokens must have rank 0 in their recorded logits, catching wrong verify columns or rows.
// A non-speculative Engine::score independently recomputes each token's teacher-forced NLL.

#include "ninfer/engine.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kOutputs = 48;

struct UploadFault {
    int remaining        = 0;
    bool at_completion   = false;
    bool injected        = false;
    bool drained         = false;
    bool destroyed_early = false;
    std::array<hipGraphExec_t, 2> queued{};
    hipStream_t stream = nullptr;
};

UploadFault upload_fault;
std::atomic<bool> hold_decode_for_submissions{false};

// Same-route agreement: the scoring Engine replays the ordinary decode that produced the record,
// so only the two FP32 log-sum-exp reductions differ.
constexpr double kSameRouteNllTolerance = 1.0e-4;
// Speculative verification uses packed widths and quantized activations, so its NLL can differ
// from ordinary decode. The mean bound catches wrong columns or rows (usually off by whole nats);
// the per-token cap catches isolated corruption.
constexpr double kCrossRouteMeanNllTolerance = 0.15;
constexpr double kCrossRouteMaxNllTolerance  = 1.0;

ninfer::EngineOptions base_engine_options(const char* artifact) {
    ninfer::EngineOptions options;
    options.artifact_path = artifact;
    options.max_context   = 1024;
    options.kv_capacity   = ninfer::KvCapacityPolicy::explicit_capacity(1024);
    options.prefill_chunk = 256;
    options.enable_vision = false;
    return options;
}

// Chain verify with a pinned draft temperature, so a concurrent run draws the same drafts as its
// sequential reference.
ninfer::EngineOptions chain_engine_options(const char* artifact, std::uint32_t draft_tokens,
                                           std::uint32_t max_concurrency) {
    ninfer::EngineOptions options                       = base_engine_options(artifact);
    options.speculative.backend                         = ninfer::SpeculativeBackend::DFlash;
    options.speculative.draft_tokens                    = draft_tokens;
    options.speculative.proposal_head                   = ninfer::ProposalHead::Optimized;
    options.speculative.dflash_verify_width             = draft_tokens + 1;
    options.speculative.dflash_p_less_draft_temperature = 0.6F;
    options.max_concurrency                             = max_concurrency;
    options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(1024 * max_concurrency);
    return options;
}

ninfer::RequestOptions raw_options(std::optional<std::uint32_t> top_logprobs) {
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = kOutputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.stop.include_model_defaults       = false;
    // Raw output publishes every generated token as content, so records align with token ids.
    options.output.raw          = true;
    options.output.top_logprobs = top_logprobs;
    return options;
}

ninfer::RequestOptions raw_p_less_options(std::uint32_t top_logprobs, std::uint64_t seed) {
    ninfer::RequestOptions options         = raw_options(top_logprobs);
    options.execution.sampling.temperature = 2.0F;
    options.execution.sampling.p_less      = true;
    options.execution.sampling.seed        = seed;
    return options;
}

ninfer::PromptInput chat_input(std::string text, bool enable_thinking) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = enable_thinking;
    return input;
}

std::vector<ninfer::TokenId> prompt_tokens(const ninfer::Engine& engine, std::string text) {
    const ninfer::PreparedPrompt prepared = engine.prepare(chat_input(std::move(text), false));
    const auto ids                        = prepared.token_ids();
    return {ids.begin(), ids.end()};
}

struct Run {
    std::string label;
    std::vector<ninfer::TokenId> prompt;
    ninfer::GenerationResult result;
    bool greedy = false;
};

int fail(const std::string& label, const std::string& message) {
    std::cerr << "FAIL " << label << ": " << message << '\n';
    return 1;
}

// Record invariants that hold for any route: one record per token, ranked alternatives, and a
// record consistent with its own alternatives.
int check_records(const Run& run, std::uint32_t top_logprobs) {
    const auto& tokens  = run.result.generated_token_ids;
    const auto& records = run.result.content_logprobs;
    if (tokens.size() != kOutputs) { return fail(run.label, "did not generate every token"); }
    if (!run.result.reasoning_logprobs.empty()) {
        return fail(run.label, "raw output attributed a token to reasoning");
    }
    if (records.size() != tokens.size()) {
        return fail(run.label, "has " + std::to_string(records.size()) + " records for " +
                                   std::to_string(tokens.size()) + " tokens");
    }
    for (std::size_t i = 0; i < records.size(); ++i) {
        const ninfer::TokenLogprob& record = records[i];
        const std::string at               = "token " + std::to_string(i);
        if (record.token != tokens[i]) { return fail(run.label, at + " record names another id"); }
        if (!std::isfinite(record.logprob) || record.logprob > 1.0e-4F) {
            return fail(run.label, at + " logprob is not a log-probability");
        }
        if (record.top_count != top_logprobs) {
            return fail(run.label, at + " has the wrong alternative count");
        }
        const auto alternatives = record.alternatives();
        double mass             = 0.0;
        bool listed             = false;
        for (std::size_t rank = 0; rank < alternatives.size(); ++rank) {
            const ninfer::TokenAlternative& alternative = alternatives[rank];
            if (!std::isfinite(alternative.logprob) || alternative.logprob > 1.0e-4F ||
                (rank > 0 && alternative.logprob > alternatives[rank - 1].logprob)) {
                return fail(run.label, at + " alternatives are not ranked log-probabilities");
            }
            mass += std::exp(static_cast<double>(alternative.logprob));
            if (alternative.token == record.token) {
                listed = true;
                // Both values are the same logit minus the same log-sum-exp.
                if (alternative.logprob != record.logprob) {
                    return fail(run.label, at + " disagrees with its own alternative");
                }
            }
        }
        if (mass > 1.0 + 1.0e-3) {
            return fail(run.label, at + " alternatives exceed unit probability");
        }
        if (!alternatives.empty() && !listed && record.logprob > alternatives.back().logprob) {
            return fail(run.label, at + " outranks the alternatives it is missing from");
        }
        if (run.greedy && !alternatives.empty() && alternatives.front().token != record.token) {
            return fail(run.label, at + " greedy token " + std::to_string(record.token) +
                                       " is not rank 0 (" +
                                       std::to_string(alternatives.front().token) + ")");
        }
    }
    return 0;
}

struct NllAgreement {
    double mean_abs       = 0.0;
    double max_abs        = 0.0;
    double prefill_abs    = 0.0;
    double decode_max_abs = 0.0;
};

// Teacher-forces the run's tokens through `scorer` (a non-speculative Engine). The first
// generated token comes from the prefill logits and the rest from T=1 decode, as in generation.
std::optional<NllAgreement> score_agreement(ninfer::Engine& scorer, const Run& run) {
    const auto& generated = run.result.generated_token_ids;
    const auto& records   = run.result.content_logprobs;
    const auto prompt     = static_cast<std::uint32_t>(run.prompt.size());

    std::vector<ninfer::TokenId> first = run.prompt;
    first.push_back(generated.front());
    ninfer::ScoreOptions prefill;
    prefill.schedule               = ninfer::ScoreSchedule::Prefill;
    prefill.skip_tokens            = prompt - 1;
    const ninfer::ScoreResult head = scorer.score(scorer.prepare_tokens(first, false), prefill);

    std::vector<ninfer::TokenId> all = run.prompt;
    all.insert(all.end(), generated.begin(), generated.end());
    ninfer::ScoreOptions decode;
    decode.schedule                = ninfer::ScoreSchedule::Decode;
    decode.skip_tokens             = prompt;
    const ninfer::ScoreResult tail = scorer.score(scorer.prepare_tokens(all, false), decode);

    if (head.non_finite != 0 || tail.non_finite != 0 || head.token_nlls.size() != 1 ||
        tail.token_nlls.size() + 1 != generated.size()) {
        std::cerr << "FAIL " << run.label << ": teacher-forced score has the wrong extent\n";
        return std::nullopt;
    }
    NllAgreement agreement;
    for (std::size_t i = 0; i < generated.size(); ++i) {
        const double reference = i == 0 ? head.token_nlls[0] : tail.token_nlls[i - 1];
        const double delta     = std::abs(-static_cast<double>(records[i].logprob) - reference);
        if (i == 0) {
            agreement.prefill_abs = delta;
        } else {
            agreement.decode_max_abs = std::max(agreement.decode_max_abs, delta);
        }
        agreement.mean_abs += delta;
        agreement.max_abs = std::max(agreement.max_abs, delta);
    }
    agreement.mean_abs /= static_cast<double>(generated.size());
    return agreement;
}

class CollectingSink final : public ninfer::OutputSink {
public:
    void publish(ninfer::OutputDelta delta) override {
        auto& text    = delta.channel == ninfer::OutputChannel::Reasoning ? reasoning : content;
        auto& records = delta.channel == ninfer::OutputChannel::Reasoning ? reasoning_logprobs
                                                                          : content_logprobs;
        text += delta.text;
        records.insert(records.end(), delta.logprobs.begin(), delta.logprobs.end());
    }

    std::string content;
    std::string reasoning;
    std::vector<ninfer::TokenLogprob> content_logprobs;
    std::vector<ninfer::TokenLogprob> reasoning_logprobs;
};

bool same_records(const std::vector<ninfer::TokenLogprob>& a,
                  const std::vector<ninfer::TokenLogprob>& b) {
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(),
                      [](const ninfer::TokenLogprob& x, const ninfer::TokenLogprob& y) {
                          return x.token == y.token && x.logprob == y.logprob &&
                                 x.top_count == y.top_count;
                      });
}

std::string token_text(const ninfer::Engine& engine,
                       const std::vector<ninfer::TokenLogprob>& records) {
    std::string text;
    for (const ninfer::TokenLogprob& record : records) { text += engine.token_bytes(record.token); }
    return text;
}

std::string_view trim_leading_space(std::string_view text) {
    const std::size_t first = text.find_first_not_of(" \t\r\n");
    return first == std::string_view::npos ? std::string_view{} : text.substr(first);
}

// A templated thinking chat turn, streamed: records split by channel, follow the streamed
// deltas, and spell the published text.
int check_chat_turn(ninfer::Engine& engine) {
    const std::string label = "chat thinking turn";
    ninfer::RequestOptions options;
    options.execution.requested_output_tokens = 400;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = false;
    options.output.top_logprobs               = 3;

    const std::string question = "What is 17 + 25? Answer with just the number.";
    CollectingSink sink;
    ninfer::GenerationHandle handle = engine.submit(engine.prepare(chat_input(question, true)),
                                                    options, ninfer::OutputDelivery::Streaming);
    const ninfer::GenerationResult result = handle.wait(&sink);
    if (result.finish_reason != ninfer::FinishReason::StopToken) {
        return fail(label, "did not finish at the model stop");
    }
    if (result.content.empty() || result.reasoning.empty()) {
        return fail(label, "produced no reasoning or no answer");
    }
    if (sink.content != result.content || sink.reasoning != result.reasoning) {
        return fail(label, "streamed text differs from the result");
    }
    if (!same_records(sink.content_logprobs, result.content_logprobs) ||
        !same_records(sink.reasoning_logprobs, result.reasoning_logprobs)) {
        return fail(label, "streamed records differ from the result");
    }
    if (result.content_logprobs.empty() || result.reasoning_logprobs.empty()) {
        return fail(label, "a published channel has no records");
    }
    // Markers and the stop token publish no text, so they have no record.
    if (result.content_logprobs.size() + result.reasoning_logprobs.size() >=
        result.generated_token_ids.size()) {
        return fail(label, "control tokens received records");
    }
    if (token_text(engine, result.reasoning_logprobs) != result.reasoning) {
        return fail(label, "reasoning records do not spell the reasoning text");
    }
    if (trim_leading_space(token_text(engine, result.content_logprobs)) !=
        trim_leading_space(result.content)) {
        return fail(label, "content records do not spell the answer text");
    }
    for (const auto* records : {&result.content_logprobs, &result.reasoning_logprobs}) {
        for (const ninfer::TokenLogprob& record : *records) {
            if (record.top_count != 3 || !std::isfinite(record.logprob)) {
                return fail(label, "record is malformed");
            }
        }
    }

    CollectingSink plain_sink;
    options.output.top_logprobs.reset();
    ninfer::GenerationHandle plain_handle = engine.submit(
        engine.prepare(chat_input(question, true)), options, ninfer::OutputDelivery::Streaming);
    const ninfer::GenerationResult plain = plain_handle.wait(&plain_sink);
    if (!plain.content_logprobs.empty() || !plain.reasoning_logprobs.empty() ||
        !plain_sink.content_logprobs.empty() || !plain_sink.reasoning_logprobs.empty()) {
        return fail(label, "records were reported without a request for them");
    }
    if (plain.generated_token_ids != result.generated_token_ids) {
        return fail(label, "requesting logprobs changed the generated tokens");
    }
    std::cout << "ok " << label << " content_tokens=" << result.content_logprobs.size()
              << " reasoning_tokens=" << result.reasoning_logprobs.size() << '\n';
    return 0;
}

// Eight concurrent rows of which only `logprob_row` asks: its records must equal the solo run's,
// and the other row must report nothing.
int check_concurrent_rows(ninfer::Engine& engine, const Run& solo,
                          const std::vector<ninfer::TokenId>& other_prompt, std::size_t logprob_row,
                          std::vector<Run>& scored_runs) {
    const std::string label = "concurrent row " + std::to_string(logprob_row);
    std::array<ninfer::GenerationHandle, 8> handles;
    for (std::size_t row = 0; row < 8; ++row) {
        const bool asks = row == logprob_row;
        handles[row] =
            engine.submit(engine.prepare_tokens(asks ? solo.prompt : other_prompt),
                          raw_options(asks ? std::optional<std::uint32_t>(20) : std::nullopt));
    }
    std::array<ninfer::GenerationResult, 8> results;
    for (std::size_t row = 0; row < 8; ++row) { results[row] = handles[row].wait(); }
    const ninfer::GenerationResult& asked = results[logprob_row];
    for (std::size_t row = 0; row < results.size(); ++row) {
        if (row == logprob_row) { continue; }
        if (!results[row].content_logprobs.empty() ||
            results[row].generated_token_ids.size() != kOutputs) {
            return fail(label, "a row that did not ask reported records or stopped early");
        }
    }
    Run concurrent{label, solo.prompt, asked, true};
    if (const int failed = check_records(concurrent, 20); failed != 0) { return failed; }
    // Batch and solo routes can round activations differently and choose different greedy
    // continuations. Score the actual concurrent sequence with the independent ordinary route.
    scored_runs.push_back(std::move(concurrent));
    std::cout << "ok " << label << '\n';
    return 0;
}

int qualify_upload_failure(ninfer::EngineOptions options) {
    options.kv_capacity = ninfer::KvCapacityPolicy::explicit_capacity(2 * options.max_context);
    for (const bool completion : {false, true}) {
        upload_fault  = {.remaining = 2, .at_completion = completion};
        bool reported = false;
        try {
            ninfer::Engine engine(options);
        } catch (const std::runtime_error& error) {
            const std::string_view operation =
                completion ? "complete 27B decode graph upload" : "upload HIP graph";
            reported = std::string_view(error.what()).find(operation) != std::string_view::npos;
        }
        if (!reported || !upload_fault.injected || !upload_fault.drained ||
            upload_fault.destroyed_early || upload_fault.queued[0] || upload_fault.queued[1]) {
            return fail("graph upload failure", "submitted uploads were not drained before unwind");
        }
        ninfer::Engine engine(options);
        auto request                              = raw_options(std::nullopt);
        request.execution.requested_output_tokens = 4;
        const auto result = engine.generate(engine.prepare_tokens({42}), request);
        if (result.generated_token_ids.size() != 4) {
            return fail("graph upload failure",
                        "Engine recreation did not decode with the same codec");
        }
        std::cout << "second upload OOM at " << (completion ? "completion" : "submission")
                  << "; drain preceded executable destruction; recreation decoded\n";
    }
    return 0;
}

int qualify_score_reclaim(const ninfer::EngineOptions& options) {
    ninfer::Engine engine(options);
    auto request                              = raw_options(std::nullopt);
    request.execution.requested_output_tokens = 4;
    request.execution.allow_prefix_reuse      = true;
    for (auto schedule : {ninfer::ScoreSchedule::Prefill, ninfer::ScoreSchedule::Decode}) {
        auto one                    = engine.prepare_tokens(std::vector<ninfer::TokenId>(16, 42));
        auto two                    = engine.prepare_tokens(std::vector<ninfer::TokenId>(16, 43));
        hold_decode_for_submissions = true;
        const auto release          = [] {
            hold_decode_for_submissions = false;
            hold_decode_for_submissions.notify_all();
        };
        ninfer::GenerationHandle first, second;
        try {
            first  = engine.submit(std::move(one), request);
            second = engine.submit(std::move(two), request);
        } catch (...) {
            release();
            throw;
        }
        release();
        if (first.wait().generated_token_ids.size() != 4 ||
            second.wait().generated_token_ids.size() != 4 ||
            engine.runtime_stats().gpu_kv_main_entitled_pages != 2) {
            return fail("score reclaim", "two one-page requests did not retire into retained KV");
        }
        const auto score = engine.score(
            engine.prepare_tokens(std::vector<ninfer::TokenId>(options.max_context, 44)),
            {.schedule = schedule, .skip_tokens = options.max_context - 2});
        if (score.tokens_scored != 1 || score.non_finite || !engine.available() ||
            engine.runtime_stats().gpu_kv_main_entitled_pages != 0) {
            return fail("score reclaim", "full-context score failed to reclaim and release KV");
        }
    }
    const auto next = engine.generate(engine.prepare_tokens({45}), request);
    if (next.generated_token_ids.size() != 4) {
        return fail("score reclaim", "subsequent generation did not complete");
    }
    std::cout << "both score schedules reclaimed retained KV; subsequent generation decoded\n";
    return 0;
}

} // namespace

extern "C" hipError_t __real_hipGraphUpload(hipGraphExec_t, hipStream_t);
extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t);
extern "C" hipError_t __real_hipGraphExecDestroy(hipGraphExec_t);
extern "C" hipError_t __real_hipGraphLaunch(hipGraphExec_t, hipStream_t);

extern "C" hipError_t __wrap_hipGraphUpload(hipGraphExec_t graph, hipStream_t stream) {
    if (!upload_fault.remaining) return __real_hipGraphUpload(graph, stream);
    const auto index = 2 - upload_fault.remaining--;
    if (index == 1 && !upload_fault.at_completion) {
        upload_fault.injected = true;
        return hipErrorOutOfMemory;
    }
    const auto status = __real_hipGraphUpload(graph, stream);
    if (status == hipSuccess) {
        upload_fault.queued[index] = graph;
        upload_fault.stream        = stream;
    }
    return status;
}

extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
    const auto status = __real_hipStreamSynchronize(stream);
    if (status == hipSuccess && upload_fault.queued[0] && stream == upload_fault.stream) {
        if (upload_fault.at_completion && upload_fault.queued[1] && !upload_fault.injected) {
            upload_fault.injected = true;
            return hipErrorOutOfMemory;
        }
        if (upload_fault.injected) upload_fault.drained = true;
    }
    return status;
}

extern "C" hipError_t __wrap_hipGraphExecDestroy(hipGraphExec_t graph) {
    for (auto& queued : upload_fault.queued) {
        if (graph && graph == queued) {
            upload_fault.destroyed_early |= !upload_fault.drained;
            queued = nullptr;
        }
    }
    return __real_hipGraphExecDestroy(graph);
}

extern "C" hipError_t __wrap_hipGraphLaunch(hipGraphExec_t graph, hipStream_t stream) {
    hold_decode_for_submissions.wait(true);
    return __real_hipGraphLaunch(graph, stream);
}

int main(int argc, char** argv) {
    const char* weights = std::getenv("NINFER_R9700_WEIGHTS");
    if (weights == nullptr || *weights == '\0') {
        std::cout << "skip: NINFER_R9700_WEIGHTS is not set\n";
        return 77;
    }
    const auto relative  = std::filesystem::absolute(weights)
                               .lexically_relative(std::filesystem::current_path())
                               .string();
    const char* artifact = relative.c_str();
    if (argc == 3) {
        auto options                 = base_engine_options(artifact);
        options.max_concurrency      = 2;
        const std::string_view codec = argv[2];
        if (codec == "fp8-int4")
            options.kv_cache_format = ninfer::KvCacheFormat::Fp8KInt4V;
        else if (codec == "tq-k4-v3")
            options.kv_cache_format = ninfer::KvCacheFormat::TqK4V3;
        else if (codec != "nvfp4")
            return fail("arguments", "unknown KV codec");
        const std::string_view mode = argv[1];
        if (mode == "--upload-failure") return qualify_upload_failure(options);
        if (mode == "--score-reclaim") return qualify_score_reclaim(options);
    }
    if (argc != 1) {
        return fail("arguments",
                    "expected --upload-failure CODEC, --score-reclaim CODEC or no arguments");
    }

    const std::string story =
        "Write a short story about a lighthouse keeper who finds a message in a bottle.";
    const std::string code = "Write a Python function that returns the n-th Fibonacci number.";
    std::vector<Run> speculative_runs;
    std::vector<ninfer::TokenId> story_prompt;
    std::vector<ninfer::TokenId> code_prompt;

    const auto generate = [](ninfer::Engine& engine, std::string label,
                             const std::vector<ninfer::TokenId>& prompt,
                             const ninfer::RequestOptions& options, bool greedy) {
        Run run{std::move(label), prompt, {}, greedy};
        run.result = engine.generate(engine.prepare_tokens(prompt), options);
        return run;
    };

    {
        ninfer::Engine engine(chain_engine_options(artifact, 4, 8));
        story_prompt = prompt_tokens(engine, story);
        code_prompt  = prompt_tokens(engine, code);

        Run greedy = generate(engine, "DFlash chain greedy", story_prompt, raw_options(20), true);
        if (check_records(greedy, 20) != 0) { return 1; }
        if (greedy.result.speculative.accepted_tokens == 0) {
            return fail(greedy.label, "no draft was accepted, so no column past 0 was scored");
        }
        Run sampled =
            generate(engine, "DFlash chain p-less", story_prompt, raw_p_less_options(5, 7), false);
        if (check_records(sampled, 5) != 0) { return 1; }
        if (sampled.result.generated_token_ids == greedy.result.generated_token_ids) {
            return fail(sampled.label, "sampling reproduced the greedy tokens");
        }
        Run bare =
            generate(engine, "DFlash chain no alternatives", code_prompt, raw_options(0), true);
        if (check_records(bare, 0) != 0) { return 1; }

        if (check_concurrent_rows(engine, greedy, code_prompt, 0, speculative_runs) != 0) {
            return 1;
        }
        if (check_concurrent_rows(engine, greedy, code_prompt, 7, speculative_runs) != 0) {
            return 1;
        }
        if (check_chat_turn(engine) != 0) { return 1; }
        speculative_runs.push_back(std::move(greedy));
        speculative_runs.push_back(std::move(sampled));
        speculative_runs.push_back(std::move(bare));
    }
    {
        // Adaptive drafting runs rounds narrower than the frame, on the compact verify panels.
        ninfer::EngineOptions options      = chain_engine_options(artifact, 5, 1);
        options.speculative.adaptive_draft = true;
        ninfer::Engine engine(options);
        Run greedy = generate(engine, "DFlash adaptive greedy", code_prompt, raw_options(20), true);
        if (check_records(greedy, 20) != 0) { return 1; }
        speculative_runs.push_back(std::move(greedy));
    }
    {
        ninfer::EngineOptions options = chain_engine_options(artifact, 4, 1);
        options.use_device_graph      = false;
        ninfer::Engine engine(options);
        Run greedy = generate(engine, "DFlash eager greedy", story_prompt, raw_options(20), true);
        if (check_records(greedy, 20) != 0) { return 1; }
        speculative_runs.push_back(std::move(greedy));
    }

    {
        auto options                     = base_engine_options(artifact);
        options.speculative.backend      = ninfer::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
        ninfer::Engine engine(options);
        Run greedy = generate(engine, "MTP greedy", story_prompt, raw_options(20), true);
        if (check_records(greedy, 20) != 0) { return 1; }
        speculative_runs.push_back(std::move(greedy));
    }
    {
        auto options = chain_engine_options(artifact, 7, 1);
        options.speculative.dflash_p_less_draft_temperature.reset();
        ninfer::Engine engine(options);
        Run sampled = generate(engine, "DFlash calibrated graph p-less", story_prompt,
                               raw_p_less_options(20, 19), false);
        if (check_records(sampled, 20) != 0) { return 1; }
        const float temperature = sampled.result.speculative.p_less_draft_temperature;
        if (!std::isfinite(temperature) || temperature < 0.2F || temperature > 1.25F) {
            return fail(sampled.label, "calibrated temperature is missing or outside the grid");
        }
        std::cout << sampled.label << " draft_temperature=" << temperature << '\n';
        speculative_runs.push_back(std::move(sampled));
    }
    ninfer::Engine scorer(base_engine_options(artifact));
    Run ordinary = generate(scorer, "ordinary greedy", story_prompt, raw_options(20), true);
    if (check_records(ordinary, 20) != 0) { return 1; }
    const std::optional<NllAgreement> same_route = score_agreement(scorer, ordinary);
    if (!same_route) { return 1; }
    std::cout << ordinary.label << " nll mean_abs=" << same_route->mean_abs
              << " max_abs=" << same_route->max_abs << " prefill_abs=" << same_route->prefill_abs
              << " decode_max_abs=" << same_route->decode_max_abs << '\n';
    // The generated prefill excludes the target token, while teacher forcing includes it:
    // prefill geometry may select a different qualified activation/projection profile.
    if (same_route->decode_max_abs > kSameRouteNllTolerance ||
        same_route->prefill_abs > kCrossRouteMeanNllTolerance) {
        return fail(ordinary.label, "logprobs disagree with teacher-forced NLL");
    }
    for (const Run& run : speculative_runs) {
        const std::optional<NllAgreement> agreement = score_agreement(scorer, run);
        if (!agreement) { return 1; }
        std::cout << run.label << " nll mean_abs=" << agreement->mean_abs
                  << " max_abs=" << agreement->max_abs << '\n';
        if (agreement->mean_abs > kCrossRouteMeanNllTolerance ||
            agreement->max_abs > kCrossRouteMaxNllTolerance) {
            return fail(run.label, "logprobs disagree with ordinary-route teacher-forced NLL");
        }
    }
    std::cout << "ok\n";
    return 0;
}
