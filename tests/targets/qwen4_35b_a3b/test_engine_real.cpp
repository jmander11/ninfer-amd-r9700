#include "real_token_panels.h"

#include "artifact/reader.h"
#include "core/device.h"
#include "ninfer/engine.h"
#include "ninfer/ops/qsa.h"
#include "targets/registry.h"
#include "targets/qwen3/impl/frontend/encoded_history_cache.h"
#include "targets/qwen3/impl/frontend/tokenizer.h"
#include "targets/qwen3/impl/runtime/kv_disk_cache.h"
#include "targets/qwen4/impl/engine/engine_program.h"
#include "targets/qwen4/impl/runtime/idle_extents.h"
#include "targets/qwen4/impl/runtime/speculation.h"
#include "targets/qwen4_35b_a3b/impl/expert_placement_prior.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <thread>
#include <utility>

#include <unistd.h>

namespace ninfer::targets::qwen4 {
class ProgramParityAccess {
public:
    using Egress                             = Forward::Speculation::Egress;
    using Ingress                            = Forward::Speculation::Ingress;
    static constexpr int kSelectorCandidates = Forward::Speculation::Candidates;

    static SpecResult verify(Program& p, std::span<const SpecRow> rows, int width) {
        const std::array caps{std::uint32_t(width - 1), std::uint32_t(width - 1)};
        return p.forward_.speculate(rows, width, caps, nullptr);
    }

    static Tensor verify_logits(Program& p, int columns) {
        auto& f = p.forward_;
        return f.layout_.logits.bind(f.storage()).slice(1, 0, columns);
    }

    static Tensor verify_rows(Program& p, int count) {
        auto& f = p.forward_;
        return f.layout_.ple_rows.bind(f.storage()).slice(2, 0, count);
    }

    static Tensor verify_taps(Program& p, int column, int count) {
        auto& s = *p.forward_.spec_;
        return s.layout.taps.bind(s.storage())
            .slice(1, column, count)
            .view({kDflashFeatures, count, 1});
    }

    static void append_control_taps(Program& p, Tensor features, int lane, int first) {
        auto& f         = p.forward_;
        const int count = features.ne[1];
        std::array<int, kDflashWidth> host_pos{};
        std::iota(host_pos.begin(), host_pos.end(), first);
        DeviceArena operands(768);
        auto positions = operands.alloc(DType::I32, {count, 1});
        auto counts    = operands.alloc(DType::I32, {1});
        auto lanes     = operands.alloc(DType::I32, {1});
        HIP_CHECK(hipMemcpyAsync(positions.data, host_pos.data(), positions.bytes(),
                                 hipMemcpyHostToDevice, f.stream_));
        HIP_CHECK(
            hipMemcpyAsync(counts.data, &count, counts.bytes(), hipMemcpyHostToDevice, f.stream_));
        HIP_CHECK(
            hipMemcpyAsync(lanes.data, &lane, lanes.bytes(), hipMemcpyHostToDevice, f.stream_));
        f.spec_->drafter->append(features, positions, counts, lanes);
        HIP_CHECK(hipStreamSynchronize(f.stream_));
        p.state_.members_[lane].draft_pending = 0;
    }
};
} // namespace ninfer::targets::qwen4

namespace {
using SpecEgress                = ninfer::targets::qwen4::ProgramParityAccess::Egress;
using SpecIngress               = ninfer::targets::qwen4::ProgramParityAccess::Ingress;
const SpecIngress* spec_ingress = nullptr;
std::atomic<bool> scripted_dflash{false};
SpecEgress* spec_egress         = nullptr;
bool speculative_graph_launched = false; // Engine worker only
std::atomic<bool> inject_qsa_failure{false};
std::atomic<bool> inject_sampler_failure{false};
std::atomic<bool> inject_late_spec_status{false};
std::atomic<bool> inject_direct_copy_oom{false};
const ninfer::Engine* late_verifier_engine = nullptr;
std::uint64_t committed_at_late_verifier   = 0;
int inject_upload_oom_after                = 0; // Engine construction thread only
int inject_completion_oom_after            = 0;
std::atomic<hipStream_t> upload_completion_stream{nullptr};
bool upload_completion_oom     = false;
bool upload_completion_drained = false;
std::atomic<int> demand_errors_on_launch{0}, demand_errors_left{0};
std::atomic<off_t> demand_fault_page{-1};
std::atomic<std::size_t> scripted_position{0};
constexpr std::uint64_t kToolScriptSeed = 686733;
std::atomic<bool> tool_script{false}, tool_script_first{false}, tool_script_shared_close{false};
std::vector<ninfer::TokenId> scripted_samples;
// Sampler readback ABI: IDs and status first, then selected and alternative logprobs.
constexpr auto kLanes = ninfer::targets::qwen4::kMaxLanes;
constexpr auto kSamplerBytes =
    kLanes * (sizeof(ninfer::TokenId) + sizeof(std::uint32_t) + sizeof(float) +
              ninfer::kMaximumTopLogprobs * (sizeof(ninfer::TokenId) + sizeof(float)));
bool poison_sampler = false;

// A submitting thread may be descheduled between submissions. Block the first prefill
// sample until the qualifier has queued every row, without holding up ingress.
struct PrefillSampleGate {
    static inline std::atomic<bool> held{false};

    PrefillSampleGate() { held = true; }

    ~PrefillSampleGate() {
        held = false;
        held.notify_all();
    }
};

struct RamCopyGate {
    std::atomic<bool> armed{false}, entered{false}, released{true};

    void arm() {
        entered  = false;
        released = false;
        armed    = true;
    }

    void release() {
        armed    = false;
        released = true;
    }

    static void wait_at_copy(void* arg) {
        auto& gate   = *static_cast<RamCopyGate*>(arg);
        gate.entered = true;
        while (!gate.released.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
};

RamCopyGate save_gate, load_gate, direct_gate;
std::atomic<std::uint64_t> restore_copies{0};
// One GDN recurrent layer of a lane: 32 x 128 x 128 FP32 values, or BF16 with
// NINFER_QWEN4_GDN_STATE=bf16.
std::atomic<std::size_t> gdn_layer_image_bytes{2U * 1024U * 1024U};
// A whole continuation image (about 62 MiB, about 32 MiB with BF16 GDN state) exceeds this.
std::atomic<std::size_t> continuation_image_floor_bytes{60U * 1024U * 1024U};
// A host RAM tier that cannot hold one continuation image, so the image spills directly.
std::atomic<std::uint64_t> below_one_image_ram_bytes{48ULL << 20};
constexpr auto kSavedCounts = ninfer::targets::qwen4::kTokenDomain;
std::atomic<const std::int32_t*> last_saved_counts{nullptr};

void poison_qsa_failed_sample_and_padding(void* arg) {
    auto& result     = *static_cast<SpecEgress*>(arg);
    result.counts[1] = 0; // Row 1 already failed QSA; its sampler extent is not authoritative.
    result.status[2 * ninfer::targets::qwen4::kDflashWidth + 7] = 1;
}

void poison_late_status(void* arg) {
    auto& result    = *static_cast<SpecEgress*>(arg);
    constexpr int w = ninfer::targets::qwen4::kDflashWidth;
    // Fix this row's sampled walk at the root so the fault is always late, but funded.
    if (spec_ingress && spec_ingress->valid[1] > 1 && inject_late_spec_status.exchange(false)) {
        result.counts[1]                              = 1;
        result.accepted[1]                            = 0;
        result.status[w + spec_ingress->valid[1] - 1] = 1;
    }
}

void script_spec_egress(void* arg) {
    auto& result     = *static_cast<SpecEgress*>(arg);
    const auto first = scripted_position.load();
    int n            = 0;
    while (n < result.counts[0] && first + n < scripted_samples.size()) {
        const auto id = scripted_samples[first + n];
        // Only repeated reasoning-body words may occupy multiple columns. In
        // particular, don't consume any tool framing past a preview boundary.
        if (n != 0 && id != scripted_samples.front()) break;
        result.tokens[n++] = id;
        if (id != scripted_samples.front()) break;
    }
    scripted_position.fetch_add(n);
    if (n == 0) {
        result.status[0] = 1;
        return;
    }
    result.counts[0]   = n;
    result.accepted[0] = n - 1;
}

void script_tool_egress(int rows) {
    constexpr int w = ninfer::targets::qwen4::kDflashWidth;
    for (int row = 0; row < rows; ++row) {
        if (spec_ingress->configs[row].seed != kToolScriptSeed) continue;
        const auto i = scripted_position.fetch_add(1);
        if (i >= scripted_samples.size()) {
            spec_egress->status[row * w] = 1;
            return;
        }
        spec_egress->tokens[row * w] = scripted_samples[i];
        spec_egress->counts[row]     = 1;
        spec_egress->accepted[row]   = 0;
        if (scripted_samples[i] == 248059 && rows > 1) tool_script_shared_close = true;
        return;
    }
}
} // namespace

extern "C" ssize_t __real_pread(int, void*, std::size_t, off_t);

extern "C" ssize_t __wrap_pread(int fd, void* data, std::size_t bytes, off_t offset) {
    if (bytes == ninfer::kRowStorePageBytes && offset >= ninfer::kRowStorePageBytes &&
        demand_errors_left > 0) {
        off_t unset = -1;
        demand_fault_page.compare_exchange_strong(unset, offset);
        // Only fail repeated attempts on one page, even when the gather reads in parallel.
        if (offset == demand_fault_page && demand_errors_left.fetch_sub(1) > 0) {
            errno = EIO;
            return -1;
        }
    }
    return __real_pread(fd, data, bytes, offset);
}

extern "C" hipError_t __real_hipGraphLaunch(hipGraphExec_t, hipStream_t);

extern "C" hipError_t __wrap_hipGraphLaunch(hipGraphExec_t graph, hipStream_t stream) {
    if (scripted_dflash || tool_script) speculative_graph_launched = true;
    if (const int errors = demand_errors_on_launch.exchange(0)) {
        demand_fault_page  = -1;
        demand_errors_left = errors;
    }
    return __real_hipGraphLaunch(graph, stream);
}

extern "C" hipError_t __real_hipGraphUpload(hipGraphExec_t, hipStream_t);

extern "C" hipError_t __wrap_hipGraphUpload(hipGraphExec_t graph, hipStream_t stream) {
    if (inject_upload_oom_after > 0 && --inject_upload_oom_after == 0) return hipErrorOutOfMemory;
    const auto status = __real_hipGraphUpload(graph, stream);
    if (status == hipSuccess && inject_completion_oom_after > 0 &&
        --inject_completion_oom_after == 0) {
        upload_completion_stream = stream;
    }
    return status;
}

extern "C" hipError_t __real_hipStreamSynchronize(hipStream_t);

extern "C" hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
    const auto status = __real_hipStreamSynchronize(stream);
    if (status == hipSuccess && stream && stream == upload_completion_stream) {
        if (!upload_completion_oom) {
            upload_completion_oom = true;
            return hipErrorOutOfMemory;
        }
        upload_completion_drained = true;
        upload_completion_stream  = nullptr;
    }
    return status;
}

extern "C" hipError_t __real_hipMemcpyAsync(void*, const void*, std::size_t, hipMemcpyKind,
                                            hipStream_t);

extern "C" hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, std::size_t size,
                                            hipMemcpyKind kind, hipStream_t stream) {
    using Result = ninfer::ops::QsaAppendResult;
    if (kind == hipMemcpyDeviceToHost && size > continuation_image_floor_bytes.load()) {
        if (inject_direct_copy_oom.exchange(false)) return hipErrorOutOfMemory;
        if (direct_gate.armed.exchange(false)) {
            const auto error = hipLaunchHostFunc(stream, RamCopyGate::wait_at_copy, &direct_gate);
            if (error != hipSuccess) return error;
        }
    }
    if (kind == hipMemcpyDeviceToHost && size == kSavedCounts * sizeof(std::int32_t)) {
        last_saved_counts = static_cast<const std::int32_t*>(dst);
    }
    // A Qwen4 GDN recurrent layer's contiguous D2H/H2D image is 2 MiB (1 MiB as BF16). D2H is
    // gated before its image copy; H2D is gated only after a restore copy has been submitted.
    if (size == gdn_layer_image_bytes.load()) {
        if (kind == hipMemcpyDeviceToHost && save_gate.armed.exchange(false)) {
            const auto error = hipLaunchHostFunc(stream, RamCopyGate::wait_at_copy, &save_gate);
            if (error != hipSuccess) return error;
        } else if (kind == hipMemcpyHostToDevice) {
            const auto error = __real_hipMemcpyAsync(dst, src, size, kind, stream);
            if (error != hipSuccess) return error;
            ++restore_copies;
            if (load_gate.armed.exchange(false))
                return hipLaunchHostFunc(stream, RamCopyGate::wait_at_copy, &load_gate);
            return hipSuccess;
        }
    }
    if (kind == hipMemcpyHostToDevice && size == sizeof(SpecIngress)) {
        spec_ingress = static_cast<const SpecIngress*>(src);
    }
    if (kind == hipMemcpyDeviceToHost && size == sizeof(SpecEgress)) {
        // During graph capture this is the fixed readback address, not a live result.
        spec_egress = static_cast<SpecEgress*>(dst);
    } else if (kind == hipMemcpyDeviceToHost && size % sizeof(Result) == 0 &&
               size <= kLanes * sizeof(Result) && (tool_script || size == sizeof(Result)) &&
               std::exchange(speculative_graph_launched, false)) {
        const auto error = tool_script ? hipLaunchHostFunc(
                                             stream,
                                             [](void* count) {
                                                 script_tool_egress(static_cast<int>(
                                                     reinterpret_cast<std::uintptr_t>(count)));
                                             },
                                             reinterpret_cast<void*>(size / sizeof(Result)))
                                       : hipLaunchHostFunc(stream, script_spec_egress, spec_egress);
        if (error != hipSuccess) return error;
    }
    // After a four-row graph has run, simulate a failed status only for its second row.
    if (kind == hipMemcpyDeviceToHost && size == 4 * sizeof(Result)) {
        if (inject_qsa_failure.exchange(false)) {
            auto* status     = const_cast<std::byte*>(static_cast<const std::byte*>(src)) +
                               sizeof(Result) + offsetof(Result, status);
            const auto error = hipMemsetAsync(status, 1, sizeof(Result::status), stream);
            if (error != hipSuccess) return error;
            if (spec_egress) {
                const auto status_error =
                    hipLaunchHostFunc(stream, poison_qsa_failed_sample_and_padding, spec_egress);
                if (status_error != hipSuccess) return status_error;
            }
        }
        if (inject_late_spec_status) {
            // This is before the worker has consumed the four-row result. Earlier legal
            // smaller rounds are not part of the failed round's publication count.
            committed_at_late_verifier =
                late_verifier_engine->runtime_stats().committed_decode_tokens;
            const auto error = hipLaunchHostFunc(stream, poison_late_status, spec_egress);
            if (error != hipSuccess) return error;
        }
        poison_sampler = inject_sampler_failure.exchange(false);
    } else if (kind == hipMemcpyDeviceToHost && size == kSamplerBytes) {
        PrefillSampleGate::held.wait(true);
        auto* base = const_cast<std::byte*>(static_cast<const std::byte*>(src));
        if (std::exchange(poison_sampler, false)) {
            auto* status     = base + (kLanes + 1) * sizeof(ninfer::TokenId);
            const auto error = hipMemsetD32Async(status, 1, 1, stream);
            if (error != hipSuccess) return error;
        }
        if ((!tool_script && !scripted_samples.empty()) || tool_script_first.exchange(false)) {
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
    out.execution.allow_prefix_reuse =
        false; // ordinary parity modes explicitly request a cold route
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
    check(static_cast<bool>(stream.read(reinterpret_cast<char*>(out.data()), bytes)),
          "bad panel read");
    return out;
}

std::vector<TokenId> read_s8_top1(const std::filesystem::path& path, std::size_t positions) {
    std::ifstream stream(path, std::ios::binary);
    std::array<unsigned char, 10> prefix{};
    stream.read(reinterpret_cast<char*>(prefix.data()), prefix.size());
    constexpr std::array<unsigned char, 8> magic{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    check(stream && std::ranges::equal(magic, std::span(prefix).first(8)),
          "expected S8a NPY v1 panel");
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
    void publish(OutputDelta delta) override {
        if (!delta.text.empty()) ++deltas;
    }

    int deltas = 0;
};

void smoke(Engine& engine, const std::filesystem::path& s8) {
    const auto defaults = engine.sampling_defaults();
    check(defaults.thinking.temperature == 1.0F && defaults.thinking.top_p == 0.95F &&
              defaults.thinking.presence_penalty == 0.0F &&
              defaults.non_thinking.temperature == 0.7F && defaults.non_thinking.top_k == 20 &&
              defaults.non_thinking.top_p == 0.8F && defaults.non_thinking.presence_penalty == 1.5F,
          "wrong checkpoint presets");
    auto greedy                = request(8);
    greedy.output.top_logprobs = 5;
    const auto result          = engine.generate(
        engine.prepare(chat("What is the capital of France? Answer in one word.")), greedy);
    check(result.content == "Paris" && result.finish_reason == FinishReason::StopToken,
          "wrong greedy answer or stop");
    check(result.content_logprobs.size() == 1 && result.content_logprobs.front().top_count == 5 &&
              result.content_logprobs.front().token == result.generated_token_ids.front() &&
              result.content_logprobs.front().top[0].token ==
                  result.content_logprobs.front().token &&
              std::isfinite(result.content_logprobs.front().logprob),
          "missing or misaligned logprobs");

    auto sampled                    = request(8, false);
    sampled.execution.sampling.seed = 832;
    auto draw =
        engine.submit(engine.prepare(chat("Name a color.")), sampled, OutputDelivery::TerminalOnly);
    check(draw.resolved_sampling().temperature == 0.7F &&
              draw.resolved_sampling().presence_penalty == 1.5F,
          "non-thinking preset not applied");
    const auto first = draw.wait();
    const auto again = engine.generate(engine.prepare(chat("Name a color.")), sampled);
    check(!first.generated_token_ids.empty() &&
              first.generated_token_ids == again.generated_token_ids,
          "seeded sampling is not repeatable across cold lanes");

    auto p_less                      = request(8, false);
    p_less.execution.sampling.p_less = true;
    auto typical = engine.submit(engine.prepare(chat("What is 2 + 3?", true)), p_less,
                                 OutputDelivery::TerminalOnly);
    check(typical.resolved_sampling().temperature == 1.0F && typical.resolved_sampling().p_less &&
              !typical.wait().generated_token_ids.empty(),
          "p-less sampling failed");

    auto constrained = chat("Reply with red or blue.");
    constrained.options.output_constraint =
        OutputConstraint{.kind = OutputConstraintKind::Choice, .choices = {"red", "blue"}};
    const auto choice = engine.generate(engine.prepare(std::move(constrained)), request(8));
    check((choice.content == "red" || choice.content == "blue") && choice.constraint.mask_calls > 0,
          "compiled output mask did not constrain generation");

    auto prefix = read_panel<TokenId>(s8 / "input/prose.i32");
    prefix.resize(32);
    auto raw                        = request(6);
    raw.output.raw                  = true;
    raw.stop.include_model_defaults = false;
    const auto raw_result = engine.generate(engine.prepare_tokens(std::move(prefix)), raw);
    check(raw_result.generated_token_ids.size() == 6 &&
              raw_result.finish_reason == FinishReason::OutputLimit,
          "raw prompt did not reach its exact budget");

    std::vector<PreparedPrompt> panels;
    for (const auto* name : {"prose", "code", "chat"}) {
        panels.push_back(engine.prepare_tokens(
            read_panel<TokenId>(s8 / "input" / (std::string(name) + ".i32"))));
    }
    const auto scores = engine.score_many(
        std::move(panels), {{.skip_tokens = 0}, {.skip_tokens = 0}, {.skip_tokens = 17}});
    std::size_t i = 0;
    for (const auto* name : {"prose", "code", "chat"}) {
        const auto nll    = read_panel<float>(s8 / name / "one/nll.f32");
        const auto top1   = read_s8_top1(s8 / name / "one/topk_ids.npy", nll.size() + 1);
        const auto skip   = i == 2 ? 17U : 0U;
        const auto& score = scores[i++];
        check(score.skip_tokens == skip && score.token_nlls.size() == nll.size() - skip &&
                  score.non_finite == 0,
              "teacher-forced panel extent differs from S8a");
        check(std::ranges::equal(score.argmax_token_ids,
                                 std::span(top1).subspan(skip, nll.size() - skip)),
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
    const auto prepare_fault_prompt = [&](std::size_t row) {
        auto input = chat(prompts[row]);
        // Keep the existing one-chunk numerical profile of this C4-vs-C1
        // diagnostic. Preserve-off closure splits are qualified by reuse-parity.
        input.options.preserve_thinking = true;
        return engine.prepare(std::move(input));
    };
    auto tracked                = request(24);
    tracked.output.raw          = true;
    tracked.output.top_logprobs = 5;
    const auto reference_start  = engine.runtime_stats();
    for (std::size_t row = 0; row < handles.size(); ++row) {
        auto opts                              = row == 2 ? tracked : request(2);
        opts.execution.requested_output_tokens = 2;
        handles[row]                           = engine.submit(prepare_fault_prompt(row), opts);
    }
    GenerationResult compact_reference;
    for (std::size_t row = 0; row < handles.size(); ++row) {
        auto reference_row = handles[row].wait();
        if (row == 2) compact_reference = std::move(reference_row);
    }
    const auto before = engine.runtime_stats();
    check(before.decode_rounds - reference_start.decode_rounds == 1 &&
              before.decode_row_rounds - reference_start.decode_row_rounds == 4 &&
              compact_reference.content_logprobs.size() == 2,
          "missing matched C4 decode reference");
    inject_qsa_failure = true;
    for (std::size_t row = 0; row < handles.size(); ++row) {
        auto opts = row == 2 ? tracked : request(row == 3 ? 128 : 24);
        handles[row] =
            engine.submit(prepare_fault_prompt(row), opts,
                          row == 3 ? OutputDelivery::Streaming : OutputDelivery::TerminalOnly);
    }
    CancelAfterDelta sink;
    const auto cancelled =
        handles.back().wait(&sink, CancellationView([&] { return sink.deltas >= 3; }));
    check(cancelled.finish_reason == FinishReason::Cancelled &&
              !cancelled.generated_token_ids.empty() && cancelled.generated_token_ids.size() < 128,
          "active cancellation failed");
    check(!inject_qsa_failure, "test did not execute a four-row decode");
    bool row_failed = false;
    try {
        (void)handles[1].wait();
    } catch (const RequestError& e) {
        row_failed = std::string_view(e.what()).find("QSA append failed") != std::string_view::npos;
    }
    check(row_failed, "QSA failure did not retire exactly the failed row");
    for (const std::size_t row : {0, 2}) {
        const auto concurrent = handles[row].wait();
        const auto solo =
            engine.generate(prepare_fault_prompt(row), row == 2 ? tracked : request(24));
        // Batch-specific BF16 math can change a near-tied draw later in these sequences.
        const auto ids       = std::span(concurrent.generated_token_ids);
        const auto reference = std::span(solo.generated_token_ids);
        check(ids.size() == 24 && reference.size() >= 8 &&
                  std::ranges::equal(ids.first(8), reference.first(8)),
              "cancellation/row failure changed another row's stable prefix or budget");
        if (row == 2) {
            check(concurrent.content_logprobs.size() == ids.size() &&
                      solo.content_logprobs.size() >= 8,
                  "missing logprobs from the surviving row");
            for (std::size_t p = 1; p < 8; ++p) { // decode, not the prefill sample
                const auto& compact = concurrent.content_logprobs[p];
                const auto& single  = solo.content_logprobs[p];
                if (compact.token != ids[p] || compact.token != single.token ||
                    compact.top_count != 5 || single.top_count != 5 ||
                    compact.top[0].token != compact.token ||
                    std::abs(compact.logprob - single.logprob) >= 0.3F) {
                    std::cerr << "logprob mismatch at " << p << ": selected=" << ids[p]
                              << " compact=" << compact.token << '/' << compact.top[0].token << '/'
                              << compact.logprob << " solo=" << single.token << '/'
                              << single.top[0].token << '/' << single.logprob << '\n';
                    throw std::runtime_error(
                        "decode logprobs after row failure do not match the surviving lane");
                }
            }
            // Compare all ranks on the fault-injected round to the same C4 arithmetic route.
            const auto& actual   = concurrent.content_logprobs[1];
            const auto& expected = compact_reference.content_logprobs[1];
            check(actual.token == expected.token && actual.top_count == expected.top_count &&
                      std::abs(actual.logprob - expected.logprob) < 2e-5F,
                  "C4 fault changed peer logprob");
            for (std::size_t rank = 0; rank < expected.top_count; ++rank) {
                check(actual.top[rank].token == expected.top[rank].token &&
                          std::abs(actual.top[rank].logprob - expected.top[rank].logprob) < 2e-5F,
                      "C4 fault changed peer ranked logprobs");
            }
        }
    }
    const auto after = engine.runtime_stats();
    check(after.decode_row_rounds - before.decode_row_rounds >
                  after.decode_rounds - before.decode_rounds &&
              after.gpu_kv_main_entitled_pages == 0 && after.gpu_kv_main_mapped_pages == 0 &&
              engine.available(),
          "compact decode or settled lane release missing");
    std::cout << "greedy/sampled/p-less/structured/raw/logprobs and C4 row failure/cancellation "
                 "passed; cancelled after "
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
        try {
            (void)handle.wait();
        } catch (const std::runtime_error& e) {
            failed = std::string_view(e.what()).find("sampler produced invalid logits or token") !=
                     std::string_view::npos;
        }
        check(failed, "sampler integrity error did not fail every request");
    }
    check(!inject_sampler_failure && !engine.available() &&
              engine.runtime_stats().committed_decode_tokens == committed_before,
          "sampler failure published a round or left the Engine available");
    std::cout << "sampler integrity failure is Engine-fatal before decode publication\n";
}

void retry_twice(Engine& engine, bool dflash) {
    auto input               = chat("Find the current status.", true);
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"status","parameters":{"type":"object","properties":{}}}})"};
    const auto word_prompt = engine.prepare(chat(" hello"));
    const auto word        = std::ranges::find_if(
        word_prompt.token_ids(), [&](TokenId id) { return engine.token_bytes(id) == " hello"; });
    check(word != word_prompt.token_ids().end(), "missing fixture reasoning word");
    constexpr int reasoning_tokens = 144; // enough funded output to pay for each splice
    std::string reasoning;
    for (int i = 0; i < reasoning_tokens; ++i) reasoning += " hello";
    for (const auto* id : {"first", "second"}) {
        input.messages.push_back(
            {.role              = ChatRole::Assistant,
             .reasoning_content = reasoning,
             .tool_calls        = {{.id = id, .name = "status", .arguments_json = "{}"}}});
        input.messages.push_back(
            {.role = ChatRole::Tool, .parts = {{.text = "unchanged"}}, .tool_call_id = id});
    }
    auto prepared    = engine.prepare(input);
    const auto ids   = prepared.token_ids();
    const auto close = std::ranges::find(ids | std::views::reverse, 248059).base();
    check(close != ids.begin(), "missing tool close fixture");
    const auto open =
        std::ranges::find(std::ranges::subrange(ids.begin(), close) | std::views::reverse, 248058)
            .base();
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
    auto opts                   = request(static_cast<std::uint32_t>(scripted_samples.size() + 64));
    const auto before           = engine.runtime_stats();
    scripted_dflash             = dflash;
    const auto result           = engine.generate(std::move(prepared), opts);
    scripted_dflash             = false;
    const auto after            = engine.runtime_stats();
    const auto expected_samples = scripted_samples.size();
    scripted_samples.clear();
    check(scripted_position == expected_samples &&
              result.finish_reason == FinishReason::StopToken && result.recovery.attempts == 2 &&
              result.recovery.prefill_samples == 2 && result.recovery.discarded_tool_calls == 2 &&
              result.tool_calls.empty() && result.content.find("hello") != std::string::npos,
          "two cold retries did not discard the duplicate calls and publish the replacement");
    std::cout << "duplicate tool cycle recovered with two cold re-prefills\n";
    if (dflash) {
        const auto& stats  = result.speculative;
        const auto rows    = after.decode_row_rounds - before.decode_row_rounds;
        const auto outputs = after.committed_decode_tokens - before.committed_decode_tokens;
        check(stats.enabled && stats.rounds > 10 && stats.rounds + stats.fallback_steps == rows &&
                  stats.accepted_tokens + rows == outputs && stats.accepted_tokens > 0 &&
                  stats.drafted_tokens >= stats.accepted_tokens,
              "DFlash recovery lost speculative work from discarded attempts");
        std::cout << "DFlash retry drafted=" << stats.drafted_tokens
                  << " accepted=" << stats.accepted_tokens << " rounds=" << stats.rounds
                  << " fallback=" << stats.fallback_steps << '\n';
    }
}

void dflash_acceptance(Engine& engine, KvCacheFormat codec) {
    // Upstream dflash_acceptance_cases.h: native chat template, thinking on,
    // greedy with model stops and at most 1,024 outputs per independent prompt.
    constexpr std::array prompts{
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips "
        "in May. How many clips did Natalia sell altogether in April and May? Please reason step "
        "by step, and put your final answer within \\boxed{}.",
        "A store sells pencils at 3 for $0.75 and erasers at 2 for $0.90. Maya buys 18 pencils "
        "and 7 erasers, and pays with a $20 bill. How much change does she receive? Please reason "
        "step by step, and put your final answer within \\boxed{}.",
        "Find all real x such that x^4 - 5x^2 + 4 = 0, and compute the sum of their squares. "
        "Please reason step by step, and put your final answer within \\boxed{}.",
    };
    std::uint64_t rounds = 0, accepted = 0;
    auto opts                        = request(1024);
    opts.stop.include_model_defaults = true;
    for (const auto* prompt : prompts) {
        const auto result = engine.generate(engine.prepare(chat(prompt, true)), opts);
        const auto& s     = result.speculative;
        // A terminal prefix can include accepted drafts but clip the bonus token.
        check(s.enabled && s.rounds > 0 && s.drafted_tokens >= s.accepted_tokens &&
                  !result.generated_token_ids.empty(),
              "math panel did not publish a valid DFlash result");
        rounds += s.rounds;
        accepted += s.accepted_tokens;
        std::cout << "math outputs=" << result.generated_token_ids.size() << " rounds=" << s.rounds
                  << " accepted=" << s.accepted_tokens << '\n';
    }
    check(accepted != 0, "math panel did not exercise an accepted draft");
    const double length = 1.0 + double(accepted) / rounds;
    std::cout << "pooled acceptance length=" << length << '\n';
    // S10b/astra: 1 + 1023 / 209 = 5.895 on AMD NVFP4; allow 0.395 tokens/round.
    // S10b did not measure the full math panel on TQ. Do not transfer the NVFP4 floor.
    if (codec == KvCacheFormat::Nvfp4)
        check(length >= 5.5, "Qwen4 math acceptance below the AMD tap-regression floor");
}

std::array<PreparedPrompt, 2> prepare_foreign(const char* artifact) {
    EngineOptions opts;
    opts.artifact_path = artifact;
    opts.max_context   = 768;
    opts.kv_capacity   = KvCapacityPolicy::explicit_capacity(768);
    Engine producer(opts);
    auto input = chat("Reply with red or blue.");
    input.options.output_constraint =
        OutputConstraint{.kind = OutputConstraintKind::Choice, .choices = {"red", "blue"}};
    return {producer.prepare(input), producer.prepare(std::move(input))};
}

void reject_foreign(Engine& engine, std::array<PreparedPrompt, 2> foreign) {
    const auto rejects = [](auto fn) {
        try {
            fn();
        } catch (const std::invalid_argument& e) {
            return std::string_view(e.what()).find("different target frontend") !=
                   std::string_view::npos;
        }
        return false;
    };
    check(rejects([&] { (void)engine.submit(std::move(foreign[0]), request(0)); }),
          "zero-output submit accepted a foreign prepared prompt");
    check(rejects([&] { (void)engine.score(std::move(foreign[1])); }),
          "scoring accepted a foreign prepared prompt");
    std::cout << "foreign prepared prompts rejected after producer Engine teardown\n";
}

void dflash_transaction(Engine& engine) {
    const std::vector<TokenId> ids(qwen4_real::kProse.begin(), qwen4_real::kProse.begin() + 128);
    auto opts                        = request(20);
    opts.output.raw                  = true;
    opts.stop.include_model_defaults = false;
    opts.output.top_logprobs         = 2;
    const auto before                = engine.runtime_stats();
    std::array<PreparedPrompt, 4> prompts;
    for (auto& prompt : prompts) prompt = engine.prepare_tokens(ids);
    auto failed_input    = ids;
    failed_input.front() = 31415;
    prompts[1]           = engine.prepare_tokens(failed_input);
    std::array<GenerationHandle, 4> handles;
    inject_qsa_failure = true;
    {
        const PrefillSampleGate gate;
        for (std::size_t row = 0; row < handles.size(); ++row) {
            auto row_opts                         = opts;
            row_opts.execution.allow_prefix_reuse = true;
            if (row == 2)
                row_opts.execution.requested_output_tokens = 2; // root-only row in a W8 round
            if (row == 3) row_opts.execution.requested_output_tokens = 128;
            handles[row] =
                engine.submit(std::move(prompts[row]), row_opts,
                              row == 3 ? OutputDelivery::Streaming : OutputDelivery::TerminalOnly);
        }
    }
    CancelAfterDelta sink;
    const auto cancelled =
        handles[3].wait(&sink, CancellationView([&] { return sink.deltas >= 3; }));
    check(cancelled.finish_reason == FinishReason::Cancelled &&
              cancelled.generated_token_ids.size() < 128,
          "DFlash cancellation did not stop publication");
    bool failed = false;
    try {
        (void)handles[1].wait();
    } catch (const RequestError& e) {
        failed = std::string_view(e.what()).find("QSA append failed") != std::string_view::npos;
    }
    check(failed && !inject_qsa_failure,
          "DFlash device status was not isolated to its compact row");
    const auto full    = handles[0].wait();
    const auto clipped = handles[2].wait();
    check(full.generated_token_ids.size() == 20 && clipped.generated_token_ids.size() == 2 &&
              std::ranges::equal(std::span(full.generated_token_ids).first(2),
                                 clipped.generated_token_ids),
          "DFlash clipped/faulted/cancelled peer changed a stable prefix or output budget");
    for (const auto* result : {&full, &clipped}) {
        check(result->content_logprobs.size() == result->generated_token_ids.size(),
              "DFlash lost output logprobs");
        for (std::size_t i = 0; i < result->generated_token_ids.size(); ++i) {
            check(result->content_logprobs[i].token == result->generated_token_ids[i],
                  "DFlash logprob column mismatch");
        }
    }
    const auto after = engine.runtime_stats();
    check(after.committed_decode_tokens - before.committed_decode_tokens ==
                  19 + 1 + cancelled.generated_token_ids.size() - 1 &&
              engine.available() &&
              after.gpu_kv_main_entitled_pages == after.gpu_kv_main_mapped_pages,
          "DFlash publication charged a discarded prefix or left a lifetime entitlement");
    auto retry                              = opts;
    retry.execution.requested_output_tokens = 1;
    retry.execution.allow_prefix_reuse      = true;
    const auto after_fault = engine.generate(engine.prepare_tokens(failed_input), retry);
    check(after_fault.reused_prompt_tokens == 0, "unready QSA image ranked as a reusable prefix");
    std::cout << "DFlash C4: padding status ignored; row-local QSA fault, cancellation and logprob "
                 "alignment passed\n";
}

void fatal_spec_sampler_failure(Engine& engine) {
    // A funded column beyond the sampled walk still belongs to target integrity.
    const std::vector<TokenId> ids(qwen4_real::kProse.begin(), qwen4_real::kProse.begin() + 128);
    std::array<PreparedPrompt, 4> prompts;
    std::array<GenerationHandle, 4> handles;
    auto wide                        = request(64);
    wide.stop.include_model_defaults = false;
    wide.output.raw                  = true;
    for (auto& prompt : prompts) prompt = engine.prepare_tokens(ids);
    late_verifier_engine    = &engine;
    inject_late_spec_status = true;
    {
        const PrefillSampleGate gate;
        for (std::size_t row = 0; row < handles.size(); ++row)
            handles[row] =
                engine.submit(std::move(prompts[row]), wide, OutputDelivery::TerminalOnly);
    }
    for (auto& handle : handles) {
        bool failed = false;
        try {
            (void)handle.wait();
        } catch (const std::runtime_error& e) {
            failed = std::string_view(e.what()).find("sampler produced invalid logits or token") !=
                     std::string_view::npos;
        }
        check(failed, "late verifier integrity error did not fail every request");
    }
    check(!inject_late_spec_status && !engine.available() &&
              engine.runtime_stats().committed_decode_tokens == committed_at_late_verifier,
          "late verifier status committed a round or left the Engine available");
    late_verifier_engine = nullptr;
    std::cout << "DFlash C4: funded status beyond the sampled prefix is Engine-fatal\n";
}

void malformed_tool_publication(Engine& engine, const std::filesystem::path& artifact_path) {
    namespace fi = targets::qwen3::frontend_internal;
    const artifact::Reader reader(artifact_path);
    const auto resource = [&](std::string_view name) {
        const auto bytes = reader.payload(name).data;
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    const fi::Tokenizer tokenizer(
        {.tokenizer_json         = resource("frontend/tokenizer.json"),
         .tokenizer_config_json  = resource("frontend/tokenizer_config.json"),
         .generation_config_json = resource("frontend/generation_config.json")},
        fi::TokenizerMode::Qwen4);
    scripted_samples =
        tokenizer.encode("<tool_call>\n<function=inspect>\n<parameter=payload>\n"
                         "{\"x\":1,\"x\":2}\n</parameter>\n</function>\n</tool_call>");
    auto prompt                      = chat("Inspect the payload.");
    prompt.options.require_tool_call = true;
    prompt.options.tool_jsons        = {
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object","properties":{"payload":{"type":"object","additionalProperties":true}},"required":["payload"],"additionalProperties":false}}})"};
    auto tool                             = engine.prepare(std::move(prompt));
    auto peer                             = engine.prepare_tokens({42});
    auto opts                             = request(128);
    opts.execution.sampling.seed          = kToolScriptSeed;
    constexpr std::uint32_t peer_limit    = 384;
    auto peer_opts                        = request(peer_limit);
    peer_opts.output.raw                  = true;
    peer_opts.stop.include_model_defaults = false;
    scripted_position                     = 0;
    tool_script = tool_script_first = true;
    auto malformed = engine.submit(std::move(tool), opts, OutputDelivery::Streaming);
    auto healthy   = engine.submit(std::move(peer), peer_opts);

    struct Sink final : OutputSink {
        bool started = false, completed = false;

        void publish(OutputDelta delta) override {
            if (!delta.tool_call) return;
            started |= delta.tool_call->kind == ToolCallDeltaKind::Start &&
                       delta.tool_call->name == "inspect";
            completed |= delta.tool_call->kind == ToolCallDeltaKind::Completed;
        }
    } sink;

    bool local = false;
    try {
        (void)malformed.wait(&sink);
    } catch (const RequestError& e) {
        local = e.kind() == RequestErrorKind::Unavailable &&
                std::string_view(e.what()).find("undecodable tool call") != std::string_view::npos;
    }
    const auto samples = scripted_samples.size();
    // Wait for the remaining worker before mutating its read-only fixture.
    check(healthy.wait().generated_token_ids.size() == peer_limit,
          "malformed tool publication disrupted a peer");
    tool_script = false;
    scripted_samples.clear();
    check(local && scripted_position == samples && tool_script_shared_close && sink.started &&
              !sink.completed && engine.available() &&
              engine.generate(engine.prepare_tokens({43}), request(1)).generated_token_ids.size() ==
                  1,
          "malformed tool close escaped its row or became executable");
    std::cout << "duplicate object keys failed only the tool request in a shared decode round\n";

    auto strings                      = chat("Inspect the text.");
    strings.options.require_tool_call = true;
    strings.options.tool_jsons        = {
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false}}})"};
    constexpr std::string_view envelope =
        "<tool_call>\n<function=inspect>\n<parameter=text>\nvalue\n</parameter>\n"
        "</function>\n</tool_call>";
    const auto draft = std::string(envelope) + " Between." + std::string(envelope) + " After." +
                       "<tool_call>\n<function=inspect>\n<parameter=text>\npartial";

    struct Stream final : OutputSink {
        std::string text;
        std::vector<ToolCallDelta> events;

        void publish(OutputDelta delta) override {
            if (delta.tool_call)
                events.push_back(std::move(*delta.tool_call));
            else if (delta.channel == OutputChannel::Content)
                text += delta.text;
        }
    } stream;

    scripted_samples                       = tokenizer.encode(draft);
    opts.execution.requested_output_tokens = static_cast<std::uint32_t>(scripted_samples.size());
    scripted_position                      = 0;
    tool_script = tool_script_first = true;
    const auto result =
        engine.submit(engine.prepare(std::move(strings)), opts, OutputDelivery::Streaming)
            .wait(&stream);
    tool_script = false;
    scripted_samples.clear();
    check(result.finish_reason == FinishReason::OutputLimit && result.tool_calls.size() == 2 &&
              result.content == " Between. After." && stream.text == result.content,
          "Qwen4 lost prose surrounding calls or published an unfinished call");
    std::string third_id, partial;
    for (const auto& event : stream.events) {
        if (event.index != 2) continue;
        if (event.kind == ToolCallDeltaKind::Start) third_id = event.id;
        if (event.kind == ToolCallDeltaKind::Arguments) partial += event.arguments;
        check(event.kind != ToolCallDeltaKind::Completed && !third_id.empty() &&
                  third_id == event.id && event.name == "inspect",
              "interrupted tool event did not retain its provisional header identity");
    }
    check(!stream.events.empty() && stream.events.back().index == 2 &&
              stream.events.back().kind == ToolCallDeltaKind::Incomplete &&
              partial == R"({"text":"partial)",
          "output limit did not interrupt the provisionally streamed call");
}

void dflash_demand_io(Engine& engine) {
    auto opts                        = request(24);
    opts.output.raw                  = true;
    opts.stop.include_model_defaults = false;
    const std::vector<TokenId> ids(qwen4_real::kCode.begin(), qwen4_real::kCode.begin() + 129);
    demand_errors_on_launch = 1;
    const auto retried      = engine.generate(engine.prepare_tokens(ids), opts);
    check(demand_fault_page > 0 && demand_errors_left == 0 && engine.available(),
          "transient demand EIO was not retried transparently");
    const auto baseline = engine.generate(engine.prepare_tokens(ids), opts);
    check(retried.generated_token_ids.size() == 24 &&
              baseline.generated_token_ids == retried.generated_token_ids,
          "demand retry changed the generated tokens");

    const auto committed = engine.runtime_stats().committed_decode_tokens;
    const std::vector<TokenId> cold(qwen4_real::kProse.begin(), qwen4_real::kProse.begin() + 129);
    demand_errors_on_launch = 5;
    bool failed             = false;
    try {
        (void)engine.generate(engine.prepare_tokens(cold), opts);
    } catch (const std::runtime_error& e) {
        failed = std::string_view(e.what()).find("pread at ") != std::string_view::npos;
    }
    check(failed && demand_fault_page > 0 && demand_errors_left.exchange(0) == 2 &&
              !engine.available() && engine.runtime_stats().committed_decode_tokens == committed,
          "persistent demand EIO did not fail the Engine before verification after three reads");
    std::cout << "demand EIO: one-shot retry preserved tokens; persistent fault stopped decode\n";
}

void score_demand_io(Engine& engine) {
    const std::vector<TokenId> ids(qwen4_real::kCode.begin(), qwen4_real::kCode.begin() + 65);
    for (const auto options :
         {ScoreOptions{.schedule = ScoreSchedule::Decode},
          ScoreOptions{.schedule = static_cast<ScoreSchedule>(255)},
          ScoreOptions{.skip_tokens = static_cast<std::uint32_t>(ids.size())}}) {
        bool rejected = false;
        try {
            (void)engine.score(engine.prepare_tokens(ids), options);
        } catch (const std::invalid_argument&) { rejected = true; }
        check(rejected && engine.available(), "caller score validation was not request-local");
    }
    bool cancellation_local = false;
    try {
        std::vector<PreparedPrompt> batch;
        batch.push_back(engine.prepare_tokens(ids));
        (void)engine.score_many(std::move(batch), {ScoreOptions{}},
                                CancellationView([] { return true; }));
    } catch (const RequestError& error) {
        cancellation_local = error.kind() == RequestErrorKind::Cancelled && engine.available();
    }
    check(cancellation_local && engine.score(engine.prepare_tokens(ids)).tokens_scored != 0,
          "score validation or cancellation made the idle Engine unusable");

    // Use a different prompt so the fault lands on a demand miss, not a cached score row.
    const std::vector<TokenId> cold(qwen4_real::kProse.begin(), qwen4_real::kProse.begin() + 129);
    demand_fault_page  = -1;
    demand_errors_left = 5;
    bool failed        = false;
    try {
        (void)engine.score(engine.prepare_tokens(cold));
    } catch (const std::runtime_error& error) {
        failed = std::string_view(error.what()).find("pread at ") != std::string_view::npos;
    }
    check(failed && demand_fault_page > 0 && demand_errors_left.exchange(0) == 2 &&
              !engine.available(),
          "exhausted scoring EIO did not make the Engine unavailable after three reads");
    bool rejected = false;
    try {
        auto unexpected = engine.submit(engine.prepare_tokens({42}), request(1));
    } catch (const RequestError& error) {
        rejected = error.kind() == RequestErrorKind::Unavailable;
    }
    check(rejected, "Engine admitted new generation after a fatal scoring EIO");
    std::cout << "score demand EIO: fatal after three reads; later admission rejected\n";
}

void dflash_publication(Engine& engine) {
    struct Sink final : OutputSink {
        std::string text;
        std::vector<TokenLogprob> records;

        void publish(OutputDelta delta) override {
            check(delta.channel == OutputChannel::Content,
                  "raw streaming used a non-content channel");
            text += delta.text;
            records.insert(records.end(), delta.logprobs.begin(), delta.logprobs.end());
        }
    };

    std::array<GenerationHandle, 2> handles;
    for (std::size_t row = 0; row < handles.size(); ++row) {
        auto o                                 = request(49 + row, false);
        o.execution.sampling.temperature       = 0.7F;
        o.execution.sampling.p_less            = row == 0;
        o.execution.sampling.seed              = 73 + row;
        o.execution.sampling.presence_penalty  = 0.4F;
        o.execution.sampling.frequency_penalty = 0.2F;
        o.output.raw                           = true;
        o.output.top_logprobs                  = 5;
        o.stop.include_model_defaults          = false;
        const auto prompt = std::span(qwen4_real::kProse).subspan(16 * row, 128 + row);
        handles[row]      = engine.submit(engine.prepare_tokens({prompt.begin(), prompt.end()}), o,
                                          OutputDelivery::Streaming);
    }
    for (std::size_t row = 0; row < handles.size(); ++row) {
        Sink sink;
        const auto result = handles[row].wait(&sink);
        const auto& spec  = result.speculative;
        check(result.finish_reason == FinishReason::OutputLimit &&
                  result.generated_token_ids.size() == 49 + row && spec.enabled &&
                  1 + spec.rounds + spec.fallback_steps + spec.accepted_tokens == 49 + row &&
                  spec.accepted_tokens <= spec.drafted_tokens && sink.text == result.content &&
                  sink.records.size() == result.content_logprobs.size() &&
                  sink.records.size() == result.generated_token_ids.size(),
              "DFlash raw streaming, terminal result and committed work disagree");
        for (std::size_t i = 0; i < sink.records.size(); ++i) {
            const auto& a = sink.records[i];
            const auto& b = result.content_logprobs[i];
            check(a.token == result.generated_token_ids[i] && a.token == b.token &&
                      a.logprob == b.logprob && std::isfinite(a.logprob) && a.top_count == 5 &&
                      b.top_count == 5,
                  "streamed logprob not aligned to a committed token");
            for (std::size_t rank = 0; rank < a.top_count; ++rank)
                check(a.top[rank].token == b.top[rank].token &&
                          a.top[rank].logprob == b.top[rank].logprob &&
                          std::isfinite(a.top[rank].logprob),
                      "streamed ranked alternative differs from terminal result");
        }
    }
}

void dflash_stop(Engine& engine) {
    const std::vector<TokenId> prompt(qwen4_real::kCode.begin(), qwen4_real::kCode.begin() + 128);
    auto o                          = request(24);
    o.output.raw                    = true;
    o.stop.include_model_defaults   = false;
    const auto baseline             = engine.generate(engine.prepare_tokens(prompt), o);
    const auto stop                 = baseline.generated_token_ids.at(4);
    auto stopped                    = o;
    stopped.stop.token_ids          = {stop};
    stopped.stop.publish_stop_token = true;
    const auto result               = engine.generate(engine.prepare_tokens(prompt), stopped);
    const auto first                = std::ranges::find(baseline.generated_token_ids, stop);
    check(result.finish_reason == FinishReason::StopToken &&
              std::equal(result.generated_token_ids.begin(), result.generated_token_ids.end(),
                         baseline.generated_token_ids.begin(), first + 1),
          "DFlash published beyond the caller's stop token");
    auto masked = chat("Answer with a JSON object: {\"city\":\"Paris\"}.");
    masked.options.output_constraint =
        OutputConstraint{.kind = OutputConstraintKind::Regex, .source = R"(\{"city":"Paris"\})"};
    o                      = request(32);
    o.output.top_logprobs  = 5;
    const auto constrained = engine.generate(engine.prepare(std::move(masked)), o);
    check(constrained.content == R"({"city":"Paris"})", "masked fixed-DFlash decode failed");
    for (const std::uint32_t limit : {0U, 1U}) {
        auto unsupported                                 = request(limit);
        unsupported.execution.allow_prefix_reuse         = true;
        unsupported.execution.capture_context_checkpoint = true;
        bool rejected                                    = false;
        try {
            (void)engine.generate(engine.prepare_tokens(prompt), unsupported);
        } catch (const std::invalid_argument& e) {
            rejected = std::string_view(e.what()).find("Qwen4 does not support explicit") !=
                       std::string_view::npos;
        }
        check(rejected, "Qwen4 accepted unsupported context checkpoints");
    }
}

void mask_overlap_perf(Engine& engine, std::uint32_t lanes, int k) {
    for (bool masked : {false, true}) {
        const auto prepare = [&](bool restricted) {
            auto input = chat("Write a long article about the history and architecture of Paris.");
            if (restricted)
                input.options.output_constraint =
                    OutputConstraint{.kind = OutputConstraintKind::Regex, .source = R"([ -~\n]*)"};
            return engine.prepare(std::move(input));
        };
        auto opts                              = request(128, false);
        opts.execution.sampling.p_less         = true;
        opts.execution.sampling.temperature    = 1.5F;
        opts.execution.sampling.seed           = 1729;
        opts.stop.include_model_defaults       = false;
        auto warm                              = opts;
        warm.execution.requested_output_tokens = 16;
        (void)engine.generate(prepare(masked), warm);
        std::vector<PreparedPrompt> prompts;
        for (std::uint32_t row = 0; row < lanes; ++row)
            prompts.push_back(prepare(masked && row == 0));
        const auto before = engine.runtime_stats();
        std::vector<GenerationHandle> handles;
        for (auto& prompt : prompts)
            handles.push_back(engine.submit(std::move(prompt), opts, OutputDelivery::TerminalOnly));
        double seconds           = 0;
        std::uint64_t mask_bytes = 0;
        for (auto& handle : handles) {
            const auto result = handle.wait();
            check(result.generated_token_ids.size() == 128,
                  "overlap cohort did not reach the budget");
            seconds = std::max(seconds, result.timings.decode_seconds);
            mask_bytes += result.constraint.mask_upload_bytes;
        }
        const auto after  = engine.runtime_stats();
        const auto rounds = after.decode_rounds - before.decode_rounds;
        const auto rows   = after.decode_row_rounds - before.decode_row_rounds;
        const auto tokens = after.committed_decode_tokens - before.committed_decode_tokens;
        std::cout << "overlap " << (masked ? "masked" : "unmasked") << " C=" << lanes << " K=" << k
                  << " mean_width=" << double(rows) / rounds << " tokens=" << tokens
                  << " mask_bytes=" << mask_bytes << " decode_tok/s=" << tokens / seconds << '\n';
    }
}

void fixed_dflash(Engine& engine, const std::filesystem::path& root, std::uint32_t lanes, int k,
                  bool adaptive = false) {
    for (const char* name : {"prose", "code", "chat"}) {
        auto ids = read_panel<TokenId>(root / "input" / (std::string(name) + ".i32"));
        ids.resize(128);
        const std::string_view panel(name);
        if (panel == "code") {
            // Teacher-force through the ordinary route's exact top-1 tie immediately
            // after this frontier. The independently qualified suffix then starts on
            // the same represented token history at every capture width.
            ids.insert(ids.end(), {580, 4561});
        }
        auto opts       = request(panel == "prose" ? 20 : panel == "code" ? 16 : 6);
        opts.output.raw = true;
        opts.stop.include_model_defaults = false;
        opts.output.top_logprobs         = 2;
        const auto before                = engine.runtime_stats();
        std::vector<GenerationHandle> handles;
        for (std::uint32_t lane = 0; lane < lanes; ++lane)
            handles.push_back(
                engine.submit(engine.prepare_tokens(ids), opts, OutputDelivery::TerminalOnly));
        double seconds         = 0;
        std::uint64_t accepted = 0, drafted = 0, rounds = 0, fallback = 0;
        for (std::size_t row = 0; row < handles.size(); ++row) {
            const auto r = handles[row].wait();
            check(r.generated_token_ids.size() == opts.execution.requested_output_tokens,
                  "fixed-DFlash budget mismatch");
            check(r.speculative.enabled == (k >= 0), "wrong backend at publication");
            if (k >= 0) {
                check(r.speculative.draft_window == static_cast<std::uint32_t>(k) &&
                          r.speculative.accepted_tokens <= r.speculative.drafted_tokens,
                      "fixed-DFlash statistics do not describe the published chain");
                if (!adaptive) {
                    for (int arm = 1; arm < k; ++arm)
                        check(r.speculative.rounds_per_draft[arm] == 0,
                              "fixed width unexpectedly changed");
                }
            }
            accepted += r.speculative.accepted_tokens;
            drafted += r.speculative.drafted_tokens;
            rounds += r.speculative.rounds;
            fallback += r.speculative.fallback_steps;
            seconds = std::max(seconds, r.timings.decode_seconds);
            std::cout << "tokens " << name << ' ' << row;
            for (auto token : r.generated_token_ids) std::cout << ' ' << token;
            std::cout << '\n';
            check(r.content_logprobs.size() == r.generated_token_ids.size(),
                  "missing fixed-DFlash raw logprobs");
            std::cout << "margins " << name << ' ' << row;
            for (std::size_t at = 0; at < r.content_logprobs.size(); ++at) {
                const auto& record = r.content_logprobs[at];
                check(record.token == r.generated_token_ids[at] &&
                          record.top[0].token == record.token,
                      "greedy logprob alignment failed");
                std::cout << ' ' << record.top[0].logprob - record.top[1].logprob;
            }
            std::cout << '\n';
        }
        const auto after        = engine.runtime_stats();
        const auto batch_rounds = after.decode_rounds - before.decode_rounds;
        const auto row_rounds   = after.decode_row_rounds - before.decode_row_rounds;
        const auto tokens       = after.committed_decode_tokens - before.committed_decode_tokens;
        check(tokens == lanes * (opts.execution.requested_output_tokens - 1),
              "decode publication counter mismatch");
        if (k >= 0)
            check(rounds + fallback == row_rounds && accepted + rounds + fallback == tokens,
                  "speculative stats disagree with the executor's published token count");
        std::cout << "fixed " << name << " C=" << lanes << " K=" << k
                  << " row_rounds=" << row_rounds
                  << " mean_width=" << double(row_rounds) / batch_rounds << " accepted=" << accepted
                  << " drafted=" << drafted << " length=" << double(tokens) / row_rounds
                  << " decode_tok/s=" << tokens / seconds << '\n';
    }
    auto input = chat("Answer with a JSON object: {\"city\":\"Paris\"}.");
    input.options.output_constraint =
        OutputConstraint{.kind = OutputConstraintKind::Regex, .source = R"(\{"city":"Paris"\})"};
    auto opts                = request(32);
    opts.output.top_logprobs = 5;
    const auto result        = engine.generate(engine.prepare(std::move(input)), opts);
    check(result.content == R"({"city":"Paris"})", "masked fixed-DFlash decode failed");
    std::cout << "masked";
    for (auto id : result.generated_token_ids) std::cout << ' ' << id;
    std::cout << '\n';
}

std::pair<PromptInput, std::uint32_t> system_chat(Engine& engine, int target, const char* user) {
    auto input = chat(user);
    input.messages.insert(input.messages.begin(),
                          ChatMessage{.role = ChatRole::System, .parts = {{}}});
    int repeats = target - 5;
    for (int attempt = 0; attempt < 4; ++attempt) {
        auto& text = input.messages[0].parts[0].text;
        text.clear();
        for (int i = 0; i < repeats; ++i) text += " river";
        const auto prepared = engine.prepare(input);
        std::vector<std::size_t> offsets;
        std::string rendered;
        for (auto token : prepared.token_ids()) {
            offsets.push_back(rendered.size());
            rendered += engine.token_bytes(token);
        }
        const auto boundary = rendered.find("<|im_start|>user\n");
        const auto found    = std::ranges::find(offsets, boundary);
        check(found != offsets.end(), "renderer did not end the system prompt at a token boundary");
        const auto actual = static_cast<int>(found - offsets.begin());
        if (actual == target) return {std::move(input), static_cast<std::uint32_t>(actual)};
        repeats += target - actual;
    }
    throw std::runtime_error("could not render the requested system frontier");
}

RequestOptions reuse_request(std::uint32_t output = 1, bool read = true, bool write = true) {
    auto opts                         = request(output);
    opts.execution.allow_prefix_reuse = read;
    opts.execution.cache_write        = write;
    opts.output.raw                   = true;
    opts.stop.include_model_defaults  = false;
    return opts;
}

void require_hit(const GenerationResult& hit, const GenerationResult& cold, std::uint32_t count,
                 PrefixReuseSource source,
                 PrefixReusePath path = PrefixReusePath::AppendAtFrontier) {
    if (!(hit.reused_prompt_tokens == count && hit.prefix_reuse_source == source &&
          hit.prefix_reuse_path == path && hit.generated_token_ids == cold.generated_token_ids)) {
        std::cerr << "prefix challenge expected=" << count << ',' << int(source) << ',' << int(path)
                  << " got=" << hit.reused_prompt_tokens << ',' << int(hit.prefix_reuse_source)
                  << ',' << int(hit.prefix_reuse_path)
                  << " next=" << hit.generated_token_ids.front()
                  << " cold=" << cold.generated_token_ids.front() << '\n';
        throw std::runtime_error("Qwen4 exact continuation challenge failed");
    }
}

void replay_at_reused_frontier(Engine& engine) {
    auto input                      = chat("Name two prime numbers.");
    input.options.preserve_thinking = true;
    const auto prompt               = engine.prepare(input);
    const auto ids                  = prompt.token_ids();
    const auto cold = engine.generate(engine.prepare(input), reuse_request(5, false, false));
    (void)engine.generate(engine.prepare_tokens({ids.begin(), ids.end()}), reuse_request());
    const auto typed = engine.generate(engine.prepare(input), reuse_request(5));
    require_hit(typed, cold, ids.size(), PrefixReuseSource::VramResident);
    const auto replay = engine.generate(engine.prepare(input), reuse_request(5));
    require_hit(replay, cold, ids.size(), PrefixReuseSource::VramResident,
                PrefixReusePath::RestoreResponseCheckpoint);
    std::cout << "Raw-token seed, typed exact hit, and response checkpoint replay passed\n";
}

void retained_parity(Engine& engine) {
    const auto& ids = qwen4_real::kProse;
    for (const auto n : {3u, 4u, 5u, 63u, 64u, 65u}) {
        std::vector<TokenId> prefix(ids.begin(), ids.begin() + n);
        prefix.front() = 2000 + n; // independent prefixes across cases
        auto extended  = prefix;
        extended.insert(extended.end(), ids.begin() + n, ids.begin() + n + 5);
        const auto cold =
            engine.generate(engine.prepare_tokens(extended), reuse_request(4, false, false));
        const auto seed  = engine.generate(engine.prepare_tokens(prefix), reuse_request());
        const auto exact = engine.generate(engine.prepare_tokens(prefix), reuse_request());
        require_hit(exact, seed, n, PrefixReuseSource::VramResident);
        // A fork must be able to cross a page/index block without changing the source image.
        const auto fork =
            engine.generate(engine.prepare_tokens(extended), reuse_request(4, true, false));
        require_hit(fork, cold, n, PrefixReuseSource::VramResident);
        const auto again = engine.generate(engine.prepare_tokens(prefix), reuse_request());
        require_hit(again, seed, n, PrefixReuseSource::VramResident);
        auto fork_frontier = extended;
        fork_frontier.insert(fork_frontier.end(), fork.generated_token_ids.begin(),
                             fork.generated_token_ids.end() - 1);
        const auto follow = engine.generate(engine.prepare_tokens(fork_frontier), reuse_request());
        const GenerationResult expected{.generated_token_ids = {cold.generated_token_ids.back()}};
        require_hit(follow, expected, fork_frontier.size(), PrefixReuseSource::VramResident);
        const auto occupy = engine.generate(engine.prepare_tokens(extended), reuse_request(4));
        require_hit(occupy, cold, n, PrefixReuseSource::VramResident);
        const auto rollback = engine.generate(engine.prepare_tokens(prefix), reuse_request());
        require_hit(rollback, seed, n, PrefixReuseSource::VramResident,
                    PrefixReusePath::RestoreTurnRollback);
    }
    // A newer disposable is still the victim ahead of an older original.
    std::vector<TokenId> original_for_reclaim(ids.begin() + 100, ids.begin() + 116);
    auto branch = original_for_reclaim;
    branch.push_back(ids[116]);
    const auto reclaim_seed =
        engine.generate(engine.prepare_tokens(original_for_reclaim), reuse_request());
    (void)engine.generate(engine.prepare_tokens(branch), reuse_request(1, true, false));
    (void)engine.generate(engine.prepare_tokens({1888}), reuse_request());
    const auto reclaim_survivor =
        engine.generate(engine.prepare_tokens(original_for_reclaim), reuse_request());
    require_hit(reclaim_survivor, reclaim_seed, original_for_reclaim.size(),
                PrefixReuseSource::VramResident);
    check(engine.generate(engine.prepare_tokens(branch), reuse_request()).reused_prompt_tokens ==
              original_for_reclaim.size(),
          "newer disposable was not evicted first");

    const auto input = chat("Name two prime numbers.");
    const auto cold  = engine.generate(engine.prepare(input), reuse_request(4, false, false));
    (void)engine.generate(engine.prepare(input), reuse_request(4));
    const auto rewrite = engine.generate(engine.prepare(input), reuse_request(4));
    require_hit(rewrite, cold, engine.prepare(input).summary().prompt_tokens - 1,
                PrefixReuseSource::VramResident, PrefixReusePath::RestoreTurnCheckpoint);
    // Within a tool turn a reply that comes back in other tokens costs only itself: the read
    // prompt before it is still resident.
    // With thinking on the prompt ends at the reply's opener, with it off one token later.
    for (const bool thinking : {false, true}) {
        auto turn =
            chat(thinking ? "Read the file and sum it up." : "Open the file and count.", thinking);
        turn.options.preserve_thinking = false;
        const auto step                = [&](const char* reply, const std::string& result) {
            turn.messages.push_back({.role = ChatRole::Assistant, .parts = {{.text = reply}}});
            turn.messages.push_back({.role = ChatRole::Tool, .parts = {{.text = result}}});
        };
        std::string file;
        for (int i = 0; i < 15; ++i) file += "line " + std::to_string(i) + "\n";
        (void)engine.generate(engine.prepare(turn), reuse_request(4));
        step("I will open the first half.", file);
        const auto read = engine.prepare(turn).summary().prompt_tokens;
        (void)engine.generate(engine.prepare(turn), reuse_request(4));
        step("Now the second half.", "done");
        const auto resumed = engine.generate(engine.prepare(turn), reuse_request(4));
        const auto afresh  = engine.generate(engine.prepare(turn), reuse_request(4, false, false));
        require_hit(resumed, afresh, thinking ? read : read - 1, PrefixReuseSource::VramResident,
                    PrefixReusePath::RestoreTurnRollback);
    }
    // Occupied retained slots are not a score destination without explicit reclamation.
    const auto scored = engine.score(engine.prepare(input), ScoreOptions{});
    check(scored.tokens_scored != 0 && engine.available(),
          "scoring could not acquire a retained lane");
    std::vector<TokenId> recorded(ids.begin() + 200, ids.begin() + 265);
    const auto walk = engine.generate(engine.prepare_tokens(recorded), reuse_request(9));
    recorded.insert(recorded.end(), walk.generated_token_ids.begin(),
                    walk.generated_token_ids.end());
    const auto next_turn = engine.generate(engine.prepare_tokens(recorded), reuse_request());
    check(next_turn.reused_prompt_tokens + 1 == recorded.size(),
          "sampled anchor entered the committed ledger");

    std::vector<TokenId> original(ids.begin() + 300, ids.begin() + 365);
    const auto seed  = engine.generate(engine.prepare_tokens(original), reuse_request());
    auto long_suffix = original;
    long_suffix.insert(long_suffix.end(), ids.begin(), ids.begin() + 150);
    const auto computed  = engine.runtime_stats().computed_prefill_tokens;
    const auto cancelled = engine.generate(
        engine.prepare_tokens(long_suffix), reuse_request(4), nullptr, CancellationView([&] {
            return engine.runtime_stats().computed_prefill_tokens > computed + 4;
        }));
    check(cancelled.finish_reason == FinishReason::Cancelled &&
              cancelled.generated_token_ids.empty() && cancelled.timings.prefill_seconds > 0,
          "occupied suffix prefill cancellation lost its target timing or published a sample");
    const auto rolled_back = engine.generate(engine.prepare_tokens(original), reuse_request());
    require_hit(rolled_back, seed, original.size(), PrefixReuseSource::VramResident);
    std::cout << "VRAM exact/strict/fork/rollback 3/4/5/63/64/65; rewrite, input ledger, "
                 "cancellation and idle scoring passed\n";
}

GenerationResult cancel_at_copy(Engine& engine, std::vector<TokenId> ids, RequestOptions options,
                                RamCopyGate& gate) {
    gate.arm();

    struct ReleaseGate {
        RamCopyGate& gate;

        ~ReleaseGate() { gate.release(); }
    } release{gate};

    auto pending          = engine.submit(engine.prepare_tokens(std::move(ids)), options);
    unsigned cancel_polls = 0;
    auto result           = pending.wait(nullptr, CancellationView([&] {
                                   if (!gate.entered) return false;
                                   // The first true return publishes cancellation. Only unblock the
                                   // stream on the next poll, which is sequenced after that store
                                   // in GenerationHandle::wait.
                                   if (++cancel_polls == 2) gate.release();
                                   return true;
                                         }));
    check(cancel_polls >= 2 && result.finish_reason == FinishReason::Cancelled &&
              result.generated_token_ids.empty(),
          "request did not cancel while the copy was held");
    return result;
}

void require_no_target_work(const GenerationResult& result) {
    check(result.timings.prefill_seconds == 0 && result.timings.decode_seconds == 0 &&
              result.timings.first_token_seconds == 0 && !result.speculative.enabled &&
              result.speculative.rounds == 0 && result.speculative.fallback_steps == 0,
          "pre-start cancellation reported another occupant's target work");
}

void cancel_resident(Engine& engine) {
    const auto& ids = qwen4_real::kProse;
    std::vector<TokenId> source(ids.begin(), ids.begin() + 16);
    const auto seed = engine.generate(engine.prepare_tokens(source), reuse_request(7));
    check(seed.timings.decode_seconds > 0 &&
              seed.speculative.rounds + seed.speculative.fallback_steps > 0,
          "cancellation fixture needs a retained DFlash occupant with completed work");
    source.insert(source.end(), seed.generated_token_ids.begin(),
                  seed.generated_token_ids.end() - 1);
    (void)engine.generate(engine.prepare_tokens({9017}), reuse_request());
    // Reserving two pages for this exact hit forces a save of the peer's page, but
    // must leave the target resident source and its old counters intact until prefill starts.
    const auto load_count = restore_copies.load();
    const auto cancelled  = cancel_at_copy(engine, source, reuse_request(100), save_gate);
    require_no_target_work(cancelled);
    check(cancelled.kv_ram_save_seconds > 0 && restore_copies == load_count,
          "in-place presampling cancellation unexpectedly restored RAM or lost its victim save");
    const GenerationResult expected{.generated_token_ids = {seed.generated_token_ids.back()}};
    require_hit(engine.generate(engine.prepare_tokens(source), reuse_request()), expected,
                source.size(), PrefixReuseSource::VramResident);

    const auto committed = engine.runtime_stats().committed_decode_tokens;
    const auto aborted =
        engine.generate(engine.prepare_tokens({ids.begin() + 16, ids.begin() + 32}),
                        reuse_request(100, false, false), nullptr, CancellationView([&] {
                            return engine.runtime_stats().committed_decode_tokens >= committed + 2;
                        }));
    check(aborted.finish_reason == FinishReason::Cancelled && aborted.timings.prefill_seconds > 0 &&
              aborted.timings.decode_seconds > 0 && aborted.speculative.enabled &&
              aborted.speculative.rounds + aborted.speculative.fallback_steps > 0,
          "aborting a non-retainable executing lane erased its actual work");
    std::cout << "Cancelled resident reservation reports no target work; cancelled decode keeps "
                 "DFlash statistics\n";
}

void ram_parity(Engine& engine) {
    const auto& ids = qwen4_real::kProse;
    for (const auto n : {3u, 4u, 5u, 63u, 64u, 65u}) {
        std::vector<TokenId> prefix(ids.begin(), ids.begin() + n);
        prefix.front() = 3000 + n;
        auto suffix    = prefix;
        suffix.insert(suffix.end(), ids.begin() + n, ids.begin() + n + 5);
        const auto baseline =
            engine.generate(engine.prepare_tokens(suffix), reuse_request(4, false, false));
        const auto first  = engine.generate(engine.prepare_tokens(prefix), reuse_request());
        const auto occupy = engine.generate(engine.prepare_tokens(suffix), reuse_request(4));
        require_hit(occupy, baseline, n, PrefixReuseSource::VramResident);
        (void)engine.generate(engine.prepare_tokens({1000 + static_cast<TokenId>(n)}),
                              reuse_request());
        const auto rollback = engine.generate(engine.prepare_tokens(prefix), reuse_request());
        require_hit(rollback, first, n, PrefixReuseSource::HostRam,
                    PrefixReusePath::RestoreTurnRollback);
        const auto fork =
            engine.generate(engine.prepare_tokens(suffix), reuse_request(4, true, false));
        require_hit(fork, baseline, n, PrefixReuseSource::HostRam);
        const auto again = engine.generate(engine.prepare_tokens(prefix), reuse_request());
        require_hit(again, first, n, PrefixReuseSource::HostRam);
    }
    const auto rewritten = chat("Give an example of a food.");
    const auto cold_rewrite =
        engine.generate(engine.prepare(rewritten), reuse_request(4, false, false));
    (void)engine.generate(engine.prepare(rewritten), reuse_request(4));
    (void)engine.generate(engine.prepare_tokens({789}), reuse_request());
    const auto rewrite = engine.generate(engine.prepare(rewritten), reuse_request(4));
    require_hit(rewrite, cold_rewrite, engine.prepare(rewritten).summary().prompt_tokens - 1,
                PrefixReuseSource::HostRam, PrefixReusePath::RestoreTurnCheckpoint);

    const auto [first, system]                = system_chat(engine, 65, "Name two prime numbers.");
    auto branch                               = first;
    branch.messages.back().parts.front().text = "Name one planet.";
    const auto baseline = engine.generate(engine.prepare(branch), reuse_request(5, false, false));
    (void)engine.generate(engine.prepare(first), reuse_request());
    const auto cached = engine.generate(engine.prepare(branch), reuse_request(5));
    require_hit(cached, baseline, system, PrefixReuseSource::HostRam);
    check(cached.system_prompt_cache_hit_tokens == system, "RAM hit did not use the system entry");
    check(engine.runtime_stats().kv_ram_system_prompt_entries == 1, "system prefix was duplicated");

    std::vector<TokenId> preserved(ids.begin() + 300, ids.begin() + 365);
    const auto original = engine.generate(engine.prepare_tokens(preserved), reuse_request());
    for (auto* gate : {&save_gate, &load_gate}) {
        const auto load_count = restore_copies.load();
        const auto cancelled =
            cancel_at_copy(engine, preserved, reuse_request(8, true, false), *gate);
        require_no_target_work(cancelled);
        const bool during_save = gate == &save_gate;
        check((restore_copies == load_count) == during_save && cancelled.kv_ram_save_seconds > 0 &&
                  (cancelled.kv_ram_load_seconds == 0) == during_save,
              "preservation cancellation launched the wrong DMA or misattributed its copy time");
        const auto survived = engine.generate(engine.prepare_tokens(preserved), reuse_request());
        require_hit(survived, original, preserved.size(), PrefixReuseSource::HostRam);
    }

    const auto fork =
        engine.generate(engine.prepare_tokens(preserved), reuse_request(4, true, false));
    check(fork.prefix_reuse_source == PrefixReuseSource::HostRam && fork.kv_ram_save_seconds > 0 &&
              fork.kv_ram_load_seconds > 0,
          "full-original preservation did not bill both directions");
    const auto captures = engine.runtime_stats().kv_ram_captures;
    const auto restored = engine.generate(engine.prepare_tokens(preserved), reuse_request());
    require_hit(restored, original, preserved.size(), PrefixReuseSource::HostRam);
    check(engine.runtime_stats().kv_ram_captures == captures && restored.kv_ram_save_seconds == 0,
          "evicting the disposable fork captured it to RAM");

    const auto before_score = engine.runtime_stats().kv_ram_save_seconds;
    ScoreResult score;
    const auto idle_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    for (;;) {
        try {
            score = engine.score(engine.prepare_tokens(preserved));
            break;
        } catch (const RequestError& e) {
            // Retirement notifies the consumer before the worker leaves its boundary lock.
            if (e.kind() != RequestErrorKind::Overloaded ||
                std::chrono::steady_clock::now() >= idle_deadline)
                throw;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    check(score.tokens_scored != 0 && engine.runtime_stats().kv_ram_save_seconds > before_score,
          "score did not settle its own save");
    const auto unrelated = engine.generate(engine.prepare_tokens({2121}), reuse_request());
    check(unrelated.kv_ram_save_seconds == 0, "scoring save was billed to the next generation");
    std::cout << "RAM straddles, system LRU, preservation timing and both DMA cancellation "
                 "boundaries passed\n";
}

void reuse_ttft(Engine& engine) {
    const auto [input, system] = system_chat(engine, 16384, "Name two prime numbers.");
    const auto cold            = engine.generate(engine.prepare(input), reuse_request());
    check(cold.reused_prompt_tokens == 0 && cold.timings.first_token_seconds > 0,
          "TTFT cold setup invalid");
    (void)engine.generate(engine.prepare_tokens({330}), reuse_request());
    const auto hit = engine.generate(engine.prepare(input), reuse_request());
    require_hit(hit, cold, system, PrefixReuseSource::HostRam);
    std::cout << "C1 system=16384 cold_ttft_s=" << cold.timings.first_token_seconds
              << " hit_ttft_s=" << hit.timings.first_token_seconds << '\n';
}

struct TierDirectory {
    std::filesystem::path path;

    static std::filesystem::path checked(const std::filesystem::path& dir) {
        const auto path     = std::filesystem::weakly_canonical(std::filesystem::absolute(dir));
        const auto base     = std::filesystem::weakly_canonical("profiles/qwen4");
        const auto relative = path.lexically_relative(base);
        check(!relative.empty() && relative != "." && *relative.begin() != "..",
              "tier scratch must be a subdirectory of profiles/qwen4");
        return path;
    }

    explicit TierDirectory(std::filesystem::path dir) : path(checked(dir)) {
        check(!std::filesystem::exists(path), "tier test requires a fresh directory");
    }

    static TierDirectory temporary() {
        std::filesystem::create_directories("profiles/qwen4");
        auto name = std::filesystem::absolute("profiles/qwen4/real-tier-XXXXXX").string();
        check(::mkdtemp(name.data()) != nullptr, "could not create a Qwen4 tier scratch directory");
        return TierDirectory(std::filesystem::path(name), Created{});
    }

    static void clean(const std::filesystem::path& dir) {
        std::filesystem::remove_all(checked(dir));
    }

    TierDirectory(const TierDirectory&)            = delete;
    TierDirectory& operator=(const TierDirectory&) = delete;

    ~TierDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path, error);
    }

private:
    struct Created {};

    TierDirectory(std::filesystem::path dir, Created) : path(std::move(dir)) {}
};

bool wait_for_tier(const auto& predicate, std::chrono::seconds duration = std::chrono::seconds(8)) {
    const auto deadline = std::chrono::steady_clock::now() + duration;
    while (!predicate() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    return predicate();
}

void require_partial_page_branch(const std::filesystem::path& directory) {
    std::vector<std::array<std::uint64_t, 2>> page_pairs;
    for (const auto& entry : std::filesystem::directory_iterator(directory / "entries")) {
        std::ifstream in(entry.path() / "meta.bin", std::ios::binary);
        std::array<char, 8> magic{};
        in.read(magic.data(), magic.size());
        check(in.good() && std::string_view(magic.data(), magic.size()) == "NIQ4MT01",
              "wrong Qwen4 disk entry format");
        // Qwen4 metadata begins with id and three frontiers. The page-id array
        // follows three hashes, the ledger id and three state-object ids.
        in.seekg(25);
        std::uint32_t rollback = 0;
        in.read(reinterpret_cast<char*>(&rollback), sizeof(rollback));
        if (rollback != 65) continue;
        in.seekg(85);
        std::array<std::uint64_t, 2> pages{};
        in.read(reinterpret_cast<char*>(pages.data()), sizeof(pages));
        check(in.good() && pages[0] && pages[1], "missing branch page records");
        page_pairs.push_back(pages);
    }
    check(page_pairs.size() == 2 && page_pairs[0][0] == page_pairs[1][0] &&
              page_pairs[0][1] != page_pairs[1][1],
          "partial-page branch did not share exactly the complete page");
}

void disk_tiers(EngineOptions o, const TierDirectory& directory, std::string_view scenario) {
    const auto& ids = qwen4_real::kProse;
    std::vector<TokenId> prefix(ids.begin(), ids.begin() + 65), left(prefix), right(prefix);
    left.insert(left.end(), ids.begin() + 70, ids.begin() + 75);
    right.insert(right.end(), ids.begin() + 90, ids.begin() + 96);
    GenerationResult cold_right, cold_cancel, cold_failure;
    {
        Engine engine(o);
        cold_right = engine.generate(engine.prepare_tokens(right), reuse_request(4, false, false));
        cold_cancel =
            engine.generate(engine.prepare_tokens({18201, 19}), reuse_request(1, false, false));
        (void)engine.generate(engine.prepare_tokens({18201, 19}), reuse_request());
        (void)engine.generate(engine.prepare_tokens(prefix), reuse_request());
        const auto occupied = engine.generate(engine.prepare_tokens(left), reuse_request(4));
        check(occupied.reused_prompt_tokens == prefix.size(),
              "occupy did not save the branch head");
        cold_failure        = engine.generate(engine.prepare_tokens({5701}), reuse_request());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (engine.runtime_stats().kv_disk_captures < 2 &&
               std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        const auto s = engine.runtime_stats();
        std::cerr << "disk seed ram=" << s.kv_ram_entry_count
                  << " indexed=" << s.kv_disk_entry_count << " drops=" << s.kv_disk_drops;
        for (std::size_t i = 0; i < s.kv_disk_drop_reasons.size(); ++i)
            if (s.kv_disk_drop_reasons[i])
                std::cerr << ' ' << kv_disk_drop_reason_name(static_cast<KvDiskDropReason>(i))
                          << '=' << s.kv_disk_drop_reasons[i];
        std::cerr << '\n';
        if (scenario == "oversize")
            check(s.kv_disk_captures >= 2 && s.kv_ram_entry_count == 0,
                  "oversize images not durable before unmap");
    }
    {
        Engine engine(o);
        const auto before = engine.runtime_stats();
        const auto branch = engine.generate(engine.prepare_tokens(right), reuse_request(4));
        const auto after  = engine.runtime_stats();
        if (branch.prefix_reuse_source != PrefixReuseSource::HostDisk) {
            std::cerr << "disk restart indexed=" << before.kv_disk_entry_count
                      << " drops=" << before.kv_disk_drops << " -> " << after.kv_disk_drops;
            for (std::size_t i = 0; i < after.kv_disk_drop_reasons.size(); ++i)
                if (after.kv_disk_drop_reasons[i])
                    std::cerr << ' ' << kv_disk_drop_reason_name(static_cast<KvDiskDropReason>(i))
                              << '=' << after.kv_disk_drop_reasons[i];
            std::cerr << '\n';
        }
        require_hit(branch, cold_right, prefix.size(), PrefixReuseSource::HostDisk,
                    PrefixReusePath::RestoreTurnRollback);
        (void)engine.generate(engine.prepare_tokens({5702}), reuse_request());
        check(wait_for_tier([&] { return engine.runtime_stats().kv_disk_captures >= 1; }),
              "branch was not durable");
        require_partial_page_branch(directory.path);
        const auto cancelled = cancel_at_copy(engine, {18201, 19}, reuse_request(), load_gate);
        require_no_target_work(cancelled);
        using Disk = ninfer::targets::qwen3::detail::KVDiskCache;
        Disk::test_fail_next_restore_event_allocation();
        const auto alloc_fallback =
            engine.generate(engine.prepare_tokens({18201, 19}), reuse_request(1, true, false));
        check(!Disk::test_restore_event_allocation_pending() &&
                  alloc_fallback.reused_prompt_tokens == 0 &&
                  alloc_fallback.generated_token_ids == cold_cancel.generated_token_ids,
              "restore event allocation did not fall back cold");
        (void)engine.generate(engine.prepare_tokens({5703}), reuse_request(1, false, false));
        const auto survived = engine.generate(engine.prepare_tokens({18201, 19}), reuse_request());
        require_hit(survived, cold_cancel, 2, PrefixReuseSource::HostDisk);
        // Change a state object after startup validation: the live read must
        // fail closed and the scheduler retry the identical request cold.
        for (const auto& file : std::filesystem::recursive_directory_iterator(directory.path)) {
            if (!file.is_regular_file() || file.path().extension() != ".pack" ||
                file.path().parent_path().filename() != "state")
                continue;
            std::ofstream stream(file.path(), std::ios::binary | std::ios::trunc);
            check(stream.good(), "failed to damage the test state pack");
        }
        const auto fallback = engine.generate(engine.prepare_tokens({5701}), reuse_request());
        check(fallback.reused_prompt_tokens == 0 &&
                  fallback.generated_token_ids == cold_failure.generated_token_ids &&
                  engine.runtime_stats().kv_disk_drops > 0,
              "failed restore did not establish a cold continuation");
    }
    std::cout << "disk restart, partial-page branch, cancelled restore and damaged-state fallback "
                 "passed: "
              << scenario << '\n';
}

void disk_identity(EngineOptions o) {
    const TierDirectory directory(o.kv_disk_location);
    {
        Engine engine(o);
        (void)engine.generate(engine.prepare_tokens({1901, 90}), reuse_request());
    }
    const auto read = [](const std::filesystem::path& path) {
        std::ifstream stream(path, std::ios::binary);
        check(stream.good(), "cannot inspect disk identity fixture");
        return std::string(std::istreambuf_iterator<char>(stream), {});
    };
    const auto fingerprint = directory.path / "FINGERPRINT";
    const auto manifest    = directory.path / "MANIFEST";
    const auto sentinel    = directory.path / "tmp" / "mismatch-must-not-clean";
    const auto original    = read(fingerprint);
    const auto indexed     = read(manifest);
    std::ofstream(sentinel) << "keep";
    const auto reject = [&](const EngineOptions& changed, std::string_view mismatch) {
        const auto before = read(fingerprint);
        bool refused      = false;
        try {
            Engine engine(changed);
        } catch (const std::runtime_error& e) {
            refused = std::string_view(e.what()).find("KV disk fingerprint mismatch") !=
                      std::string_view::npos;
        }
        check(refused && read(fingerprint) == before && read(manifest) == indexed &&
                  read(sentinel) == "keep",
              "mismatched disk profile wrote or cleaned the store");
        std::cout << "fingerprint rejected without writes: " << mismatch << '\n' << std::flush;
    };
    auto changed = o;
    changed.kv_cache_format =
        o.kv_cache_format == KvCacheFormat::Nvfp4 ? KvCacheFormat::TqK4V3 : KvCacheFormat::Nvfp4;
    reject(changed, "codec");
    changed                         = o;
    changed.qwen4.qsa_select_budget = 1024;
    reject(changed, "QSA select budget");
    changed                                 = o;
    changed.qwen4.expert_prefill_activation = ExpertPrefillActivation::A8;
    reject(changed, "A16/A8");
    changed             = o;
    changed.speculative = {};
    reject(changed, "active companion/backend");
    auto foreign                 = original;
    const std::string_view field = "frontend/chat_template.jinja:";
    const auto at                = foreign.find(field);
    check(at != std::string::npos, "template digest missing from durable profile");
    auto& digit = foreign.at(at + field.size());
    digit       = digit == '0' ? '1' : '0';
    std::ofstream(fingerprint, std::ios::binary | std::ios::trunc)
        .write(foreign.data(), foreign.size());
    reject(o, "template resource digest");
}

void disk_overlap(EngineOptions o, const TierDirectory& directory) {
    o.kv_disk_location = directory.path / "cache";
    std::filesystem::create_directories(directory.path);
    o.qwen4.speculation_log =
        o.speculative.adaptive_draft ? directory.path / "timing.jsonl" : std::filesystem::path{};
    const auto decode_during_spill = [&](bool fail_copy) {
        Engine engine(o);
        (void)engine.generate(engine.prepare_tokens(std::vector<TokenId>(65, 501)),
                              reuse_request());
        auto long_request                        = reuse_request(200, false, false);
        long_request.stop.include_model_defaults = false;
        long_request.output.raw                  = true;
        auto donor =
            engine.submit(engine.prepare_tokens({441}), long_request, OutputDelivery::TerminalOnly);
        check(wait_for_tier([&] { return engine.runtime_stats().decode_ready_requests == 1; }),
              "no decode donor");
        if (fail_copy)
            inject_direct_copy_oom = true;
        else
            direct_gate.arm();
        struct Release {
            ~Release() { direct_gate.release(); }
        } release;
        auto pending = engine.submit(engine.prepare_tokens({442}), reuse_request());
        if (!fail_copy) {
            check(wait_for_tier([&] { return direct_gate.entered.load(); }),
                  "direct spill never held the immutable source");
            const auto before = engine.runtime_stats();
            const bool moved  = wait_for_tier([&] {
                return engine.runtime_stats().committed_decode_tokens >
                       before.committed_decode_tokens + 2;
            });
            direct_gate.release();
            check(moved, "direct spill stalled an unrelated decode lane");
        }
        check(pending.wait().generated_token_ids.size() == 1 &&
                  donor.wait().generated_token_ids.size() == 200 && engine.available(),
              "oversize copy affected a request lifetime");
        const auto stats = engine.runtime_stats();
        if (fail_copy) {
            const auto reason = static_cast<std::size_t>(KvDiskDropReason::SpillFailed);
            check(!inject_direct_copy_oom.exchange(false) && stats.kv_disk_drop_reasons[reason] > 0,
                  "a drained direct spill OOM did not stay optional");
        } else {
            check(stats.kv_disk_captures == 1, "oversize ticket was not published exactly once");
        }
    };
    decode_during_spill(false);
    if (!o.qwen4.speculation_log.empty()) {
        std::ifstream timing(o.qwen4.speculation_log);
        bool clean = false, overlapped = false;
        for (std::string line; std::getline(timing, line);) {
            if (line.find("\"event\":\"timing\"") == std::string::npos) continue;
            clean |= line.find("\"copy_overlap\":false") != std::string::npos;
            overlapped |= line.find("\"copy_overlap\":true") != std::string::npos;
        }
        check(clean && overlapped, "adaptive timing did not distinguish clean and disk-DMA rounds");
    }
    std::cout << "decode progressed while a direct spill D2H was held\n";

    o.kv_disk_location = directory.path / "oom-cache";
    o.qwen4.speculation_log.clear();
    decode_during_spill(true);
}

void idle_tiers(EngineOptions o) {
    namespace q4 = ninfer::targets::qwen4;
    {
        DeviceContext device(o.device);
        const auto e = q4::idle_extent_pages(o.kv_cache_format);
        LayoutBuilder b;
        const auto spec = plan_paged_kv_pool(b, {2 * e + 3, e + 8, 4, {{DType::BF16, 1, 1}}});
        DeviceBuffer data(b.finish(256));
        PagedKVPool pool({data.data(), data.size()}, spec);
        auto low = pool.reserve(3);
        low.materialize_pages(3);
        auto first = pool.reserve(1);
        first.materialize_pages(1);
        auto middle = pool.reserve(e - 1);
        middle.materialize_pages(e - 1);
        auto second = pool.reserve(1);
        second.materialize_pages(1);
        middle.release();
        check(pool.free_pages() / e == 1 && !q4::free_whole_extents(pool, o.kv_cache_format),
              "fragmented whole extents counted as lendable");
        first.release();
        check(q4::free_whole_extents(pool, o.kv_cache_format) == 1,
              "released extent not discovered");
        second.release();
        check(q4::free_whole_extents(pool, o.kv_cache_format) == 2,
              "low remainder shifted extent alignment");
        std::cout << "fragmented extent check passed: " << e << " pages\n";
    }

    Engine engine(o);
    (void)engine.generate(engine.prepare_tokens({221}), reuse_request(1, true, false));
    const auto original =
        engine.generate(engine.prepare_tokens(std::vector<TokenId>(65, 222)), reuse_request());
    check(wait_for_tier([&] { return engine.runtime_stats().gpu_kv_main_mapped_pages == 2; }),
          "disposable idle lane was not released without ingress");
    check(engine.runtime_stats().kv_ram_captures == 0, "disposable lane was captured");
    save_gate.arm();

    struct Release {
        ~Release() { save_gate.release(); }
    } release;

    (void)engine.generate(engine.prepare_tokens({223}), reuse_request());
    check(wait_for_tier([&] { return save_gate.entered.load(); }),
          "retained expiry did not start without ingress");
    check(engine.runtime_stats().gpu_kv_main_mapped_pages == 3,
          "idle expiry unmapped before D2H completed");
    save_gate.release();
    check(wait_for_tier([&] { return engine.runtime_stats().gpu_kv_main_mapped_pages == 1; }),
          "fenced expiry did not release oldest lane or released the newest");
    const auto restored =
        engine.generate(engine.prepare_tokens(std::vector<TokenId>(65, 222)), reuse_request());
    require_hit(restored, original, 65, PrefixReuseSource::HostRam);
    std::cout
        << "no-ingress idle expiry, newest exemption, disposable release and fenced unmap passed\n";
}

void disk_safety(EngineOptions o, std::string_view route) {
    using namespace ninfer::runtime;
    namespace q4 = ninfer::targets::qwen4_35b_a3b;
    const TierDirectory directory(o.kv_disk_location);
    artifact::Reader reader(o.artifact_path);
    DeviceContext device(o.device);
    auto loaded  = targets::construct_target(o, device, reader, targets::TargetKind::Qwen4_35B_A3B);
    auto& target = *std::get<std::unique_ptr<q4::Instance>>(loaded.active);
    auto& program = *target.program;
    const ResolvedExecutionOptions greedy{.sampling                = {.temperature = 0.0F},
                                          .requested_output_tokens = 1};
    const auto prepare = [&](TokenId token, std::size_t n = 1) {
        return target.loaded->frontend.prepare_tokens(std::vector<TokenId>(n, token), true);
    };
    const auto open = [&](std::uint32_t lane, auto prompt) {
        const auto base = program.plan_request_base(prompt, greedy);
        auto plan       = program.plan_request_for_lane(lane, prompt, base);
        auto step       = program.start_prefill_lane(lane, std::move(prompt), std::move(plan), {},
                                                     nullptr, false);
        while (!step.complete) step = program.advance_prefill_lane(lane, false);
        program.resolve_prefill_lane(lane, false);
        check(program.retain_reusable_lane(lane), "could not retain disk-safety fixture");
    };
    const auto match = [&](const auto& prompt) {
        return program.plan_disk_reuse(prompt, program.plan_request_base(prompt, greedy))
            .summary()
            .disk_entry_id;
    };
    const auto stats = [&] {
        return program.try_kv_disk_snapshot().value_or(targets::qwen3::detail::KvDiskSnapshot{});
    };
    const auto expire = [&](std::uint32_t lane) {
        check(wait_for_tier([&] {
                  if (const auto expired = program.expire_idle_lane())
                      check(*expired == lane, "wrong lane expired");
                  return !program.has_retained_lane(lane);
              }),
              "idle maintenance failed to settle its victim");
    };
    if (route == "oversize") {
        open(0, prepare(501, 65));
        const auto original = prepare(501, 65);
        (void)program.capture_retained_lane(0, nullptr, true, nullptr, {});
        const auto removed = match(original);
        check(removed && program.has_retained_lane(0),
              "direct spill did not persist beside its resident source");
        program.invalidate_disk_entry(removed);
        check(wait_for_tier([&] { return stats().entry_count == 0; }),
              "persisted entry was not evicted");

        // A foreground fork makes the old source the newest idle lane again.
        open(1, prepare(502));
        auto disposable        = greedy;
        disposable.cache_write = false;
        const auto plan        = program.plan_request_for_lane(
            0, original, program.plan_request_base(original, disposable));
        check(plan.summary().reusable_prompt_tokens == 65, "fixture did not plan a resident fork");
        program.fork_retained_lane(2, 0, plan);
        program.abort_lane(2);
        check(program.retained_lane_precedes(1, 0), "foreground fork did not refresh the source");
        expire(1);
        check(program.has_retained_lane(0) && !match(original),
              "fork source expired at its former deadline");
        open(1, prepare(503));
        expire(0);
        check(match(original) && match(original) != removed,
              "idle expiry trusted an evicted direct spill instead of preserving its image again");
        std::cout << "idle re-spill after disk eviction and foreground fork recency: PASS\n";
        return;
    }

    open(0, prepare(504));
    std::uint64_t captured = 0;
    check(program.capture_retained_lane(0, &captured, false, nullptr, {}) && captured,
          "ordinary retention did not capture RAM");
    program.abort_lane(0);
    if (route == "credit") {
        check(wait_for_tier([&] { return stats().drops > 0; }) && !match(prepare(504)),
              "fixture did not leave a non-durable, spill-eligible ordinary RAM entry");
        check(wait_for_tier([&] {
                  return program.reserve_suspension_credit(5, o.kv_ram_capacity_bytes - 4096);
              }) &&
                  program.kv_ram_snapshot().entry_count == 0,
              "credit did not retire the ordinary RAM entry");
        program.release_suspension_credit(5);
        bool reported = false;
        program.shutdown_kv_tiers({.callback = [&](std::string_view phase, auto, auto total) {
            if (phase != "kv-disk save cache entries") return;
            reported = true;
            check(total == 0, "shutdown still planned disk writes for a credit-retired RAM entry");
        }});
        check(reported && !stats().entry_count, "suspension credit entered the disk index");
        std::cout << "credit-retired RAM bookkeeping removed before shutdown: PASS\n";
        return;
    }
    check(wait_for_tier([&] { return match(prepare(504)) != 0; }),
          "ordinary RAM capture did not write behind with idle permission still off");
    program.discard_ram_capture(captured);
    open(0, prepare(505));
    open(1, prepare(506));
    program.set_cache_idle(true);
    save_gate.arm();

    struct Release {
        ~Release() { save_gate.release(); }
    } release;

    check(wait_for_tier([&] {
              (void)program.expire_idle_lane();
              return save_gate.entered.load();
          }),
          "idle write-behind capture did not start");
    check(!match(prepare(505)) && program.has_retained_lane(0),
          "idle capture published during held D2H");
    save_gate.release();
    expire(0);
    check(wait_for_tier([&] { return match(prepare(505)) != 0; }),
          "released idle RAM claim did not rearm write-behind without ingress or shutdown");
    const auto durable = stats().entry_count;
    check(program.kv_ram_snapshot().entry_count == 1, "anchor fixture lacks its ordinary victim");
    auto input = chat("Name one river.");
    input.messages.insert(
        input.messages.begin(),
        ChatMessage{.role  = ChatRole::System,
                    .parts = {{.text = "Reply concisely and give no explanation."}}});
    targets::qwen3::frontend_internal::EncodedHistoryCache history;
    auto system = targets::qwen3::EncodedHistoryPrepare::prepare(target.loaded->frontend, input,
                                                                 history, true);
    check(targets::qwen3::PreparedPromptAccess::view(system).system_prompt_frontier.has_value(),
          "fixture has no rendered system frontier");
    open(0, std::move(system));
    program.wait_kv_ram_copies();
    const auto ram  = program.kv_ram_snapshot();
    const auto disk = stats();
    if (ram.system_prompt_entries != 1 || ram.entry_count != 1 || disk.entry_count != durable) {
        std::cerr << "anchor ram=" << ram.entry_count << '/' << ram.system_prompt_entries
                  << " captures=" << ram.captures << " evictions=" << ram.evictions
                  << " drops=" << ram.drops << " disk=" << disk.entry_count << '/' << durable
                  << '\n';
    }
    check(ram.system_prompt_entries == 1 && ram.entry_count == 1 && disk.entry_count == durable &&
              match(prepare(505)),
          "system anchor did not reclaim the ordinary disk-durable RAM victim or entered the disk "
          "index itself");
    std::cout << "ordinary and idle write-behind, anchor reclaim of durable ordinary RAM: PASS\n";
}

void disk_ttft(EngineOptions o) {
    const TierDirectory directory(o.kv_disk_location);
    GenerationResult cold, ram;
    PromptInput input;
    std::uint32_t system = 0, total = 0;
    {
        Engine engine(o);
        auto fixture = system_chat(engine, 16384, "Name two prime numbers.");
        input        = std::move(fixture.first);
        system       = fixture.second;
        total        = engine.prepare(input).summary().prompt_tokens;
        cold         = engine.generate(engine.prepare(input), reuse_request());
        (void)engine.generate(engine.prepare_tokens({330}), reuse_request());
        ram = engine.generate(engine.prepare(input), reuse_request());
        check(ram.prefix_reuse_source == PrefixReuseSource::HostRam &&
                  ram.reused_prompt_tokens >= system &&
                  ram.generated_token_ids == cold.generated_token_ids,
              "16K RAM hit did not preserve output");
    }
    Engine engine(o);
    const auto disk = engine.generate(engine.prepare(input), reuse_request());
    check(disk.prefix_reuse_source == PrefixReuseSource::HostDisk &&
              disk.reused_prompt_tokens >= system &&
              disk.generated_token_ids == cold.generated_token_ids,
          "16K disk restart hit did not preserve output");
    std::cout << "system=" << system << " total=" << total
              << " cold_ttft_s=" << cold.timings.first_token_seconds
              << " ram_ttft_s=" << ram.timings.first_token_seconds
              << " disk_ttft_s=" << disk.timings.first_token_seconds
              << " ram_reused=" << ram.reused_prompt_tokens
              << " disk_reused=" << disk.reused_prompt_tokens << '\n';
}

void require_live_counts(std::span<const TokenId> generated) {
    const auto* saved = last_saved_counts.exchange(nullptr);
    check(saved != nullptr, "live copy did not store sampling counts");
    std::vector<std::int32_t> expected(kSavedCounts);
    for (auto id : generated) ++expected.at(id);
    check(std::ranges::equal(expected, std::span(saved, kSavedCounts)),
          "live sampler state differs from the published token history");
}

// Physical lane changes without changing the numerical route: both requests use
// the same compact row order, inputs, seed, arm, budgets and softmax/logprob kernels.
void live_state(const EngineOptions& o) {
    using namespace ninfer::runtime;
    namespace q4 = ninfer::targets::qwen4_35b_a3b;
    artifact::Reader reader(o.artifact_path);
    DeviceContext device(o.device);
    auto loaded  = targets::construct_target(o, device, reader, targets::TargetKind::Qwen4_35B_A3B);
    auto& target = *std::get<std::unique_ptr<q4::Instance>>(loaded.active);
    auto& program       = *target.program;
    const auto& ids     = qwen4_real::kProse;
    const auto initial  = program.kv_gpu_snapshot().main;
    const auto retained = program.kv_ram_snapshot();
    check(program.chunked_execution_enabled() &&
              !program.reserve_suspension_credit(99, retained.capacity_bytes + 1) &&
              program.kv_ram_snapshot().used_bytes == retained.used_bytes &&
              program.kv_gpu_snapshot().main.entitled_pages == initial.entitled_pages,
          "failed live RAM credit changed ownership");

    const bool adaptive = o.speculative.backend == SpeculativeBackend::DFlash;
    const auto prepare  = [&](std::size_t n) {
        return target.loaded->frontend.prepare_tokens({ids.begin(), ids.begin() + n}, true);
    };
    const auto start = [&](std::uint32_t lane, const ResolvedExecutionOptions& execution,
                           std::uint32_t n = 63, std::uint32_t reuse = 0,
                           PrefixReusePath path = PrefixReusePath::FullReset) {
        auto prompt     = prepare(n);
        const auto base = program.plan_request_base(prompt, execution);
        auto plan       = program.plan_request_for_lane(lane, prompt, base);
        check(plan.summary().reusable_prompt_tokens == reuse &&
                  plan.summary().disk_reuse_path == path,
              "live fixture did not select its expected prefix head");
        const auto prefill = program.start_prefill_lane(lane, std::move(prompt), std::move(plan),
                                                        {}, nullptr, false);
        check(prefill.complete && prefill.processed_prompt_tokens == n - reuse &&
                  prefill.round.tokens.size() == 1,
              "live fixture prefill did not publish exactly one root");
        const auto sample =
            std::pair{prefill.round.tokens.front(), prefill.round.logprobs.token_logprobs.front()};
        program.resolve_prefill_lane(lane, false);
        return sample;
    };

    {
        ResolvedExecutionOptions execution{
            .requested_output_tokens = 2, .reservation_window_tokens = 1, .token_logprobs = true};
        execution.sampling.temperature = 0;
        (void)start(0, execution, 62);
        check(program.retain_reusable_lane(0), "could not seed credit fixture");
        const auto exact = prepare(62), longer = prepare(63);
        const auto base       = program.plan_request_base(longer, execution);
        const auto exact_base = program.plan_request_base(exact, execution);
        const auto cold = program.plan_request_for_lane(3, longer, base).summary().suspension_bytes;
        const auto suffix =
            program.plan_request_for_lane(0, longer, base).summary().suspension_bytes;
        check(suffix > cold &&
                  program.plan_request_for_lane(0, exact, exact_base).summary().suspension_bytes ==
                      exact_base.summary().suspension_bytes,
              "resident credit charged the wrong checkpoint heads");
        std::uint64_t prefix = 0;
        bool deferred        = false;
        check(program.capture_retained_lane(0, &prefix, false, &deferred, {}) && prefix,
              "could not seed RAM credit fixture");
        program.wait_kv_ram_copies();
        const auto ram_exact  = program.plan_ram_reuse(exact, exact_base).summary();
        const auto ram_suffix = program.plan_ram_reuse(longer, base).summary();
        check(ram_exact.ram_entry_id == prefix && ram_suffix.ram_entry_id == prefix &&
                  ram_exact.suspension_bytes == exact_base.summary().suspension_bytes &&
                  ram_suffix.suspension_bytes == suffix,
              "RAM credit charged the wrong checkpoint heads");
        program.discard_ram_capture(prefix);
        check(program.reserve_suspension_credit(98, retained.capacity_bytes - cold - 4096) &&
                  !program.reserve_suspension_credit(99, suffix) &&
                  program.reserve_suspension_credit(99, cold),
              "one-output cold admission required unreachable rollback credit");
        (void)start(3, execution);
        program.abort_lane(3);
        program.abort_lane(0);
        program.release_suspension_credit(99);
        program.release_suspension_credit(98);
    }
    for (const bool sampled : {false, true}) {
        ResolvedExecutionOptions execution{
            .requested_output_tokens = 130, .allow_prefix_reuse = sampled, .token_logprobs = true};
        execution.sampling = {.temperature       = sampled ? 0.7F : 0.0F,
                              .top_k             = 20,
                              .top_p             = 0.95F,
                              .presence_penalty  = 1.6F,
                              .frequency_penalty = 0.6F,
                              .seed              = 1729};
        std::pair<TokenId, float> checkpoint_root{}, cold_root{};
        if (sampled) {
            cold_root = start(3, execution);
            program.abort_lane(3);
            checkpoint_root = start(0, execution, 62);
            check(start(1, execution, 62) == checkpoint_root && program.retain_reusable_lane(0) &&
                      program.retain_reusable_lane(1),
                  "could not seed writable suffix fixture");
        }
        const auto path  = sampled ? PrefixReusePath::AppendAtFrontier : PrefixReusePath::FullReset;
        const auto reuse = sampled ? 62U : 0U;
        const auto root_sample = start(0, execution, 63, reuse, path);
        check(start(1, execution, 63, reuse, path) == root_sample,
              "matched lanes disagreed before suspension");
        std::vector<TokenId> generated{root_sample.first};
        std::array<std::uint32_t, 2> members{0, 1};
        const auto step = [&](std::uint32_t budget = 8, bool reject = false) {
            const std::array<RoundBudget, 2> budgets{{{budget}, {budget}}};
            const auto batch = program.decode_batch(members, budgets);
            const auto count = batch.row_counts[0];
            check(count > 0 && count == batch.row_counts[1],
                  "matched live/control lanes disagreed on verified width");
            for (int i = 0; i < count; ++i) {
                const auto a = static_cast<std::size_t>(i), b = a + batch.row_stride;
                check(batch.tokens[a] == batch.tokens[b] &&
                          batch.logprobs.token_logprobs[a] == batch.logprobs.token_logprobs[b],
                      "live/control token or selected logprob differs on the matched route");
                if (!reject) generated.push_back(batch.tokens[a]);
            }
            const auto kept = reject ? 0U : std::uint32_t(count);
            const std::array accepted{kept, kept};
            constexpr std::array<std::uint8_t, 2> flags{}, rejected{1, 1};
            program.resolve_pending_batch(members, accepted, flags, flags,
                                          reject ? rejected : flags);
        };
        AdaptiveDraftState trained;
        if (adaptive && sampled) {
            const auto has_exposure = [](const auto& state) {
                return std::ranges::any_of(state.hazard_exposure,
                                           [](float exposure) { return exposure > 0; });
            };
            // Resolve complete walks, not just their roots. Compare the request-local
            // posterior itself; a common batch arm cannot establish preservation.
            for (int i = 0; i < 48 && !has_exposure(trained); ++i) {
                step();
                trained = program.adaptive_draft_evidence_lane(0);
            }
            check(trained.law == AdaptiveDraftLaw::Sampled && has_exposure(trained),
                  "adaptive suspension fixture did not train a request posterior");
        } else if (adaptive) {
            step(8, true); // verify across the boundary without committing past position 63
        }
        const auto consumed = static_cast<std::uint32_t>(generated.size());
        check(!program.shrink_window(0, program.plan_window(0, consumed)),
              "shrink accepted a window with no room for the unappended anchor");
        const auto small = program.plan_window(0, consumed + 1);
        if (adaptive && !sampled)
            check(small.admission.main_kv_pages == 2,
                  "speculative verify did not map the second page at frontier 63");
        check(program.shrink_window(0, small) && program.kv_gpu_snapshot().main.entitled_pages ==
                                                     3 + small.admission.main_kv_pages,
              "window shrink did not preserve exactly the mapped-page floor");
        const auto mapped_before  = program.kv_gpu_snapshot().main.mapped_pages;
        const std::uint64_t owner = sampled ? 2 : 1;
        check(program.reserve_suspension_credit(owner, small.suspension_bytes) &&
                  program.start_suspend(0, owner),
              "could not start funded live capture");
        program.wait_kv_ram_copies();
        if (sampled) require_live_counts(generated);
        program.finish_suspend(0, owner);
        check(program.kv_ram_snapshot().entry_count == retained.entry_count &&
                  program.kv_gpu_snapshot().main.entitled_pages == 3,
              "park did not release GPU entitlement or indexed a live image");
        const auto peer_mapped = program.kv_gpu_snapshot().main.mapped_pages;
        auto restored          = program.plan_suspended_window(owner, consumed + 1);
        check(restored.admission.main_kv_pages == small.admission.main_kv_pages &&
                  program.start_resume(2, owner, restored),
              "cross-lane resume lost the mapped-page floor");
        program.wait_kv_ram_copies();
        program.finish_resume(2, owner);
        const auto mapped_after = program.kv_gpu_snapshot().main.mapped_pages;
        check(mapped_after == mapped_before &&
                  (!adaptive || sampled || mapped_after - peer_mapped == 2),
              "restore did not materialize the saved mapped-page floor");
        if (adaptive && sampled) {
            const auto evidence = program.adaptive_draft_evidence_lane(2);
            check(evidence.law == trained.law &&
                      evidence.hazard_exposure == trained.hazard_exposure &&
                      evidence.hazard_failures == trained.hazard_failures,
                  "live restore reset trained draft evidence");
        }
        program.release_suspension_credit(owner);
        members[0] = 2;
        step(1); // Consume the useful output in the shrunken window before growing it.
        const auto grown  = program.plan_window(2, 130);
        const auto mapped = program.kv_gpu_snapshot().main.mapped_pages;
        check(program.grant_window(2, grown) &&
                  program.kv_gpu_snapshot().main.mapped_pages == mapped,
              "window growth materialized unfunded work");
        for (int i = 0; i < 12; ++i) step();

        if (sampled) {
            // Migrate the control too, then prove its restored rollback is usable.
            const std::uint64_t checkpoint_owner = 3;
            const auto window                    = program.plan_window(1, 130);
            check(program.reserve_suspension_credit(checkpoint_owner, window.suspension_bytes) &&
                      program.start_suspend(1, checkpoint_owner),
                  "could not save writable suffix checkpoint");
            program.wait_kv_ram_copies();
            program.finish_suspend(1, checkpoint_owner);
            const auto resume = program.plan_suspended_window(checkpoint_owner, 130);
            check(program.start_resume(3, checkpoint_owner, resume),
                  "could not load writable suffix checkpoint");
            program.wait_kv_ram_copies();
            program.finish_resume(3, checkpoint_owner);
            program.release_suspension_credit(checkpoint_owner);
            check(program.retain_reusable_lane(3) &&
                      start(3, execution, 62, 62, PrefixReusePath::RestoreTurnRollback) ==
                          checkpoint_root,
                  "live checkpoint reuse differed from its original token and logprob");
            program.abort_lane(3);
        }

        // Exercise both partial-DMA cancellation paths on the already migrated lane.
        auto& gate       = sampled ? load_gate : save_gate;
        const auto again = program.plan_window(2, 130);
        check(program.reserve_suspension_credit(owner, again.suspension_bytes),
              "lost reacquired credit");
        gate.arm();

        struct ReleaseGate {
            RamCopyGate& gate;

            ~ReleaseGate() { gate.release(); }
        } release{gate};

        check(program.start_suspend(2, owner), "second live capture failed");
        if (sampled) {
            program.wait_kv_ram_copies();
            require_live_counts(
                generated); // exact counters, now after decoding on the different lane
            program.finish_suspend(2, owner);
            restored = program.plan_suspended_window(owner, 130);
            check(program.start_resume(0, owner, restored),
                  "cancel-load fixture did not start restore");
        }
        const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!gate.entered && std::chrono::steady_clock::now() < until)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        check(gate.entered &&
                  !(sampled ? program.resume_ready(owner) : program.suspension_ready(owner)),
              "live transfer fence settled while its DMA was held");
        std::jthread unblock([&gate] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            gate.release();
        });
        program.discard_suspended(owner);
        program.release_suspension_credit(owner);
        program.abort_lane(1);
        check(program.kv_ram_snapshot().used_bytes == retained.used_bytes &&
                  program.kv_gpu_snapshot().main.entitled_pages == initial.entitled_pages &&
                  program.kv_gpu_snapshot().main.mapped_pages == initial.mapped_pages,
              "cancelled live DMA leaked RAM credit or GPU pages");
        check(start(0, execution) == (sampled ? cold_root : root_sample),
              "cancelled live DMA left a stale lane");
        program.abort_lane(0);
        std::cout << "live-state " << (sampled ? "sampled" : "greedy")
                  << " exact=" << generated.size()
                  << " lane=0->2 cancel=" << (sampled ? "load" : "save") << '\n';
    }
    program.shutdown_kv_tiers({});
}

void live_contention(Engine& engine, std::uint32_t lanes, bool pressured,
                     RamCopyGate* cancel_at = nullptr) {
    constexpr std::uint32_t prompt = 60, output = 140;
    const auto& ids                  = qwen4_real::kProse;
    auto opts                        = request(output);
    opts.execution.cache_write       = false;
    opts.stop.include_model_defaults = false;
    opts.output.raw                  = true;
    (void)engine.generate(engine.prepare_tokens({ids.begin(), ids.begin() + prompt}), request(1));
    std::vector<PreparedPrompt> prompts;
    for (std::uint32_t row = 0; row < lanes; ++row) {
        const auto begin = ids.begin() + 16 * row;
        prompts.push_back(engine.prepare_tokens({begin, begin + prompt}));
    }
    const auto before = engine.runtime_stats();
    const auto start  = std::chrono::steady_clock::now();
    std::vector<GenerationHandle> handles;
    std::atomic<bool> cancel{false};
    std::atomic<std::uint32_t> cancellation_observed{0};
    std::vector<GenerationResult> results(lanes);
    std::vector<std::exception_ptr> errors(lanes);
    std::vector<std::jthread> waiters;

    struct ReleaseGate {
        RamCopyGate* gate;

        ~ReleaseGate() {
            if (gate) gate->release();
        }
    } release{cancel_at};

    if (cancel_at) cancel_at->arm();
    for (auto& prepared : prompts)
        handles.push_back(engine.submit(std::move(prepared), opts, OutputDelivery::TerminalOnly));
    if (cancel_at) {
        for (std::size_t i = 0; i < handles.size(); ++i) {
            waiters.emplace_back([&, i] {
                unsigned polls = 0;
                try {
                    results[i] = handles[i].wait(nullptr, CancellationView([&] {
                                                     if (!cancel) return false;
                                                     if (++polls == 2) ++cancellation_observed;
                                                     return true;
                                                 }));
                } catch (...) { errors[i] = std::current_exception(); }
                if (polls < 2) ++cancellation_observed;
            });
        }
        const auto until    = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        const auto wait_for = [&](auto ready) {
            while (!ready() && std::chrono::steady_clock::now() < until)
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return ready();
        };
        const bool entered  = wait_for([&] { return cancel_at->entered.load(); });
        cancel              = true;
        const bool observed = wait_for([&] { return cancellation_observed == lanes; });
        cancel_at->release();
        waiters.clear();
        for (auto error : errors)
            if (error) std::rethrow_exception(error);
        check(entered && observed &&
                  std::ranges::any_of(results,
                                      [&](const auto& result) {
                                          return result.finish_reason == FinishReason::Cancelled &&
                                                 (cancel_at == &save_gate
                                                      ? result.kv_ram_save_seconds
                                                      : result.kv_ram_load_seconds) > 0;
                                      }),
              "no request cancelled with a held live DMA");
        const auto after = engine.runtime_stats();
        check(after.running_requests == 0 && after.kv_suspended_requests == 0 &&
                  after.kv_ram_used_bytes == 0 && after.gpu_kv_main_entitled_pages == 0,
              "Engine cancellation leaked live RAM, page ownership or an admitted request");
        check(engine.generate(engine.prepare_tokens({ids.begin(), ids.begin() + prompt}), opts)
                      .generated_token_ids.size() == output,
              "post-cancellation generation could not reuse capacity");
        std::cout << "live contention cancellation passed during "
                  << (cancel_at == &save_gate ? "save" : "load") << '\n';
        return;
    }
    for (auto& handle : handles) {
        const auto result = handle.wait();
        check(result.finish_reason == FinishReason::OutputLimit &&
                  result.generated_token_ids.size() == output && result.reused_prompt_tokens == 0,
              "contention request did not finish its lifetime");
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const auto after      = engine.runtime_stats();
    const auto saves      = after.kv_live_suspensions - before.kv_live_suspensions;
    const auto loads      = after.kv_live_resumes - before.kv_live_resumes;
    const auto extensions = after.kv_window_extensions - before.kv_window_extensions;
    check(after.computed_prefill_tokens - before.computed_prefill_tokens == lanes * prompt &&
              after.committed_decode_tokens - before.committed_decode_tokens ==
                  lanes * (output - 1) &&
              after.kv_ram_used_bytes == 0 && after.kv_ram_entry_count == 0,
          "contention resumed by replay or leaked live RAM");
    check(saves == loads && (pressured ? saves && extensions : !saves),
          "contention did not exercise paired live transfers and window growth");
    std::cout << "live-throughput C=" << lanes << " pressured=" << pressured
              << " aggregate_tok/s=" << lanes * output / seconds << " extensions=" << extensions
              << " suspend=" << saves << " resume=" << loads << " mean_save_ms="
              << (saves ? 1000 * (after.kv_ram_save_seconds - before.kv_ram_save_seconds) / saves
                        : 0)
              << " mean_load_ms="
              << (loads ? 1000 * (after.kv_ram_load_seconds - before.kv_ram_load_seconds) / loads
                        : 0)
              << '\n';
}
namespace q  = ninfer::targets::qwen4;
using Tokens = std::vector<TokenId>;
using Ids    = std::span<const TokenId>;

struct RealProgram {
    DeviceContext device;
    targets::qwen4_35b_a3b::LoadedModel model;
    q::Program program;

    RealProgram(const EngineOptions& engine, q::ProgramOptions opts)
        : device(engine.device), model(artifact::Reader(engine.artifact_path), device, nullptr,
                                       opts.draft_tokens.has_value()),
          program(device, model.view(), q::ExpertRecordSource(model.expert_records()),
                  targets::qwen4_35b_a3b::kExpertRouteCounts, model.ngram_constants(),
                  engine.qwen4.ngram_table, opts) {}
};

q::ProgramOptions program_options(const EngineOptions& o) {
    return {.context_tokens     = int(o.max_context),
            .lanes              = int(o.max_concurrency),
            .prefill_chunk      = int(o.prefill_chunk),
            .codec              = o.kv_cache_format,
            .prefill_activation = ops::MoeActivationProfile::A16,
            .kv_capacity_tokens = int(o.max_context * o.max_concurrency)};
}

void prefill(q::Program& program, int lane, Ids history) {
    while (!history.empty()) {
        const auto chunk = std::min(history.size(), std::size_t(program.prefill_chunk_limit()));
        (void)program.prefill_chunk(lane, history.first(chunk), chunk == history.size());
        history = history.subspan(chunk);
    }
}

using Words = std::vector<std::uint16_t>;

float bf16(std::uint16_t value) { return std::bit_cast<float>(std::uint32_t(value) << 16); }

Words read_logits(const Tensor& t, hipStream_t stream) {
    Words words(t.bytes() / sizeof(std::uint16_t));
    HIP_CHECK(hipMemcpyAsync(words.data(), t.data, t.bytes(), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    return words;
}

using Logits = std::span<const std::uint16_t>;

Logits column(Logits panel, int c) {
    return panel.subspan(std::size_t(c) * q::kVocabRows, q::kTokenDomain);
}

TokenId argmax(Logits logits) {
    return TokenId(std::ranges::max_element(logits, {}, bf16) - logits.begin());
}

TokenId tail_argmax(q::Program& p, int lane, hipStream_t s) {
    const auto words = read_logits(p.tail(lane), s);
    return argmax(Logits(words).first(q::kTokenDomain));
}

Words step(q::Program& p, int lane, TokenId id, hipStream_t stream, bool eager = false) {
    const q::DecodeRow row{lane, id};
    const auto r = eager ? p.decode_eager_diagnostic({&row, 1}) : p.decode({&row, 1});
    check(r.healthy[0], "ordinary Program decode failed");
    return read_logits(r.logits, stream);
}

Tokens program_greedy(const EngineOptions& o, const q::ProgramOptions& options, Ids prompt,
                      int outputs, bool require_tail = false) {
    RealProgram run(o, options);
    auto& p       = run.program;
    const auto& m = p.memory();
    check(m.resident_expert_bytes + m.host_expert_bytes == q::kExpertBankBytes &&
              (require_tail ? m.host_expert_bytes > 0 &&
                                  m.resident_expert_bytes <= *options.diagnostic_expert_cap_bytes
                            : m.host_expert_bytes == 0),
          "Program did not load the requested expert placement");
    p.open(0, options.context_tokens);
    prefill(p, 0, prompt);
    Tokens result{tail_argmax(p, 0, run.device.stream)};
    std::vector<Words> graph_logits;
    for (int n = 1; n < outputs; ++n) {
        auto forward = step(p, 0, result.back(), run.device.stream);
        result.push_back(argmax(column(forward, 0)));
        if (!require_tail) graph_logits.push_back(std::move(forward));
    }
    check(p.position(0) == int(prompt.size()) + outputs - 1, "incorrect Program frontier");
    p.close(0);
    if (!require_tail) {
        p.open(0, options.context_tokens);
        prefill(p, 0, prompt);
        for (std::size_t n = 0; n < graph_logits.size(); ++n) {
            const auto eager = step(p, 0, result[n], run.device.stream, true);
            check(std::ranges::equal(column(eager, 0), column(graph_logits[n], 0)),
                  "HIP graph and eager logits differ on the same represented route");
        }
        p.close(0);
    }
    return result;
}

void program_parity(const EngineOptions& o, bool tail) {
    const auto prompt     = Ids(qwen4_real::kProse).first(2 * o.prefill_chunk + 1);
    constexpr int outputs = 12;
    auto options          = program_options(o);
    const auto expected   = program_greedy(o, options, prompt, outputs);
    if (tail) {
        // A meaningful but bounded cold tail on AMD, not upstream's 12 GiB resident cap.
        options.diagnostic_expert_cap_bytes = q::kExpertBankBytes - (512ULL << 20);
        check(program_greedy(o, options, prompt, outputs, true) == expected,
              "mapped host-tail Program differs from all-resident Program");
    } else {
        auto greedy                        = request(outputs);
        greedy.output.raw                  = true;
        greedy.stop.include_model_defaults = false;
        Engine engine(o);
        const auto result =
            engine.generate(engine.prepare_tokens({prompt.begin(), prompt.end()}), greedy);
        check(result.finish_reason == FinishReason::OutputLimit &&
                  result.generated_token_ids == expected,
              "Engine differs from the Program greedy route");
    }
    std::cout << (tail ? "resident-tail" : "Engine/Program") << ": " << expected.size()
              << " exact greedy tokens after " << prompt.size() << " prefill tokens\n";
}

void automatic_pool(EngineOptions o) {
    o.kv_capacity = KvCapacityPolicy::automatic();
    // The small envelope probes the maximum first. Test both an immediate proposal-upload
    // error and a completion error after a real selection upload. With K1, each of the
    // four (B, width) profiles uploads context, proposal, unmasked QSA, masked QSA, and
    // selection. Arm at the very last selection, immediately before capture-lane teardown.
    for (const bool completion : {false, true}) {
        auto probe                     = o;
        probe.max_context              = 256;
        probe.max_concurrency          = 2;
        probe.speculative.draft_tokens = 1;
        if (completion)
            inject_completion_oom_after = 20;
        else
            inject_upload_oom_after = 2;
        Engine recovered(probe);
        const auto capacity              = recovered.memory_summary().kv_capacity;
        auto opts                        = request(8);
        opts.stop.include_model_defaults = false;
        check(inject_upload_oom_after == 0 && inject_completion_oom_after == 0 &&
                  (!completion || (upload_completion_oom && upload_completion_drained)) &&
                  capacity == 2 * probe.max_context - kPagedKVPageSize &&
                  recovered.generate(recovered.prepare_tokens({42}), opts)
                          .generated_token_ids.size() == 8,
              "automatic pool did not retry after a failed companion upload");
    }
    // Twelve full windows exceed the card with every KV codec, so the pool has to be trimmed.
    o.max_context     = 262144;
    o.max_concurrency = 12;
    Engine engine(o);
    const auto m = engine.memory_summary();
    check(m.mapped_host_expert_bytes == 0 && m.resident_expert_bytes == q::kExpertBankBytes &&
              m.kv_capacity >= o.max_context && m.kv_capacity < o.max_context * o.max_concurrency &&
              m.kv_capacity % kPagedKVPageSize == 0 &&
              m.full_context_lanes == m.kv_capacity / o.max_context &&
              m.kv_capacity_headroom_bytes > 0 &&
              m.available_after_startup_bytes >= m.kv_capacity_headroom_bytes,
          "automatic pool did not trim the envelope beside all-resident weights");
    auto opts                        = request(8);
    opts.output.raw                  = true;
    opts.stop.include_model_defaults = false;
    const auto prompt                = Ids(qwen4_real::kProse).first(129);
    const auto result =
        engine.generate(engine.prepare_tokens({prompt.begin(), prompt.end()}), opts);
    check(result.finish_reason == FinishReason::OutputLimit &&
              result.generated_token_ids.size() == 8,
          "automatic pool did not run a real request");
    std::cout << "automatic pool: " << m.kv_capacity
              << " tokens, free=" << m.available_after_startup_bytes
              << " headroom=" << m.kv_capacity_headroom_bytes << '\n';
}

// Compare full logical distributions along the actual verifier inputs, not free-running text.
class Distribution {
public:
    explicit Distribution(Logits logits) : reference_(logits) {
        const float peak = bf16(logits[argmax(logits)]);
        for (auto v : logits) {
            check(std::isfinite(bf16(v)), "nonfinite serial logit");
            reference_sum_ += std::exp(double(bf16(v)) - peak);
        }
        log_z_ = peak + std::log(reference_sum_);
    }

    double kl(Logits other) const {
        const float peak = bf16(other[argmax(other)]);
        double sum = 0, difference = 0;
        for (std::size_t i = 0; i < other.size(); ++i) {
            const auto a = double(bf16(reference_[i]));
            const auto b = double(bf16(other[i]));
            check(std::isfinite(b), "nonfinite comparison logit");
            sum += std::exp(b - peak);
            difference += std::exp(a - log_z_) * (a - b);
        }
        return std::max(0.0, difference + peak + std::log(sum) - log_z_);
    }

private:
    Logits reference_;
    double reference_sum_ = 0;
    double log_z_;
};

void verify_parity(const EngineOptions& o) {
    struct Panel {
        std::array<Ids, 2> prefix;
        std::array<Words, 2> tail;
        Tokens forced;
        Words packed;
    };

    std::array<std::array<Panel, 3>, q::kDflashWidth - 1> by_width;
    const std::array panels{Ids(qwen4_real::kProse), Ids(qwen4_real::kCode),
                            Ids(qwen4_real::kChat)};
    auto options = program_options(o);
    {
        auto verify_options               = options;
        verify_options.lanes              = 2;
        verify_options.kv_capacity_tokens = 2 * options.context_tokens;
        verify_options.draft_tokens       = q::kDflashWidth - 1;
        verify_options.adaptive_draft     = true; // capture every arm; run each explicitly
        RealProgram run(o, verify_options);
        auto& p      = run.program;
        const auto s = run.device.stream;
        for (int w = 2; w <= q::kDflashWidth; ++w) {
            for (std::size_t i = 0; i < panels.size(); ++i) {
                auto& [prefix, tail, forced, packed] = by_width[w - 2][i];
                prefix = {panels[i].first(63 + 64 * i),
                          panels[(i + 1) % panels.size()].first(94 + 64 * i)};
                std::array<q::SpecRow, 2> rows{};
                for (int row = 0; row < 2; ++row) {
                    p.open(1 - row, options.context_tokens);
                    prefill(p, 1 - row, prefix[row]);
                    tail[row] = read_logits(p.tail(1 - row), s);
                    rows[row] = {1 - row,
                                 argmax(Logits(tail[row]).first(q::kTokenDomain)),
                                 std::uint32_t(w),
                                 {}};
                }
                const auto pending = q::ProgramParityAccess::verify(p, rows, w);
                for (int row = 0; row < 2; ++row) {
                    check(!pending.errors[row] && pending.extents[row] == w - 1 &&
                              p.position(rows[row].lane) == int(prefix[row].size()),
                          "verify failed or published provisional input");
                }
                forced.assign(pending.verified_inputs.begin(), pending.verified_inputs.end());
                check(forced.size() == std::size_t(2 * w) && forced[0] == rows[0].anchor &&
                          forced[w] == rows[1].anchor,
                      "verified chain does not start at its row's represented anchor");
                packed = read_logits(q::ProgramParityAccess::verify_logits(p, 2 * w), s);
                p.resolve_speculation(std::array<std::uint32_t, 2>{});
                for (const auto& row : rows) p.close(row.lane);
            }
        }
    }
    // Ordinary graph decode and DFlash are distinct startup-fixed Program routes. Keep
    // only host observations from verify while loading the ordinary Program.
    RealProgram run(o, options);
    auto& p      = run.program;
    const auto s = run.device.stream;
    int matches = 0, columns = 0;
    for (int w = 2; w <= q::kDflashWidth; ++w) {
        std::vector<double> excess;
        double peak_kl = 0, peak_floor = 0;
        int packed_misses = 0, floor_misses = 0;
        for (const auto& [prefix, tail, forced, packed] : by_width[w - 2]) {
            const auto start = [&](int lane, int row) {
                p.open(lane, options.context_tokens);
                prefill(p, lane, prefix[row]);
            };
            for (int row = 0; row < 2; ++row) {
                const auto chain = Ids(forced).subspan(row * w, w);
                start(0, row);
                check(read_logits(p.tail(0), s) == tail[row],
                      "ordinary and DFlash A16 prefills disagree before verification");
                std::vector<Words> serial;
                for (auto id : chain) serial.push_back(step(p, 0, id, s));
                p.close(0);
                std::vector<q::DecodeRow> compact_rows;
                for (int c = 0; c < w; ++c) {
                    const auto lane = w - 1 - c;
                    start(lane, row);
                    for (auto id : chain.first(c)) {
                        const q::DecodeRow teacher{lane, id};
                        check(p.decode({&teacher, 1}).healthy[0], "teacher-forced prefix failed");
                    }
                    compact_rows.push_back({lane, chain[c]});
                }
                const auto compact = p.decode(compact_rows);
                check(std::ranges::all_of(std::span(compact.healthy).first(w), std::identity{}),
                      "compact numerical floor failed");
                const auto floor = read_logits(compact.logits, s);
                for (const auto& r : compact_rows) p.close(r.lane);
                start(0, row);
                Tokens with_label(chain.begin(), chain.end());
                with_label.push_back(0);
                Words prefill_logits;
                const q::PrefillTrace trace{
                    .logits = [&](const Tensor& t, int, hipStream_t stream) {
                        prefill_logits = read_logits(t, stream);
                    }};
                (void)p.score(0, with_label, &trace);
                p.close(0);
                for (int c = 0; c < w; ++c) {
                    const auto single = column(serial[c], 0);
                    const auto actual = column(packed, row * w + c);
                    const auto batch  = column(floor, c);
                    const auto block  = column(prefill_logits, c);
                    const Distribution dist(single);
                    const auto top         = argmax(single);
                    const double actual_kl = dist.kl(actual);
                    const double floor_kl  = std::max(dist.kl(batch), dist.kl(block));
                    peak_kl                = std::max(peak_kl, actual_kl);
                    peak_floor             = std::max(peak_floor, floor_kl);
                    excess.push_back(actual_kl - floor_kl);
                    packed_misses += top != argmax(actual);
                    floor_misses += top != argmax(batch) || top != argmax(block);
                }
            }
        }
        std::ranges::sort(excess);
        const double median = excess[excess.size() / 2];
        const int compared  = static_cast<int>(excess.size());
        matches += compared - packed_misses;
        columns += compared;
        std::cout << "W" << w << " KL excess median/max=" << median << '/' << excess.back()
                  << " packed max=" << peak_kl << " floor max=" << peak_floor
                  << " top-1 misses=" << packed_misses << " floor union=" << floor_misses << '\n';
        // S10b (AMD): largest packed KL 0.3643, largest paired excess 0.04006. A16
        // histories have isolated larger pointwise excesses, so keep the absolute tail
        // bound (+0.0357 nats) and use the paired bound (+0.01 nats) for the median.
        check(peak_kl <= 0.40 && median <= 0.05, "packed verify exceeded the AMD KL envelope");
    }
    // S10b observed 194/210 top-1; allow 2.38 percentage points for the A16/codec panel.
    check(10 * matches >= 9 * columns, "packed verify top-1 below the AMD panel envelope");
    std::cout << "packed verify top-1=" << matches << '/' << columns << '\n';
}

void dflash_program(const EngineOptions& o) {
    constexpr int width     = q::kDflashWidth;
    constexpr int q_stride  = (width - 1) * q::ProgramParityAccess::kSelectorCandidates;
    auto options            = program_options(o);
    options.draft_tokens    = width - 1;
    options.speculation_log = "capture-proposal-q"; // Program-only readback; opens no file
    RealProgram run(o, options);
    auto& p      = run.program;
    const auto s = run.device.stream;
    const std::array streams{Ids(qwen4_real::kCode), Ids(qwen4_real::kProse)};
    for (int lane = 0; lane < 4; ++lane) {
        p.open(lane, options.context_tokens);
        prefill(p, lane, streams[lane % 2].first(62 + lane % 2));
    }
    constexpr std::array<std::uint32_t, 4> discard{}, partial{1, 2, 1, 2};
    std::array<TokenId, 4> anchors{}, next{};
    std::array<q::NgramHistory, 4> histories{};
    const auto advance = [](q::NgramHistory& history, TokenId token) {
        history.tokens = {history.tokens[1], token};
    };
    bool committed = false;
    for (int attempt = 0; attempt < 32 && !committed; ++attempt) {
        std::array<q::SpecRow, 4> rows{};
        for (int lane = 0; lane < 4; ++lane) {
            anchors[lane] = tail_argmax(p, lane, s);
            rows[lane]    = {lane, anchors[lane], width, {}};
        }
        const auto pending = p.speculate(rows);
        check(std::ranges::none_of(pending.errors, [](const auto& e) { return bool(e); }),
              "speculative pending round failed");
        committed = true;
        for (int row = 0; row < 4; ++row)
            committed &= std::uint32_t(pending.counts[row]) > partial[row];
        if (!committed) {
            p.resolve_speculation(discard);
            for (int lane = 0; lane < 4; ++lane)
                (void)p.prefill_chunk(lane, streams[lane % 2].subspan(p.position(lane), 1));
            continue;
        }
        DeviceArena mirror(3 * q::kDflashFeatures * sizeof(std::uint16_t));
        const std::array saved{mirror.alloc(DType::BF16, {q::kDflashFeatures, 1, 1}),
                               mirror.alloc(DType::BF16, {q::kDflashFeatures, 2, 1})};
        std::array<int, 4> positions{};
        for (int row = 0; row < 4; ++row) {
            next[row]             = pending.tokens[row * width + partial[row] - 1];
            positions[row]        = p.position(row);
            const auto prefix     = streams[row % 2];
            histories[row].tokens = {prefix[positions[row] - 2], prefix[positions[row] - 1]};
            for (auto id : pending.verified_inputs.subspan(row * width, partial[row]))
                advance(histories[row], id);
            if (row < 2) continue;
            check(next[row] == next[row - 2], "mirror anchors disagree before partial commit");
            const auto tap = q::ProgramParityAccess::verify_taps(p, row * width, partial[row]);
            HIP_CHECK(hipMemcpyAsync(saved[row - 2].data, tap.data, tap.bytes(),
                                     hipMemcpyDeviceToDevice, s));
        }
        p.resolve_speculation(partial);
        for (int row = 0; row < 4; ++row)
            check(p.position(row) == positions[row] + int(partial[row]),
                  "partial commit changed the wrong frontier");
        for (int lane : {2, 3})
            q::ProgramParityAccess::append_control_taps(p, saved[lane - 2], lane, positions[lane]);
    }
    check(committed, "fixture did not produce unequal strictly partial commits");
    const ops::SamplingConfig sampling{
        .temperature = 1.0F, .p_less = 1, .draft_temperature = 0.7F, .seed = 1729};
    const std::array root_rows{
        q::SpecRow{1, next[1], 1, sampling}, q::SpecRow{0, next[0], 1, sampling},
        q::SpecRow{3, next[3], 1, sampling}, q::SpecRow{2, next[2], 1, sampling}};
    const auto packed_rows = [&](int count) {
        const auto dev = q::ProgramParityAccess::verify_rows(p, count);
        std::vector<std::uint8_t> bytes(dev.bytes());
        HIP_CHECK(hipMemcpyAsync(bytes.data(), dev.data, bytes.size(), hipMemcpyDeviceToHost, s));
        HIP_CHECK(hipStreamSynchronize(s));
        return bytes;
    };
    std::ifstream table(o.qwen4.ngram_table, std::ios::binary);
    check(bool(table), "cannot open the table for the PLE readback oracle");
    const auto check_ple = [&](const q::SpecResult& round, std::span<const q::SpecRow> rows) {
        auto bytes = packed_rows(rows.size() * round.width);
        std::array<std::uint8_t, q::kNgramRecordBytes> expected{};
        for (std::size_t row = 0; row < rows.size(); ++row) {
            auto history = histories[rows[row].lane];
            for (int c = 0; c <= round.extents[row]; ++c) {
                const auto col = row * round.width + c;
                const auto ids = q::ngram_row_ids(round.verified_inputs[col], history,
                                                  run.model.ngram_constants());
                for (std::size_t h = 0; h < ids.size(); ++h) {
                    const auto id = ids[h];
                    table.seekg(4096 + (id / 31) * 4096 + (id % 31) * expected.size());
                    table.read(reinterpret_cast<char*>(expected.data()), expected.size());
                    const auto offset = col * q::kNgramTokenBytes + h * expected.size();
                    check(bool(table) && std::ranges::equal(expected, std::span(bytes).subspan(
                                                                          offset, expected.size())),
                          "uploaded PLE bytes differ from the table for the verified input");
                }
            }
        }
        return bytes;
    };
    const auto check_root_ids = [](const q::SpecResult& round, std::span<const q::SpecRow> rows) {
        check(round.width == 1 && std::ranges::equal(round.verified_inputs, rows, std::equal_to{},
                                                     std::identity{}, &q::SpecRow::anchor),
              "K0 did not verify the anchors in permuted row order");
    };
    const auto root = p.speculate(root_rows);
    check_root_ids(root, root_rows);
    check(root.append_width == 2 && root.tokens[0] == root.tokens[2] &&
              root.tokens[1] == root.tokens[3],
          "K0 did not consume the unequal committed taps");
    (void)check_ple(root, root_rows);
    for (const auto& row : root_rows) advance(histories[row.lane], row.anchor);
    const Tokens root_tokens(root.tokens.begin(), root.tokens.end());
    p.resolve_speculation(std::array<std::uint32_t, 4>{1, 1, 1, 1});
    for (int row : {2, 3}) {
        const auto lane     = root_rows[row].lane;
        const auto features = q::ProgramParityAccess::verify_taps(p, row, 1);
        q::ProgramParityAccess::append_control_taps(p, features, lane, p.position(lane) - 1);
    }
    auto reentry = root_rows;
    for (int row = 0; row < 4; ++row) {
        reentry[row].anchor      = root_tokens[row];
        reentry[row].output_room = width;
    }
    const auto resumed = p.speculate(reentry);
    check(resumed.width == width && resumed.append_width == 1 &&
              resumed.proposal_q.size() == 4 * q_stride &&
              std::ranges::equal(resumed.verified_inputs.first(2 * width),
                                 resumed.verified_inputs.last(2 * width)) &&
              std::ranges::equal(resumed.proposal_q.first(2 * q_stride),
                                 resumed.proposal_q.last(2 * q_stride)),
          "packed K7 reentry disagreed with the direct ring append control");
    const Tokens ids(resumed.verified_inputs.begin(), resumed.verified_inputs.end());
    const std::vector probabilities(resumed.proposal_q.begin(), resumed.proposal_q.end());
    const auto uploaded = check_ple(resumed, reentry);
    std::array<Tokens, 4> licensed;
    check(std::ranges::all_of(resumed.counts, [](int n) { return n > 0; }),
          "retried K7 round did not license tokens for every lane");
    for (int row = 0; row < 4; ++row) {
        const auto tokens = resumed.tokens.subspan(row * width, resumed.counts[row]);
        licensed[row].assign(tokens.begin(), tokens.end());
    }
    p.resolve_speculation(discard);

    const auto bytes = p.continuation_layout().bytes;
    PinnedHostBuffer before(bytes), after(bytes);
    std::memset(before.data(), 0, bytes);
    std::memset(after.data(), 0, bytes);
    const auto header = p.continuation_header(0);
    p.pack_continuation(0, {static_cast<std::byte*>(before.data()), bytes}, hipMemcpyDeviceToHost,
                        s);
    HIP_CHECK(hipStreamSynchronize(s));
    const auto retry = p.speculate(reentry);
    check(std::ranges::equal(retry.verified_inputs, ids) &&
              std::ranges::equal(retry.proposal_q, probabilities) &&
              packed_rows(4 * width) == uploaded,
          "zero commit changed verified IDs, draft probabilities or PLE bytes");
    for (int row = 0; row < 4; ++row)
        check(
            std::ranges::equal(retry.tokens.subspan(row * width, retry.counts[row]), licensed[row]),
            "zero commit changed the verified tokens");
    p.resolve_speculation(discard);
    check(p.continuation_header(0).frontier == header.frontier,
          "zero commit advanced the frontier");
    p.pack_continuation(0, {static_cast<std::byte*>(after.data()), bytes}, hipMemcpyDeviceToHost,
                        s);
    HIP_CHECK(hipStreamSynchronize(s));
    check(std::memcmp(before.data(), after.data(), bytes) == 0,
          "zero commit changed the canonical continuation");
    const auto frontend = targets::qwen3::make_frontend(run.model.frontend_resources(), false);
    constexpr std::string_view choice = "zqxj";
    PromptInput prompt;
    ChatMessage message;
    MessagePart part;
    part.text = "Pick one.";
    message.parts.push_back(std::move(part));
    prompt.messages.push_back(std::move(message));
    prompt.options.enable_thinking   = false;
    prompt.options.output_constraint = {.kind    = OutputConstraintKind::Choice,
                                        .choices = {std::string(choice)}};
    const auto prepared              = frontend.prepare(std::move(prompt));
    const auto output                = frontend.make_output_session(prepared, {});
    check(output.has_token_masks(), "K0 fixture must license only constrained tokens");
    auto masked_rows = reentry;
    for (auto& row : masked_rows) {
        row.output_room = 1;
        row.output      = &output;
    }
    const auto masked = p.speculate(masked_rows);
    check_root_ids(masked, masked_rows);
    (void)check_ple(masked, masked_rows);
    for (int row = 0; row < 4; ++row) {
        check(!masked.errors[row] && masked.counts[row] == 1, "masked K0 failed");
        const auto text = frontend.token_bytes(masked.tokens[row]);
        check(!text.empty() && choice.starts_with(text), "masked K0 sampled an unlicensed token");
    }
    p.resolve_speculation(discard);
    for (int lane = 0; lane < 4; ++lane) p.close(lane);
    std::cout << "DFlash Program: permuted K7/K0/K7, masked K0 and exact PLE bytes\n";
}

constexpr auto kRealModes = std::to_array<std::string_view>({
    "program-parity",
    "reuse-parity",
    "verify-parity",
    "resident-tail",
    "automatic-pool",
    "dflash-program",
    "dflash-engine",
    "dflash-demand-io",
    "score-demand-io",
    "dflash-disk-overlap",
    "dflash-acceptance",
    "dflash-retained",
    "dflash-ram-tiers",
    "dflash-disk-tiers",
    "dflash-live-tiers",
    "cancel-reuse",
});

// NINFER_QWEN4_PREFIX_CHECKPOINT_MEMORY=device|host runs a mode with either checkpoint home;
// unset keeps the Engine default (host).
void checkpoint_memory_from_environment(EngineOptions& o) {
    const auto* value = std::getenv("NINFER_QWEN4_PREFIX_CHECKPOINT_MEMORY");
    if (!value || !*value) return;
    const std::string_view home(value);
    check(home == "device" || home == "host",
          "NINFER_QWEN4_PREFIX_CHECKPOINT_MEMORY must be device or host");
    o.qwen4.prefix_checkpoint_memory =
        home == "host" ? PrefixCheckpointMemory::Host : PrefixCheckpointMemory::Device;
}

// NINFER_QWEN4_GDN_STATE=fp32|bf16 runs a mode with either GDN recurrent state storage; unset
// keeps the Engine default (fp32).
void gdn_state_from_environment(EngineOptions& o) {
    const auto* value = std::getenv("NINFER_QWEN4_GDN_STATE");
    if (!value || !*value) return;
    const std::string_view format(value);
    check(format == "fp32" || format == "bf16", "NINFER_QWEN4_GDN_STATE must be fp32 or bf16");
    o.qwen4.gdn_state              = format == "bf16" ? GdnStateFormat::BF16 : GdnStateFormat::FP32;
    gdn_layer_image_bytes          = (format == "bf16" ? 1U : 2U) * 1024U * 1024U;
    continuation_image_floor_bytes = (format == "bf16" ? 30U : 60U) * 1024U * 1024U;
    below_one_image_ram_bytes      = (format == "bf16" ? 24ULL : 48ULL) << 20;
}

void fixed_dflash_options(EngineOptions& o, bool adaptive = false) {
    o.speculative = {
        .backend = SpeculativeBackend::DFlash, .draft_tokens = 7, .adaptive_draft = adaptive};
}

int run_real_mode(std::string_view mode, std::string_view codec) {
    constexpr auto base      = "NINFER_QWEN4_35B_A3B_WEIGHTS";
    constexpr auto companion = "NINFER_QWEN4_35B_A3B_DFLASH_WEIGHTS";
    constexpr auto ngram     = "NINFER_QWEN4_35B_A3B_NGRAM_TABLE";
    const bool dflash        = mode.starts_with("dflash-") || mode == "verify-parity" ||
                               mode == "automatic-pool" || mode == "cancel-reuse";
    const auto named_weights = dflash ? companion : base;
    const auto* weights      = std::getenv(named_weights);
    const auto* table        = std::getenv(ngram);
    check(codec == "nvfp4" || codec == "tq-k4-v3", "expected nvfp4 or tq-k4-v3");
    if (!weights || !*weights || !table || !*table) {
        std::cout << "skip: set " << named_weights << " and " << ngram << '\n';
        return 77;
    }
    // A typo in a configured path is a failure rather than a skip.
    check(std::filesystem::is_regular_file(weights) && std::filesystem::is_regular_file(table),
          "configured Qwen4 artifact or n-gram table is not a regular file");
    EngineOptions o;
    checkpoint_memory_from_environment(o);
    gdn_state_from_environment(o);
    // Use a relative spelling even when configured with an absolute fixture path.
    o.artifact_path =
        std::filesystem::absolute(weights).lexically_relative(std::filesystem::current_path());
    o.qwen4.ngram_table   = table;
    o.kv_cache_format     = codec == "nvfp4" ? KvCacheFormat::Nvfp4 : KvCacheFormat::TqK4V3;
    o.max_context         = 256;
    o.max_concurrency     = 1;
    o.prefill_chunk       = 64;
    o.kv_capacity         = KvCapacityPolicy::explicit_capacity(o.max_context);
    o.generation_recovery = false;
    if (dflash) fixed_dflash_options(o);
    if (mode == "program-parity" || mode == "resident-tail") {
        program_parity(o, mode == "resident-tail");
    } else if (mode == "automatic-pool") {
        automatic_pool(o);
    } else if (mode == "verify-parity") {
        o.max_context     = 384;
        o.max_concurrency = 8;
        o.prefill_chunk   = 256;
        verify_parity(o);
    } else if (mode == "dflash-program") {
        o.max_concurrency = 4;
        dflash_program(o);
    } else if (mode == "dflash-engine") {
        o.max_context     = 512; // leave room for the native tool template and scripted envelopes
        o.max_concurrency = 4;
        o.kv_capacity     = KvCapacityPolicy::explicit_capacity(o.max_context * o.max_concurrency);
        o.prefill_chunk   = 256;
        {
            Engine engine(o);
            malformed_tool_publication(engine, o.artifact_path);
            dflash_transaction(engine);
            dflash_publication(engine);
            dflash_stop(engine);
            fatal_spec_sampler_failure(engine);
        }
        fixed_dflash_options(o, true);
        Engine adaptive(o);
        dflash_publication(adaptive);
    } else if (mode == "dflash-demand-io") {
        Engine engine(o);
        dflash_demand_io(engine);
    } else if (mode == "score-demand-io") {
        Engine engine(o);
        score_demand_io(engine);
    } else if (mode == "dflash-disk-overlap") {
        const auto directory = TierDirectory::temporary();
        fixed_dflash_options(o, true);
        o.max_concurrency        = 2;
        o.prefill_chunk          = 1;
        o.kv_capacity            = KvCapacityPolicy::explicit_capacity(2 * o.max_context);
        o.kv_ram_capacity_bytes  = below_one_image_ram_bytes;
        o.kv_disk_capacity_bytes = 3ULL << 30;
        o.kv_disk_location       = directory.path;
        disk_overlap(o, directory);
    } else if (mode == "dflash-acceptance") {
        o.max_context = 1536;
        o.kv_capacity = KvCapacityPolicy::explicit_capacity(o.max_context);
        Engine engine(o);
        dflash_acceptance(engine, o.kv_cache_format);
    } else if (mode == "reuse-parity" || mode == "dflash-retained") {
        o.max_concurrency = 2;
        o.kv_capacity     = KvCapacityPolicy::explicit_capacity(o.max_context * o.max_concurrency);
        // Use identical A16 partitions for the strict suffix and its cold reference.
        o.prefill_chunk = 1;
        Engine engine(o);
        retained_parity(engine);
        replay_at_reused_frontier(engine);
    } else if (mode == "dflash-ram-tiers") {
        o.prefill_chunk         = 1;
        o.kv_ram_capacity_bytes = 640ULL << 20;
        o.kv_ram_system_prompts = 1;
        Engine engine(o);
        ram_parity(engine);
    } else if (mode == "dflash-disk-tiers") {
        auto directory           = TierDirectory::temporary();
        o.kv_disk_location       = directory.path;
        o.prefill_chunk          = 1;
        o.kv_ram_capacity_bytes  = 256ULL << 20;
        o.kv_disk_capacity_bytes = 3ULL << 30;
        disk_tiers(o, directory, "raw");
    } else if (mode == "dflash-live-tiers") {
        // Preserve adaptive request-local evidence as well as fixed target/drafter state.
        fixed_dflash_options(o, true);
        o.max_concurrency       = 4;
        o.kv_capacity           = KvCapacityPolicy::explicit_capacity(1024);
        o.kv_ram_capacity_bytes = 320ULL << 20;
        live_state(o);
        auto directory           = TierDirectory::temporary();
        o.kv_disk_location       = directory.path;
        o.kv_capacity            = KvCapacityPolicy::explicit_capacity(512);
        o.kv_ram_capacity_bytes  = 960ULL << 20;
        o.kv_disk_capacity_bytes = 3ULL << 30;
        Engine engine(o);
        live_contention(engine, o.max_concurrency, true);
        check(engine.runtime_stats().kv_disk_entry_count <= 1,
              "live owners entered the optional disk index");
    } else if (mode == "cancel-reuse") {
        fixed_dflash_options(o, true);
        o.max_context           = 128;
        o.max_concurrency       = 2;
        o.kv_capacity           = KvCapacityPolicy::explicit_capacity(o.max_context);
        o.prefill_chunk         = 1;
        o.kv_ram_capacity_bytes = 640ULL << 20;
        Engine engine(o);
        cancel_resident(engine);
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 3) {
        const std::string_view mode = argv[1];
        if (mode.starts_with("--") &&
            std::ranges::find(kRealModes, mode.substr(2)) != kRealModes.end()) {
            try {
                return run_real_mode(mode.substr(2), argv[2]);
            } catch (const std::exception& e) {
                std::cerr << mode << ' ' << argv[2] << ": " << e.what() << '\n';
                return 1;
            }
        }
    }
    if (argc == 3 && std::string_view(argv[1]) == "--clean-tier") {
        try {
            TierDirectory::clean(argv[2]);
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    if (argc < 4 || argc > 9) {
        std::cerr << "usage: ninfer_qwen4_engine_real_test --MODE nvfp4|tq-k4-v3\n"
                     "Real modes (use explicit NINFER_QWEN4_35B_A3B_* inputs):\n";
        for (const auto mode : kRealModes) std::cerr << "  --" << mode << '\n';
        std::cerr << "Additional diagnostic modes: MODEL TABLE S8A_DIR [diagnostic options]\n"
                     "See tools/parity/qwen4_35b_a3b/README.md.\n";
        return 2;
    }
    try {
        EngineOptions o;
        checkpoint_memory_from_environment(o);
        gdn_state_from_environment(o);
        o.artifact_path             = argv[1];
        o.qwen4.ngram_table         = argv[2];
        o.max_context               = 768;
        o.prefill_chunk             = 512;
        o.max_concurrency           = 4;
        o.kv_capacity               = KvCapacityPolicy::automatic();
        const std::string_view mode = argc >= 5 ? argv[4] : "";
        if (mode == "--idle-tiers") {
            check(argc == 6 &&
                      (std::string_view(argv[5]) == "nvfp4" || std::string_view(argv[5]) == "tq"),
                  "expected idle codec");
            if (std::string_view(argv[5]) == "tq") o.kv_cache_format = KvCacheFormat::TqK4V3;
            o.max_concurrency                 = 2;
            o.max_context                     = 256;
            o.prefill_chunk                   = 1;
            o.kv_capacity                     = KvCapacityPolicy::explicit_capacity(512);
            o.kv_ram_capacity_bytes           = 256ULL << 20;
            o.qwen4.idle_lane_timeout_seconds = 1;
            o.generation_recovery             = false;
            idle_tiers(o);
            return 0;
        }
        if (mode == "--disk-live") {
            check(argc == 8, "expected live disk codec, backend and directory");
            const TierDirectory directory(argv[7]);
            if (std::string_view(argv[5]) == "tq") o.kv_cache_format = KvCacheFormat::TqK4V3;
            if (std::string_view(argv[6]) == "adaptive")
                o.speculative = {.backend        = SpeculativeBackend::DFlash,
                                 .draft_tokens   = 7,
                                 .adaptive_draft = true};
            o.max_concurrency        = 4;
            o.max_context            = 256;
            o.kv_capacity            = KvCapacityPolicy::explicit_capacity(512);
            o.prefill_chunk          = 64;
            o.kv_ram_capacity_bytes  = 960ULL << 20;
            o.kv_disk_capacity_bytes = 3ULL << 30;
            o.kv_disk_location       = directory.path;
            o.generation_recovery    = false;
            Engine engine(o);
            live_contention(engine, 4, true);
            check(engine.runtime_stats().kv_disk_entry_count <= 1,
                  "live owners entered the optional disk index");
            return 0;
        }
        if (mode == "--disk-safety") {
            check(argc == 9, "expected disk safety codec, backend, route, and fresh directory");
            const std::string_view codec = argv[5], backend = argv[6], route = argv[7];
            check(codec == "nvfp4" || codec == "tq", "invalid safety codec");
            check(backend == "ordinary" || backend == "adaptive", "invalid safety backend");
            check(route == "raw" || route == "oversize" || route == "credit",
                  "invalid safety route");
            if (codec == "tq") o.kv_cache_format = KvCacheFormat::TqK4V3;
            if (backend == "adaptive")
                o.speculative = {.backend        = SpeculativeBackend::DFlash,
                                 .draft_tokens   = 7,
                                 .adaptive_draft = true};
            o.max_concurrency                 = 3;
            o.max_context                     = 256;
            o.prefill_chunk                   = 128;
            o.kv_capacity                     = KvCapacityPolicy::explicit_capacity(768);
            o.generation_recovery             = false;
            o.qwen4.idle_lane_timeout_seconds = 1;
            o.kv_ram_system_prompts           = route == "raw" ? 1 : 0;
            o.kv_ram_capacity_bytes =
                route == "oversize" ? below_one_image_ram_bytes.load() : 112ULL << 20;
            o.kv_disk_capacity_bytes = (route == "credit" ? 8ULL : 640ULL) << 20;
            o.kv_disk_location       = argv[8];
            disk_safety(o, route);
            return 0;
        }
        if (mode == "--disk-tiers" || mode == "--disk-ttft" || mode == "--disk-overlap" ||
            mode == "--disk-identity") {
            check(argc == 9, "expected disk codec, backend, route, and fresh directory");
            const std::string_view codec = argv[5], backend = argv[6], route = argv[7];
            check(codec == "nvfp4" || codec == "tq", "invalid disk codec");
            check(backend == "ordinary" || backend == "adaptive", "invalid disk backend");
            check(route == "raw" || route == "zstd" || route == "oversize", "invalid disk route");
            const bool ttft = mode == "--disk-ttft";
            if (codec == "tq") o.kv_cache_format = KvCacheFormat::TqK4V3;
            if (backend == "adaptive")
                o.speculative = {.backend        = SpeculativeBackend::DFlash,
                                 .draft_tokens   = 7,
                                 .adaptive_draft = true};
            const bool overlap = mode == "--disk-overlap";
            o.max_concurrency  = overlap ? 2 : 1;
            o.max_context      = ttft ? 16448 : 256;
            o.kv_capacity = KvCapacityPolicy::explicit_capacity(o.max_context * o.max_concurrency);
            o.prefill_chunk          = ttft ? 256 : 1;
            o.generation_recovery    = false;
            o.kv_ram_system_prompts  = ttft ? 1 : 0;
            o.kv_ram_capacity_bytes  = route == "oversize" ? below_one_image_ram_bytes.load()
                                                           : (ttft ? 640ULL : 256ULL) << 20;
            o.kv_disk_capacity_bytes = 3ULL << 30;
            o.kv_disk_location       = argv[8];
            o.kv_disk_compress       = route == "zstd" ? KvDiskCompress::Zstd : KvDiskCompress::Off;
            if (ttft)
                disk_ttft(o);
            else if (overlap) {
                const TierDirectory directory(o.kv_disk_location);
                disk_overlap(o, directory);
            } else if (mode == "--disk-identity") {
                check(backend == "adaptive",
                      "identity qualification requires the active companion baseline");
                disk_identity(o);
            } else {
                const TierDirectory directory(o.kv_disk_location);
                disk_tiers(o, directory, route);
            }
            return 0;
        }
        if (mode == "--live-state" || mode == "--live-contention") {
            const bool state = mode == "--live-state";
            check(argc == (state ? 7 : 9), "expected live mode controls");
            const std::string_view codec = argv[5], backend = argv[6];
            check(codec == "nvfp4" || codec == "tq", "invalid live codec");
            check(backend == "ordinary" || backend == "adaptive", "invalid live backend");
            if (codec == "tq") o.kv_cache_format = KvCacheFormat::TqK4V3;
            if (backend == "adaptive")
                o.speculative = {.backend        = SpeculativeBackend::DFlash,
                                 .draft_tokens   = 7,
                                 .adaptive_draft = true};
            o.max_context         = 256;
            o.prefill_chunk       = 64;
            o.generation_recovery = false;
            if (state) {
                o.kv_capacity           = KvCapacityPolicy::explicit_capacity(1024);
                o.kv_ram_capacity_bytes = 320U << 20;
                live_state(o);
            } else {
                o.max_concurrency = std::stoul(argv[7]);
                check(o.max_concurrency >= 4 && o.max_concurrency <= 12,
                      "invalid live concurrency");
                const std::string_view capacity = argv[8];
                check(capacity == "pressure" || capacity == "room" || capacity == "cancel",
                      "invalid live capacity");
                const bool pressured = capacity != "room";
                o.kv_capacity        = KvCapacityPolicy::explicit_capacity(o.max_concurrency *
                                                                           (pressured ? 128 : 256));
                o.kv_ram_capacity_bytes = 960ULL << 20;
                Engine engine(o);
                if (capacity == "cancel") {
                    live_contention(engine, o.max_concurrency, true, &save_gate);
                    live_contention(engine, o.max_concurrency, true, &load_gate);
                } else
                    live_contention(engine, o.max_concurrency, pressured);
            }
            return 0;
        }
        const bool ttft    = mode == "--ttft-reuse" || mode == "--ttft-reuse-dflash";
        const bool rewrite = mode == "--rewrite-at-frontier";
        if (mode == "--ram-tiers" || ttft || rewrite) {
            check(argc == 6 &&
                      (std::string_view(argv[5]) == "nvfp4" || std::string_view(argv[5]) == "tq"),
                  "reuse qualification requires nvfp4 or tq");
            const bool ram    = mode == "--ram-tiers" || ttft;
            const bool dflash = mode == "--ttft-reuse-dflash";
            if (std::string_view(argv[5]) == "tq") o.kv_cache_format = KvCacheFormat::TqK4V3;
            o.max_concurrency = 1;
            o.max_context     = ttft ? 16448 : 256;
            // One-column cold prefill gives exactly the same represented route as
            // reuse + suffix at each selected block and page straddle.
            o.prefill_chunk = ttft ? 256 : 1;
            if (ram) {
                o.kv_ram_capacity_bytes = (ttft ? 256U : 640U) << 20;
                o.kv_ram_system_prompts = 1;
            }
            if (dflash)
                o.speculative = {.backend        = SpeculativeBackend::DFlash,
                                 .draft_tokens   = 7,
                                 .adaptive_draft = true};
            Engine engine(o);
            if (ttft)
                reuse_ttft(engine);
            else if (rewrite)
                replay_at_reused_frontier(engine);
            else
                ram_parity(engine);
            return 0;
        }
        if (mode == "--adaptive-greedy") {
            check(argc == 6 || (argc == 7 && std::string_view(argv[6]) == "tq"),
                  "expected C and optional tq codec");
            if (argc == 7) o.kv_cache_format = KvCacheFormat::TqK4V3;
            o.max_concurrency = std::stoul(argv[5]);
            o.prefill_chunk   = 256;
            fixed_dflash_options(o, true);
            Engine engine(o);
            fixed_dflash(engine, argv[3], o.max_concurrency, 7, true);
            return 0;
        }
        if (mode == "--fixed-greedy" || mode == "--mask-overlap-perf") {
            const bool tq =
                mode == "--fixed-greedy" && argc == 8 && std::string_view(argv[7]) == "tq";
            check(argc == 7 || tq,
                  "fixed DFlash qualification requires C and K, optionally tq for greedy");
            if (tq) o.kv_cache_format = KvCacheFormat::TqK4V3;
            o.max_concurrency = std::stoul(argv[5]);
            const int k       = std::stoi(argv[6]);
            check(k >= -1 && k <= 7, "invalid qualification K");
            if (k >= 0)
                o.speculative = {.backend      = SpeculativeBackend::DFlash,
                                 .draft_tokens = std::uint32_t(k)};
            o.prefill_chunk = 256;
            Engine engine(o);
            if (mode == "--mask-overlap-perf")
                mask_overlap_perf(engine, o.max_concurrency, k);
            else
                fixed_dflash(engine, argv[3], o.max_concurrency, k);
            return 0;
        }
        if (mode == "--retry-twice" || mode == "--retry-dflash") {
            const bool dflash = mode != "--retry-twice";
            o.max_context     = 2048;
            o.max_concurrency = 1;
            o.kv_capacity     = KvCapacityPolicy::explicit_capacity(o.max_context);
            if (dflash) o.speculative = {.backend = SpeculativeBackend::DFlash, .draft_tokens = 7};
            if (mode == "--retry-dflash") {
                check(argc == 6, "DFlash retry requires a numeric trace path");
                o.qwen4.speculation_log = argv[5];
            }
            Engine engine(o);
            check(engine.memory_summary().kv_capacity_headroom_bytes == 0,
                  "explicit capacity charged automatic headroom");
            retry_twice(engine, dflash);
            return 0;
        }
        std::array<PreparedPrompt, 2> foreign;
        if (mode == "--foreign" && argc == 6)
            foreign = prepare_foreign(argv[5]);
        else
            check(argc == 4, "unknown test mode");
        Engine engine(o);
        const auto mem = engine.memory_summary();
        check(engine.load_summary().model_id == "qwen4-35b-a3b" && mem.full_context_lanes == 4 &&
                  mem.kv_capacity == 3072 && mem.resident_expert_bytes == 18119393280ULL &&
                  mem.mapped_host_expert_bytes == 0,
              "wrong loaded identity or auto capacity");
        check(mem.available_after_weights_bytes ==
                      mem.runtime_reservation_bytes + mem.planned_slack_bytes &&
                  mem.runtime_reservation_bytes ==
                      mem.sequence.capacity_bytes + mem.workspace.capacity_bytes +
                          mem.device_graph_observed_bytes + mem.device_graph_allowance_bytes &&
                  mem.available_after_startup_bytes >= mem.kv_capacity_headroom_bytes,
              "startup capacity components do not reconcile");
        if (foreign.front()) reject_foreign(engine, std::move(foreign));
        smoke(engine, argv[3]);
        fatal_sampler_failure(engine);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
