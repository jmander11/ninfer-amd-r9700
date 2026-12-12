#include "targets/qwen4/impl/engine/engine_program.h"

#include "core/device.h"
#include "ninfer/ops/p_less_proposal_calibration.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/token_logprobs.h"
#include "runtime/contract/typical_cycle.h"
#include "targets/qwen3/impl/runtime/score_index.h"
#include "targets/qwen4/impl/runtime/draft_round.h"
#include "targets/qwen4/impl/runtime/speculation_log.h"

#include <ninfer/targets/qwen3/prepared_prompt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

namespace ninfer::targets::qwen4 {
namespace {
using namespace runtime;
using Clock = std::chrono::steady_clock;
constexpr int kWords = (kTokenDomain + 31) / 32;
constexpr int kTop = kMaximumTopLogprobs;
static_assert(kTop == ops::kMaximumTopLogprobs);

struct SampleInput {
    std::array<ops::SamplingConfig, kMaxLanes> configs;
    std::array<std::int32_t, kMaxLanes> positions, logprob_enabled;
};
struct SampleOutput {
    std::array<TokenId, kMaxLanes> tokens;
    std::array<std::uint32_t, kMaxLanes> status;
    std::array<float, kMaxLanes> logprobs;
    std::array<TokenId, kMaxLanes * kTop> top_ids;
    std::array<float, kMaxLanes * kTop> top_logprobs;
};

struct SampleLayout {
    explicit SampleLayout(int lanes) {
        LayoutBuilder b;
        const auto panel = [&](DType dtype, std::initializer_list<std::int32_t> shape) {
            return b.add_tensor(dtype, shape, 256, "Qwen4 sample panel");
        };
        counts = panel(DType::I32, {kTokenDomain, lanes});
        masks = panel(DType::I32, {kWords, lanes});
        logits = panel(DType::BF16, {kVocabRows, lanes});
        input = b.add(sizeof(SampleInput), 256, "Qwen4 sampler ingress");
        output = b.add(sizeof(SampleOutput), 256, "Qwen4 sampler egress");
        workspace = b.add(ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, lanes), 256,
                          "Qwen4 sampler workspace");
        bytes = b.finish(256);
    }
    TensorRegion counts, masks, logits;
    LayoutRegion input, output, workspace;
    std::size_t bytes;
};

ProgramOptions sampler_already_allocated(ProgramOptions options) {
    options.sampler_enabled = false;
    return options;
}

std::exception_ptr row_failure(const char* message) {
    return std::make_exception_ptr(RequestError(RequestErrorKind::Unavailable, message));
}

} // namespace

struct EngineProgram::Impl {
    enum class Phase { Free, Prefill, PrefillSampled, Ready, Sampled, Settled };
    struct Lane {
        Phase phase = Phase::Free;
        qwen3::OutputSession* output = nullptr; // executor owns it until request retirement
        ResolvedExecutionOptions execution;
        std::vector<TokenId> prompt, generated;
        std::uint32_t appended = 0;
        TokenId next_input = -1; // only set when executor commits a generated token
        bool typical_cycle = false;
        GenerationTimings timings;
        SpeculativeStats speculative;
        std::uint64_t serial = 0;
        float draft_temperature = 0.4F;
        std::array<unsigned, ops::kPLessProposalCalibrationTemperatureCount> trials{};
        std::array<double, ops::kPLessProposalCalibrationTemperatureCount> agreement{};
    };

    Impl(DeviceContext& context, const ModelView& model, const ExpertRecordSource& experts,
         const NgramHashConstants& hash, const std::filesystem::path& table, ProgramOptions opts,
         std::size_t dense_bytes, const artifact::LoadProgress* progress)
        : device(context), options(opts), dense_device_bytes(dense_bytes),
          free_after_dense(context.available_vram()), layout(opts.lanes), backing(layout.bytes),
          host_input(sizeof(SampleInput)), host_output(sizeof(SampleOutput)),
          host_masks(sizeof(std::uint32_t) * kWords * opts.lanes),
          workspace(layout.workspace.bind(storage())),
          program(context, model, experts, hash, table, sampler_already_allocated(opts), progress) {
        if (!opts.speculation_log.empty()) numeric.emplace(opts.speculation_log);
    }

    [[nodiscard]] DeviceSpan storage() const { return {backing.data(), backing.size()}; }
    [[nodiscard]] Tensor counts(std::uint32_t lane) const {
        return layout.counts.bind(storage()).slice(1, lane, 1);
    }
    [[nodiscard]] RoundLogprobs logprobs(std::size_t rows, bool enabled) const {
        if (!enabled) return {};
        return {std::span(records.logprobs).first(rows), std::span(records.top_ids).first(rows * kTop),
                std::span(records.top_logprobs).first(rows * kTop)};
    }
    void record_commit(std::uint32_t lane, TokenId token, bool terminal) {
        auto& entry = lanes.at(lane);
        if (!terminal) {
            const auto& sampling = entry.execution.sampling;
            if (sampling.temperature > 0 && !sampling.p_less &&
                (sampling.presence_penalty != 0 || sampling.frequency_penalty != 0)) {
                entry.generated.push_back(token);
            } else if (sampling.p_less && sampling.temperature > 0) {
                entry.generated.push_back(token);
            }
            entry.next_input = token;
        }
        entry.phase = terminal ? Phase::Settled : Phase::Ready;
    }
    ops::SamplingConfig make_config(std::uint32_t lane, int compact, bool& cycle, bool root_mask = true) {
        auto& entry = lanes.at(lane);
        const auto& exec = entry.execution;
        const auto& s = exec.sampling;
        ops::SamplingConfig cfg{.temperature = s.temperature, .top_k = s.top_k,
            .top_p = s.top_p, .min_p = s.min_p, .presence_penalty = s.presence_penalty,
            .frequency_penalty = s.frequency_penalty, .p_less = s.p_less ? 1 : 0, .seed = s.seed};
        // sample() tentatively increments this token's counter. Rejection restores it from
        // the committed host ledger; cancelled/failed lanes are discarded.
        if (s.temperature > 0 && !s.p_less &&
            (s.presence_penalty != 0 || s.frequency_penalty != 0)) {
            cfg.token_counts = static_cast<std::int32_t*>(counts(lane).data);
        }
        cfg.suppressed_token_count = static_cast<std::int32_t>(exec.suppressed_token_count);
        std::copy_n(exec.suppressed_token_ids.begin(), exec.suppressed_token_count,
                    cfg.suppressed_tokens);
        if (entry.typical_cycle && entry.output) {
            const auto exclude = typical_exclude_for_sample(entry.output->in_reasoning(), s.p_less,
                                                           s.temperature, entry.generated);
            if (exclude >= 0 && entry.output->reasoning_cycle_exclusion_allowed(exclude)) {
                cfg.typical_exclude = exclude;
                cycle = true;
            }
        }
        if (root_mask && entry.output && entry.output->has_token_masks()) {
            auto* mask = static_cast<std::uint32_t*>(host_masks.data()) + compact * kWords;
            constexpr std::array<TokenId, 1> tokens{0};
            constexpr std::array<std::int32_t, 1> parents{-1};
            entry.output->fill_token_masks(tokens, parents, {mask, kWords});
            mask[kWords - 1] &= (std::uint32_t{1} << (kTokenDomain % 32)) - 1;
            for (int i = 0; i < cfg.suppressed_token_count; ++i) {
                const auto token = cfg.suppressed_tokens[i];
                mask[token / 32] &= ~(std::uint32_t{1} << (token % 32));
            }
            if (std::none_of(mask, mask + kWords, [](std::uint32_t word) { return word != 0; })) {
                throw RequestError(RequestErrorKind::InvalidOutputConstraint,
                                   "Qwen4 output mask has no eligible token");
            }
            auto* dst = layout.masks.bind(storage()).slice(1, compact, 1).data;
            cfg.allowed_token_words = static_cast<const std::uint32_t*>(dst);
        }
        return cfg;
    }

    struct SampleBatch {
        BatchedGeneratedRound round;
        std::array<std::size_t, kMaxLanes> member_rows{};
        std::array<int, kMaxLanes> forward_rows{}; // -1: sample the retained tail
        int width = 0;
        bool any_logprobs = false;
    };

    bool prepare_sample(SampleBatch& batch, std::size_t row, std::uint32_t lane, int forward_row) {
        errors[row] = nullptr;
        row_counts[row] = 0;
        auto& input = *static_cast<SampleInput*>(host_input.data());
        auto* out = static_cast<SampleOutput*>(layout.output.bind(storage()).data);
        const int i = batch.width;
        try {
            input.configs[i] = make_config(lane, i, batch.round.cycle_exclusions[row]);
        } catch (const RequestError&) {
            errors[row] = std::current_exception();
            return false;
        }
        input.configs[i].nonfinite_logits = &out->status[i];
        input.positions[i] = program.position(lane) + (forward_row >= 0 ? 1 : 0);
        const bool want = lanes[lane].execution.token_logprobs;
        input.logprob_enabled[i] = want;
        batch.any_logprobs |= want;
        batch.member_rows[i] = row;
        batch.forward_rows[i] = forward_row;
        ++batch.width;
        return true;
    }

    void enqueue_sample(const SampleBatch& batch, std::span<const std::uint32_t> members,
                        int purpose, Tensor panel, bool direct_logits) {
        const auto stream = device.stream;
        const auto& input = *static_cast<const SampleInput*>(host_input.data());
        auto* in = static_cast<SampleInput*>(layout.input.bind(storage()).data);
        auto* out = static_cast<SampleOutput*>(layout.output.bind(storage()).data);
        const int width = batch.width;
        if (!direct_logits) {
            const Tensor forwarded = panel;
            panel = layout.logits.bind(storage()).slice(1, 0, width);
            for (int i = 0; i < width; ++i) {
                const int f = batch.forward_rows[i];
                const Tensor src = f >= 0 ? forwarded.slice(1, f, 1)
                                          : program.tail(members[batch.member_rows[i]]);
                HIP_CHECK(hipMemcpyAsync(panel.slice(1, i, 1).data, src.data, src.bytes(),
                                         hipMemcpyDeviceToDevice, stream));
            }
        }
        for (int i = 0; i < width; ++i) {
            if (!input.configs[i].allowed_token_words) continue;
            const auto* mask = static_cast<const std::uint32_t*>(host_masks.data()) + i * kWords;
            auto* dst = layout.masks.bind(storage()).slice(1, i, 1).data;
            HIP_CHECK(hipMemcpyAsync(dst, mask, sizeof(*mask) * kWords, hipMemcpyHostToDevice, stream));
            lanes[members[batch.member_rows[i]]].output->record_token_mask_upload(sizeof(*mask) * kWords);
        }
        HIP_CHECK(hipMemcpyAsync(in, &input, sizeof(input), hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipMemsetAsync(out->status.data(), 0, width * sizeof(std::uint32_t), stream));
        Tensor ids(out->tokens.data(), DType::I32, {width});
        const Tensor pos(in->positions.data(), DType::I32, {width});
        ops::sample(panel, ids, kTokenDomain, in->configs.data(), pos, purpose, workspace, stream);
        if (batch.any_logprobs) {
            const Tensor logit_view(panel.data, DType::BF16, {panel.ne[0], 1, width});
            const Tensor token_view(ids.data, DType::I32, {1, width});
            const Tensor enabled(in->logprob_enabled.data(), DType::I32, {width});
            Tensor probs(out->logprobs.data(), DType::FP32, {1, width});
            Tensor top_ids(out->top_ids.data(), DType::I32, {kTop, 1, width});
            Tensor top_probs(out->top_logprobs.data(), DType::FP32, {kTop, 1, width});
            ops::token_logprobs(logit_view, token_view, enabled, nullptr, nullptr, kTokenDomain,
                                probs, top_ids, top_probs, stream);
        }
        HIP_CHECK(hipMemcpyAsync(host_output.data(), out, sizeof(*out), hipMemcpyDeviceToHost, stream));
    }

    BatchedGeneratedRound finish_sample(SampleBatch& batch, std::size_t members,
                                       const DecodeResult* forward = nullptr) {
        const auto& input = *static_cast<const SampleInput*>(host_input.data());
        const auto& result = *static_cast<const SampleOutput*>(host_output.data());
        for (int i = 0; i < batch.width; ++i) {
            const auto row = batch.member_rows[i];
            const int f = batch.forward_rows[i];
            if (f >= 0 && !forward->healthy[f]) {
                errors[row] = row_failure("Qwen4 QSA append failed");
                continue; // these logits are not valid; their sample/status is unlicensed
            }
            const TokenId token = result.tokens[i];
            if (result.status[i] != 0 || token < 0 || token >= kTokenDomain ||
                (input.logprob_enabled[i] && !std::isfinite(result.logprobs[i]))) {
                throw std::runtime_error("Qwen4 sampler produced invalid logits or token");
            }
            records.tokens[row] = token;
            row_counts[row] = 1;
            if (input.logprob_enabled[i]) {
                records.logprobs[row] = result.logprobs[i];
                std::copy_n(result.top_ids.data() + i * kTop, kTop,
                            records.top_ids.data() + row * kTop);
                std::copy_n(result.top_logprobs.data() + i * kTop, kTop,
                            records.top_logprobs.data() + row * kTop);
            }
        }
        auto& round = batch.round;
        round.tokens = std::span(records.tokens).first(members);
        round.row_counts = std::span(row_counts).first(members);
        round.row_errors = std::span(errors).first(members);
        round.logprobs = logprobs(members, batch.any_logprobs);
        return round;
    }

    void resolve_speculation(std::span<const std::uint32_t> members,
                             std::span<const std::uint32_t> accepted,
                             std::span<const std::uint8_t> terminal,
                             std::span<const std::uint8_t> cancelled,
                             std::span<const std::uint8_t> rejected);

    DeviceContext& device;
    ProgramOptions options;
    std::size_t dense_device_bytes, free_after_dense;
    SampleLayout layout;
    DeviceBuffer backing;
    PinnedHostBuffer host_input, host_output, host_masks;
    WorkspaceArena workspace;
    Program program;
    std::array<Lane, kMaxLanes> lanes;
    std::array<std::int32_t, kMaxLanes> row_counts{};
    std::array<std::exception_ptr, kMaxLanes> errors{};
    SampleOutput records{};
    std::optional<SpecResult> pending_spec;
    SpeculationLogBatch spec_timing;
    std::array<SpecRow, kMaxLanes> spec_rows{};
    std::optional<SpeculationLog> numeric;
    std::uint64_t next_serial = 0, batch_serial = 0;
};

EngineProgram::EngineProgram(DeviceContext& device, const ModelView& model,
                             const ExpertRecordSource& experts, const NgramHashConstants& hash,
                             const std::filesystem::path& table, ProgramOptions opts,
                             std::size_t dense_device_bytes, const artifact::LoadProgress* progress)
    : impl_(std::make_unique<Impl>(device, model, experts, hash, table, opts, dense_device_bytes,
                                   progress)) {}
EngineProgram::~EngineProgram() = default;

RequestBasePlan EngineProgram::plan_request_base(const qwen3::PreparedPrompt& prompt,
                                                const ResolvedExecutionOptions& execution) const {
    const auto& data = qwen3::PreparedPromptAccess::view(prompt);
    if (data.token_ids.empty() || data.has_media() || std::ranges::any_of(data.token_ids, [](auto id) {
            return id < 0 || id >= kTokenDomain;
        })) {
        throw std::invalid_argument("Qwen4 requires a nonempty prompt in the text token domain");
    }
    const auto n = static_cast<std::uint32_t>(data.token_ids.size());
    const auto capacity = static_cast<std::uint32_t>(impl_->options.context_tokens);
    if (n > capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded, "Qwen4 prompt exceeds max_context");
    }
    RequestBasePlan plan{.resources = {}, .execution = execution};
    auto& s = plan.resources;
    s.prompt_tokens = n;
    s.requested_output_tokens = execution.requested_output_tokens;
    s.effective_output_tokens = std::min(execution.requested_output_tokens, capacity - n + 1);
    s.effective_limit_reason = s.effective_output_tokens == s.requested_output_tokens
        ? FinishReason::OutputLimit : FinishReason::ContextCapacity;
    const auto writes = std::max(s.effective_output_tokens, 1u) - 1;
    s.admission = s.lifetime_admission = {1, pages_for_tokens(n + writes), 0};
    s.window_output_tokens = s.effective_output_tokens;
    const auto chunk = static_cast<std::uint32_t>(impl_->program.prefill_chunk_limit());
    s.service_work_quanta = (n + chunk - 1) / chunk + writes;
    if (data.generation_recovery) {
        s.service_work_quanta += qwen3::GenerationRecoveryContext::maximum_attempts *
            ((n + writes + chunk - 1) / chunk + 2);
    }
    return plan;
}

RequestPlan EngineProgram::plan_request_for_lane(std::uint32_t, const qwen3::PreparedPrompt&,
                                                 const RequestBasePlan& base) const {
    return {base};
}
AdmissionResources EngineProgram::admission_capacity() const {
    return {static_cast<std::uint32_t>(impl_->options.lanes), impl_->program.memory().pages, 0};
}
bool EngineProgram::can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const {
    const auto pool = impl_->program.pool_snapshot();
    return impl_->lanes.at(lane).phase == Impl::Phase::Free &&
           plan.summary().admission.main_kv_pages <= pool.page_group_count - pool.entitled_pages;
}

PrefillStepResult EngineProgram::start_prefill_lane(std::uint32_t lane, qwen3::PreparedPrompt&& prompt,
    RequestPlan&& plan, TransientRegion, qwen3::OutputSession* output, bool) {
    auto& self = *impl_;
    auto& entry = self.lanes.at(lane);
    if (!can_admit_lane(lane, plan)) throw std::logic_error("Qwen4 prefill lacks its reservation");
    auto data = qwen3::PreparedPromptAccess::take(std::move(prompt));
    if (data.token_ids.size() != plan.summary().prompt_tokens)
        throw std::logic_error("Qwen4 prefill prompt differs from its plan");
    const auto reserve = data.token_ids.size() + plan.summary().effective_output_tokens - 1;
    self.program.open(lane, static_cast<int>(reserve));
    entry.phase = Impl::Phase::Prefill;
    entry.execution = plan.execution;
    entry.output = output;
    entry.prompt = std::move(data.token_ids);
    if (self.options.draft_tokens) {
        const auto k = static_cast<std::uint32_t>(*self.options.draft_tokens);
        entry.speculative = {.backend = SpeculativeBackend::DFlash, .enabled = true, .draft_window = k};
        entry.speculative.accepted_per_position.resize(k);
        entry.speculative.rounds_per_draft.resize(k + 1);
        entry.serial = ++self.next_serial;
    }
    if (plan.execution.sampling.temperature > 0 && !plan.execution.sampling.p_less &&
        (plan.execution.sampling.presence_penalty != 0 || plan.execution.sampling.frequency_penalty != 0)) {
        const auto counts = self.counts(lane);
        HIP_CHECK(hipMemsetAsync(counts.data, 0, counts.bytes(), self.device.stream));
    }
    return advance_prefill_lane(lane, false);
}

PrefillStepResult EngineProgram::advance_prefill_lane(std::uint32_t lane, bool) {
    auto& self = *impl_;
    auto& entry = self.lanes.at(lane);
    if (entry.phase != Impl::Phase::Prefill) throw std::logic_error("Qwen4 prefill phase mismatch");
    const auto started = Clock::now();
    const auto n = std::min(static_cast<std::uint32_t>(entry.prompt.size()) - entry.appended,
                           static_cast<std::uint32_t>(self.program.prefill_chunk_limit()));
    const bool final = entry.appended + n == entry.prompt.size();
    const auto tail = self.program.prefill_chunk(lane, std::span(entry.prompt).subspan(entry.appended, n), final);
    entry.appended += n;
    PrefillStepResult step{.summary = {.prompt_tokens = static_cast<std::uint32_t>(entry.prompt.size())},
                           .round = {}, .processed_prompt_tokens = n, .complete = final};
    if (final) {
        Impl::SampleBatch batch;
        if (!self.prepare_sample(batch, 0, lane, -1)) std::rethrow_exception(self.errors[0]);
        self.enqueue_sample(batch, {&lane, 1}, ops::kSamplePurposePrefill, tail, true);
        self.device.synchronize();
        const auto sampled = self.finish_sample(batch, 1);
        step.round = {sampled.tokens, sampled.logprobs};
        entry.phase = Impl::Phase::PrefillSampled;
        entry.prompt = {};
    }
    entry.timings.prefill_seconds += std::chrono::duration<double>(Clock::now() - started).count();
    return step;
}

void EngineProgram::resolve_prefill_lane(std::uint32_t lane, bool terminal) {
    auto& self = *impl_;
    if (self.lanes.at(lane).phase != Impl::Phase::PrefillSampled)
        throw std::logic_error("Qwen4 has no pending prefill sample");
    self.record_commit(lane, self.records.tokens[0], terminal);
}

BatchedGeneratedRound EngineProgram::decode_batch(std::span<const std::uint32_t> members,
                                                  std::span<const RoundBudget> budgets) {
    auto& self = *impl_;
    const auto started = Clock::now();
    if (self.options.draft_tokens) {
        if (self.pending_spec) throw std::logic_error("Qwen4 has an unresolved DFlash batch");
        BatchedGeneratedRound round;
        for (std::size_t row = 0; row < members.size(); ++row) {
            const auto lane = members[row];
            auto& entry = self.lanes.at(lane);
            if (entry.phase != Impl::Phase::Ready || entry.next_input < 0 || !budgets[row].generated_tokens_remaining)
                throw std::logic_error("Qwen4 DFlash requires a ready anchor and budget");
            auto config = self.make_config(lane, static_cast<int>(row), round.cycle_exclusions[row], false);
            if (config.p_less && config.temperature > 0)
                config.draft_temperature = self.options.draft_temperature.value_or(entry.draft_temperature);
            self.spec_rows[row] = {static_cast<int>(lane), entry.next_input,
                budgets[row].generated_tokens_remaining, config, entry.output, entry.execution.token_logprobs};
        }
        // Qwen4 currently admits neither RAM nor disk tiers, so no copy can overlap this
        // replay. This is the launch boundary at which tier-enabled routes classify timing.
        self.pending_spec = self.program.speculate(std::span(self.spec_rows).first(members.size()),
                                                   AdaptiveTimingSample::Clean,
                                                   self.numeric ? &self.spec_timing.candidates : nullptr);
        const auto& packet = *self.pending_spec;
        round.tokens = packet.tokens;
        round.logprobs = packet.logprobs;
        round.row_counts = packet.counts;
        round.row_errors = packet.errors;
        round.row_stride = static_cast<std::uint32_t>(packet.width);
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        for (auto lane : members) {
            self.lanes[lane].phase = Impl::Phase::Sampled;
            self.lanes[lane].timings.decode_seconds += seconds;
        }
        return round;
    }
    std::array<DecodeRow, kMaxLanes> rows{};
    Impl::SampleBatch batch;
    int width = 0;
    for (std::size_t row = 0; row < members.size(); ++row) {
        const auto lane = members[row];
        auto& entry = self.lanes.at(lane);
        if (entry.phase != Impl::Phase::Ready || budgets[row].generated_tokens_remaining == 0)
            throw std::logic_error("Qwen4 decode requested without a ready row and budget");
        const int forward_row = entry.next_input >= 0 ? width : -1;
        if (self.prepare_sample(batch, row, lane, forward_row) && forward_row >= 0) {
            rows[width++] = {static_cast<int>(lane), std::exchange(entry.next_input, -1)};
        }
        entry.phase = Impl::Phase::Sampled;
    }
    DecodeResult forward;
    if (width != 0) {
        forward = self.program.decode(std::span(rows).first(width), [&](const Tensor& logits) {
            self.enqueue_sample(batch, members, ops::kSamplePurposeDecode, logits, width == batch.width);
        }); // one stream completion covers QSA status, sampler status/IDs and optional logprobs
    } else if (batch.width != 0) {
        // All rows are resampling a settled tail after rejection.
        self.enqueue_sample(batch, members, ops::kSamplePurposeDecode, {}, false);
        self.device.synchronize();
    }
    auto round = self.finish_sample(batch, members.size(), &forward);
    const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
    for (auto lane : members) self.lanes[lane].timings.decode_seconds += seconds;
    return round;
}

void EngineProgram::resolve_pending_batch(std::span<const std::uint32_t> members,
    std::span<const std::uint32_t> accepted, std::span<const std::uint8_t> terminal,
    std::span<const std::uint8_t> cancelled, std::span<const std::uint8_t> rejected) {
    auto& self = *impl_;
    if (self.pending_spec) {
        self.resolve_speculation(members, accepted, terminal, cancelled, rejected);
        return;
    }
    for (std::size_t row = 0; row < members.size(); ++row) {
        const auto lane = members[row];
        auto& entry = self.lanes.at(lane);
        const bool discarded = self.errors[row] || cancelled[row] || rejected[row];
        if (entry.phase != Impl::Phase::Sampled || accepted[row] != (discarded ? 0u : 1u))
            throw std::logic_error("Qwen4 decode resolution exceeds the licensed row");
        if (discarded) {
            // A rejection keeps exactly the prior committed frontier. Resample from its tail
            // with the new eligibility next round, without appending the preceding token twice.
            if (rejected[row]) {
                const auto& s = entry.execution.sampling;
                if (s.temperature > 0 && !s.p_less &&
                    (s.presence_penalty != 0 || s.frequency_penalty != 0)) {
                    const auto token = self.records.tokens[row];
                    auto count = self.counts(lane).slice(0, token, 1);
                    ops::set_i32_scalar(count, static_cast<std::int32_t>(
                        std::ranges::count(entry.generated, token)), self.device.stream);
                }
            }
            entry.phase = rejected[row] ? Impl::Phase::Ready : Impl::Phase::Settled;
        } else {
            self.record_commit(lane, self.records.tokens[row], terminal[row] != 0);
        }
    }
}

void EngineProgram::Impl::resolve_speculation(std::span<const std::uint32_t> members,
    std::span<const std::uint32_t> accepted, std::span<const std::uint8_t> terminal,
    std::span<const std::uint8_t> cancelled, std::span<const std::uint8_t> rejected) {
    const auto started = Clock::now();
    const auto packet = *pending_spec;
    const int k = packet.width - 1;
    for (std::size_t row = 0; row < members.size(); ++row) {
        const auto lane = members[row];
        const auto& entry = lanes.at(lane);
        const bool discard = cancelled[row] || rejected[row] || packet.errors[row];
        if (spec_rows[row].lane != static_cast<int>(lane) || entry.phase != Phase::Sampled ||
            (discard ? accepted[row] != 0 : accepted[row] == 0 || accepted[row] >
                static_cast<std::uint32_t>(packet.counts[row]))) {
            throw std::logic_error("Qwen4 DFlash resolution exceeds its licensed prefix");
        }
        // Acceptance tentatively counts its complete walk. Restore touched counters from
        // the committed ledger plus the surviving output prefix before the publication fence.
        const auto& config = spec_rows[row].sampling;
        if (!terminal[row] && config.temperature > 0 && config.token_counts) {
            const auto tokens = packet.tokens.subspan(row * packet.width, packet.raw_counts[row]);
            const auto published = tokens.first(accepted[row]);
            const auto dropped = tokens.subspan(accepted[row]);
            for (auto it = dropped.begin(); it != dropped.end(); ++it) {
                if (std::find(dropped.begin(), it, *it) != it) continue;
                auto count = counts(lane).slice(0, *it, 1);
                ops::set_i32_scalar(count, static_cast<std::int32_t>(std::ranges::count(entry.generated, *it) +
                    std::ranges::count(published, *it)), device.stream);
            }
        }
    }
    program.resolve_speculation(accepted);
    ++batch_serial;
    std::array<SpeculationLogRow, kMaxLanes> log_rows;
    for (std::size_t row = 0; row < members.size(); ++row) {
        const auto lane = members[row];
        auto& entry = lanes[lane];
        const auto count = accepted[row];
        if (count) {
            const auto tokens = packet.tokens.subspan(row * packet.width, count);
            for (std::size_t col = 0; col < count; ++col)
                record_commit(lane, tokens[col], terminal[row] && col + 1 == count);
        } else {
            entry.phase = rejected[row] ? Phase::Ready : Phase::Settled;
        }
        const auto& cfg = spec_rows[row].sampling;
        auto& stats = entry.speculative;
        const int extent = packet.extents[row];
        const auto kept = std::min(count, static_cast<std::uint32_t>(packet.accepted[row]));
        if (count) {
            stats.live_draft_tokens = k;
            ++stats.rounds_per_draft[k];
            if (extent == 0) ++stats.fallback_steps;
            else {
                ++stats.rounds;
                stats.drafted_tokens += extent;
                stats.accepted_tokens += kept;
                for (std::uint32_t hop = 0; hop < kept; ++hop) ++stats.accepted_per_position[hop];
            }
            if (extent && cfg.temperature > 0 && cfg.p_less) {
                stats.p_less_draft_temperature = cfg.draft_temperature;
                constexpr auto grid = ops::kPLessProposalCalibrationTemperatures;
                if (!packet.calibration.empty() && count == static_cast<std::uint32_t>(packet.raw_counts[row])) {
                    for (int hop = 0; hop < extent; ++hop) {
                        for (std::size_t g = 0; g < grid.size(); ++g) {
                            const float v = packet.calibration[(row * k + hop) * grid.size() + g];
                            if (!(v >= 0 && v <= 1.000001F)) continue;
                            if (entry.trials[g] >= 256) {
                                entry.trials[g] /= 2;
                                entry.agreement[g] *= 0.5;
                            }
                            ++entry.trials[g];
                            entry.agreement[g] += v;
                        }
                    }
                    const auto score = [&](std::size_t g) {
                        return (entry.agreement[g] + 16 * 0.65) / (entry.trials[g] + 16);
                    };
                    std::size_t best = 2; // 0.4 prior until a grid arm separates.
                    for (std::size_t g = 0; g < grid.size(); ++g) if (score(g) > score(best)) best = g;
                    entry.draft_temperature = grid[best];
                }
            }
        }
        if (numeric) {
            auto& item = log_rows[row];
            item = {.request = entry.serial, .batch = batch_serial,
                .lanes = static_cast<int>(members.size()), .k = k, .extent = extent,
                .sampler = cfg.temperature <= 0 ? 0 : cfg.p_less ? 2 : 1,
                .accepted = kept, .published = count,
                .draft_temperature = extent == 0 || cfg.temperature <= 0 ? 0 :
                                     cfg.p_less ? cfg.draft_temperature : cfg.temperature,
                .full_walk = draft_walk(count, packet.raw_counts[row]) == AdaptiveWalk::Complete,
                .explored = packet.choice.role == AdaptiveRoundRole::PoolProbe,
                .time_source = packet.choice.timing.source, .replay_ms = packet.replay_ms};
            constexpr int candidates = 16;
            for (int hop = 0; hop < extent; ++hop) {
                const auto q = packet.proposal_q.subspan((row * k + hop) * candidates, candidates);
                item.top1[hop] = *std::ranges::max_element(q);
            }
        }
    }
    pending_spec.reset();
    const double elapsed = std::chrono::duration<double>(Clock::now() - started).count();
    if (numeric) {
        spec_timing.append_width = packet.append_width;
        numeric->submit(std::span(log_rows).first(members.size()), spec_timing);
    }
    for (auto lane : members) lanes[lane].timings.decode_seconds += elapsed;
}

void EngineProgram::abort_lane(std::uint32_t lane) noexcept {
    auto& self = *impl_;
    self.program.close(static_cast<int>(lane));
    self.lanes[lane] = {};
}
void EngineProgram::set_suppressed_tokens_lane(std::uint32_t lane, std::span<const TokenId> tokens) {
    auto& exec = impl_->lanes.at(lane).execution;
    if (tokens.size() > exec.suppressed_token_ids.size()) throw std::logic_error("too many stops");
    std::ranges::copy(tokens, exec.suppressed_token_ids.begin());
    exec.suppressed_token_count = static_cast<std::uint32_t>(tokens.size());
}
void EngineProgram::set_typical_cycle_reasoning_lane(std::uint32_t lane, bool enabled) {
    impl_->lanes.at(lane).typical_cycle = enabled;
}
GenerationTimings EngineProgram::generation_timings_lane(std::uint32_t lane) const {
    return impl_->lanes.at(lane).timings;
}
SpeculativeStats EngineProgram::speculative_stats_lane(std::uint32_t lane) const {
    return impl_->lanes.at(lane).speculative;
}

void EngineProgram::validate_score_options(const ScoreOptions& options) {
    if (options.schedule != ScoreSchedule::Prefill) {
        throw std::invalid_argument("Qwen4 supports only the prefill scoring schedule");
    }
}

ScoreResult EngineProgram::score(qwen3::PreparedPrompt&& prompt, RequestPlan&& plan,
                                 TransientRegion, const ScoreOptions& options) {
    validate_score_options(options);
    auto& self = *impl_;
    auto data = qwen3::PreparedPromptAccess::take(std::move(prompt));
    const auto n = plan.summary().prompt_tokens;
    const auto skip = resolve_score_skip(n, options.skip_tokens);
    const auto started = Clock::now();
    self.device.bind_to_current_thread(); // synchronous idle Engine scoring may run on any thread
    // Run the same prompt columns as ordinary prefill, including the last input. A
    // dummy label licenses that column in the score Op, but never enters the result.
    // Dropping the last input instead can change the represented prefill math route.
    self.program.open(0, n);
    struct Close { Program& program; ~Close() { program.close(0); } } close{self.program};
    data.token_ids.push_back(0);
    std::vector<TokenId> argmax(n);
    const auto logprobs = self.program.score(0, data.token_ids, nullptr, argmax);
    ScoreResult result;
    result.prompt_tokens = n;
    result.skip_tokens = skip;
    for (std::uint32_t i = skip; i < n - 1; ++i) {
        record_score_nll(result, -static_cast<double>(logprobs[i]));
        if (std::isfinite(logprobs[i])) result.argmax_token_ids.push_back(argmax[i]);
    }
    result.score_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    if (result.tokens_scored != 0) {
        result.mean_nll = result.sum_nll / result.tokens_scored;
        result.perplexity = std::exp(result.mean_nll);
    }
    return result;
}

MemorySummary EngineProgram::memory_summary() const {
    const auto& self = *impl_;
    const auto& mem = self.program.memory();
    MemorySummary out;
    out.device = self.device.device;
    out.max_context = mem.context_tokens;
    out.kv_capacity = mem.pages * kPagedKVPageSize;
    out.full_context_lanes = mem.full_context_lanes;
    out.resident_expert_bytes = mem.resident_expert_bytes;
    out.mapped_host_expert_bytes = mem.host_expert_bytes;
    const auto weights = self.dense_device_bytes + mem.resident_expert_bytes;
    out.weights = {weights, weights, weights};
    const auto seq = mem.state_bytes + mem.pool_bytes;
    out.sequence = {seq, seq, seq};
    const auto workspace = mem.forward_bytes + self.layout.bytes;
    out.workspace = {workspace, workspace, workspace};
    out.device_graph_allowance_bytes = mem.startup.driver_allowance_bytes;
    out.device_graph_observed_bytes = mem.free_before_graphs - std::min(mem.free_before_graphs,
                                                                       mem.free_after_graphs);
    LayoutBuilder layout;
    out.kv_payload_bytes = plan_qsa_cache(layout, self.options.codec, mem.context_tokens,
                                         mem.pages, self.options.lanes).storage.payload_bytes();
    return out;
}
KvCapacityResolution EngineProgram::capacity_resolution(KvCapacityMode mode) const {
    const auto& self = *impl_;
    const auto& mem = self.program.memory();
    const auto lane_pages = pages_for_tokens(mem.context_tokens);
    const auto min_pages = std::max(lane_pages, static_cast<std::uint32_t>(self.options.lanes));
    const auto graph_bytes = mem.free_before_graphs - std::min(mem.free_before_graphs, mem.free_after_graphs);
    const auto fixed = mem.state_bytes + mem.forward_bytes + self.layout.bytes +
                       graph_bytes + mem.startup.device_reservation_bytes();
    const auto min_pool = qsa_pool_bytes(mem.context_tokens, self.options.codec, self.options.lanes, min_pages);
    // Same decomposition for either placement order: charge only the resident portion
    // of the routed weights to the pre-runtime free budget, then charge every runtime cost.
    const auto after_weights = self.free_after_dense - mem.resident_expert_bytes;
    const auto reservation = fixed + mem.pool_bytes;
    if (reservation > after_weights || mem.headroom_bytes > after_weights - reservation)
        throw std::logic_error("Qwen4 capacity exceeds its planned VRAM budget");
    return {.mode = mode, .main_page_groups = mem.pages,
            .maximum_main_page_groups = lane_pages * self.options.lanes,
            .resolved_tokens = mem.pages * kPagedKVPageSize,
            .minimum_runtime_reservation_bytes = fixed + min_pool,
            .runtime_reservation_bytes = reservation,
            .available_after_weights_bytes = after_weights,
            .available_after_startup_bytes = mem.free_at_ready,
            .automatic_headroom_bytes = mem.headroom_bytes,
            .planned_slack_bytes = after_weights - reservation};
}
KvGpuSnapshot EngineProgram::kv_gpu_snapshot() const { return {.main = impl_->program.pool_snapshot(), .spec = {}}; }

} // namespace ninfer::targets::qwen4
