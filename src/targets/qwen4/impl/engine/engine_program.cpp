#include "targets/qwen4/impl/engine/engine_program.h"

#include "core/capacity_exhausted.h"
#include "core/device.h"
#include "ninfer/ops/p_less_proposal_calibration.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/scalar.h"
#include "ninfer/ops/token_logprobs.h"
#include "runtime/contract/typical_cycle.h"
#include "targets/qwen3/impl/frontend/tokenizer.h"
#include "targets/qwen3/impl/runtime/score_index.h"
#include "targets/qwen3/impl/runtime/kv_disk_cache.h"
#include "runtime/engine/idle_lane_policy.h"
#include "targets/qwen4/impl/runtime/idle_extents.h"
#include "targets/qwen4/impl/runtime/stream_safety.h"
#include "targets/qwen4/impl/runtime/draft_round.h"
#include "targets/qwen4/impl/runtime/speculation_log.h"

#include <ninfer/targets/qwen3/prepared_prompt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <unordered_map>
#include <utility>

namespace ninfer::targets::qwen4 {
namespace {
using namespace runtime;
namespace tier       = qwen3::detail;
using Clock          = std::chrono::steady_clock;
constexpr int kWords = (kTokenDomain + 31) / 32;
constexpr int kTop   = kMaximumTopLogprobs;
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
        counts    = panel(DType::I32, {kTokenDomain, lanes});
        masks     = panel(DType::I32, {kWords, lanes});
        logits    = panel(DType::BF16, {kVocabRows, lanes});
        input     = b.add(sizeof(SampleInput), 256, "Qwen4 sampler ingress");
        output    = b.add(sizeof(SampleOutput), 256, "Qwen4 sampler egress");
        workspace = b.add(ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, lanes), 256,
                          "Qwen4 sampler workspace");
        bytes     = b.finish(256);
    }

    TensorRegion counts, masks, logits;
    LayoutRegion input, output, workspace;
    std::size_t bytes;
};

ProgramOptions sampler_already_allocated(ProgramOptions options) {
    options.sampler_enabled = false;
    return options;
}

// Startup memory report. Labels are summed, sorted largest first and printed in MiB.
std::vector<LayoutPart> merged(const std::vector<LayoutPart>& parts) {
    std::vector<LayoutPart> out;
    for (const auto& part : parts) {
        const auto same = std::ranges::find(out, part.label, &LayoutPart::label);
        if (same == out.end())
            out.push_back(part);
        else
            same->bytes += part.bytes;
    }
    std::ranges::stable_sort(out, std::greater{}, &LayoutPart::bytes);
    return out;
}

std::string mib(std::size_t bytes) {
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", static_cast<double>(bytes) / (1U << 20));
    return text;
}

// `floor`: smaller parts are left to the caller's remainder.
std::string listed(const std::vector<LayoutPart>& parts, std::size_t floor, std::size_t& sum) {
    std::string out;
    for (const auto& part : merged(parts)) {
        if (part.bytes < floor || part.bytes == 0) continue;
        out += (out.empty() ? "" : ", ") + part.label + "=" + mib(part.bytes);
        sum += part.bytes;
    }
    return out;
}

std::uint32_t window_end(std::uint32_t prompt, std::uint32_t output) {
    return prompt + std::max(output, 1U) - 1;
}

int reserve_tokens(const RequestPlanSummary& plan) {
    return static_cast<int>(window_end(plan.prompt_tokens, plan.window_output_tokens));
}

bool tracks_counts(const ResolvedSamplingParameters& s) {
    return s.temperature > 0 && !s.p_less && (s.presence_penalty != 0 || s.frequency_penalty != 0);
}

constexpr std::size_t kCountBytes = kTokenDomain * sizeof(std::int32_t);

PrefixReusePath rewrite_path(qwen3::RewriteCheckpointKind kind) {
    return kind == qwen3::RewriteCheckpointKind::TurnClosure
               ? PrefixReusePath::RestoreTurnCheckpoint
               : PrefixReusePath::RestoreResponseCheckpoint;
}

std::exception_ptr row_failure(const char* message) {
    return std::make_exception_ptr(RequestError(RequestErrorKind::Unavailable, message));
}

} // namespace

struct EngineProgram::Impl {
    enum class Phase { Free, Retained, Staged, Prefill, PrefillSampled, Ready, Sampled, Settled };

    struct Lane {
        Phase phase                  = Phase::Free;
        qwen3::OutputSession* output = nullptr; // executor owns it until request retirement
        ResolvedExecutionOptions execution;
        std::vector<TokenId> prompt, generated, ledger;
        std::vector<std::uint64_t> hashes;
        std::vector<std::uint32_t> closures;
        std::optional<qwen3::RewriteCheckpointSpec> rewrite_spec, capture_rewrite;
        std::optional<std::uint32_t> capture_system, capture_reply;
        ContinuationHeader rewrite, rollback, staged;
        BeginSummary begin;
        std::uint32_t output_limit = 0, window_output = 0;
        bool retain_resident = false, turn_closed = false;
        std::uint64_t recency     = 0;
        std::uint64_t disk_parent = 0;
        std::uint64_t idle_ram    = 0;
        tier::DiskImageStamp direct_image;
        bool direct_full = false, direct_branch = false;
        TokenId next_input = -1; // only set when executor commits a generated token
        bool typical_cycle = false;
        GenerationTimings timings;
        SpeculativeStats speculative;
        std::uint64_t serial    = 0;
        float draft_temperature = 0.4F;
        std::array<unsigned, ops::kPLessProposalCalibrationTemperatureCount> trials{};
        std::array<double, ops::kPLessProposalCalibrationTemperatureCount> agreement{};

        [[nodiscard]] std::uint32_t reservation_end(std::uint32_t output_tokens) const {
            return std::max(static_cast<std::uint32_t>(ledger.size()),
                            window_end(begin.prompt_tokens, output_tokens));
        }
    };

    struct Suspended {
        enum class Phase { Saving, Parked, Loading };
        Phase phase        = Phase::Saving;
        std::uint32_t lane = 0, mapped_pages = 0, resumed_output = 0;
        std::uint64_t image = 0;
        Lane entry;
        ContinuationHeader loaded;
        AdaptiveDraftState evidence;
    };

    Impl(DeviceContext& context, const ModelView& model, const ExpertRecordSource& experts,
         std::span<const std::uint32_t> expert_prior, const NgramHashConstants& hash,
         const std::filesystem::path& table, ProgramOptions opts, std::size_t dense_bytes,
         const artifact::LoadProgress* progress, DiskArtifactIdentity identity)
        : device(context), options(opts), dense_device_bytes(dense_bytes),
          free_after_dense(context.available_vram()), layout(opts.lanes), backing(layout.bytes),
          host_input(sizeof(SampleInput)), host_output(sizeof(SampleOutput)),
          host_masks(sizeof(std::uint32_t) * kWords * opts.lanes),
          workspace(layout.workspace.bind(storage())),
          program(context, model, experts, expert_prior, hash, table,
                  sampler_already_allocated(opts), progress),
          idle(opts.idle_timeout) {
        if (!opts.speculation_log.empty()) {
            numeric.emplace(opts.speculation_log, opts.draft_tokens.value_or(0),
                            opts.adaptive_draft);
        }
        if (opts.reserve_kv_ram_bytes) {
            ram.emplace(opts.reserve_kv_ram_bytes, opts.system_prompt_limit);
            ram->set_exact_geometry(
                program.page_image_bytes(1), image_bytes(),
                static_cast<std::size_t>(opts.context_tokens) * sizeof(TokenId) + kCountBytes);
        }
        if (opts.disk_capacity) {
            auto computation =
                "qsa-r9700-v1/" + std::to_string(static_cast<int>(opts.codec)) + "/g16/blocks4/" +
                std::to_string(static_cast<int>(opts.select_budget)) + "/" +
                std::to_string(static_cast<int>(opts.prefill_activation)) +
                (opts.dense_prefill_a8 ? "/dense-a8" : "") +
                (opts.block_score_bf16 ? "/score-bf16" : "") +
                (opts.gdn_state_bf16 ? "/gdn-state-bf16" : "") + (opts.mtp ? "/mtp" : "") +
                "/image/taps-next-read-v1/" + std::to_string(ContinuationHeader::kVersion) + "/" +
                std::to_string(opts.draft_tokens.value_or(-1)) + "/" +
                program.ngram_content_identity() + "/" + identity.frontend;
            auto fp = tier::make_qwen4_disk_fingerprint(
                std::move(identity.model), std::move(identity.weights), std::move(identity.tensors),
                {image_bytes(), std::move(computation)}, program.kv_pool());
            disk.emplace(
                tier::DiskOpenConfig{.location       = opts.disk_location,
                                     .capacity_bytes = opts.disk_capacity,
                                     .compress       = opts.disk_compress,
                                     .max_context = static_cast<std::uint32_t>(opts.context_tokens),
                                     .ram         = &*ram,
                                     .fingerprint = std::move(fp),
                                     .text_pool   = &program.kv_pool(),
                                     .logical_page_bytes = program.page_image_bytes(1),
                                     .restore_io_threads = tier::kKvDiskRestoreIoThreads,
                                     .exact_image_ready  = [this](auto bytes, auto frontier) {
                                         return program.disk_image_ready(bytes, frontier);
                                     }});
            direct_image = DeviceBuffer(program.continuation_layout().bytes);
        }
    }

    ~Impl() {
        if (direct_lane) (void)disk->finish_device_spill(true, true);
        drain_or_abort(device.copy_stream);
        drain_or_abort(device.stream);
    }

    void append_ledger(std::uint32_t lane, std::span<const TokenId> tokens) {
        auto& entry = lanes[lane];
        if (entry.hashes.empty()) entry.hashes.push_back(0);
        for (auto token : tokens)
            entry.hashes.push_back(tier::extend_text_prefix_hash(entry.hashes.back(), token));
        entry.ledger.insert(entry.ledger.end(), tokens.begin(), tokens.end());
        check_ledger(lane);
    }

    void check_ledger(std::uint32_t lane) const {
        if (static_cast<std::size_t>(program.position(lane)) != lanes[lane].ledger.size())
            throw std::logic_error(
                "Qwen4 committed input ledger does not match execution frontier");
    }

    void snapshot(std::uint32_t lane, int index, ContinuationHeader& header) {
        check_ledger(lane);
        const auto next = program.continuation_header(lane);
        program.save_checkpoint(lane, index);
        // Same-stream consumers are ordered; RAM readers wait on the compute frontier.
        header = next;
    }

    [[nodiscard]] auto checkpoint(std::uint32_t lane, PrefixReusePath path) {
        auto& entry = lanes[lane];
        using Image = std::pair<ContinuationHeader, std::span<const std::byte>>;
        if (path == PrefixReusePath::AppendAtFrontier)
            return Image{program.continuation_header(lane), {}};
        if (path == PrefixReusePath::RestoreTurnRollback)
            return Image{entry.rollback, program.checkpoint_storage(lane, 1)};
        return Image{entry.rewrite, program.checkpoint_storage(lane, 0)};
    }

    [[nodiscard]] std::size_t image_bytes() const {
        return program.continuation_layout().bytes + ContinuationHeader::kStorageBytes;
    }

    [[nodiscard]] ExecutionWindow execution_window(std::uint32_t prompt, std::uint32_t output,
                                                   std::uint32_t committed, std::uint32_t mapped,
                                                   std::size_t checkpoints, bool counts) const {
        const auto end   = std::max(committed, window_end(prompt, output));
        const auto pages = std::max(mapped, pages_for_tokens(end));
        return {{1, pages, 0},
                output,
                ram ? tier::ExactRamRecord::packed_bytes(end, program.page_image_bytes(pages),
                                                         (1 + checkpoints) * image_bytes(),
                                                         counts ? kCountBytes : 0)
                    : 0};
    }

    [[nodiscard]] ExecutionWindow execution_window(const Lane& entry, std::uint32_t output,
                                                   std::uint32_t mapped) const {
        if (output > entry.output_limit)
            throw std::logic_error("Qwen4 window exceeds request lifetime");
        return execution_window(entry.begin.prompt_tokens, output, entry.ledger.size(), mapped,
                                (entry.rewrite.frontier != 0) + (entry.rollback.frontier != 0),
                                tracks_counts(entry.execution.sampling));
    }

    void fund_admission(RequestPlan& plan, std::uint32_t source_rewrite) const {
        auto& s = plan.resources;
        // A rewrite before the hit needs an existing compatible head. At the hit
        // it can be copied from the restored state; beyond it, prefill captures it.
        const bool rewrite = plan.rewrite && (plan.rewrite->frontier >= s.reusable_prompt_tokens ||
                                              plan.rewrite->frontier == source_rewrite);
        s.suspension_bytes = execution_window(s.prompt_tokens, s.window_output_tokens, 0, 0,
                                              rewrite + plan.captures_rollback(),
                                              tracks_counts(plan.execution.sampling))
                                 .suspension_bytes;
    }

    struct CaptureImage {
        ContinuationHeader current;
        tier::ExactRamRecord record;
        bool cut;

        [[nodiscard]] std::size_t bytes() const {
            return tier::ExactRamRecord::packed_bytes(current.frontier, record.page_bytes,
                                                      record.image_count() * record.image_bytes,
                                                      record.live_tail_bytes);
        }
    };

    [[nodiscard]] CaptureImage capture_image(std::uint32_t lane, bool system, bool full,
                                             std::uint64_t owner);
    [[nodiscard]] std::uint64_t capture(std::uint32_t lane, bool system, bool full,
                                        std::span<const std::uint64_t> keep,
                                        std::uint64_t owner = 0, bool may_block = true,
                                        bool* deferred = nullptr, bool hold_for_expiry = false);
    enum class DirectResult { Durable, Pending, Failed };
    DirectResult spill_direct(std::uint32_t lane, bool full, bool wait);
    [[nodiscard]] bool direct_covers(std::uint32_t lane, bool full) const;
    void release_ram_claim(std::uint64_t id);
    void leave_idle(std::uint32_t lane);
    [[nodiscard]] std::pair<ContinuationHeader, std::span<const std::byte>>
    read_image(const tier::ExactRamView&, std::size_t index) const;

    [[nodiscard]] std::optional<tier::ExactRamMatch>
    ram_match(std::span<const TokenId> ids, std::span<const std::uint64_t> hashes,
              std::optional<std::uint32_t> system = {}) const {
        return ram->plan_exact(
            ids, hashes,
            [&](std::span<const std::byte> image, std::uint32_t frontier) {
                if (image.size() < ContinuationHeader::kStorageBytes) return false;
                ContinuationHeader header;
                std::memcpy(&header, image.data(), sizeof(header));
                return program.matches_continuation(
                    header, image.size() - ContinuationHeader::kStorageBytes, frontier);
            },
            system);
    }

    [[nodiscard]] DeviceSpan storage() const { return {backing.data(), backing.size()}; }

    [[nodiscard]] Tensor counts(std::uint32_t lane) const {
        return layout.counts.bind(storage()).slice(1, lane, 1);
    }

    [[nodiscard]] RoundLogprobs logprobs(std::size_t rows, bool enabled) const {
        if (!enabled) return {};
        return {std::span(records.logprobs).first(rows),
                std::span(records.top_ids).first(rows * kTop),
                std::span(records.top_logprobs).first(rows * kTop)};
    }

    void record_commit(std::uint32_t lane, TokenId token, bool terminal) {
        auto& entry = lanes.at(lane);
        if (!terminal) {
            const auto& sampling = entry.execution.sampling;
            if (tracks_counts(sampling) || (sampling.p_less && sampling.temperature > 0)) {
                entry.generated.push_back(token);
            }
            entry.next_input = token;
        }
        entry.phase = terminal ? Phase::Settled : Phase::Ready;
    }

    ops::SamplingConfig make_config(std::uint32_t lane, int compact, bool& cycle,
                                    bool root_mask = true) {
        auto& entry      = lanes.at(lane);
        const auto& exec = entry.execution;
        const auto& s    = exec.sampling;
        ops::SamplingConfig cfg{.temperature       = s.temperature,
                                .top_k             = s.top_k,
                                .top_p             = s.top_p,
                                .min_p             = s.min_p,
                                .presence_penalty  = s.presence_penalty,
                                .frequency_penalty = s.frequency_penalty,
                                .p_less            = s.p_less ? 1 : 0,
                                .seed              = s.seed};
        // sample() tentatively increments this token's counter. Rejection restores it from
        // the committed host ledger; cancelled/failed lanes are discarded.
        if (tracks_counts(s)) { cfg.token_counts = static_cast<std::int32_t*>(counts(lane).data); }
        cfg.suppressed_token_count = static_cast<std::int32_t>(exec.suppressed_token_count);
        std::copy_n(exec.suppressed_token_ids.begin(), exec.suppressed_token_count,
                    cfg.suppressed_tokens);
        if (entry.typical_cycle && entry.output) {
            const auto exclude = typical_exclude_for_sample(entry.output->in_reasoning(), s.p_less,
                                                            s.temperature, entry.generated);
            if (exclude >= 0 && entry.output->reasoning_cycle_exclusion_allowed(exclude)) {
                cfg.typical_exclude = exclude;
                cycle               = true;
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
            auto* dst               = layout.masks.bind(storage()).slice(1, compact, 1).data;
            cfg.allowed_token_words = static_cast<const std::uint32_t*>(dst);
        }
        return cfg;
    }

    struct SampleBatch {
        BatchedGeneratedRound round;
        std::array<std::size_t, kMaxLanes> member_rows{};
        std::array<int, kMaxLanes> forward_rows{}; // -1: sample the retained tail
        int width         = 0;
        bool any_logprobs = false;
    };

    bool prepare_sample(SampleBatch& batch, std::size_t row, std::uint32_t lane, int forward_row) {
        errors[row]     = nullptr;
        row_counts[row] = 0;
        auto& input     = *static_cast<SampleInput*>(host_input.data());
        auto* out       = static_cast<SampleOutput*>(layout.output.bind(storage()).data);
        const int i     = batch.width;
        try {
            input.configs[i] = make_config(lane, i, batch.round.cycle_exclusions[row]);
        } catch (const RequestError&) {
            errors[row] = std::current_exception();
            return false;
        }
        input.configs[i].nonfinite_logits = &out->status[i];
        input.positions[i]                = program.position(lane) + (forward_row >= 0 ? 1 : 0);
        const bool want                   = lanes[lane].execution.token_logprobs;
        input.logprob_enabled[i]          = want;
        batch.any_logprobs |= want;
        batch.member_rows[i]  = row;
        batch.forward_rows[i] = forward_row;
        ++batch.width;
        return true;
    }

    void enqueue_sample(const SampleBatch& batch, std::span<const std::uint32_t> members,
                        int purpose, Tensor panel, bool direct_logits) {
        const auto stream = device.stream;
        const auto& input = *static_cast<const SampleInput*>(host_input.data());
        auto* in          = static_cast<SampleInput*>(layout.input.bind(storage()).data);
        auto* out         = static_cast<SampleOutput*>(layout.output.bind(storage()).data);
        const int width   = batch.width;
        if (!direct_logits) {
            const Tensor forwarded = panel;
            panel                  = layout.logits.bind(storage()).slice(1, 0, width);
            for (int i = 0; i < width; ++i) {
                const int f = batch.forward_rows[i];
                const Tensor src =
                    f >= 0 ? forwarded.slice(1, f, 1) : program.tail(members[batch.member_rows[i]]);
                HIP_CHECK(hipMemcpyAsync(panel.slice(1, i, 1).data, src.data, src.bytes(),
                                         hipMemcpyDeviceToDevice, stream));
            }
        }
        for (int i = 0; i < width; ++i) {
            if (!input.configs[i].allowed_token_words) continue;
            const auto* mask = static_cast<const std::uint32_t*>(host_masks.data()) + i * kWords;
            auto* dst        = layout.masks.bind(storage()).slice(1, i, 1).data;
            HIP_CHECK(
                hipMemcpyAsync(dst, mask, sizeof(*mask) * kWords, hipMemcpyHostToDevice, stream));
            lanes[members[batch.member_rows[i]]].output->record_token_mask_upload(sizeof(*mask) *
                                                                                  kWords);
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
        HIP_CHECK(
            hipMemcpyAsync(host_output.data(), out, sizeof(*out), hipMemcpyDeviceToHost, stream));
    }

    BatchedGeneratedRound finish_sample(SampleBatch& batch, std::size_t members,
                                        const DecodeResult* forward = nullptr) {
        const auto& input  = *static_cast<const SampleInput*>(host_input.data());
        const auto& result = *static_cast<const SampleOutput*>(host_output.data());
        for (int i = 0; i < batch.width; ++i) {
            const auto row = batch.member_rows[i];
            const int f    = batch.forward_rows[i];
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
            row_counts[row]     = 1;
            if (input.logprob_enabled[i]) {
                records.logprobs[row] = result.logprobs[i];
                std::copy_n(result.top_ids.data() + i * kTop, kTop,
                            records.top_ids.data() + row * kTop);
                std::copy_n(result.top_logprobs.data() + i * kTop, kTop,
                            records.top_logprobs.data() + row * kTop);
            }
        }
        auto& round      = batch.round;
        round.tokens     = std::span(records.tokens).first(members);
        round.row_counts = std::span(row_counts).first(members);
        round.row_errors = std::span(errors).first(members);
        round.logprobs   = logprobs(members, batch.any_logprobs);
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
    std::uint64_t batch_serial = 0, retain_clock = 0;
    std::optional<tier::KVRamCache> ram;
    DeviceBuffer direct_image;
    std::optional<tier::KVDiskCache> disk;
    IdleLanePolicy idle;
    std::optional<std::uint32_t> direct_lane;
    bool direct_full             = false;
    std::uint64_t restore_ticket = 0;
    std::unordered_map<std::uint64_t, Suspended> suspended;
};

EngineProgram::EngineProgram(DeviceContext& device, const ModelView& model,
                             const ExpertRecordSource& experts,
                             std::span<const std::uint32_t> expert_prior,
                             const NgramHashConstants& hash, const std::filesystem::path& table,
                             ProgramOptions opts, std::size_t dense_device_bytes,
                             const artifact::LoadProgress* progress, DiskArtifactIdentity identity)
    : impl_(std::make_unique<Impl>(device, model, experts, expert_prior, hash, table, opts,
                                   dense_device_bytes, progress, std::move(identity))) {}

EngineProgram::~EngineProgram() = default;

RequestBasePlan EngineProgram::plan_request_base(const qwen3::PreparedPrompt& prompt,
                                                 const ResolvedExecutionOptions& execution) const {
    if (execution.capture_context_checkpoint)
        throw std::invalid_argument("Qwen4 does not support explicit context-checkpoint capture");
    const auto& data = qwen3::PreparedPromptAccess::view(prompt);
    if (data.token_ids.empty() || data.has_media() ||
        std::ranges::any_of(data.token_ids, [](auto id) { return id < 0 || id >= kTokenDomain; })) {
        throw std::invalid_argument("Qwen4 requires a nonempty prompt in the text token domain");
    }
    const auto n        = static_cast<std::uint32_t>(data.token_ids.size());
    const auto capacity = static_cast<std::uint32_t>(impl_->options.context_tokens);
    if (n > capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "Qwen4 prompt exceeds max_context");
    }
    if (data.rope_delta != 0 || data.token_types.size() != n || data.positions.size() != 3 * n ||
        std::ranges::any_of(data.token_types, [](auto type) { return type != 0; })) {
        throw std::invalid_argument("Qwen4 requires canonical text positions and token types");
    }
    for (int axis = 0; axis < 3; ++axis) {
        const auto positions = data.position_axis(axis);
        for (std::uint32_t i = 0; i < n; ++i) {
            if (positions[i] != static_cast<int>(i))
                throw std::invalid_argument("Qwen4 requires equal absolute MRoPE axes");
        }
    }
    RequestBasePlan plan{.resources = {}, .execution = execution, .hashes = {}};
    if (execution.allow_prefix_reuse && data.identity.reusable) {
        auto hashes = std::make_shared<std::vector<std::uint64_t>>();
        hashes->reserve(n + 1);
        hashes->push_back(0);
        for (auto id : data.token_ids)
            hashes->push_back(tier::extend_text_prefix_hash(hashes->back(), id));
        plan.hashes = std::move(hashes);
    }
    auto& s                   = plan.resources;
    s.prompt_tokens           = n;
    s.requested_output_tokens = execution.requested_output_tokens;
    s.effective_output_tokens = std::min(execution.requested_output_tokens, capacity - n + 1);
    s.effective_limit_reason  = s.effective_output_tokens == s.requested_output_tokens
                                    ? FinishReason::OutputLimit
                                    : FinishReason::ContextCapacity;
    const auto writes         = std::max(s.effective_output_tokens, 1u) - 1;
    s.lifetime_admission      = {1, pages_for_tokens(n + writes), 0};
    const bool windows        = chunked_execution_enabled();
    if (windows && s.effective_output_tokens && !execution.reservation_window_tokens)
        throw std::invalid_argument("Qwen4 chunked admission needs a positive output window");
    const auto output =
        windows ? std::min({8192U, execution.reservation_window_tokens, s.effective_output_tokens})
                : s.effective_output_tokens;
    // The cold route can capture its rewrite boundary, but has no source to roll back to.
    const bool checkpoints =
        plan.hashes && execution.cache_write && data.identity.rewrite_checkpoint;
    const auto window =
        impl_->execution_window(n, output, 0, 0, checkpoints, tracks_counts(execution.sampling));
    s.admission            = window.admission;
    s.window_output_tokens = output;
    s.suspension_bytes     = window.suspension_bytes;
    const auto chunk       = static_cast<std::uint32_t>(impl_->program.prefill_chunk_limit());
    s.service_work_quanta  = (n + chunk - 1) / chunk + writes;
    if (data.generation_recovery) {
        s.service_work_quanta += qwen3::GenerationRecoveryContext::maximum_attempts *
                                 ((n + writes + chunk - 1) / chunk + 2);
    }
    return plan;
}

namespace {
RequestPlan prompt_plan(const qwen3::PreparedPromptData& prompt, const RequestBasePlan& base) {
    RequestPlan plan{base, {}, {}};
    if (base.execution.allow_prefix_reuse && base.execution.cache_write && prompt.identity.reusable)
        plan.rewrite = prompt.identity.rewrite_checkpoint;
    return plan;
}
} // namespace

RequestPlan EngineProgram::plan_request_for_lane(std::uint32_t lane,
                                                 const qwen3::PreparedPrompt& prompt,
                                                 const RequestBasePlan& base) const {
    const auto& data = qwen3::PreparedPromptAccess::view(prompt);
    auto plan        = prompt_plan(data, base);
    if (!base.hashes || base.execution.force_cold_prefill || !has_retained_lane(lane)) return plan;
    const auto& entry   = impl_->lanes[lane];
    const auto consider = [&](std::uint32_t frontier, PrefixReusePath path) {
        if (frontier <= plan.resources.reusable_prompt_tokens || frontier > data.token_ids.size() ||
            entry.hashes[frontier] != (*base.hashes)[frontier])
            return;
        if (!std::ranges::equal(std::span(entry.ledger).first(frontier),
                                std::span(data.token_ids).first(frontier)))
            return;
        plan.resources.reusable_prompt_tokens = frontier;
        plan.resources.disk_reuse_path        = path;
        plan.resources.reuse_source           = PrefixReuseSource::VramResident;
        plan.source_lane                      = lane;
    };
    if (impl_->program.continuation_ready(lane))
        consider(entry.ledger.size(), PrefixReusePath::AppendAtFrontier);
    const auto ready = [&](const ContinuationHeader& header) {
        return header.frontier <= entry.ledger.size() &&
               impl_->program.matches_continuation(
                   header, impl_->program.continuation_layout().bytes, header.frontier);
    };
    if (entry.rewrite_spec && ready(entry.rewrite))
        consider(entry.rewrite.frontier, rewrite_path(entry.rewrite_spec->kind));
    if (ready(entry.rollback))
        consider(entry.rollback.frontier, PrefixReusePath::RestoreTurnRollback);
    if (plan.source_lane) impl_->fund_admission(plan, entry.rewrite.frontier);
    return plan;
}

AdmissionResources EngineProgram::admission_capacity() const {
    return {static_cast<std::uint32_t>(impl_->options.lanes), impl_->program.memory().pages, 0};
}

bool EngineProgram::kv_fits_after_releasing(std::uint32_t lane, const AdmissionResources& resources,
                                            std::span<const std::uint32_t> victims) const {
    const auto pool = impl_->program.pool_snapshot();
    auto available  = pool.page_group_count - pool.entitled_pages;
    // The destination's current claim is replaced (or, for a staged transfer, already held).
    if (impl_->program.healthy(lane)) available += impl_->program.entitlement(lane);
    for (auto victim : victims) {
        if (victim != lane && has_retained_lane(victim))
            available += impl_->program.entitlement(victim);
    }
    return resources.main_kv_pages <= available;
}

bool EngineProgram::can_admit_lane(std::uint32_t lane, const RequestPlan& plan) const {
    const auto phase = impl_->lanes.at(lane).phase;
    return (phase == Impl::Phase::Free || phase == Impl::Phase::Retained ||
            phase == Impl::Phase::Staged) &&
           kv_fits_after_releasing(lane, plan.summary().admission, {});
}

bool EngineProgram::can_admit_lane_after_retained_eviction(std::uint32_t lane,
                                                           const RequestPlan& plan) const {
    std::array<std::uint32_t, kMaxLanes> retained{};
    std::size_t count = 0;
    for (int other = 0; other < impl_->options.lanes; ++other) {
        if (has_retained_lane(other)) retained[count++] = other;
    }
    return kv_fits_after_releasing(lane, plan.summary().admission,
                                   std::span(retained).first(count));
}

bool EngineProgram::can_admit_lane_after_releasing(std::uint32_t lane, const RequestPlan& plan,
                                                   std::span<const std::uint32_t> victims) const {
    return kv_fits_after_releasing(lane, plan.summary().admission, victims);
}

PrefillStepResult EngineProgram::start_prefill_lane(std::uint32_t lane,
                                                    qwen3::PreparedPrompt&& prompt,
                                                    RequestPlan&& plan, TransientRegion,
                                                    qwen3::OutputSession* output, bool,
                                                    std::uint64_t request_id) {
    auto& self  = *impl_;
    auto& entry = self.lanes.at(lane);
    if (!can_admit_lane(lane, plan)) throw std::logic_error("Qwen4 prefill lacks its reservation");
    self.leave_idle(lane);
    auto data = qwen3::PreparedPromptAccess::take(std::move(prompt));
    if (data.token_ids.size() != plan.summary().prompt_tokens)
        throw std::logic_error("Qwen4 prefill prompt differs from its plan");
    const auto reuse   = plan.summary().reusable_prompt_tokens;
    const auto reserve = reserve_tokens(plan.summary());
    const auto ledger  = std::span(data.token_ids).first(reuse);
    const bool staged  = entry.phase == Impl::Phase::Staged;
    if (reuse) {
        if (entry.ledger.size() < reuse ||
            !std::ranges::equal(ledger, std::span(entry.ledger).first(reuse)))
            throw CacheRestoreFailure("Qwen4 prefix no longer matches its planned input",
                                      CacheRestoreFailureKind::StalePlan);
        if (staged) {
            if (entry.staged.frontier)
                self.program.publish_continuation(lane, entry.staged, ledger);
        } else {
            if (plan.source_lane != lane || !has_retained_lane(lane))
                throw std::logic_error("Qwen4 resident input lost its retained lane");
            const auto [header, image] = self.checkpoint(lane, plan.summary().disk_reuse_path);
            self.program.restore_resident(lane, reserve, ledger, header, image);
        }
        entry.ledger.resize(reuse);
        entry.hashes.resize(reuse + 1);
        self.check_ledger(lane);
    } else {
        if (entry.phase != Impl::Phase::Free) abort_lane(lane);
        self.program.open(lane, reserve);
    }
    entry.retain_resident = plan.execution.allow_prefix_reuse && data.identity.reusable;
    entry.execution       = plan.execution;
    entry.output_limit    = plan.summary().effective_output_tokens;
    entry.window_output   = plan.summary().window_output_tokens;
    entry.turn_closed     = false;
    entry.phase           = Impl::Phase::Prefill;
    entry.staged          = {};
    entry.generated.clear();
    entry.next_input        = -1;
    entry.typical_cycle     = false;
    entry.timings           = {};
    entry.speculative       = {};
    entry.trials            = {};
    entry.agreement         = {};
    entry.draft_temperature = 0.4F;
    entry.begin             = {.prompt_tokens        = plan.summary().prompt_tokens,
                               .reused_prompt_tokens = reuse,
                               .prefix_reuse_path    = plan.summary().disk_reuse_path,
                               .prefix_reuse_source  = plan.summary().reuse_source,
                               .system_prompt_cache_hit_tokens =
                                   plan.summary().ram_entry_id &&
                                           self.ram->is_system_prompt(plan.summary().ram_entry_id)
                                       ? reuse
                                       : 0};
    entry.closures          = std::move(data.turn_closure_frontiers);
    const auto add_boundary = [&](std::uint32_t frontier) {
        if (frontier > 0 && frontier <= data.token_ids.size()) entry.closures.push_back(frontier);
    };
    if (data.identity.rewrite_checkpoint) add_boundary(data.identity.rewrite_checkpoint->frontier);
    if (data.system_prompt_frontier) add_boundary(*data.system_prompt_frontier);
    std::ranges::sort(entry.closures);
    entry.capture_rewrite.reset();
    if (plan.rewrite && entry.rewrite.frontier == plan.rewrite->frontier &&
        entry.rewrite.frontier <= reuse) {
        entry.rewrite_spec = plan.rewrite;
    } else {
        entry.rewrite = {};
        entry.rewrite_spec.reset();
        if (plan.rewrite && reuse && plan.rewrite->frontier == reuse) {
            self.snapshot(lane, 0, entry.rewrite);
            entry.rewrite_spec = plan.rewrite;
        } else if (plan.rewrite && plan.rewrite->frontier > reuse) {
            entry.capture_rewrite = plan.rewrite;
        }
    }
    const bool cache_writable = entry.retain_resident && entry.execution.cache_write;
    entry.rollback            = {};
    entry.capture_reply.reset();
    if (plan.captures_rollback()) {
        self.snapshot(lane, 1, entry.rollback);
        // Within a tool turn the rewrite checkpoint stays at the turn's first reply. A client may
        // send this reply back in other tokens, so the rollback moves up to its opener once the
        // prompt is read: only the reply is read again then, not the prompt before it.
        // The frontend lists no closure at the very end, where a prompt with thinking on stops.
        const auto opener = data.token_ids.back() == qwen3::frontend_internal::kQwen4ThinkOpenId
                                ? static_cast<std::uint32_t>(data.token_ids.size())
                            : entry.closures.empty() ? 0U
                                                     : entry.closures.back();
        if (opener > reuse && (!plan.rewrite || opener > plan.rewrite->frontier))
            entry.capture_reply = opener;
    }
    entry.capture_system.reset();
    if (cache_writable && self.ram && self.options.system_prompt_limit &&
        data.system_prompt_frontier && *data.system_prompt_frontier > reuse &&
        (!plan.hashes ||
         !self.ram_match(data.token_ids, *plan.hashes, data.system_prompt_frontier))) {
        entry.capture_system = data.system_prompt_frontier;
    }
    entry.output = output;
    entry.prompt = std::move(data.token_ids);
    if (self.options.draft_tokens) {
        const auto k      = static_cast<std::uint32_t>(*self.options.draft_tokens);
        entry.speculative = {.backend      = self.options.mtp ? SpeculativeBackend::Mtp
                                                              : SpeculativeBackend::DFlash,
                             .enabled      = true,
                             .draft_window = k};
        entry.speculative.accepted_per_position.resize(k);
        entry.speculative.rounds_per_draft.resize(k + 1);
        entry.serial = request_id;
    }
    if (tracks_counts(plan.execution.sampling)) {
        const auto counts = self.counts(lane);
        HIP_CHECK(hipMemsetAsync(counts.data, 0, counts.bytes(), self.device.stream));
    }
    return advance_prefill_lane(lane, false);
}

PrefillStepResult EngineProgram::advance_prefill_lane(std::uint32_t lane, bool) {
    auto& self  = *impl_;
    auto& entry = self.lanes.at(lane);
    if (entry.phase != Impl::Phase::Prefill) throw std::logic_error("Qwen4 prefill phase mismatch");
    const auto started = Clock::now();
    const auto first   = entry.ledger.size();
    const auto end     = std::min(entry.prompt.size(), first + self.program.prefill_chunk_limit());
    while (entry.ledger.size() < end) {
        const auto begin = entry.ledger.size();
        auto stop        = end;
        const auto split = std::ranges::upper_bound(entry.closures, begin);
        if (split != entry.closures.end()) stop = std::min(stop, static_cast<std::size_t>(*split));
        const bool rewrite = entry.capture_rewrite && entry.capture_rewrite->frontier == stop;
        const bool system  = entry.capture_system == stop;
        const bool reply   = entry.capture_reply == stop;
        const auto tokens  = std::span(entry.prompt).subspan(begin, stop - begin);
        static_cast<void>(self.program.prefill_chunk(
            lane, tokens, rewrite || system || reply || stop == entry.prompt.size()));
        self.append_ledger(lane, tokens);
        if (rewrite) {
            self.snapshot(lane, 0, entry.rewrite);
            entry.rewrite_spec = std::exchange(entry.capture_rewrite, {});
        }
        if (reply) {
            self.snapshot(lane, 1, entry.rollback);
            entry.capture_reply.reset();
        }
        if (system) {
            const auto id = self.capture(lane, true, false, {});
            // The next segment may write the same physical page and always writes GDN/PLE.
            if (id) self.ram->wait_entry_copies_on_stream(id, self.device.stream);
            entry.capture_system.reset();
        }
    }
    const bool final = end == entry.prompt.size();
    PrefillStepResult step{.summary                 = entry.begin,
                           .round                   = {},
                           .processed_prompt_tokens = static_cast<std::uint32_t>(end - first),
                           .complete                = final};
    if (final) {
        const auto tail = self.program.tail(lane);
        Impl::SampleBatch batch;
        if (!self.prepare_sample(batch, 0, lane, -1)) std::rethrow_exception(self.errors[0]);
        self.enqueue_sample(batch, {&lane, 1}, ops::kSamplePurposePrefill, tail, true);
        self.device.synchronize();
        const auto sampled = self.finish_sample(batch, 1);
        step.round         = {sampled.tokens, sampled.logprobs};
        entry.phase        = Impl::Phase::PrefillSampled;
        entry.prompt       = {};
        entry.closures     = {};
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
    auto& self         = *impl_;
    const auto started = Clock::now();
    if (self.options.draft_tokens) {
        if (self.pending_spec) throw std::logic_error("Qwen4 has an unresolved DFlash batch");
        BatchedGeneratedRound round;
        for (std::size_t row = 0; row < members.size(); ++row) {
            const auto lane = members[row];
            auto& entry     = self.lanes.at(lane);
            if (entry.phase != Impl::Phase::Ready || entry.next_input < 0 ||
                !budgets[row].generated_tokens_remaining)
                throw std::logic_error("Qwen4 DFlash requires a ready anchor and budget");
            auto config =
                self.make_config(lane, static_cast<int>(row), round.cycle_exclusions[row], false);
            if (config.p_less && config.temperature > 0)
                // MTP keeps greedy drafts for p-less requests: measured, a sampled MTP draft
                // accepts no more under the p-less law.
                config.draft_temperature =
                    self.options.mtp
                        ? 0.0F
                        : self.options.draft_temperature.value_or(entry.draft_temperature);
            self.spec_rows[row] = {static_cast<int>(lane),
                                   entry.next_input,
                                   budgets[row].generated_tokens_remaining,
                                   config,
                                   entry.output,
                                   entry.execution.token_logprobs};
        }
        const bool measure  = self.options.adaptive_draft || self.numeric.has_value();
        const bool ram_idle = !measure || kv_ram_copies_ready();
        const auto disk_epoch =
            measure && self.disk ? self.disk->idle_gpu_copy_epoch() : std::nullopt;
        if (self.numeric) {
            self.spec_timing = {};
            for (auto lane : members) {
                self.spec_timing.max_context = std::max(
                    self.spec_timing.max_context, self.program.position(static_cast<int>(lane)));
            }
        }
        self.pending_spec =
            self.program.speculate(std::span(self.spec_rows).first(members.size()),
                                   self.numeric ? &self.spec_timing.candidates : nullptr);
        const bool disk_idle = !measure || !self.disk ||
                               (disk_epoch && self.disk->gpu_copy_epoch_unchanged(*disk_epoch));
        self.spec_timing.timing_sample = ram_idle && disk_idle
                                             ? AdaptiveTimingSample::Clean
                                             : AdaptiveTimingSample::KvCopyOverlap;
        const auto& packet             = *self.pending_spec;
        round.tokens                   = packet.tokens;
        round.logprobs                 = packet.logprobs;
        round.row_counts               = packet.counts;
        round.row_errors               = packet.errors;
        round.row_stride               = static_cast<std::uint32_t>(packet.width);
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        if (self.numeric) self.spec_timing.host_decode_ms = seconds * 1000;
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
        auto& entry     = self.lanes.at(lane);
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
            self.enqueue_sample(batch, members, ops::kSamplePurposeDecode, logits,
                                width == batch.width);
        }); // one stream completion covers QSA status, sampler status/IDs and optional logprobs
        for (int i = 0; i < width; ++i) {
            if (forward.healthy[i]) self.append_ledger(rows[i].lane, {&rows[i].token, 1});
        }
    } else if (batch.width != 0) {
        // All rows are resampling a settled tail after rejection.
        self.enqueue_sample(batch, members, ops::kSamplePurposeDecode, {}, false);
        self.device.synchronize();
    }
    auto round           = self.finish_sample(batch, members.size(), &forward);
    const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
    for (auto lane : members) self.lanes[lane].timings.decode_seconds += seconds;
    return round;
}

void EngineProgram::resolve_pending_batch(std::span<const std::uint32_t> members,
                                          std::span<const std::uint32_t> accepted,
                                          std::span<const std::uint8_t> terminal,
                                          std::span<const std::uint8_t> cancelled,
                                          std::span<const std::uint8_t> rejected) {
    auto& self = *impl_;
    if (self.pending_spec) {
        self.resolve_speculation(members, accepted, terminal, cancelled, rejected);
        return;
    }
    for (std::size_t row = 0; row < members.size(); ++row) {
        const auto lane      = members[row];
        auto& entry          = self.lanes.at(lane);
        const bool discarded = self.errors[row] || cancelled[row] || rejected[row];
        if (entry.phase != Impl::Phase::Sampled || accepted[row] != (discarded ? 0u : 1u))
            throw std::logic_error("Qwen4 decode resolution exceeds the licensed row");
        if (discarded) {
            // A rejection keeps exactly the prior committed frontier. Resample from its tail
            // with the new eligibility next round, without appending the preceding token twice.
            if (rejected[row]) {
                const auto& s = entry.execution.sampling;
                if (tracks_counts(s)) {
                    const auto token = self.records.tokens[row];
                    auto count       = self.counts(lane).slice(0, token, 1);
                    ops::set_i32_scalar(
                        count,
                        static_cast<std::int32_t>(std::ranges::count(entry.generated, token)),
                        self.device.stream);
                }
            }
            if (self.errors[row]) entry.retain_resident = false;
            if (self.program.healthy(lane)) self.check_ledger(lane);
            entry.phase = rejected[row] ? Impl::Phase::Ready : Impl::Phase::Settled;
        } else {
            self.record_commit(lane, self.records.tokens[row], terminal[row] != 0);
        }
    }
}

void EngineProgram::Impl::resolve_speculation(std::span<const std::uint32_t> members,
                                              std::span<const std::uint32_t> accepted,
                                              std::span<const std::uint8_t> terminal,
                                              std::span<const std::uint8_t> cancelled,
                                              std::span<const std::uint8_t> rejected) {
    const auto started = Clock::now();
    const auto packet  = *pending_spec;
    const int k        = packet.width - 1;
    for (std::size_t row = 0; row < members.size(); ++row) {
        const auto lane    = members[row];
        const auto& entry  = lanes.at(lane);
        const bool discard = cancelled[row] || rejected[row] || packet.errors[row];
        if (spec_rows[row].lane != static_cast<int>(lane) || entry.phase != Phase::Sampled ||
            (discard ? accepted[row] != 0
                     : accepted[row] == 0 ||
                           accepted[row] > static_cast<std::uint32_t>(packet.counts[row]))) {
            throw std::logic_error("Qwen4 DFlash resolution exceeds its licensed prefix");
        }
        // Acceptance tentatively counts its complete walk. Restore touched counters from
        // the committed ledger plus the surviving output prefix before the publication fence.
        const auto& config = spec_rows[row].sampling;
        if (!terminal[row] && config.temperature > 0 && config.token_counts) {
            const auto tokens = packet.tokens.subspan(row * packet.width, packet.raw_counts[row]);
            const auto published = tokens.first(accepted[row]);
            const auto dropped   = tokens.subspan(accepted[row]);
            for (auto it = dropped.begin(); it != dropped.end(); ++it) {
                if (std::find(dropped.begin(), it, *it) != it) continue;
                auto count = counts(lane).slice(0, *it, 1);
                ops::set_i32_scalar(
                    count,
                    static_cast<std::int32_t>(std::ranges::count(entry.generated, *it) +
                                              std::ranges::count(published, *it)),
                    device.stream);
            }
        }
    }
    std::optional<std::array<SpeculationLogRow, kMaxLanes>> log_rows;
    if (numeric) {
        ++batch_serial;
        log_rows.emplace();
        for (std::size_t row = 0; row < members.size(); ++row) {
            (*log_rows)[row].prior = program.draft_evidence(members[row]);
        }
    }
    // A row that leaves the batch may have its state captured or its lane reused: settle first.
    bool settle = false;
    for (std::size_t row = 0; row < members.size(); ++row)
        settle |= terminal[row] || accepted[row] == 0;
    program.resolve_speculation(accepted, spec_timing.timing_sample, settle);
    for (std::size_t row = 0; row < members.size(); ++row) {
        const auto lane  = members[row];
        auto& entry      = lanes[lane];
        const auto count = accepted[row];
        if (count) {
            const auto tokens = packet.tokens.subspan(row * packet.width, count);
            const auto inputs = packet.verified_inputs.subspan(row * packet.width, count);
            if (inputs.front() != entry.next_input)
                throw std::logic_error("Qwen4 verify published a different input anchor");
            append_ledger(lane, inputs);
            for (std::size_t col = 0; col < count; ++col)
                record_commit(lane, tokens[col], terminal[row] && col + 1 == count);
        } else {
            if (program.healthy(lane)) check_ledger(lane);
            if (packet.errors[row]) entry.retain_resident = false;
            entry.phase = rejected[row] ? Phase::Ready : Phase::Settled;
        }
        const auto& cfg  = spec_rows[row].sampling;
        auto& stats      = entry.speculative;
        const int extent = packet.extents[row];
        const auto kept  = std::min(count, static_cast<std::uint32_t>(packet.accepted[row]));
        if (count) {
            stats.live_draft_tokens = k;
            ++stats.rounds_per_draft[k];
            if (extent == 0)
                ++stats.fallback_steps;
            else {
                ++stats.rounds;
                stats.drafted_tokens += extent;
                stats.accepted_tokens += kept;
                for (std::uint32_t hop = 0; hop < kept; ++hop) ++stats.accepted_per_position[hop];
            }
            if (extent && cfg.temperature > 0 && cfg.p_less) {
                stats.p_less_draft_temperature = cfg.draft_temperature;
                constexpr auto grid            = ops::kPLessProposalCalibrationTemperatures;
                if (!packet.calibration.empty() &&
                    count == static_cast<std::uint32_t>(packet.raw_counts[row])) {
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
                    for (std::size_t g = 0; g < grid.size(); ++g)
                        if (score(g) > score(best)) best = g;
                    entry.draft_temperature = grid[best];
                }
            }
        }
        if (numeric) {
            auto& item = (*log_rows)[row];
            item       = {.request           = entry.serial,
                          .batch             = batch_serial,
                          .k                 = k,
                          .extent            = extent,
                          .sampler           = draft_law(cfg.temperature, cfg.p_less != 0),
                          .raw_accepted      = static_cast<std::uint32_t>(packet.accepted[row]),
                          .accepted          = kept,
                          .published         = count,
                          .draft_temperature = k == 0 || cfg.temperature <= 0 ? 0
                                               : cfg.p_less ? cfg.draft_temperature
                                                            : cfg.temperature,
                          .full_walk =
                              draft_walk(count, packet.raw_counts[row]) == AdaptiveWalk::Complete,
                          .prior = item.prior};
            constexpr int candidates = 16;
            for (int hop = 0; hop < k; ++hop) {
                const auto q = packet.proposal_q.subspan((row * k + hop) * candidates, candidates);
                item.top1[hop] = *std::ranges::max_element(q);
            }
        }
    }
    pending_spec.reset();
    const double elapsed = std::chrono::duration<double>(Clock::now() - started).count();
    if (numeric) {
        spec_timing.batch          = batch_serial;
        spec_timing.lanes          = static_cast<int>(members.size());
        spec_timing.k              = k;
        spec_timing.append_width   = packet.append_width;
        spec_timing.verify_ms      = packet.replay_ms;
        spec_timing.host_commit_ms = 1000 * elapsed;
        spec_timing.choice         = packet.choice;
        numeric->submit(std::span(*log_rows).first(members.size()), spec_timing);
    }
    for (auto lane : members) lanes[lane].timings.decode_seconds += elapsed;
}

void EngineProgram::trace_request_outcome(std::uint64_t request, std::optional<FinishReason> finish,
                                          std::size_t generated) noexcept {
    if (impl_->numeric) impl_->numeric->outcome({request, finish, generated});
}

bool EngineProgram::has_retained_lane(std::uint32_t lane) const noexcept {
    return impl_->lanes[lane].phase == Impl::Phase::Retained;
}

bool EngineProgram::retained_lane_cache_writable(std::uint32_t lane) const noexcept {
    return impl_->ram && has_retained_lane(lane) && impl_->lanes[lane].execution.cache_write;
}

bool EngineProgram::retained_lane_precedes(std::uint32_t a, std::uint32_t b) const noexcept {
    const auto& left  = impl_->lanes[a];
    const auto& right = impl_->lanes[b];
    if (left.execution.cache_write != right.execution.cache_write)
        return !left.execution.cache_write;
    return left.recency < right.recency;
}

bool EngineProgram::retained_lane_extended_by(std::uint32_t lane, const RequestPlan& plan) const {
    const auto& entry = impl_->lanes.at(lane);
    auto begin        = entry.begin.prompt_tokens;
    if (entry.rewrite_spec && entry.rewrite_spec->kind == qwen3::RewriteCheckpointKind::TurnClosure)
        begin = std::min(begin, entry.rewrite.frontier);
    return has_retained_lane(lane) && plan.source_lane == lane &&
           plan.summary().reusable_prompt_tokens >= begin &&
           plan.summary().reusable_prompt_tokens != 0;
}

bool EngineProgram::retain_reusable_lane(std::uint32_t lane) {
    auto& self  = *impl_;
    auto& entry = self.lanes.at(lane);
    if (entry.phase == Impl::Phase::Retained) return true;
    if ((entry.phase != Impl::Phase::Ready && entry.phase != Impl::Phase::Settled) ||
        !entry.retain_resident || !self.program.continuation_ready(lane))
        return false;
    self.check_ledger(lane);
    self.program.resize(lane, static_cast<int>(entry.ledger.size()));
    entry.phase   = Impl::Phase::Retained;
    entry.recency = ++self.retain_clock;
    self.idle.idle(lane, Clock::now());
    entry.output     = nullptr;
    entry.next_input = -1;
    return true;
}

void EngineProgram::retire_lane(std::uint32_t lane) {
    if (!retain_reusable_lane(lane)) abort_lane(lane);
}

void EngineProgram::mark_turn_closed(std::uint32_t lane) {
    impl_->lanes.at(lane).turn_closed = true;
}

void EngineProgram::evict_retained_lane(std::uint32_t lane) {
    if (has_retained_lane(lane)) abort_lane(lane);
}

bool EngineProgram::copy_reusable_prompt(std::uint32_t lane, std::uint32_t length,
                                         std::vector<TokenId>& out, std::uint32_t& rewrite) const {
    const auto& entry = impl_->lanes.at(lane);
    rewrite           = entry.rewrite.frontier;
    if (length > entry.ledger.size()) return false;
    out.assign(entry.ledger.begin(), entry.ledger.begin() + length);
    return true;
}

bool EngineProgram::revert_cancelled_prefill_lane(std::uint32_t lane) {
    auto& self  = *impl_;
    auto& entry = self.lanes.at(lane);
    if (entry.phase == Impl::Phase::Retained) return true;
    if ((entry.phase != Impl::Phase::Prefill && entry.phase != Impl::Phase::PrefillSampled) ||
        !entry.retain_resident || !entry.execution.cache_write || !self.program.healthy(lane))
        return false;
    const bool rollback = entry.rollback.frontier != 0;
    const auto& header  = rollback ? entry.rollback : entry.rewrite;
    if (!header.frontier) return false;
    const auto tokens = std::span(entry.ledger).first(header.frontier);
    self.program.restore_resident(lane, header.frontier, tokens, header,
                                  self.program.checkpoint_storage(lane, rollback ? 1 : 0));
    entry.hashes.resize(header.frontier + 1);
    entry.ledger.resize(header.frontier);
    if (entry.rewrite.frontier > header.frontier) {
        entry.rewrite = {};
        entry.rewrite_spec.reset();
    }
    entry.rollback = {};
    entry.phase    = Impl::Phase::Settled;
    entry.prompt   = {};
    entry.closures = {};
    return retain_reusable_lane(lane);
}

void EngineProgram::fork_retained_lane(std::uint32_t to, std::uint32_t from,
                                       const RequestPlan& plan) {
    auto& self       = *impl_;
    auto& dst        = self.lanes.at(to);
    const auto& src  = self.lanes.at(from);
    const auto reuse = plan.summary().reusable_prompt_tokens;
    if (to == from || !has_retained_lane(from) || dst.phase != Impl::Phase::Free ||
        plan.execution.cache_write || !reuse || plan.source_lane != from) {
        throw std::logic_error("Qwen4 retained fork requires an independent destination");
    }
    const auto [header, image] = self.checkpoint(from, plan.summary().disk_reuse_path);
    const auto ledger          = std::span(src.ledger).first(reuse);
    // This foreground read refreshes recency without taking ownership from an
    // already-started background capture: both only read the immutable source.
    auto& source = self.lanes[from];
    self.idle.activity(from);
    const auto refresh = [&] {
        const auto now = Clock::now();
        source.recency = ++self.retain_clock;
        self.idle.idle(from, now);
        if (source.idle_ram || self.direct_lane == from) self.idle.await_capture(from, now);
    };
    try {
        self.program.fork_resident(to, from, reserve_tokens(plan.summary()), ledger, header, image);
    } catch (...) {
        refresh();
        throw;
    }
    refresh();
    dst.ledger.assign(ledger.begin(), ledger.end());
    dst.hashes.assign(src.hashes.begin(), src.hashes.begin() + reuse + 1);
    dst.phase = Impl::Phase::Staged;
}

EngineProgram::Impl::CaptureImage EngineProgram::Impl::capture_image(std::uint32_t lane,
                                                                     bool system, bool full,
                                                                     std::uint64_t owner) {
    const auto& entry = lanes[lane];
    check_ledger(lane);
    const bool cut     = !full && !system && entry.turn_closed && entry.rewrite_spec &&
                         entry.rewrite_spec->kind == qwen3::RewriteCheckpointKind::TurnClosure &&
                         entry.rewrite_spec->generation_opener;
    const auto current = cut ? entry.rewrite : program.continuation_header(lane);
    tier::ExactRamRecord exact;
    exact.images[0] = {PrefixReusePath::AppendAtFrontier, current.frontier,
                       entry.hashes[current.frontier]};
    if (!system && !cut && entry.rewrite_spec) {
        exact.images[1] = {rewrite_path(entry.rewrite_spec->kind), entry.rewrite.frontier,
                           entry.hashes[entry.rewrite.frontier]};
    }
    if (!system && !cut && entry.rollback.frontier) {
        exact.images[2] = {PrefixReusePath::RestoreTurnRollback, entry.rollback.frontier,
                           entry.hashes[entry.rollback.frontier]};
    }
    const auto mapped     = owner ? program.mapped_pages(lane) : pages_for_tokens(current.frontier);
    exact.pages           = mapped;
    exact.page_bytes      = program.page_image_bytes(mapped);
    exact.image_bytes     = image_bytes();
    exact.live_tail_bytes = owner && tracks_counts(entry.execution.sampling) ? kCountBytes : 0;
    return {current, exact, cut};
}

std::uint64_t EngineProgram::Impl::capture(std::uint32_t lane, bool system, bool full,
                                           std::span<const std::uint64_t> keep, std::uint64_t owner,
                                           bool may_block, bool* deferred, bool hold_for_expiry) {
    const auto& entry = lanes[lane];
    if (!ram || (!owner && (!entry.retain_resident || !entry.execution.cache_write)) ||
        !program.continuation_ready(lane))
        return 0;
    const auto [current, exact, cut] = capture_image(lane, system, full, owner);
    device.order_copy_after_compute();
    const auto enqueue = [&](const tier::ExactRamTarget& to) {
        program.pack_pages(lane, to.pages, device.copy_stream);
        const std::array headers{current, entry.rewrite, entry.rollback};
        for (std::size_t i = 0; i < headers.size(); ++i) {
            if (!exact.images[i].frontier) continue;
            const auto image = to.images[i];
            std::memset(image.data(), 0, ContinuationHeader::kStorageBytes);
            std::memcpy(image.data(), &headers[i], sizeof(ContinuationHeader));
            const auto payload = image.subspan(ContinuationHeader::kStorageBytes);
            if (i == 0 && !cut)
                program.pack_continuation(lane, payload, hipMemcpyDeviceToHost, device.copy_stream);
            else
                program.read_checkpoint(lane, i == 2 ? 1 : 0, payload, device.copy_stream);
        }
        if (!to.live_tail.empty()) {
            HIP_CHECK(hipMemcpyAsync(to.live_tail.data(), counts(lane).data, to.live_tail.size(),
                                     hipMemcpyDeviceToHost, device.copy_stream));
        }
    };
    bool allow_system_eviction = !disk;
    for (;;) {
        const auto result = ram->capture_exact(
            system, std::span(entry.ledger).first(current.frontier), exact, device.copy_stream,
            keep, enqueue, owner, disk.has_value(), allow_system_eviction);
        if (result.entry_id) {
            if (hold_for_expiry) ram->claim(result.entry_id);
            if (disk && !system && !owner)
                disk->note_ram_resident(result.entry_id, entry.disk_parent);
            return result.entry_id;
        }
        if (!disk || owner || result.status != tier::RamCaptureStatus::NeedsEviction) return 0;
        // Disk policy only sees ordinary victims. If those cannot make room, an
        // anchor may replace a RAM-only system entry in LRU order.
        const auto reclaimed = disk->reclaim_ram_entry(may_block, keep);
        if (reclaimed == tier::RamReclaim::Evicted || reclaimed == tier::RamReclaim::Retry)
            continue;
        if (reclaimed == tier::RamReclaim::Pending) {
            if (deferred) *deferred = true;
        } else if (system) {
            allow_system_eviction = true;
            continue;
        }
        return 0;
    }
}

std::pair<ContinuationHeader, std::span<const std::byte>>
EngineProgram::Impl::read_image(const tier::ExactRamView& view, std::size_t slot) const {
    ContinuationHeader header;
    const auto image = view.image(slot);
    if (image.size() < ContinuationHeader::kStorageBytes)
        throw CacheRestoreFailure("Qwen4 RAM continuation header is missing");
    std::memcpy(&header, image.data(), sizeof(header));
    const auto payload = image.subspan(ContinuationHeader::kStorageBytes);
    program.validate_continuation(header, payload.size(), view.record.images[slot].frontier);
    return {header, payload};
}

#include "targets/qwen4/impl/engine/execution_windows_impl.h"
#include "targets/qwen4/impl/engine/kv_tiers_impl.h"

RequestPlan EngineProgram::plan_ram_reuse(const qwen3::PreparedPrompt& prompt,
                                          const RequestBasePlan& base) const {
    const auto& data = qwen3::PreparedPromptAccess::view(prompt);
    auto plan        = prompt_plan(data, base);
    if (impl_->ram && base.hashes && !base.execution.force_cold_prefill) {
        if (const auto hit = impl_->ram_match(data.token_ids, *base.hashes)) {
            plan.resources.reusable_prompt_tokens = hit->reuse_base;
            plan.resources.disk_reuse_path        = hit->reuse;
            plan.resources.reuse_source           = PrefixReuseSource::HostRam;
            plan.resources.ram_entry_id           = hit->entry_id;
            impl_->fund_admission(plan, hit->rewrite_frontier);
        }
    }
    return plan;
}

std::uint64_t EngineProgram::kv_ram_index_version() const noexcept {
    return impl_->ram ? impl_->ram->index_version() : 0;
}

tier::KvRamSnapshot EngineProgram::kv_ram_snapshot() const noexcept {
    return impl_->ram ? impl_->ram->snapshot() : tier::KvRamSnapshot{};
}

tier::KvRamCopySeconds EngineProgram::harvest_kv_ram_copy_seconds() {
    return impl_->ram ? impl_->ram->harvest_copy_seconds() : tier::KvRamCopySeconds{};
}

bool EngineProgram::capture_retained_lane(std::uint32_t lane, std::uint64_t* id, bool may_block,
                                          bool* deferred, std::span<const std::uint64_t> keep) {
    if (deferred) *deferred = false;
    if (id) *id = 0;
    auto& s = *impl_;
    if (!retained_lane_cache_writable(lane)) return false;
    auto& entry = s.lanes[lane];
    if (s.direct_covers(lane, false)) return false;
    if (entry.idle_ram) {
        if (may_block)
            s.ram->wait_entry_copies(entry.idle_ram);
        else if (deferred)
            *deferred = !s.ram->copies_ready(entry.idle_ram);
        return false;
    }
    const auto image = s.capture_image(lane, false, false, 0);
    if (s.disk && (s.direct_lane == lane || image.bytes() > s.options.reserve_kv_ram_bytes)) {
        const auto outcome = s.spill_direct(lane, false, may_block);
        if (deferred) *deferred = outcome == Impl::DirectResult::Pending;
        return false;
    }
    const auto captured = s.capture(lane, false, false, keep, 0, may_block, deferred);
    if (id) *id = captured;
    return captured != 0;
}

bool EngineProgram::preserve_retained_lane(std::uint32_t lane, std::uint64_t& id, bool may_block,
                                           bool& deferred) {
    deferred = false;
    id = has_retained_lane(lane) ? impl_->capture(lane, false, true, {}, 0, may_block, &deferred)
                                 : 0;
    return id != 0;
}

void EngineProgram::retarget_plan_to_ram(RequestPlan& plan, std::uint64_t id) {
    plan.resources.ram_entry_id = id;
    plan.resources.reuse_source = PrefixReuseSource::HostRam;
    plan.source_lane.reset();
}

void EngineProgram::claim_ram_entry(std::uint64_t id) { impl_->ram->claim(id); }

void EngineProgram::release_ram_entry(std::uint64_t id) { impl_->release_ram_claim(id); }

void EngineProgram::discard_ram_capture(std::uint64_t id) {
    if (impl_->disk) impl_->disk->abandon_ram_spill(id);
    impl_->ram->discard(id);
}

void EngineProgram::restore_ram_entry(std::uint32_t lane, std::uint64_t id,
                                      const RequestPlan& plan) try {
    auto& self  = *impl_;
    auto& entry = self.lanes.at(lane);
    if (entry.phase != Impl::Phase::Free)
        throw std::logic_error("Qwen4 RAM restore requires a free lane");
    entry.disk_parent = self.ram->disk_entry_id(id);
    self.ram->restore_exact(id, self.device.copy_stream, [&](const tier::ExactRamView& view) {
        const auto reuse  = plan.summary().reusable_prompt_tokens;
        const auto& heads = view.record.images;
        const auto head   = std::ranges::find_if(heads, [&](const auto& candidate) {
            return candidate.path == plan.summary().disk_reuse_path &&
                   candidate.frontier == reuse && candidate.hash == plan.hashes->at(reuse);
        });
        if (head == heads.end())
            throw CacheRestoreFailure("Qwen4 RAM plan lost its frontier",
                                      CacheRestoreFailureKind::StalePlan);
        const auto index             = static_cast<std::size_t>(head - heads.begin());
        const auto [header, payload] = self.read_image(view, index);
        const bool keep_rewrite = plan.rewrite && heads[1].frontier && heads[1].frontier <= reuse &&
                                  heads[1].frontier == plan.rewrite->frontier;
        // Validate every selected image before opening maps or writing destination state.
        if (keep_rewrite) entry.rewrite = self.read_image(view, 1).first;
        entry.ledger.assign(view.ledger.begin(), view.ledger.begin() + reuse);
        entry.hashes.assign(plan.hashes->begin(), plan.hashes->begin() + reuse + 1);
        self.program.stage_ram_restore(lane, reserve_tokens(plan.summary()), entry.ledger.size(),
                                       header, payload, view.pages, self.device);
        if (keep_rewrite) {
            const auto rewrite = view.image(1).subspan(ContinuationHeader::kStorageBytes);
            self.program.write_checkpoint(lane, 0, rewrite, self.device.copy_stream);
            entry.rewrite_spec = plan.rewrite;
        }
        entry.staged = header;
        entry.phase  = Impl::Phase::Staged;
    });
} catch (const std::bad_alloc&) {

    throw CacheRestoreFailure("Qwen4 could not acquire RAM restore destination metadata",
                              CacheRestoreFailureKind::DestinationUnavailable);
}

void EngineProgram::finish_ram_restore(std::uint64_t id, CacheReadIntent intent) {
    if (intent == CacheReadIntent::Fork) {
        impl_->ram->release_restored(id);
        if (impl_->disk) impl_->disk->request_exact_write_behind(id);
    } else {
        if (impl_->disk && !impl_->ram->is_system_prompt(id)) impl_->disk->forget_ram_resident(id);
        impl_->ram->consume(id); // System entries remain indexed for either intent.
    }
}

bool EngineProgram::ram_restore_ready(std::uint64_t id) const {
    return impl_->ram->copies_ready(id);
}

bool EngineProgram::kv_ram_copies_ready() const {
    if (!impl_->ram) return true;
    // Include retired blocks: their DMA no longer appears in the index but can
    // still read the immutable source lane until the ordered copy stream settles.
    const auto status = hipStreamQuery(impl_->device.copy_stream);
    if (status == hipErrorNotReady) return false;
    HIP_CHECK(status);
    return true;
}

void EngineProgram::wait_kv_ram_copies() {
    if (impl_->ram) HIP_CHECK(hipStreamSynchronize(impl_->device.copy_stream));
}

void EngineProgram::wait_kv_ram_copies_on_compute() {
    if (impl_->ram) impl_->ram->wait_pending_copies_on_stream(impl_->device.stream);
    if (impl_->restore_ticket) {
        impl_->disk->wait_copies_on_stream(impl_->device.stream, impl_->restore_ticket);
        impl_->disk->release_restore_ticket(std::exchange(impl_->restore_ticket, 0));
    }
}

void EngineProgram::synchronize_all() { impl_->device.synchronize_all(); }

void EngineProgram::shutdown_kv_tiers(const LoadProgress& progress) {
    while (!impl_->suspended.empty()) {
        const auto owner = impl_->suspended.begin()->first;
        discard_suspended(owner);
        release_suspension_credit(owner);
    }
    cancel_disk_restore();
    if (impl_->disk) {
        if (impl_->direct_lane) (void)impl_->spill_direct(*impl_->direct_lane, true, true);
        for (std::uint32_t lane = 0; lane < static_cast<std::uint32_t>(impl_->options.lanes);
             ++lane) {
            (void)capture_retained_lane(lane, nullptr, true, nullptr, {});
        }
        impl_->disk->flush_not_durable_ram([&](auto done, auto total) {
            if (progress.callback) progress.callback("kv-disk save cache entries", done, total);
        });
        impl_->disk->wait_idle_and_fsync();
    }
    wait_kv_ram_copies();
}

void EngineProgram::abort_lane(std::uint32_t lane) noexcept {
    auto& self = *impl_;
    self.leave_idle(lane);
    self.program.close(static_cast<int>(lane));
    self.lanes[lane] = {};
}

void EngineProgram::set_suppressed_tokens_lane(std::uint32_t lane,
                                               std::span<const TokenId> tokens) {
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

AdaptiveDraftState EngineProgram::adaptive_draft_evidence_lane(std::uint32_t lane) const {
    return impl_->program.draft_evidence(lane);
}

SpeculativeStats EngineProgram::speculative_stats_lane(std::uint32_t lane) const {
    return impl_->lanes.at(lane).speculative;
}

ScoreResult EngineProgram::score(qwen3::PreparedPrompt&& prompt, RequestPlan&& plan,
                                 TransientRegion, const ScoreOptions& options) {
    if (options.schedule != ScoreSchedule::Prefill) {
        throw std::logic_error("invalid execution schedule for Qwen4 scoring");
    }
    auto& self         = *impl_;
    auto data          = qwen3::PreparedPromptAccess::take(std::move(prompt));
    const auto n       = plan.summary().prompt_tokens;
    const auto skip    = resolve_score_skip(n, options.skip_tokens);
    const auto started = Clock::now();
    self.device.bind_to_current_thread(); // synchronous idle Engine scoring may run on any thread
    // Run the same prompt columns as ordinary prefill, including the last input. A
    // dummy label licenses that column in the score Op, but never enters the result.
    // Dropping the last input instead can change the represented prefill math route.
    // The executor holds the scoring/retention lock. Prefer any free lane, then
    // reclaim oldest retained lanes only as needed to fund the score mapping.
    std::optional<std::uint32_t> free;
    for (;;) {
        std::optional<std::uint32_t> oldest;
        for (int i = 0; i < self.options.lanes; ++i) {
            if (self.lanes[i].phase == Impl::Phase::Free)
                free = i;
            else if (has_retained_lane(i) && (!oldest || retained_lane_precedes(i, *oldest)))
                oldest = i;
        }
        const auto pool = self.program.pool_snapshot();
        if (free && pages_for_tokens(n) <= pool.page_group_count - pool.entitled_pages) break;
        if (!oldest) throw std::logic_error("Qwen4 scoring cannot fund a lane on the idle Engine");
        if (retained_lane_cache_writable(*oldest) && self.disk &&
            (self.direct_lane == *oldest || self.capture_image(*oldest, false, true, 0).bytes() >
                                                self.options.reserve_kv_ram_bytes)) {
            (void)self.spill_direct(*oldest, true, true);
            (void)self.disk->harvest_copy_seconds();
        } else if (const auto id = self.capture(*oldest, false, true, {})) {
            self.ram->wait_entry_copies(id);
            // Scoring owns this capture; settle it into lifetime totals, not a generation bill.
            (void)self.ram->harvest_copy_seconds();
        }
        evict_retained_lane(*oldest);
    }
    const int lane = *free;
    self.program.open(lane, n);

    struct Close {
        Program& program;
        int lane;

        ~Close() { program.close(lane); }
    } close{self.program, lane};

    data.token_ids.push_back(0);
    std::vector<TokenId> argmax(n);
    const auto logprobs = self.program.score(lane, data.token_ids, nullptr, argmax);
    ScoreResult result;
    result.prompt_tokens = n;
    result.skip_tokens   = skip;
    for (std::uint32_t i = skip; i < n - 1; ++i) {
        record_score_nll(result, -static_cast<double>(logprobs[i]));
        if (std::isfinite(logprobs[i])) result.argmax_token_ids.push_back(argmax[i]);
    }
    result.score_seconds = std::chrono::duration<double>(Clock::now() - started).count();
    if (result.tokens_scored != 0) {
        result.mean_nll   = result.sum_nll / result.tokens_scored;
        result.perplexity = std::exp(result.mean_nll);
    }
    return result;
}

MemorySummary EngineProgram::memory_summary() const {
    const auto& self = *impl_;
    const auto& mem  = self.program.memory();
    MemorySummary out;
    out.device                       = self.device.device;
    out.max_context                  = mem.context_tokens;
    out.kv_capacity                  = mem.pages * kPagedKVPageSize;
    out.full_context_lanes           = mem.full_context_lanes;
    out.resident_expert_bytes        = mem.resident_expert_bytes;
    out.mapped_host_expert_bytes     = mem.host_expert_bytes;
    const auto weights               = self.dense_device_bytes + mem.resident_expert_bytes;
    out.weights                      = {weights, weights, weights};
    const auto seq                   = mem.state_bytes + mem.pool_bytes;
    out.sequence                     = {seq, seq, seq};
    const auto workspace             = mem.forward_bytes + self.layout.bytes;
    out.workspace                    = {workspace, workspace, workspace};
    out.device_graph_allowance_bytes = mem.startup.driver_allowance_bytes;
    out.device_graph_observed_bytes =
        mem.free_before_graphs - std::min(mem.free_before_graphs, mem.free_after_graphs);
    LayoutBuilder layout;
    const auto ram             = kv_ram_snapshot();
    out.kv_ram_capacity_bytes  = ram.capacity_bytes;
    out.kv_ram_used_bytes      = ram.used_bytes;
    out.kv_ram_entry_count     = ram.entry_count;
    out.kv_disk_capacity_bytes = self.options.disk_capacity;
    if (const auto disk = try_kv_disk_snapshot()) {
        out.kv_disk_used_bytes  = disk->used_bytes;
        out.kv_disk_entry_count = disk->entry_count;
    }
    out.kv_payload_bytes = plan_qsa_cache(layout, self.options.codec, mem.context_tokens, mem.pages,
                                          self.options.lanes, self.options.qsa_layers())
                               .storage.payload_bytes();

    // The same terms as capacity_resolution()'s runtime reservation, by name.
    constexpr std::size_t kListFloor = 8U << 20;
    auto parts                       = mem.parts;
    parts.push_back({"QSA page pool", mem.pool_bytes});
    parts.push_back({"decode graphs (observed)", out.device_graph_observed_bytes});
    parts.push_back({"driver allowance (reserved)", mem.startup.driver_allowance_bytes});
    parts.push_back({"sampler (reserved)", mem.startup.sampler_bytes});
    parts.push_back({"KV RAM registration (reserved)", mem.startup.ram_registration_bytes});
    parts.push_back(
        {"prefix checkpoint registration (reserved)", mem.startup.checkpoint_registration_bytes});
    parts.push_back({"disk staging (reserved)", mem.startup.disk_staging_bytes});
    parts.push_back({"sampler token counts", self.layout.counts.region.bytes});
    parts.push_back({"sampler masks", self.layout.masks.region.bytes});
    parts.push_back({"sampler logits", self.layout.logits.region.bytes});
    parts.push_back({"sampler workspace", self.layout.workspace.bytes});
    const auto runtime = mem.state_bytes + mem.forward_bytes + self.layout.bytes +
                         out.device_graph_observed_bytes + mem.startup.device_reservation_bytes() +
                         mem.pool_bytes;
    std::size_t sum = 0, pool_sum = 0, phase_sum = 0, uncounted_sum = 0;
    auto line = listed(parts, kListFloor, sum);
    out.runtime_memory_report.push_back(
        "runtime memory " + mib(runtime) +
        " MiB by component (MiB; lanes=" + std::to_string(self.options.lanes) + "): " + line +
        ", other=" + mib(runtime - std::min(runtime, sum)) + " (regions under " + mib(kListFloor) +
        " MiB and padding)");
    out.runtime_memory_report.push_back("QSA page pool by plane (MiB): " +
                                        listed(mem.pool_parts, 0, pool_sum));
    out.runtime_memory_report.push_back("forward workspace is the largest of its phases (MiB): " +
                                        listed(mem.workspace_phases, 0, phase_sum));
    line = listed(mem.uncounted, 0, uncounted_sum);
    if (!line.empty())
        out.runtime_memory_report.push_back("device buffers outside the runtime figure " +
                                            mib(uncounted_sum) + " MiB (MiB): " + line);
    std::size_t pinned_sum = 0;
    line                   = listed(mem.pinned_host, 0, pinned_sum);
    if (!line.empty())
        out.runtime_memory_report.push_back(
            "pinned host memory instead of VRAM " + mib(pinned_sum) + " MiB (MiB; 2 images x " +
            std::to_string(self.options.lanes) + " lanes x " +
            mib(self.program.continuation_layout().bytes) + "): " + line);
    return out;
}

KvCapacityResolution EngineProgram::capacity_resolution(KvCapacityMode mode) const {
    const auto& self      = *impl_;
    const auto& mem       = self.program.memory();
    const auto lane_pages = pages_for_tokens(mem.context_tokens);
    const auto min_pages  = std::max(lane_pages, static_cast<std::uint32_t>(self.options.lanes));
    const auto graph_bytes =
        mem.free_before_graphs - std::min(mem.free_before_graphs, mem.free_after_graphs);
    const auto fixed    = mem.state_bytes + mem.forward_bytes + self.layout.bytes + graph_bytes +
                          mem.startup.device_reservation_bytes();
    const auto min_pool = qsa_pool_bytes(mem.context_tokens, self.options.codec, self.options.lanes,
                                         min_pages, self.options.qsa_layers());
    // Same decomposition for either placement order: charge only the resident portion
    // of the routed weights to the pre-runtime free budget, then charge every runtime cost.
    const auto after_weights = self.free_after_dense - mem.resident_expert_bytes;
    const auto reservation   = fixed + mem.pool_bytes;
    const auto available_at_ready =
        self.ram || self.disk ? self.device.available_vram() : mem.free_at_ready;
    if (available_at_ready < mem.headroom_bytes)
        throw std::runtime_error(
            "Qwen4 KV RAM registration exhausted the configured VRAM headroom");
    if (reservation > after_weights || mem.headroom_bytes > after_weights - reservation)
        throw std::logic_error("Qwen4 capacity exceeds its planned VRAM budget");
    return {.mode                              = mode,
            .main_page_groups                  = mem.pages,
            .maximum_main_page_groups          = lane_pages * self.options.lanes,
            .resolved_tokens                   = mem.pages * kPagedKVPageSize,
            .minimum_runtime_reservation_bytes = fixed + min_pool,
            .runtime_reservation_bytes         = reservation,
            .available_after_weights_bytes     = after_weights,
            .available_after_startup_bytes     = available_at_ready,
            .automatic_headroom_bytes          = mem.headroom_bytes,
            .planned_slack_bytes               = after_weights - reservation};
}

KvGpuSnapshot EngineProgram::kv_gpu_snapshot() const {
    return {.main = impl_->program.pool_snapshot(), .spec = {}};
}

} // namespace ninfer::targets::qwen4
