#include "targets/qwen4/impl/runtime/program.h"
#include "targets/qwen4/impl/runtime/expert_route_profile.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "core/startup_phase.h"
#include "ninfer/ops/sampling.h"
#include "targets/qwen4/impl/runtime/draft_round.h"

#include <ninfer/targets/qwen3/frontend.h>
#include "targets/qwen4/impl/runtime/stream_safety.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace ninfer::targets::qwen4 {
namespace {

int verify_width(const ProgramOptions& o) {
    const int k = o.draft_tokens.value_or(0);
    if (k < 0 || k > kDflashMaxK || (o.adaptive_draft && k == 0))
        throw std::invalid_argument("Qwen4 DFlash requires K in [0,7] (adaptive ceiling in [1,7])");
    return k + 1;
}

int chunk_limit(const ProgramOptions& o) {
    if (o.context_tokens < 1 || o.context_tokens > kMaxContext || o.prefill_chunk < 1 ||
        o.prefill_chunk > kMaxPrefillChunk || o.lanes < 1 || o.lanes > kMaxLanes ||
        (o.codec != KvCacheFormat::Nvfp4 && o.codec != KvCacheFormat::TqK4V3))
        throw std::invalid_argument(
            "Qwen4: invalid context, prefill chunk, concurrency or KV codec");
    if (o.prefill_activation != ops::MoeActivationProfile::A16 &&
        o.prefill_activation != ops::MoeActivationProfile::A8)
        throw std::invalid_argument("Qwen4: invalid expert prefill activation");
    if (!o.kv_capacity_tokens && o.diagnostic_expert_cap_bytes)
        throw std::invalid_argument("Qwen4: an expert cap requires explicit KV capacity");
    if (o.kv_capacity_tokens) {
        const auto max_pages = pages_for_tokens(o.context_tokens) * o.lanes;
        const auto min_pages =
            std::max(pages_for_tokens(o.context_tokens), static_cast<std::uint32_t>(o.lanes));
        if (*o.kv_capacity_tokens < o.context_tokens ||
            *o.kv_capacity_tokens > static_cast<int>(max_pages * kPagedKVPageSize) ||
            pages_for_tokens(*o.kv_capacity_tokens) < min_pages)
            throw std::invalid_argument("Qwen4: explicit KV pool must cover one context and one "
                                        "page per lane, up to C x rounded context");
    }
    return std::min(o.prefill_chunk, o.context_tokens);
}

std::uint32_t fit_pages(const ProgramOptions& o, std::size_t budget) {
    const auto one = pages_for_tokens(o.context_tokens);
    if (qsa_pool_bytes(o.context_tokens, o.codec, o.lanes, one, o.qsa_layers()) > budget) return 0;
    auto lo = one, hi = one * o.lanes + 1;
    while (hi - lo > 1) {
        const auto mid = lo + (hi - lo) / 2;
        if (qsa_pool_bytes(o.context_tokens, o.codec, o.lanes, mid, o.qsa_layers()) <= budget)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}

std::size_t subtract_floor(std::size_t lhs, std::size_t rhs) { return lhs > rhs ? lhs - rhs : 0; }

constexpr std::size_t kMiB            = 1U << 20;
constexpr std::size_t kAllocationUnit = 2 * kMiB;

std::size_t round_allocation(std::size_t bytes) {
    return (bytes + kAllocationUnit - 1) / kAllocationUnit * kAllocationUnit;
}

StartupMemoryPlan plan_startup(const ProgramOptions& o, std::size_t continuation_bytes) {
    StartupMemoryPlan p;
    // Lazy ordinary prefill, decode, scoring and sampling residency is NInfer-owned.
    p.driver_allowance_bytes = 16 * kMiB;
    if (o.sampler_enabled) {
        const auto per_lane = kTokenDomain * sizeof(std::int32_t) +
                              (kTokenDomain + 31) / 32 * sizeof(std::uint32_t) +
                              sizeof(ops::SamplingConfig) +
                              4 * sizeof(std::int32_t); // positions, output, status and alignment
        p.sampler_bytes     = round_allocation(
            o.lanes * per_lane + ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, o.lanes));
    }
    if (o.reserve_kv_ram_bytes) {
        // Budget one region's GPU page tables (4 KiB base pages, 8-byte PTEs) and mapping overhead.
        // Pinned RAM is allocated by the Engine after this budgeted Program startup.
        p.ram_registration_bytes =
            round_allocation((o.reserve_kv_ram_bytes / 4096 + 1) * 8) + 4 * kMiB;
        p.tier_host_bytes = o.reserve_kv_ram_bytes;
    }
    if (o.retain_prefixes && o.host_checkpoints) {
        // Pinned after the pool is sized, like the RAM tier: budget the mapping now.
        p.checkpoint_host_bytes = 2 * static_cast<std::size_t>(o.lanes) * continuation_bytes;
        p.checkpoint_registration_bytes =
            round_allocation((p.checkpoint_host_bytes / 4096 + 1) * 8) + 4 * kMiB;
    }
    if (o.disk_capacity) {
        LayoutBuilder layout;
        const auto qsa = plan_qsa_cache(layout, o.codec, kPagedKVPageSize, 1, 1, o.qsa_layers());
        const auto page_bytes       = qsa.storage.payload_bytes();
        constexpr std::size_t slots = 2 * 16; // two pages per reader, as in 27B
        p.disk_staging_bytes = round_allocation(slots * page_bytes) + kAllocationUnit +
                               round_allocation(continuation_bytes); // immutable direct-spill state
        const auto align_io  = [](std::size_t n) { return (n + 4095) / 4096 * 4096; };
        // Restore window, four-page direct spill, and two restore/three spill state images.
        const auto io_bytes = slots * align_io(page_bytes + 16) + 4 * page_bytes +
                              5 * align_io(continuation_bytes + ContinuationHeader::kStorageBytes);
        p.ram_registration_bytes += round_allocation((io_bytes / 4096 + 1) * 8) + 4 * kMiB;
        if (p.tier_host_bytes > SIZE_MAX - io_bytes)
            throw std::overflow_error("Qwen4 tier byte budget");
        p.tier_host_bytes += io_bytes;
        p.driver_allowance_bytes += kAllocationUnit; // disk scatter residency
    }
    return p;
}

} // namespace

std::size_t StartupMemoryPlan::device_reservation_bytes() const {
    return sampler_bytes + ram_registration_bytes + checkpoint_registration_bytes +
           disk_staging_bytes + driver_allowance_bytes;
}

Program::Program(DeviceContext& device, const ModelView& model, const ExpertRecordSource& records,
                 std::span<const std::uint32_t> expert_prior, const NgramHashConstants& ngram,
                 const std::filesystem::path& ngram_path, ProgramOptions options,
                 const artifact::LoadProgress* progress)
    : Program(device, model, records, expert_prior, ngram, ngram_path, options, progress,
              plan_state(options.lanes, options.draft_tokens ? verify_width(options) + 1 : 1,
                         options.mtp, options.gdn_state_bf16),
              plan_forward(chunk_limit(options), options.prefill_activation, options.context_tokens,
                           options.select_budget, options.lanes, verify_width(options),
                           options.dense_prefill_a8, options.mtp)) {}

Program::Program(DeviceContext& device, const ModelView& model, const ExpertRecordSource& records,
                 std::span<const std::uint32_t> expert_prior, const NgramHashConstants& ngram,
                 const std::filesystem::path& ngram_path, ProgramOptions o,
                 const artifact::LoadProgress* progress, StateLayout state_layout,
                 ForwardLayout forward_layout)
    : chunk_(chunk_limit(o)), experts_(device),
      table_({.path       = ngram_path,
              .io_threads = NgramTable::decode_io_workers(o.lanes, o.draft_tokens.value_or(0) > 0)},
             ngram),
      feeder_(table_, chunk_, o.lanes, verify_width(o)),
      state_(o.context_tokens, o.lanes, device.stream, state_layout),
      forward_(model, experts_, state_, feeder_, chunk_, o.prefill_activation, o.select_budget,
               forward_layout, o.draft_tokens, !o.speculation_log.empty(), !o.draft_temperature,
               o.adaptive_draft),
      continuation_(state_.gdn_.conv_host_image_bytes(), state_.gdn_.recurrent_host_image_bytes(),
                    o.draft_tokens.value_or(0) > 0 && !o.mtp, o.mtp),
      continuation_binding_(next_continuation_binding()),
      checkpoints_(o.retain_prefixes && !o.host_checkpoints
                       ? DeviceBuffer(2 * o.lanes * continuation_.bytes)
                       : DeviceBuffer{}),
      checkpoint_staging_(o.retain_prefixes && o.host_checkpoints
                              ? DeviceBuffer(HostCheckpoints::kStagingSlots * continuation_.bytes)
                              : DeviceBuffer{}),
      draft_ceiling_(o.draft_tokens.value_or(0)), adaptive_draft_(o.adaptive_draft) {
    forward_.dense_a8_         = o.dense_prefill_a8;
    forward_.block_score_bf16_ = o.block_score_bf16;
    if (o.draft_head_bits) forward_.enable_low_bit_draft_head(o.draft_head_bits);
    if (!o.expert_route_profile.empty()) {
        forward_.route_profile_ = std::make_unique<ExpertRouteProfile>(o.expert_route_profile);
    }
    if (adaptive_draft_ || o.measure_round_device || !o.speculation_log.empty())
        round_timer_.emplace(device);
    if (o.headroom_bytes >= device.total_vram())
        throw std::invalid_argument("Qwen4: requested device headroom exceeds VRAM");
    memory_.startup                        = plan_startup(o, continuation_.bytes);
    memory_.startup.dflash_state_bytes     = forward_.dflash_state_bytes();
    memory_.startup.dflash_workspace_bytes = forward_.dflash_workspace_bytes();
    const auto reserve    = o.headroom_bytes + memory_.startup.device_reservation_bytes();
    const auto ngram_peak = o.ngram_ram_bytes ? table_.resident_peak_bytes(o.ngram_ram_bytes) : 0;
    // Pinned later in this constructor (checkpoints) and by the Engine (tiers).
    const auto checkpoint_host = memory_.startup.checkpoint_host_bytes;
    if (memory_.startup.tier_host_bytes > SIZE_MAX - checkpoint_host ||
        ngram_peak > SIZE_MAX - checkpoint_host - memory_.startup.tier_host_bytes)
        throw std::overflow_error("Qwen4 joint host byte budget");
    const auto future_pinned = memory_.startup.tier_host_bytes + checkpoint_host;
    ResidentExpertOptions expert_options{.reserved_vram_bytes = reserve,
                                         .future_host_bytes   = ngram_peak + future_pinned,
                                         .future_pinned_bytes = future_pinned};
    memory_.context_tokens = o.context_tokens;
    memory_.headroom_bytes = o.headroom_bytes;
    memory_.state_bytes    = state_layout.bytes + memory_.startup.dflash_state_bytes +
                             checkpoints_.size() + checkpoint_staging_.size();
    memory_.forward_bytes  = forward_layout.bytes + memory_.startup.dflash_workspace_bytes +
                             forward_.fitq_scratch_bytes();
    const auto lane_pages  = pages_for_tokens(o.context_tokens);
    const auto min_pages   = std::max(lane_pages, static_cast<std::uint32_t>(o.lanes));
    const auto max_pages   = lane_pages * o.lanes;
    const auto pool_bytes  = [&](std::uint32_t pages) {
        return qsa_pool_bytes(o.context_tokens, o.codec, o.lanes, pages, o.qsa_layers());
    };
    const auto capture = [&](std::uint32_t pages) {
        const StartupPhase phase("qwen4-decode-graph-upload");
        state_.attach_pool(o.codec, pages, o.qsa_layers());
        memory_.free_before_graphs = device.available_vram();
        try {
            forward_.capture_decode_graphs();
        } catch (...) {
            // Capture has fenced its work before unwinding the bound capture lanes.
            forward_.clear_decode_graphs();
            state_.detach_pool();
            throw;
        }
        memory_.free_after_graphs = device.available_vram();
    };
    const auto discard = [&](std::size_t before_pool) {
        forward_.clear_decode_graphs();
        state_.detach_pool();
        // hipFree can return while amdgpu still charges the entire released KV slab.
        // Wait for that charge to drop before attempting a second large allocation.
        using namespace std::chrono_literals;
        const auto timeout = std::chrono::steady_clock::now() + 2s;
        // Startup can retain small driver allocations between probes. Do not confuse a
        // still-charged gigabyte slab with a real upper bound on the next probe.
        const auto reclaim_floor = subtract_floor(before_pool, 16 * kMiB);
        while (device.available_vram() < reclaim_floor) {
            if (std::chrono::steady_clock::now() >= timeout)
                throw std::runtime_error("Qwen4: timed out reclaiming the startup QSA sizing pool");
            std::this_thread::sleep_for(10ms);
        }
    };
    const auto fail_context = [&] {
        throw AutomaticCapacityError("Qwen4 automatic KV capacity cannot fit one complete " +
                                     std::to_string(o.context_tokens) + "-token context with " +
                                     std::to_string(o.headroom_bytes) +
                                     " bytes of headroom and all "
                                     "routed experts resident; lower context/concurrency/chunk or "
                                     "set explicit KV capacity");
    };
    ResidentExpertPlan placement;
    if (o.kv_capacity_tokens) {
        memory_.pages = pages_for_tokens(*o.kv_capacity_tokens);
        capture(memory_.pages);
        expert_options.policy               = ExpertTailPolicy::AllowMappedTail;
        expert_options.diagnostic_cap_bytes = o.diagnostic_expert_cap_bytes;
        placement = experts_.place(records, expert_options, expert_prior, progress);
    } else {
        // All nonpool allocations, including the full expert slab, precede the actual solve.
        // Expert upload slots are transient; do not subtract them from the steady KV budget.
        const auto used = records.used_bytes(); // not empty: the resident part of each record
        const auto bank = used.empty() ? kExpertBankBytes
                                       : std::accumulate(used.begin(), used.end(), std::size_t{0});
        if (subtract_floor(device.available_vram(), reserve) < bank) fail_context();
        placement         = experts_.place(records, expert_options, expert_prior, progress);
        std::uint32_t fit = min_pages - 1, over = max_pages + 1;
        auto before_pool    = device.available_vram();
        const auto estimate = fit_pages(o, subtract_floor(before_pool, reserve));
        auto pages          = estimate == max_pages ? max_pages : min_pages;
        for (;;) {
            bool uploaded = false;
            try {
                capture(pages);
                uploaded = true;
            } catch (const RuntimeHipError& e) {
                if (e.code != hipErrorOutOfMemory) throw;
            }
            const auto free = uploaded ? memory_.free_after_graphs : 0;
            const bool fits = uploaded && free >= reserve;
            if (fits)
                fit = pages;
            else
                over = pages;
            if (over == min_pages) fail_context();
            if (fits && over == fit + 1) break;

            // Logical byte arithmetic is only a probe hint. In particular, try the adjacent
            // page even with less than one logical page free (HIP slabs are rounded).
            std::uint32_t next;
            if (over == fit + 1)
                next = fit; // restore the last fit after the adjacent failure
            else if (fits && over == max_pages + 1) {
                next =
                    std::clamp(fit_pages(o, pool_bytes(fit) + free - reserve), fit + 1, over - 1);
            } else if (fit < min_pages)
                next = min_pages;
            else
                next = fit + (over - fit) / 2;
            discard(before_pool);
            before_pool = device.available_vram();
            pages       = next;
        }
        memory_.pages = fit;
        if (over <= max_pages) memory_.first_over_pages = over;
    }
    if (o.ngram_ram_bytes != 0) static_cast<void>(table_.load_resident(o.ngram_ram_bytes));
    if (forward_.route_profile_) forward_.route_profile_->start(placement);
    memory_.pool_bytes            = pool_bytes(memory_.pages);
    memory_.full_context_lanes    = static_cast<int>(memory_.pages / lane_pages);
    memory_.resident_expert_bytes = placement.resident_bytes;
    memory_.host_expert_bytes     = placement.tail_bytes;
    memory_.free_at_ready         = device.available_vram();
    if (memory_.free_at_ready < reserve)
        throw std::runtime_error(
            "Qwen4 Program: graph upload and expert placement exhausted VRAM headroom");
    if (checkpoint_host) {
        // Expert placement already kept this and the tiers' bytes free of its own pinning.
        // The n-gram subset is resident by now; the tiers are still to come.
        require_host_memory(host_memory_budget(), checkpoint_host,
                            kHostMemoryHeadroomBytes + memory_.startup.tier_host_bytes,
                            "Qwen4 prefix checkpoints (--prefix-checkpoint-memory device keeps "
                            "them in VRAM)");
        const auto gtt = available_pinned_host_memory();
        if (future_pinned > gtt)
            throw std::runtime_error("Qwen4 prefix checkpoints and pinned tiers exceed GTT budget "
                                     "(--prefix-checkpoint-memory device keeps them in VRAM)");
        host_checkpoints_.emplace(
            2 * static_cast<std::size_t>(o.lanes), continuation_.bytes,
            DeviceSpan{checkpoint_staging_.data(), checkpoint_staging_.size()}, state_.stream_);
    }
    report_memory(o, state_layout, forward_layout);
}

// Names for the startup memory report. No allocation or sizing depends on this.
void Program::report_memory(const ProgramOptions& o, const StateLayout& state,
                            const ForwardLayout& forward) {
    const auto ends_with = [](const std::string& s, std::string_view tail) {
        return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    };
    for (const auto& part : state.parts) { // "Linear Attention layer N conv|recurrent"
        if (ends_with(part.label, " recurrent"))
            memory_.parts.push_back({"GDN recurrent states", part.bytes});
        else if (ends_with(part.label, " conv"))
            memory_.parts.push_back({"GDN conv windows", part.bytes});
        else
            memory_.parts.push_back(part);
    }
    memory_.parts.insert(memory_.parts.end(), forward.parts.begin(), forward.parts.end());
    memory_.workspace_phases = forward.workspace_phases;
    forward_.memory_parts(memory_.parts, memory_.uncounted);
    if (checkpoints_.size()) memory_.parts.push_back({"prefix checkpoints", checkpoints_.size()});
    if (host_checkpoints_) {
        memory_.parts.push_back({"prefix checkpoint staging", checkpoint_staging_.size()});
        memory_.pinned_host.push_back({"prefix checkpoints", host_checkpoints_->bytes()});
    }

    std::vector<LayoutPart> planes;
    LayoutBuilder pool;
    pool.record(planes);
    static_cast<void>(
        plan_qsa_cache(pool, o.codec, o.context_tokens, memory_.pages, o.lanes, o.qsa_layers()));
    // plan_paged_kv_pool: K, V, V scale (and K scale) of each layer, then one sealed-key plane
    // per layer, then the block tables; plan_qsa_cache appends the open-block ring.
    const auto per_layer = kv_planes_per_layer(o.codec);
    const auto core      = static_cast<std::size_t>(o.qsa_layers()) * per_layer;
    constexpr std::array<const char*, 4> kinds{"K planes", "V planes", "V scale planes",
                                               "K scale planes"};
    for (std::size_t i = 0; i < planes.size(); ++i) {
        const bool plane = planes[i].label.starts_with("Paged KV plane ");
        memory_.pool_parts.push_back({!plane     ? planes[i].label
                                      : i < core ? kinds[i % per_layer]
                                                 : "sealed index keys",
                                      planes[i].bytes});
    }
}

void Program::open(int lane, int reserve_tokens) {
    state_.open(lane, reserve_tokens);
    feeder_.reset(lane);
    draft_evidence_[lane] = {};
}

void Program::close(int lane) {
    forward_.abandon_speculation();
    pending_draft_.reset();
    state_.close(lane);
}

Tensor Program::prefill_chunk(int lane, std::span<const std::int32_t> tokens, bool retain_tail) {
    forward_.prefill_chunk(lane, tokens, retain_tail);
    return retain_tail ? tail(lane) : Tensor{};
}

std::vector<float> Program::score(int lane, std::span<const std::int32_t> tokens,
                                  const PrefillTrace* trace, std::span<TokenId> argmax) {
    return forward_.score(lane, tokens, trace, argmax);
}

runtime::KvGpuPoolSnapshot Program::pool_snapshot() const {
    const auto& pool = state_.qsa_->pool_;
    return {pool.page_group_count(), pool.entitled_pages(), pool.mapped_pages(), pool.free_pages()};
}

DecodeResult Program::decode(std::span<const DecodeRow> rows, const DecodeEpilogue& epilogue) {
    return forward_.decode(rows, DecodeExecution::Graph, nullptr, -1, epilogue);
}

DecodeResult Program::decode_eager_diagnostic(std::span<const DecodeRow> rows) {
    return forward_.decode(rows, DecodeExecution::EagerDiagnostic);
}

SpecResult Program::speculate(std::span<const SpecRow> rows, DraftCandidates* trace) {
    if (pending_draft_ || rows.empty() || rows.size() > static_cast<std::size_t>(state_.lanes_))
        throw std::logic_error("Qwen4: invalid speculative membership or unresolved round");
    constexpr std::array<std::uint32_t, kDflashWidth> arms{0, 1, 2, 3, 4, 5, 6, 7};
    std::array<runtime::AdaptiveDraftRow, kMaxLanes> candidates{};
    std::array<runtime::AdaptiveDraftState*, kMaxLanes> states{};
    std::array<std::uint32_t, kMaxLanes> caps{};
    std::uint32_t context = 0;
    bool any_drafts       = false;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        state_.check_append(row.lane, 1);
        const int position = state_.position(row.lane);
        caps[i] = draft_cap(row.output_room, state_.members_[row.lane].reserve_tokens - position,
                            row.sampling.allowed_token_words &&
                                (!row.output || !row.output->has_token_masks()));
        any_drafts |= caps[i] > 0;
        if (adaptive_draft_) {
            auto& evidence = draft_evidence_[row.lane];
            const auto law = draft_law(row.sampling.temperature, row.sampling.p_less != 0);
            if (law != evidence.law) evidence = {.law = law};
            candidates[i] = {&evidence, caps[i]};
            states[i]     = &evidence;
            context       = std::max(context, static_cast<std::uint32_t>(position));
        }
    }
    // One physical arm for the compact batch. Rows with less room keep their funded prefix
    // without widening the reservation; a completely root-only batch uses the K0 graph.
    runtime::AdaptiveDraftChoice choice{
        .arm = any_drafts ? static_cast<std::uint32_t>(draft_ceiling_) : 0};
    if (adaptive_draft_) {
        if (trace) *trace = {};
        choice = runtime::adaptive_pick_draft(
            draft_rates_, draft_time_, std::span(arms).first(draft_ceiling_ + 1),
            std::span(candidates).first(rows.size()), context,
            trace ? std::span<runtime::AdaptiveDraftCandidate>(*trace)
                  : std::span<runtime::AdaptiveDraftCandidate>{});
    }
    auto packet   = forward_.speculate(rows, static_cast<int>(choice.arm) + 1,
                                       std::span(caps).first(rows.size()),
                                       round_timer_ ? &*round_timer_ : nullptr);
    packet.choice = choice;
    if (adaptive_draft_) pending_draft_ = PendingDraft{packet, states, context};
    return packet;
}

void Program::resolve_speculation(std::span<const std::uint32_t> counts,
                                  runtime::AdaptiveTimingSample timing_sample, bool settle) {
    forward_.resolve_speculation(counts, settle);
    if (!pending_draft_) return;
    const auto& [packet, states, context] = *pending_draft_;
    std::array<runtime::AdaptiveDraftObservation, kMaxLanes> observations{};
    for (std::size_t row = 0; row < counts.size(); ++row) {
        observations[row] = {states[row], static_cast<std::uint32_t>(packet.extents[row]),
                             static_cast<std::uint32_t>(packet.accepted[row]),
                             draft_walk(counts[row], packet.raw_counts[row])};
    }
    runtime::adaptive_observe_draft_round(draft_rates_, packet.choice,
                                          std::span(observations).first(counts.size()));
    runtime::adaptive_observe_round_time(draft_time_, static_cast<std::uint32_t>(counts.size()),
                                         packet.choice.arm, 0.001F * packet.replay_ms, context,
                                         timing_sample);
    pending_draft_.reset();
}

} // namespace ninfer::targets::qwen4
