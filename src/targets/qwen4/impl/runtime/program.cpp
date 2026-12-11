#include "targets/qwen4/impl/runtime/program.h"

#include "core/device.h"
#include "core/startup_phase.h"
#include "core/cyclic_kv_cache.h"
#include "ninfer/ops/dflash2_path_select.h"
#include "ninfer/ops/dflash_linear.h"
#include "ninfer/ops/grouped_dynamic_conv.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/swa.h"
#include "targets/qwen4/impl/runtime/stream_safety.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <thread>

namespace ninfer::targets::qwen4 {
namespace {

int chunk_limit(const ProgramOptions& o) {
    if (o.context_tokens < 1 || o.context_tokens > kMaxContext ||
        o.prefill_chunk < 1 || o.prefill_chunk > kMaxPrefillChunk ||
        o.lanes < 1 || o.lanes > kMaxLanes ||
        (o.codec != KvCacheFormat::Nvfp4 && o.codec != KvCacheFormat::TqK4V3))
        throw std::invalid_argument("Qwen4: invalid context, prefill chunk, concurrency or KV codec");
    if (o.prefill_activation != ops::MoeActivationProfile::A16 &&
        o.prefill_activation != ops::MoeActivationProfile::A8)
        throw std::invalid_argument("Qwen4: invalid expert prefill activation");
    if (!o.kv_capacity_tokens && o.diagnostic_expert_cap_bytes)
        throw std::invalid_argument("Qwen4: an expert cap requires explicit KV capacity");
    if (o.kv_capacity_tokens) {
        const auto max_pages = pages_for_tokens(o.context_tokens) * o.lanes;
        const auto min_pages = std::max(pages_for_tokens(o.context_tokens),
                                        static_cast<std::uint32_t>(o.lanes));
        if (*o.kv_capacity_tokens < o.context_tokens ||
            *o.kv_capacity_tokens > static_cast<int>(max_pages * kPagedKVPageSize) ||
            pages_for_tokens(*o.kv_capacity_tokens) < min_pages)
            throw std::invalid_argument("Qwen4: explicit KV pool must cover one context and one page per lane, up to C x rounded context");
    }
    return std::min(o.prefill_chunk, o.context_tokens);
}

std::uint32_t fit_pages(const ProgramOptions& o, std::size_t budget) {
    const auto one = pages_for_tokens(o.context_tokens);
    if (qsa_pool_bytes(o.context_tokens, o.codec, o.lanes, one) > budget) return 0;
    auto lo = one, hi = one * o.lanes + 1;
    while (hi - lo > 1) {
        const auto mid = lo + (hi - lo) / 2;
        if (qsa_pool_bytes(o.context_tokens, o.codec, o.lanes, mid) <= budget) lo = mid;
        else hi = mid;
    }
    return lo;
}

std::size_t subtract_floor(std::size_t lhs, std::size_t rhs) { return lhs > rhs ? lhs - rhs : 0; }

constexpr std::size_t kMiB = 1U << 20;
constexpr std::size_t kAllocationUnit = 2 * kMiB;
std::size_t round_allocation(std::size_t bytes) {
    return (bytes + kAllocationUnit - 1) / kAllocationUnit * kAllocationUnit;
}

StartupMemoryPlan plan_startup(const ProgramOptions& o, const ModelView& model) {
    StartupMemoryPlan p;
    // Lazy ordinary prefill, decode, scoring and sampling residency is NInfer-owned.
    p.driver_allowance_bytes = 16 * kMiB;
    if (o.sampler_enabled) {
        const auto per_lane = kTokenDomain * sizeof(std::int32_t) +
            (kTokenDomain + 31) / 32 * sizeof(std::uint32_t) + sizeof(ops::SamplingConfig) +
            4 * sizeof(std::int32_t); // positions, output, status and alignment
        p.sampler_bytes = round_allocation(o.lanes * per_lane +
            ops::sampling_workspace_capacity_bytes(kTokenDomain, 1, o.lanes));
    }
    if (o.reserve_dflash) {
        if (!model.dflash) throw std::invalid_argument("Qwen4: DFlash reservation requires the companion");
        const int b = o.lanes, w = kDflashWidth, k = kDflashMaxK;
        LayoutBuilder ring;
        static_cast<void>(plan_cyclic_kv_cache(ring, kDflashLayers, kDflashWindow,
                                             kDflashKvHeads, kDflashHeadDim, b));
        p.dflash_state_bytes = round_allocation(ring.finish() +
            sizeof(std::uint16_t) * kDflashFeatures * w * b + 256U * b);
        // Pack the previous round's pending taps or one prefill suffix (only a window can
        // survive in the committed ring), then reuse scratch across all five drafter layers.
        const int append = std::max(w * b, std::min(chunk_limit(o), kDflashWindow));
        const auto append_images = sizeof(std::uint16_t) * append *
            (kDflashFeatures + 2 * kHidden + 2 * kDflashKvDim) + sizeof(std::int32_t) * append;
        const auto block_images = sizeof(std::uint16_t) * w * b *
            (7 * kHidden + 4 * kDflashKvDim + kDflashQueryDim + 3 * kDflashIntermediate + 256);
        const auto full_head = sizeof(std::uint16_t) * kVocabRows * k * b;
        const auto scratch = std::max({
            ops::causal_swa_workspace_capacity_bytes({0, kDflashWindow + w - 1}, 1, w, b),
            ops::grouped_dynamic_conv_prepare_workspace_capacity_bytes(w, b),
            ops::dflash2_path_select_workspace_capacity_bytes(QType::NVFP4, kHidden, 1, k, b),
            ops::dflash_linear_workspace_capacity_bytes(2 * kDflashIntermediate, w * b),
            ops::dflash_linear_workspace_capacity_bytes(kHidden, append)});
        p.dflash_workspace_bytes = round_allocation(append_images + block_images + full_head + scratch +
                                                     256U * w * b);
        // AMD immutable executable bound (same 4 MiB/executable policy as 27B).
        // Proposal, unmasked target verify, and masked target verify across B and arms K0..7.
        // S10b must reconcile this reservation with its actual uploaded HIP inventory.
        p.dflash_graph_bytes = 4 * kMiB * 3 * w * b;
    }
    if (o.reserve_kv_ram_bytes) {
        // Budget one region's GPU page tables (4 KiB base pages, 8-byte PTEs) and mapping overhead.
        // S13 measures the actual registration before making its tier available.
        p.ram_registration_bytes = round_allocation((o.reserve_kv_ram_bytes / 4096 + 1) * 8) + 4 * kMiB;
        p.tier_host_bytes = o.reserve_kv_ram_bytes;
    }
    if (o.reserve_kv_disk) {
        LayoutBuilder layout;
        const auto qsa = plan_qsa_cache(layout, o.codec, kPagedKVPageSize, 1, 1);
        const auto page_bytes = qsa.storage.payload_bytes();
        constexpr std::size_t slots = 2 * 16; // two pages per reader, as in 27B
        p.disk_staging_bytes = round_allocation(slots * page_bytes) + kAllocationUnit;
        // Aligned restore window plus a spill bounce, pinned; device scatter descriptors above.
        const auto io_bytes = (slots + 1) * ((page_bytes + 4095) / 4096 * 4096);
        if (p.tier_host_bytes > SIZE_MAX - io_bytes) throw std::overflow_error("Qwen4 tier byte budget");
        p.tier_host_bytes += io_bytes;
        p.driver_allowance_bytes += kAllocationUnit; // disk scatter residency
    }
    return p;
}

} // namespace

std::size_t StartupMemoryPlan::device_reservation_bytes() const {
    return sampler_bytes + dflash_state_bytes + dflash_workspace_bytes + dflash_graph_bytes +
           ram_registration_bytes + disk_staging_bytes + driver_allowance_bytes;
}

Program::Program(DeviceContext& device, const ModelView& model, const ExpertRecordSource& records,
                 const NgramHashConstants& ngram, const std::filesystem::path& ngram_path,
                 ProgramOptions options, const artifact::LoadProgress* progress)
    : Program(device, model, records, ngram, ngram_path, options, progress,
              plan_state(options.lanes),
              plan_forward(chunk_limit(options), options.prefill_activation, options.context_tokens,
                           options.select_budget, options.lanes)) {}

Program::Program(DeviceContext& device, const ModelView& model, const ExpertRecordSource& records,
                 const NgramHashConstants& ngram, const std::filesystem::path& ngram_path,
                 ProgramOptions o, const artifact::LoadProgress* progress,
                 StateLayout state_layout, ForwardLayout forward_layout)
    : chunk_(chunk_limit(o)), experts_(device), table_({.path = ngram_path}, ngram),
      feeder_(table_, chunk_, o.lanes, 1), state_(o.context_tokens, o.lanes, device.stream, state_layout),
      forward_(model, experts_, state_, feeder_, chunk_, o.prefill_activation, o.select_budget,
               forward_layout) {
    if (o.headroom_bytes >= device.total_vram())
        throw std::invalid_argument("Qwen4: requested device headroom exceeds VRAM");
    memory_.startup = plan_startup(o, model);
    const auto reserve = o.headroom_bytes + memory_.startup.device_reservation_bytes();
    const auto ngram_peak = o.ngram_ram_bytes ? table_.resident_peak_bytes(o.ngram_ram_bytes) : 0;
    if (ngram_peak > SIZE_MAX - memory_.startup.tier_host_bytes)
        throw std::overflow_error("Qwen4 joint host byte budget");
    ResidentExpertOptions expert_options{.reserved_vram_bytes = reserve,
        .future_host_bytes = ngram_peak + memory_.startup.tier_host_bytes,
        .future_pinned_bytes = memory_.startup.tier_host_bytes};
    memory_.context_tokens = o.context_tokens;
    memory_.headroom_bytes = o.headroom_bytes;
    memory_.state_bytes = state_layout.bytes;
    memory_.forward_bytes = forward_layout.bytes;
    const auto lane_pages = pages_for_tokens(o.context_tokens);
    const auto min_pages = std::max(lane_pages, static_cast<std::uint32_t>(o.lanes));
    const auto max_pages = lane_pages * o.lanes;
    const auto pool_bytes = [&](std::uint32_t pages) {
        return qsa_pool_bytes(o.context_tokens, o.codec, o.lanes, pages);
    };
    const auto capture = [&](std::uint32_t pages) {
        const StartupPhase phase("qwen4-decode-graph-upload");
        state_.attach_pool(o.codec, pages);
        memory_.free_before_graphs = device.available_vram();
        forward_.capture_decode_graphs();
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
                                 std::to_string(o.headroom_bytes) + " bytes of headroom and all "
                                 "routed experts resident; lower context/concurrency/chunk or "
                                 "set explicit KV capacity");
    };
    ResidentExpertPlan placement;
    if (o.kv_capacity_tokens) {
        memory_.pages = pages_for_tokens(*o.kv_capacity_tokens);
        capture(memory_.pages);
        expert_options.policy = ExpertTailPolicy::AllowMappedTail;
        expert_options.diagnostic_cap_bytes = o.diagnostic_expert_cap_bytes;
        placement = experts_.place(records, expert_options, progress);
    } else {
        // All nonpool allocations, including the full expert slab, precede the actual solve.
        // Expert upload slots are transient; do not subtract them from the steady KV budget.
        if (subtract_floor(device.available_vram(), reserve) < kExpertBankBytes) fail_context();
        placement = experts_.place(records, expert_options, progress);
        std::uint32_t fit = min_pages - 1, over = max_pages + 1;
        auto before_pool = device.available_vram();
        const auto estimate = fit_pages(o, subtract_floor(before_pool, reserve));
        auto pages = estimate == max_pages ? max_pages : min_pages;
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
            if (fits) fit = pages;
            else over = pages;
            if (over == min_pages) fail_context();
            if (fits && over == fit + 1) break;

            // Logical byte arithmetic is only a probe hint. In particular, try the adjacent
            // page even with less than one logical page free (HIP slabs are rounded).
            std::uint32_t next;
            if (over == fit + 1) next = fit; // restore the last fit after the adjacent failure
            else if (fits && over == max_pages + 1) {
                next = std::clamp(fit_pages(o, pool_bytes(fit) + free - reserve), fit + 1, over - 1);
            } else if (fit < min_pages) next = min_pages;
            else next = fit + (over - fit) / 2;
            discard(before_pool);
            before_pool = device.available_vram();
            pages = next;
        }
        memory_.pages = fit;
        if (over <= max_pages) memory_.first_over_pages = over;
    }
    if (o.ngram_ram_bytes != 0) static_cast<void>(table_.load_resident(o.ngram_ram_bytes));
    memory_.pool_bytes = pool_bytes(memory_.pages);
    memory_.full_context_lanes = static_cast<int>(memory_.pages / lane_pages);
    memory_.resident_expert_bytes = placement.resident_bytes;
    memory_.host_expert_bytes = placement.tail_bytes;
    memory_.free_at_ready = device.available_vram();
    if (memory_.free_at_ready < reserve)
        throw std::runtime_error("Qwen4 Program: graph upload and expert placement exhausted VRAM headroom");
}

void Program::open(int lane, int reserve_tokens) {
    state_.open(lane, reserve_tokens);
    feeder_.reset(lane);
}
void Program::close(int lane) { state_.close(lane); }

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

} // namespace ninfer::targets::qwen4
