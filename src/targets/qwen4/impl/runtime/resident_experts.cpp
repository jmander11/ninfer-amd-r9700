#include "targets/qwen4/impl/runtime/resident_experts.h"

#include "core/device.h"
#include "core/host_memory.h"
#include "targets/qwen4/impl/runtime/stream_safety.h"
#include "core/startup_phase.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen4 {
namespace {

constexpr std::size_t kUploadSlots   = 3;
constexpr std::size_t kSlotAlignment = ops::kMoeRecordAlignment;
constexpr std::size_t kTableBytes    = kExpertRecordCount * sizeof(std::uint64_t);

void check_upload(hipError_t error, const char* operation) {
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("Qwen4 expert placement ") + operation + ": " +
                                 hipGetErrorString(error));
    }
}

// Each staging slot stays pinned and immutable while its H2D copies are in flight. The owner
// drains the load stream on both success and failure before destroying any slots.
class UploadSlot {
public:
    explicit UploadSlot(std::size_t bytes) : buffer_(bytes) {
        check_upload(hipEventCreateWithFlags(&done_, hipEventDisableTiming), "create H2D fence");
    }

    ~UploadSlot() { (void)hipEventDestroy(done_); }

    UploadSlot(const UploadSlot&)            = delete;
    UploadSlot& operator=(const UploadSlot&) = delete;

    [[nodiscard]] std::byte* borrow() {
        if (pending_) { check_upload(hipEventSynchronize(done_), "wait for staging slot"); }
        return static_cast<std::byte*>(buffer_.data());
    }

    void release_after(hipStream_t stream) {
        check_upload(hipEventRecord(done_, stream), "fence staging slot");
        pending_ = true;
    }

private:
    PinnedHostBuffer buffer_;
    hipEvent_t done_ = nullptr;
    bool pending_    = false;
};

void check_vram(std::size_t free, std::size_t reserved, std::size_t resident) {
    if (reserved > free || resident > free - reserved) {
        throw std::runtime_error("Qwen4 expert placement: " + std::to_string(free) +
                                 " free VRAM bytes cannot fit " + std::to_string(resident) +
                                 " resident budget bytes beside the " + std::to_string(reserved) +
                                 "-byte runtime reservation");
    }
}

std::optional<DeviceBuffer> try_resident_slab(std::size_t bytes) {
    DeviceBuffer slab;
    if (bytes != 0) {
        const auto error = hipMalloc(&slab.p, bytes);
        if (error == hipErrorOutOfMemory) {
            const auto pending = hipGetLastError();
            if (pending != hipErrorOutOfMemory) { check_upload(pending, "allocate VRAM slab"); }
            return std::nullopt;
        }
        check_upload(error, "allocate VRAM slab");
        slab.bytes = bytes;
    }
    return slab;
}

void notify_progress(const artifact::LoadProgress* progress, std::size_t bytes) {
    if (progress != nullptr && progress->callback) {
        progress->callback("experts", bytes, kExpertBankBytes);
    }
}

void preflight_host(const ResidentExpertOptions& options, std::size_t tail_growth,
                    std::size_t upload_bytes) {
    // ExpertRecordSource streams through four ordinary-RAM O_DIRECT read slots, each with
    // at most one extra alignment block. Include the simultaneously live pinned H2D slots.
    constexpr auto read_bytes =
        4 * (kExpertRecordsPerRead * kExpertRecordBytes + artifact::Reader::direct_io_alignment);
    constexpr auto allocation_padding = 1U << 20; // host slab alignment and bookkeeping
    const auto pinned                 = tail_growth + upload_bytes;
    require_host_memory(host_memory_budget(), options.future_host_bytes,
                        kHostMemoryHeadroomBytes + pinned + read_bytes + kTableBytes +
                            allocation_padding,
                        "Qwen4 expert tail, record staging and resident host tiers");
    const auto gtt = available_pinned_host_memory();
    if (pinned > gtt || options.future_pinned_bytes > gtt - pinned)
        throw std::runtime_error(
            "Qwen4 expert tail, upload staging and pinned tiers exceed GTT budget");
}

std::size_t resident_size(std::span<const std::uint32_t> used, std::size_t index) {
    return used.empty() ? kExpertRecordBytes : used[index];
}

std::size_t bank_bytes(std::span<const std::uint32_t> used) {
    return used.empty() ? kExpertBankBytes
                        : std::accumulate(used.begin(), used.end(), std::size_t{0});
}

ResidentExpertPlan plan_from_budget(std::size_t budget, ExpertTailPolicy policy,
                                    std::span<const std::uint32_t> prior,
                                    std::span<const std::uint32_t> used) {
    if (prior.size() != kExpertRecordCount) {
        throw std::invalid_argument("Qwen4 expert placement prior must rank every record");
    }
    if (!used.empty() && used.size() != kExpertRecordCount) {
        throw std::invalid_argument("Qwen4 expert placement needs the used size of every record");
    }
    ResidentExpertPlan plan{.tail = {}, .resident_bytes = bank_bytes(used), .tail_bytes = 0};
    if (plan.resident_bytes <= budget) { return plan; }
    if (policy == ExpertTailPolicy::RequireAllResident) {
        throw std::runtime_error("Qwen4 expert placement requires the full routed bank in VRAM");
    }

    std::vector<std::size_t> coldest(kExpertRecordCount);
    std::iota(coldest.begin(), coldest.end(), std::size_t{0});
    std::ranges::sort(coldest, [&](std::size_t a, std::size_t b) {
        return prior[a] != prior[b] ? prior[a] < prior[b] : a < b;
    });
    for (std::size_t i = 0; i < kExpertRecordCount && plan.resident_bytes > budget; ++i) {
        plan.tail.set(coldest[i]);
        plan.resident_bytes -= resident_size(used, coldest[i]);
        plan.tail_bytes += kExpertRecordBytes;
    }
    return plan;
}

} // namespace

ResidentExpertPlan plan_resident_experts(std::size_t free_vram_bytes,
                                         const ResidentExpertOptions& options,
                                         std::span<const std::uint32_t> prior,
                                         std::span<const std::uint32_t> used_bytes) {
    if (options.diagnostic_cap_bytes && options.program_budget_bytes) {
        throw std::invalid_argument("Qwen4 expert placement cannot combine a diagnostic cap and "
                                    "an explicit Program budget");
    }
    check_vram(free_vram_bytes, options.reserved_vram_bytes,
               options.program_budget_bytes.value_or(0));
    const auto available = free_vram_bytes - options.reserved_vram_bytes;
    const auto budget    = options.program_budget_bytes.value_or(
        std::min(available, options.diagnostic_cap_bytes.value_or(bank_bytes(used_bytes))));
    return plan_from_budget(budget, options.policy, prior, used_bytes);
}

ResidentExperts::ResidentExperts(DeviceContext& device) : device_(device) {
    device_.bind_to_current_thread();
    table_ = DeviceBuffer(kTableBytes);
    table_.fill(0);
}

Tensor ResidentExperts::layer_table(std::int32_t layer) const {
    if (layer < 0 || layer >= kLayers) { throw std::out_of_range("Qwen4 expert table layer"); }
    return Tensor(static_cast<std::uint64_t*>(table_.p) +
                      static_cast<std::size_t>(layer) * kMoeExperts,
                  DType::I64, {kMoeExperts});
}

ResidentExpertPlan ResidentExperts::place(const ExpertRecordSource& source,
                                          const ResidentExpertOptions& options,
                                          std::span<const std::uint32_t> prior,
                                          const artifact::LoadProgress* progress) {
    if (state_ != State::Empty) {
        throw std::logic_error(state_ == State::Placing ? "Qwen4 expert placement is in progress"
                                                        : "Qwen4 experts are already placed");
    }
    if (source.record_count() != kExpertRecordCount) {
        throw std::invalid_argument("Qwen4 expert placement requires the full record bank");
    }
    state_ = State::Placing;
    ResidentExpertPlan plan;
    try {
        const StartupPhase phase("expert-record-pass");
        notify_progress(progress, 0);
        plan = place_records(source, options, prior, progress);
    } catch (...) {
        state_ = State::Empty;
        throw;
    }
    state_ = State::Placed;
    try {
        notify_progress(progress, kExpertBankBytes);
    } catch (...) {
        std::fputs("Qwen4 expert placement: ignoring exception from completion notification\n",
                   stderr);
    }
    return plan;
}

ResidentExpertPlan ResidentExperts::place_records(const ExpertRecordSource& source,
                                                  const ResidentExpertOptions& options,
                                                  std::span<const std::uint32_t> prior,
                                                  const artifact::LoadProgress* progress) {
    const auto used    = source.used_bytes();
    auto plan          = plan_resident_experts(device_.available_vram(), options, prior, used);
    const auto reserve = options.reserved_vram_bytes;
    const bool can_grow_tail =
        options.policy == ExpertTailPolicy::AllowMappedTail && !options.program_budget_bytes;
    MappedExpertTail tail;
    std::array<std::optional<UploadSlot>, kUploadSlots> staging;
    const auto slot_bytes =
        std::min(plan.resident_bytes, kExpertRecordsPerRead * kExpertRecordBytes);
    preflight_host(options, plan.tail_bytes, kUploadSlots * slot_bytes);
    if (slot_bytes != 0) {
        for (auto& slot : staging) { slot.emplace(slot_bytes); }
    }
    const auto reduce_resident = [&](std::size_t budget) {
        plan = plan_from_budget(budget, options.policy, prior, used);
        if (plan.resident_bytes == 0) {
            for (auto& slot : staging) { slot.reset(); }
        }
    };

    // Pin and measure the mappings, then probe the actual slab cost. In automatic tail mode
    // only enlarge the coldest prefix, and do not read any records until the reserve fits.
    DeviceBuffer resident;
    for (;;) {
        const auto count = plan.tail.count();
        if (count > tail.records()) {
            // Round the incremental check up to include the partial chunk being replaced.
            const auto growth =
                count - tail.records() + tail.records() % kMappedExpertRecordsPerChunk;
            preflight_host(options, growth * kExpertRecordBytes, 0);
            tail.grow_to(count);
        }
        const auto free = device_.available_vram();
        const auto room = free > reserve ? free - reserve : 0;
        if (can_grow_tail && plan.resident_bytes > room) {
            reduce_resident(room);
            continue;
        }
        check_vram(free, reserve, options.program_budget_bytes.value_or(plan.resident_bytes));
        auto slab = try_resident_slab(plan.resident_bytes);
        if (!slab) {
            if (!can_grow_tail) { check_upload(hipErrorOutOfMemory, "allocate planned VRAM slab"); }
            // The allocator may reject a near-limit request despite the free-byte estimate.
            reduce_resident(plan.resident_bytes -
                            std::min(plan.resident_bytes, kExpertRecordBytes));
            continue;
        }
        const auto after = device_.available_vram();
        if (after >= reserve) {
            resident = std::move(*slab);
            break;
        }
        if (!can_grow_tail || plan.resident_bytes == 0) { check_vram(after, reserve, 0); }
        const auto deficit = std::min(plan.resident_bytes, reserve - after);
        // amdgpu can defer uncharging the slab after hipFree. Don't turn its still-charged
        // payload into a much larger apparent deficit on the next sizing pass.
        const auto reclaimed = after + std::min(plan.resident_bytes, free - after);
        slab.reset();
        using namespace std::chrono_literals;
        const auto deadline = std::chrono::steady_clock::now() + 2s;
        while (device_.available_vram() < reclaimed) {
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("Qwen4 expert placement: released VRAM slab is still "
                                         "charged to the physical budget");
            }
            std::this_thread::sleep_for(10ms);
        }
        reduce_resident(plan.resident_bytes - deficit);
    }
    // The table's scan is deferred, but its committed host budget must still be available
    // after pinning the final tail and before committing the O_DIRECT read buffers.
    preflight_host(options, 0, 0);
    if (reinterpret_cast<std::uintptr_t>(resident.p) % kSlotAlignment != 0) {
        throw std::runtime_error("resident expert storage is not 256-byte aligned");
    }

    auto* const slots = static_cast<std::byte*>(resident.p);
    const auto stream = device_.load_stream;
    std::vector<std::uint64_t> addresses(kExpertRecordCount);
    std::size_t resident_bytes = 0;
    std::size_t tail_rank      = 0;
    std::size_t next_staging   = 0;
    bool work_pending          = false;
    try {
        source.stream([&](std::size_t first, std::span<const std::byte> records) {
            auto& staging_slot      = staging[next_staging];
            std::byte* pinned       = nullptr;
            const std::size_t count = records.size() / kExpertRecordBytes;
            const auto chunk_begin  = resident_bytes;
            for (std::size_t i = 0; i < count;) {
                const auto index = first + i;
                if (plan.tail[index]) {
                    const auto dst = tail.slot(tail_rank++);
                    std::memcpy(dst.host, records.data() + i * kExpertRecordBytes,
                                kExpertRecordBytes);
                    addresses[index] = dst.device;
                    ++i;
                    continue;
                }
                if (pinned == nullptr) { pinned = staging_slot->borrow(); }
                if (!used.empty()) {
                    // Packed: only the bytes the kernels read, one record after the other.
                    addresses[index] = reinterpret_cast<std::uint64_t>(slots + resident_bytes);
                    std::memcpy(pinned + (resident_bytes - chunk_begin),
                                records.data() + i * kExpertRecordBytes, used[index]);
                    resident_bytes += used[index];
                    ++i;
                    continue;
                }
                const auto start      = i;
                const auto run_offset = resident_bytes;
                do {
                    addresses[first + i] = reinterpret_cast<std::uint64_t>(slots + resident_bytes);
                    resident_bytes += kExpertRecordBytes;
                    ++i;
                } while (i < count && !plan.tail[first + i]);
                std::memcpy(pinned + (run_offset - chunk_begin),
                            records.data() + start * kExpertRecordBytes,
                            resident_bytes - run_offset);
            }
            // Gathering VRAM runs removes the holes for tail records. One DMA per chunk.
            if (pinned != nullptr) {
                work_pending = true;
                check_upload(hipMemcpyAsync(slots + chunk_begin, pinned,
                                            resident_bytes - chunk_begin, hipMemcpyHostToDevice,
                                            stream),
                             "upload records");
                staging_slot->release_after(stream);
                next_staging = (next_staging + 1) % staging.size();
            }
            const auto delivered = (first + count) * kExpertRecordBytes;
            if (delivered < kExpertBankBytes) { notify_progress(progress, delivered); }
        });
        if (resident_bytes != plan.resident_bytes || tail_rank != plan.tail.count()) {
            throw artifact::ArtifactError("routed-expert pass did not cover the placement");
        }
        work_pending = true;
        check_upload(
            hipMemcpyAsync(table_.p, addresses.data(), kTableBytes, hipMemcpyHostToDevice, stream),
            "upload address table");
        check_upload(hipStreamSynchronize(stream), "complete record and table uploads");
    } catch (...) {
        // Includes failures enqueueing an event or throwing from load progress with DMA pending.
        if (work_pending) { drain_or_abort(stream); }
        throw;
    }
    resident_ = std::move(resident);
    tail_     = std::move(tail);
    return plan;
}

} // namespace ninfer::targets::qwen4
