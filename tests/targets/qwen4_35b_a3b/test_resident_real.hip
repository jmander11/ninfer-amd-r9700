#include "core/decode_graph.h"
#include "ninfer/ops/moe_experts.h"
#include "targets/qwen4/impl/runtime/resident_experts.h"
#include "targets/qwen4_35b_a3b/impl/expert_placement_prior.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>

namespace q    = ninfer::targets::qwen4;
namespace leaf = ninfer::targets::qwen4_35b_a3b;
namespace ops  = ninfer::ops;
using namespace ninfer;

namespace {

constexpr std::size_t kForcedTail    = q::kMappedExpertRecordsPerChunk + 16;
constexpr std::size_t kReadbackBatch = 32;
constexpr std::size_t kReserve       = 512U << 20;
constexpr double kGiB                = 1ULL << 30;
constexpr int kThreads               = 256;
constexpr auto kRecordVectors        = q::kExpertRecordBytes / sizeof(uint4);
static_assert(kRecordVectors % kThreads == 0);

void expect(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

// Read through the actual device address, even if HIP can access that address from the CPU.
__global__ void read_records(const std::uint64_t* addresses, std::size_t first, uint4* output) {
    const auto* record = reinterpret_cast<const uint4*>(addresses[first + blockIdx.y]);
    const auto i       = blockIdx.x * blockDim.x + threadIdx.x;
    output[blockIdx.y * kRecordVectors + i] = record[i];
}

struct Memory {
    std::size_t vram_free;
    std::size_t gtt_free;
};

Memory memory(const DeviceContext& device) {
    return {device.available_vram(), available_pinned_host_memory()};
}

void report_memory(const char* mode, Memory before, Memory after) {
    std::cout << mode << " VRAM_delta_bytes="
              << static_cast<std::int64_t>(before.vram_free) -
                     static_cast<std::int64_t>(after.vram_free)
              << " GTT_delta_bytes="
              << static_cast<std::int64_t>(before.gtt_free) -
                     static_cast<std::int64_t>(after.gtt_free)
              << " VRAM_free_bytes=" << after.vram_free << " GTT_free_bytes=" << after.gtt_free
              << '\n';
}

void check_release(const char* mode, const DeviceContext& device, Memory baseline) {
    // amdgpu can defer freeing physical allocations. Allow for persistent HIP runtime overhead,
    // but distinguish it from the routed slab and the multi-chunk mapped tail.
    constexpr std::size_t slack = 64U << 20;
    const auto deadline         = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto current                = memory(device);
    while (current.vram_free + slack < baseline.vram_free ||
           current.gtt_free + slack < baseline.gtt_free) {
        if (std::chrono::steady_clock::now() >= deadline) { break; }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        current = memory(device);
    }
    report_memory(mode, baseline, current);
    expect(current.vram_free + slack >= baseline.vram_free &&
               current.gtt_free + slack >= baseline.gtt_free,
           "amdgpu did not release the expert allocation budget");
}

struct Route {
    int layer = 0;
    std::array<std::int32_t, q::kMoe.top_k> experts{};
};

Route choose_route(const q::ResidentExpertPlan& plan) {
    Route route;
    for (; route.layer < q::kLayers; ++route.layer) {
        const auto first = static_cast<std::size_t>(route.layer) * q::kMoeExperts;
        std::size_t cold = 0;
        for (int e = 0; e < q::kMoeExperts; ++e) { cold += plan.tail[first + e] ? 1 : 0; }
        if (cold >= route.experts.size() / 2 && q::kMoeExperts - cold >= route.experts.size() / 2) {
            break;
        }
    }
    expect(route.layer < q::kLayers, "test placement needs a mixed route");
    const auto first     = static_cast<std::size_t>(route.layer) * q::kMoeExperts;
    std::size_t selected = 0;
    for (int expert = 0; expert < q::kMoeExperts && selected < route.experts.size() / 2; ++expert) {
        if (plan.tail[first + static_cast<std::size_t>(expert)]) {
            route.experts[selected++] = expert;
        }
    }
    for (int expert = 0; expert < q::kMoeExperts && selected < route.experts.size(); ++expert) {
        if (!plan.tail[first + static_cast<std::size_t>(expert)]) {
            route.experts[selected++] = expert;
        }
    }
    expect(selected == route.experts.size(), "test needs a mixed route");
    return route;
}

void check_bytes(const q::ResidentExperts& placement, const q::ResidentExpertPlan& plan,
                 const artifact::Reader& oracle, const leaf::LoadedModel& model,
                 const DeviceContext& device) {
    const auto records = oracle.payload("text/routed_experts/records").data;
    const auto scales  = oracle.payload("text/routed_experts/matrix_scales").data;
    const auto table   = placement.layer_table(0);
    std::unordered_set<void*> mapped_chunks;
    std::size_t tail_records = 0;
    std::uint64_t next_vram  = 0;
    for (int layer = 0; layer < q::kLayers; ++layer) {
        const auto first = static_cast<std::size_t>(layer) * q::kMoeExperts;
        std::array<std::uint64_t, q::kMoeExperts> addresses;
        HIP_CHECK(hipMemcpy(addresses.data(), placement.layer_table(layer).data, sizeof(addresses),
                            hipMemcpyDeviceToHost));
        std::array<float, q::kMoeExperts * 3> scales_read;
        const auto bank = model.view().layers[static_cast<std::size_t>(layer)].experts;
        HIP_CHECK(hipMemcpy(scales_read.data(), bank.matrix_scales.data, sizeof(scales_read),
                            hipMemcpyDeviceToHost));
        const auto expected = scales.subspan(static_cast<std::size_t>(layer) * sizeof(scales_read),
                                             sizeof(scales_read));
        expect(std::ranges::equal(std::as_bytes(std::span{scales_read}), expected),
               "matrix multiplier table differs from the file");
        for (std::size_t e = 0; e < addresses.size(); ++e) {
            const auto address = addresses[e];
            expect(address != 0 && address % ops::kMoeRecordAlignment == 0,
                   "invalid device expert address");
            auto* ptr = reinterpret_cast<void*>(address);
            hipPointerAttribute_t attr{};
            HIP_CHECK(hipPointerGetAttributes(&attr, ptr));
            const bool host = attr.type == hipMemoryTypeHost;
            expect(!attr.isManaged && attr.device == device.device && attr.devicePointer == ptr &&
                       (host || attr.type == hipMemoryTypeDevice),
                   "expert address lacks VRAM or mapped-host backing");
            expect(host == plan.tail[first + e],
                   "actual expert backing differs from cold-tail plan");
            if (host) {
                ++tail_records;
                void* base        = nullptr;
                std::size_t bytes = 0;
                HIP_CHECK(hipMemGetAddressRange(&base, &bytes, ptr));
                const auto offset = address - reinterpret_cast<std::uint64_t>(base);
                expect(offset <= bytes && q::kExpertRecordBytes <= bytes - offset,
                       "mapped record crosses its allocation boundary");
                if (mapped_chunks.insert(base).second) {
                    unsigned flags = 0;
                    HIP_CHECK(hipHostGetFlags(&flags, base));
                    constexpr unsigned required = hipHostMallocMapped | hipHostMallocCoherent;
                    expect((flags & required) == required, "host tail is not mapped and coherent");
                }
            } else {
                expect(next_vram == 0 || address == next_vram, "VRAM slots are not packed");
                next_vram = address + q::kExpertRecordBytes;
            }
        }
    }
    expect(tail_records == plan.tail.count(), "unexpected number of mapped-host records");
    const auto expected_chunks =
        (tail_records + q::kMappedExpertRecordsPerChunk - 1) / q::kMappedExpertRecordsPerChunk;
    expect(mapped_chunks.size() == expected_chunks && (tail_records == 0 || expected_chunks > 1),
           "forced tail must span multiple actual mapped allocations");

    DeviceBuffer output(kReadbackBatch * q::kExpertRecordBytes);
    PinnedHostBuffer readback(output.bytes);
    const auto* actual = static_cast<const std::byte*>(readback.data());
    for (std::size_t first = 0; first < q::kExpertRecordCount; first += kReadbackBatch) {
        const auto count = std::min(kReadbackBatch, q::kExpertRecordCount - first);
        const auto bytes = count * q::kExpertRecordBytes;
        const dim3 grid(kRecordVectors / kThreads, static_cast<unsigned>(count));
        read_records<<<grid, kThreads, 0, device.stream>>>(
            static_cast<const std::uint64_t*>(table.data), first, static_cast<uint4*>(output.p));
        HIP_CHECK(hipGetLastError());
        output.copy_to_host_async(readback.data(), bytes, device.stream);
        device.synchronize();
        const auto expected = records.subspan(first * q::kExpertRecordBytes, bytes);
        if (std::memcmp(actual, expected.data(), bytes) != 0) {
            std::size_t i = 0;
            for (; i < bytes; i += q::kExpertRecordBytes) {
                if (std::memcmp(actual + i, expected.data() + i, q::kExpertRecordBytes) != 0) {
                    break;
                }
            }
            throw std::runtime_error("device record " +
                                     std::to_string(first + i / q::kExpertRecordBytes) +
                                     " differs from file bytes");
        }
    }
    std::cout << "verified " << q::kExpertRecordCount - tail_records << " VRAM records, "
              << tail_records << " host records in " << mapped_chunks.size()
              << " coherent mapped chunks, and every matrix multiplier\n";
}

using Output = std::array<std::uint16_t, q::kHidden>;

Output replay_mixed_route(const DeviceContext& device, DecodeGraphExecutable& graph,
                          const DeviceBuffer& output) {
    graph.launch(device.stream);
    device.synchronize();
    Output result;
    output.copy_to_host(result.data(), sizeof(result));
    expect(std::ranges::any_of(result, [](auto word) { return (word & 0x7fffU) != 0; }) &&
               std::ranges::all_of(result, [](auto word) { return (word & 0x7f80U) != 0x7f80U; }),
           "MoE output was zero or non-finite");
    return result;
}

constexpr q::ResidentExpertOptions kAllResident{.reserved_vram_bytes = kReserve};
constexpr q::ResidentExpertOptions kMixed{
    .reserved_vram_bytes  = kReserve,
    .policy               = q::ExpertTailPolicy::AllowMappedTail,
    .diagnostic_cap_bytes = q::kExpertBankBytes - kForcedTail * q::kExpertRecordBytes};

void interrupt_placement(q::ResidentExperts& placement, const q::ExpertRecordSource& source) {
    struct ProgressInterrupted {};

    const auto progress = artifact::LoadProgress{
        .callback = [&](std::string_view, std::uint64_t done, std::uint64_t) {
            if (done == 0) {
                try {
                    placement.place(source, kAllResident, leaf::kExpertRouteCounts);
                } catch (const std::logic_error&) { return; }
                throw std::runtime_error("progress callback could reenter placement");
            }
            // Fail with the first upload potentially in flight; the same owner must accept a retry.
            throw ProgressInterrupted{};
        }};
    try {
        placement.place(source, kAllResident, leaf::kExpertRouteCounts, &progress);
    } catch (const ProgressInterrupted&) { return; }
    throw std::runtime_error("progress callback could not interrupt an in-flight placement");
}

Output run_placement(DeviceContext& device, const leaf::LoadedModel& model,
                     const artifact::Reader& oracle, const Route& route, bool forced_tail) {
    const char* mode = forced_tail ? "multi-chunk-tail" : "all-resident";
    q::ResidentExperts placement(device);
    auto bank         = model.view().layers[static_cast<std::size_t>(route.layer)].experts;
    bank.expert_table = placement.layer_table(route.layer);
    Output x;
    for (std::size_t i = 0; i < x.size(); ++i) {
        // Small, nontrivial represented BF16 values of both signs.
        x[i] = static_cast<std::uint16_t>(0x3dd0U + (i * 53U % 128U) + (i % 2U) * 0x8000U);
    }
    std::array<float, q::kMoe.top_k> weights;
    weights.fill(0.125F);
    constexpr float shared = 0.5F;
    DeviceBuffer x_dev(sizeof(x)), y_dev(sizeof(x)), ids_dev(sizeof(route.experts)),
        weights_dev(sizeof(weights)), shared_dev(sizeof(shared));
    x_dev.copy_from_host(x.data(), sizeof(x));
    ids_dev.copy_from_host(route.experts.data(), sizeof(route.experts));
    weights_dev.copy_from_host(weights.data(), sizeof(weights));
    shared_dev.copy_from_host(&shared, sizeof(shared));
    const Tensor input(x_dev.p, DType::BF16, {q::kHidden, 1});
    const Tensor ids(ids_dev.p, DType::I32, {q::kMoe.top_k, 1});
    const Tensor route_weights(weights_dev.p, DType::FP32, {q::kMoe.top_k, 1});
    const Tensor shared_scale(shared_dev.p, DType::FP32, {1});
    Tensor output(y_dev.p, DType::BF16, {q::kHidden, 1});
    constexpr auto a16 = ops::MoeActivationProfile::A16;
    WorkspaceArena work(ops::moe_experts_workspace_capacity_bytes(q::kMoe, 1, a16));
    DecodeGraphDefinition definition;
    DecodeGraphExecutable graph;
    definition.capture(device.stream, [&] {
        ops::moe_experts(input, ids, route_weights, shared_scale, bank, a16, output, work,
                         device.stream);
    });
    graph.instantiate(definition);
    graph.upload(device.stream);
    device.synchronize();

    const q::ExpertRecordSource source(model.expert_records());
    if (!forced_tail) {
        const auto before_interruption = memory(device);
        interrupt_placement(placement, source);
        check_release("interrupted placement released", device, before_interruption);
    }
    const auto before   = memory(device);
    std::size_t last    = 0;
    const auto progress = artifact::LoadProgress{
        .callback = [&](std::string_view phase, std::uint64_t done, std::uint64_t total) {
            expect(phase == "experts" && total == q::kExpertBankBytes && done >= last &&
                       done <= total,
                   "bad expert load progress");
            last = done;
            if (forced_tail && done == total) {
                throw std::runtime_error("completion observer failed");
            }
        }};
    auto options = forced_tail ? kMixed : kAllResident;
    if (forced_tail) {
        // Make the requested cap an exact fit before allocations. On this route, any measured
        // mapping/slab overhead must be paid for by increasing the tail, not by losing reserve.
        expect(before.vram_free >= *options.diagnostic_cap_bytes + kReserve,
               "not enough VRAM to exercise the tight reservation");
        options.reserved_vram_bytes = before.vram_free - *options.diagnostic_cap_bytes;
    }
    const auto start = std::chrono::steady_clock::now();
    const auto plan  = placement.place(source, options, leaf::kExpertRouteCounts, &progress);
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    expect(last == q::kExpertBankBytes, "expert progress did not complete");
    expect(forced_tail ? plan.tail.count() >= kForcedTail : plan.tail.none(),
           "unexpected placement size");
    const auto after = memory(device);
    expect(after.vram_free >= options.reserved_vram_bytes, "placement consumed its reservation");
    std::cout << std::fixed << std::setprecision(3) << mode << " records=" << q::kExpertRecordCount
              << " resident_bytes=" << plan.resident_bytes << " tail_bytes=" << plan.tail_bytes
              << " seconds=" << elapsed.count()
              << " GiB/s=" << q::kExpertBankBytes / (elapsed.count() * kGiB) << '\n';
    report_memory(mode, before, after);
    check_bytes(placement, plan, oracle, model, device);

    // Separate integration check: replay a graph captured before any records were placed.
    if (forced_tail) {
        const auto first = static_cast<std::size_t>(route.layer) * q::kMoeExperts;
        const auto cold  = std::ranges::count_if(route.experts, [&](auto expert) {
            return plan.tail[first + static_cast<std::size_t>(expert)];
        });
        expect(cold > 0 && static_cast<std::size_t>(cold) < route.experts.size(),
               "graph route must actually span both backing types");
    }
    return replay_mixed_route(device, graph, y_dev);
}

} // namespace

int main() {
    try {
        const char* path = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
        if (path == nullptr || *path == '\0') {
            std::cerr << "set NINFER_QWEN4_35B_A3B_WEIGHTS to the converted base artifact\n";
            return 77;
        }
        DeviceContext device;
        const auto baseline = memory(device);
        const auto model    = [&] {
            const artifact::Reader reader(path);
            return std::make_unique<leaf::LoadedModel>(reader, device);
        }();
        const auto dense = memory(device);
        report_memory("dense", baseline, dense);
        const auto route = choose_route(
            q::plan_resident_experts(dense.vram_free, kMixed, leaf::kExpertRouteCounts));
        const artifact::Reader oracle(path);
        const auto full = run_placement(device, *model, oracle, route, false);
        check_release("all-resident released", device, dense);
        const auto tail = run_placement(device, *model, oracle, route, true);
        check_release("multi-chunk-tail released", device, dense);
        expect(full == tail, "MoE output differs between placements");
        std::cout << "exact file bytes and matrix scales; graph-captured layer " << route.layer
                  << " MoE output is bitwise equal (" << full.size() << " BF16 words)\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
