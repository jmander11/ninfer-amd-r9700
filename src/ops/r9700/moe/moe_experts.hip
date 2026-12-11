#include "ninfer/ops/moe_experts.h"

#include "core/device.h"
#include "ninfer/ops/linear.h"
#include "ops/common/math.h"
#include "ops/r9700/linear/a16_projection.h"
#include "ops/r9700/moe/moe_views.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace ninfer::ops {
namespace {

constexpr int kExperts       = kQwen4Moe.experts;
constexpr int kTop           = kQwen4Moe.top_k;
constexpr int kHidden        = kQwen4Moe.hidden;
constexpr int kIntermediate  = kQwen4Moe.intermediate;
constexpr int kWave          = 32;
constexpr int kTileTokens    = 16;
constexpr int kWaves         = 4;
constexpr int kBlock         = 256;
constexpr int kBucket        = 4 * kBlock;
constexpr int kDecodeMax     = 4;
constexpr int kFp32Max       = 48;
constexpr std::size_t kAlign = 256;
static_assert(kExperts == kBlock && kBlock % kWave == 0);

struct Job {
    int first;
    int size;
    int expert;
};

struct Schedule {
    int first[kExperts];
    int jobs;
};

struct Group {
    int* hist;
    Schedule* schedule;
    Job* jobs;
    int* assignments;
};

struct Routed {
    const int* ids;
    const float* weights;
    const std::uint64_t* table;
    const float* scales;
    const std::uint16_t* x;
    std::uint16_t* gated;
    void* contributions;
};

struct ScratchLayout {
    int buckets;
    int max_jobs;
    std::size_t hist;
    std::size_t schedule;
    std::size_t jobs;
    std::size_t assignments;
    std::size_t phase;
    std::size_t bytes;
};

ScratchLayout scratch_layout(int tokens) {
    const int routes   = tokens * kTop;
    const bool grouped = tokens > kDecodeMax;
    const int buckets  = grouped ? div_up(routes, kBucket) : 0;
    // Sum ceil(count_e/16) <= floor(routes/16) + E; each nonempty job uses at
    // least one assignment. The grid is fixed even when route contents change.
    const int jobs      = grouped ? std::min(routes, routes / kTileTokens + kExperts) : 0;
    const auto t        = static_cast<std::size_t>(tokens);
    const auto gated    = static_cast<std::size_t>(routes) * kIntermediate * sizeof(std::uint16_t);
    const auto hist     = gated;
    const auto schedule = hist + static_cast<std::size_t>(buckets) * kExperts * sizeof(int);
    const auto job_offset = align_up<kAlign>(schedule + sizeof(Schedule));
    const auto assignments =
        align_up<kAlign>(job_offset + static_cast<std::size_t>(jobs) * sizeof(Job));
    const auto routed_end =
        grouped ? assignments + static_cast<std::size_t>(routes) * sizeof(int) : gated;
    // After routed down finishes, its gated/plan memory is reused. The FP32 shared gate
    // and up live at the shared down's eventual address, not alongside it.
    const auto shared_end = t * (kHidden * sizeof(float) + kIntermediate * sizeof(std::uint16_t));
    static_assert(2 * kIntermediate <= kHidden);
    const auto phase              = align_up<kAlign>(std::max(routed_end, shared_end));
    const auto contribution_bytes = static_cast<std::size_t>(routes) * kHidden *
                                    (tokens <= kFp32Max ? sizeof(float) : sizeof(std::uint16_t));
    return {buckets,    jobs,        hist,  schedule,
            job_offset, assignments, phase, phase + contribution_bytes};
}

__device__ __forceinline__ int expert_id(int id) { return max(0, min(kExperts - 1, id)); }

__global__ void histogram(const int* ids, int count, int* hist) {
    __shared__ int local[kExperts];
    const int tid   = static_cast<int>(threadIdx.x);
    const int first = static_cast<int>(blockIdx.x) * kBucket;
    local[tid]      = 0;
    __syncthreads();
    for (int j = first + tid; j < min(first + kBucket, count); j += kBlock)
        atomicAdd(&local[expert_id(ids[j])], 1);
    __syncthreads();
    hist[blockIdx.x * kExperts + threadIdx.x] = local[tid];
}

// Allocate compact expert-major assignment lists and a separate compact array of up to
// 16-token jobs. The histogram becomes per-bucket cursors before scattering.
__global__ void plan(Group g, int buckets) {
    const int expert = static_cast<int>(threadIdx.x);
    const int lane   = expert % kWave;
    const int wave   = expert / kWave;
    __shared__ int2 wave_totals[kBlock / kWave];
    int count = 0;
    for (int b = 0; b < buckets; ++b) {
        int& cell   = g.hist[b * kExperts + expert];
        const int n = cell;
        cell        = count;
        count += n;
    }
    const int jobs = div_up(count, kTileTokens);
    int c          = count;
    int j          = jobs;
#pragma unroll
    for (int delta = 1; delta < kWave; delta *= 2) {
        const int dc = __shfl_up(c, delta, kWave);
        const int dj = __shfl_up(j, delta, kWave);
        if (lane >= delta) {
            c += dc;
            j += dj;
        }
    }
    if (lane == kWave - 1) wave_totals[wave] = make_int2(c, j);
    __syncthreads();
    for (int w = 0; w < wave; ++w) {
        const auto extra = wave_totals[w];
        c += extra.x;
        j += extra.y;
    }
    const int first           = c - count;
    g.schedule->first[expert] = first;
    if (expert == kExperts - 1) g.schedule->jobs = j;
    for (int i = 0; i < jobs; ++i) {
        const int offset     = i * kTileTokens;
        g.jobs[j - jobs + i] = {first + offset, min(kTileTokens, count - offset), expert};
    }
}

__global__ void scatter(const int* ids, int count, Group g) {
    __shared__ int cursor[kExperts];
    const int tid   = static_cast<int>(threadIdx.x);
    const int first = static_cast<int>(blockIdx.x) * kBucket;
    cursor[tid]     = g.schedule->first[tid] + g.hist[blockIdx.x * kExperts + threadIdx.x];
    __syncthreads();
    // Integer reservation order is immaterial: each position retains the original
    // assignment, which is also the down destination, and thus the merge slot.
    for (int j = first + tid; j < min(first + kBucket, count); j += kBlock)
        g.assignments[atomicAdd(&cursor[expert_id(ids[j])], 1)] = j;
}

using U32x2        = unsigned __attribute__((ext_vector_type(2)));
using U32x4        = unsigned __attribute__((ext_vector_type(4)));
using Bf16Fragment = short __attribute__((ext_vector_type(8)));
using F32Fragment  = float __attribute__((ext_vector_type(8)));
using Record       = const std::uint8_t __attribute__((address_space(1)))*;

__device__ __forceinline__ Record record(const Routed& p, int expert) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr): the resident table stores addresses as bits.
    return reinterpret_cast<Record>(p.table[expert]);
}

template <typename T>
__device__ __forceinline__ T record_load(Record p) {
    return *reinterpret_cast<const T __attribute__((address_space(1)))*>(p);
}

__device__ __forceinline__ float widen(std::uint16_t bits) {
    return __builtin_bit_cast(float, static_cast<unsigned>(bits) << 16U);
}

__device__ __forceinline__ std::uint16_t narrow(float x) {
    return __builtin_bit_cast(std::uint16_t, hip_bfloat16(x));
}

__device__ __forceinline__ float gated_value(float gate, float up) {
    return (gate / (1.0F + expf(-gate))) * up;
}

// Exact E2M1*E4M3FN magnitude products, split into BF16 byte planes for v_perm.
// Stage only the 2 KiB operator constant in LDS, never an expanded weight record.
struct alignas(16) ScaleLut {
    unsigned lo0, lo1, hi0, hi1;
};

struct ScaledLevels {
    ScaleLut value[128];
};

consteval ScaledLevels make_scaled_levels() noexcept {
    ScaledLevels table{};
    constexpr float levels[] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    for (unsigned c = 0; c < 127; ++c) {
        const unsigned e  = c / 8;
        const unsigned m  = c % 8;
        const float scale = e == 0 ? static_cast<float>(m) * 0x1p-9F
                                   : static_cast<float>(8 + m) * 0x1p-10F * (1U << e);
        unsigned bytes[4]{};
        for (unsigned j = 0; j < 8; ++j) {
            const unsigned bf16  = std::bit_cast<unsigned>(scale * levels[j]) >> 16U;
            const unsigned shift = 8 * (j % 4);
            bytes[j / 4] |= (bf16 & 255U) << shift;
            bytes[2 + j / 4] |= (bf16 >> 8U) << shift;
        }
        table.value[c] = {bytes[0], bytes[1], bytes[2], bytes[3]};
    }
    table.value[127] = {0xc0c0c0c0U, 0xc0c0c0c0U, 0x7f7f7f7fU, 0x7f7f7f7fU};
    return table;
}

static_assert(kWaves * kWave == 128);
__device__ const ScaledLevels kScaledLevels = make_scaled_levels();

// One aligned dword holds eight K nibbles. Packing their low/high nibbles
// separately yields K order 0,2,4,6,1,3,5,7; apply it on the activation side too.
__device__ __forceinline__ Bf16Fragment decode(unsigned word, unsigned scale, const ScaleLut* lut) {
    const ScaleLut t    = lut[scale & 127U];
    const unsigned even = word & 0x07070707U;
    const unsigned odd  = (word >> 4) & 0x07070707U;
    const unsigned sign = (scale & 128U) != 0U ? 0x80808080U : 0U;
    const unsigned el   = __builtin_amdgcn_perm(t.lo1, t.lo0, even);
    const unsigned ol   = __builtin_amdgcn_perm(t.lo1, t.lo0, odd);
    const unsigned eh =
        __builtin_amdgcn_perm(t.hi1, t.hi0, even) ^ ((word << 4) & 0x80808080U) ^ sign;
    const unsigned oh = __builtin_amdgcn_perm(t.hi1, t.hi0, odd) ^ (word & 0x80808080U) ^ sign;
    const U32x4 out{
        __builtin_amdgcn_perm(eh, el, 0x05010400U), __builtin_amdgcn_perm(eh, el, 0x07030602U),
        __builtin_amdgcn_perm(oh, ol, 0x05010400U), __builtin_amdgcn_perm(oh, ol, 0x07030602U)};
    return __builtin_bit_cast(Bf16Fragment, out);
}

__device__ __forceinline__ Bf16Fragment load_activation(const std::uint16_t* x, int k) {
    const auto v = *reinterpret_cast<const Bf16Fragment*>(x + k);
    return {v[0], v[2], v[4], v[6], v[1], v[3], v[5], v[7]};
}

template <bool GateUp>
inline constexpr int kTiles = GateUp ? kQwen4Moe.gate_up_tiles() : kQwen4Moe.down_tiles();

template <bool GateUp>
inline constexpr int kColumns = GateUp ? kHidden : kIntermediate;

template <bool GateUp>
__device__ __forceinline__ Record tile_address(const Routed& p, int expert, int tile) {
    constexpr int start = GateUp ? 0 : kQwen4Moe.gate_up_chunks();
    return record(p, expert) +
           (start + tile * (kColumns<GateUp> / kMoeChunkK)) * kMoeNvfp4ChunkBytes;
}

template <bool Fp32>
__device__ __forceinline__ void put(void* base, int index, float value) {
    if constexpr (Fp32)
        static_cast<float*>(base)[index] = value;
    else
        static_cast<std::uint16_t*>(base)[index] = narrow(value);
}

template <bool Fp32>
__device__ __forceinline__ float get(const void* base, int index) {
    if constexpr (Fp32)
        return static_cast<const float*>(base)[index];
    else
        return widen(static_cast<const std::uint16_t*>(base)[index]);
}

// Decode GEMV: a wave owns one tile and assignment. The lane owns the same 4 rows
// x 32 K as its storage slot, so all the code and scale reads are coalesced. The
// four adjacent lanes reduce the four K quarters within a row.
template <bool GateUp>
__global__ void decode_experts(Routed p) {
    __shared__ ScaleLut lut[128];
    lut[threadIdx.x] = kScaledLevels.value[threadIdx.x];
    __syncthreads();
    const int a    = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int tile = static_cast<int>(blockIdx.x) * kWaves + static_cast<int>(threadIdx.x) / kWave;
    const int expert = expert_id(p.ids[a]);
    const auto* x    = GateUp ? p.x + (a / kTop) * kHidden : p.gated + a * kIntermediate;
    auto chunk       = tile_address<GateUp>(p, expert, tile);
    const int k0     = (lane % 4) * 32;
    float partial[4]{};
    for (int k = 0; k < kColumns<GateUp>; k += kMoeChunkK, chunk += kMoeNvfp4ChunkBytes) {
        const auto scales = record_load<U32x2>(chunk + 8 * lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto activation = load_activation(x, k + k0 + 8 * j);
            const auto words      = record_load<U32x4>(chunk + 256 + 16 * (32 * j + lane));
            const unsigned shift  = static_cast<unsigned>(8 * (j / 2));
            const unsigned raw[4] = {words.x, words.y, words.z, words.w};
            const unsigned s[4]   = {scales.x >> shift, scales.x >> (shift + 16), scales.y >> shift,
                                     scales.y >> (shift + 16)};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const auto w = decode(raw[r], s[r], lut);
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    partial[r] = fmaf(widen(static_cast<std::uint16_t>(w[i])),
                                      widen(static_cast<std::uint16_t>(activation[i])), partial[r]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        partial[r] += __shfl_xor(partial[r], 2, kWave);
        partial[r] += __shfl_xor(partial[r], 1, kWave);
    }
    const int row = lane / 4;
    if (lane % 4 != 0) return;
    if constexpr (GateUp) {
        const float gs = p.scales[3 * expert];
        const float us = p.scales[3 * expert + 1];
        auto* y        = p.gated + a * kIntermediate + 16 * tile + row;
        y[0]           = narrow(gated_value(partial[0] * gs, partial[2] * us));
        y[8]           = narrow(gated_value(partial[1] * gs, partial[3] * us));
    } else {
        const float ds     = p.scales[3 * expert + 2];
        const float weight = p.weights[a];
#pragma unroll
        for (int r = 0; r < 4; ++r)
            put<true>(p.contributions, a * kHidden + 32 * tile + row + 8 * r,
                      partial[r] * ds * weight);
    }
}

// Grouped GEMM: one wave holds 16 assignment rows x 32 output rows (two WMMA
// accumulators). Each 16-K step takes a different scale group. Lane 16*h+n owns
// the input row n and weight row n at K offsets 8*h..8*h+7. The output lane
// owns channel n for assignments 8*h..8*h+7. No inter-wave dependencies.
template <bool GateUp, bool Fp32>
__global__ void grouped_experts(Routed p, Group g) {
    const int j = static_cast<int>(blockIdx.y);
    if (j >= g.schedule->jobs) return;
    __shared__ ScaleLut lut[128];
    lut[threadIdx.x] = kScaledLevels.value[threadIdx.x];
    __syncthreads();
    const Job job  = g.jobs[j];
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int n    = lane % 16;
    const int half = lane / 16;
    const int tile = static_cast<int>(blockIdx.x) * kWaves + static_cast<int>(threadIdx.x) / kWave;
    const int* assignments = g.assignments + job.first;
    // Use the first initialized row for a masked WMMA row, but do not store it.
    const int a        = assignments[n < job.size ? n : 0];
    const auto* x      = GateUp ? p.x + (a / kTop) * kHidden : p.gated + a * kIntermediate;
    auto chunk         = tile_address<GateUp>(p, job.expert, tile);
    const int row_unit = n / 8;
    F32Fragment v0{};
    F32Fragment v1{};
    for (int k = 0; k < kColumns<GateUp>; k += kMoeChunkK, chunk += kMoeNvfp4ChunkBytes) {
#pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            const int l  = 4 * (n % 8) + c;
            const auto s = record_load<U32x2>(chunk + 8 * l);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int run     = 2 * u + half;
                const int shift   = 16 * row_unit + 8 * u;
                const auto* codes = chunk + 256 + 16 * (32 * run + l) + 4 * row_unit;
                const auto w0     = decode(record_load<unsigned>(codes), s.x >> shift, lut);
                const auto w1     = decode(record_load<unsigned>(codes + 8), s.y >> shift, lut);
                const auto input  = load_activation(x, k + 32 * c + 8 * run);
                v0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(input, w0, v0);
                v1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(input, w1, v1);
            }
        }
    }
    const float s0 = p.scales[3 * job.expert + (GateUp ? 0 : 2)];
    const float s1 = GateUp ? p.scales[3 * job.expert + 1] : s0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = 8 * half + i;
        if (t < job.size) {
            const int slot = assignments[t];
            if constexpr (GateUp) {
                p.gated[slot * kIntermediate + 16 * tile + n] =
                    narrow(gated_value(v0[i] * s0, v1[i] * s1));
            } else {
                const float weight = p.weights[slot];
                const int index    = slot * kHidden + 32 * tile + n;
                put<Fp32>(p.contributions, index, v0[i] * s0 * weight);
                put<Fp32>(p.contributions, index + 16, v1[i] * s1 * weight);
            }
        }
    }
}

__global__ void shared_gated(const float* g, const float* u, std::uint16_t* out, int size) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < size) out[i] = narrow(gated_value(g[i], u[i]));
}

template <bool Fp32>
__global__ void merge(const void* contributions, const float* shared_down,
                      const float* shared_scale, std::uint16_t* y) {
    // Like the routed slots, the shared product is rounded before the slot-order sum.
#pragma clang fp contract(off)
    const int token = static_cast<int>(blockIdx.y);
    const int row   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int first = token * kTop * kHidden + row;
    float sum       = 0.0F;
#pragma unroll
    for (int s = 0; s < kTop; ++s) sum += get<Fp32>(contributions, first + s * kHidden);
    const int i  = token * kHidden + row;
    float shared = shared_down[i] * shared_scale[token];
    if constexpr (!Fp32) shared = widen(narrow(shared));
    y[i] = narrow(sum + shared);
}

void launch_routed(Routed p, Group g, const ScratchLayout& layout, int tokens, hipStream_t stream) {
    const int routes = tokens * kTop;
    const dim3 block(kWaves * kWave);
    if (tokens <= kDecodeMax) {
        hipLaunchKernelGGL((decode_experts<true>), dim3(kTiles<true> / kWaves, routes), block, 0,
                           stream, p);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL((decode_experts<false>), dim3(kTiles<false> / kWaves, routes), block, 0,
                           stream, p);
    } else {
        hipLaunchKernelGGL(histogram, dim3(layout.buckets), dim3(kBlock), 0, stream, p.ids, routes,
                           g.hist);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(plan, dim3(1), dim3(kBlock), 0, stream, g, layout.buckets);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(scatter, dim3(layout.buckets), dim3(kBlock), 0, stream, p.ids, routes,
                           g);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL((grouped_experts<true, true>),
                           dim3(kTiles<true> / kWaves, layout.max_jobs), block, 0, stream, p, g);
        HIP_CHECK(hipGetLastError());
        const dim3 grid(kTiles<false> / kWaves, layout.max_jobs);
        if (tokens <= kFp32Max) {
            hipLaunchKernelGGL((grouped_experts<false, true>), grid, block, 0, stream, p, g);
        } else {
            hipLaunchKernelGGL((grouped_experts<false, false>), grid, block, 0, stream, p, g);
        }
    }
    HIP_CHECK(hipGetLastError());
}

void require_profile(int tokens, MoeActivationProfile profile) {
    if (tokens < 1 || tokens > kMoeMaxTokens || profile != MoeActivationProfile::A16)
        throw std::invalid_argument("moe_experts: requires A16 and 1 <= T <= 16384");
}

} // namespace

std::size_t moe_experts_workspace_capacity_bytes(const MoeGeometry& geometry,
                                                 std::int32_t min_tokens, std::int32_t max_tokens,
                                                 MoeActivationProfile profile) {
    require_profile(max_tokens, profile);
    if (geometry != kQwen4Moe || min_tokens < 1 || min_tokens > max_tokens)
        throw std::invalid_argument("moe_experts: invalid geometry or workspace interval");
    // Scratch is monotone within each regime, but contribution storage narrows after T=48.
    const auto exact = scratch_layout(max_tokens).bytes;
    return min_tokens <= kFp32Max && max_tokens > kFp32Max
               ? std::max(scratch_layout(kFp32Max).bytes, exact)
               : exact;
}

void moe_experts(const Tensor& x, const Tensor& expert_ids, const Tensor& route_weights,
                 const Tensor& shared_scale, const MoeExpertBank& bank,
                 MoeActivationProfile profile, Tensor& y, WorkspaceArena& workspace,
                 hipStream_t stream) {
    constexpr const char* shape_error = "moe_experts: invalid shape, dtype or alignment";
    constexpr const char* alias_error = "moe_experts: overlapping output, workspace or input";
    const int tokens                  = x.ne[1];
    require_profile(tokens, profile);
    const auto payload_range = [&](const Weight& w) {
        return detail::moe_range(w.payload, w.payload_bytes, shape_error);
    };
    const std::array inputs{
        detail::moe_tensor(x, DType::BF16, kHidden, tokens, shape_error),
        detail::moe_tensor(expert_ids, DType::I32, kTop, tokens, shape_error),
        detail::moe_tensor(route_weights, DType::FP32, kTop, tokens, shape_error),
        detail::moe_tensor(shared_scale, DType::FP32, tokens, 1, shape_error),
        detail::moe_tensor(bank.expert_table, DType::I64, kExperts, 1, shape_error),
        detail::moe_tensor(bank.matrix_scales, DType::FP32, 3, kExperts, shape_error),
        payload_range(bank.shared_gate),
        payload_range(bank.shared_up),
        payload_range(bank.shared_down)};
    const auto output  = detail::moe_tensor(y, DType::BF16, kHidden, tokens, shape_error);
    const auto layout  = scratch_layout(tokens);
    auto scope         = workspace.scope();
    const auto storage = workspace.alloc_bytes(layout.bytes, kAlign);
    const auto scratch = detail::moe_range(storage.data, storage.bytes, shape_error);
    detail::moe_disjoint(output, scratch, alias_error);
    for (auto input : inputs) {
        detail::moe_disjoint(output, input, alias_error);
        detail::moe_disjoint(scratch, input, alias_error);
    }
    auto* base = static_cast<std::byte*>(storage.data);
    const Routed routed{static_cast<const int*>(expert_ids.data),
                        static_cast<const float*>(route_weights.data),
                        static_cast<const std::uint64_t*>(bank.expert_table.data),
                        static_cast<const float*>(bank.matrix_scales.data),
                        static_cast<const std::uint16_t*>(x.data),
                        reinterpret_cast<std::uint16_t*>(base),
                        base + layout.phase};
    Group group{};
    if (tokens > kDecodeMax)
        group = {reinterpret_cast<int*>(base + layout.hist),
                 reinterpret_cast<Schedule*>(base + layout.schedule),
                 reinterpret_cast<Job*>(base + layout.jobs),
                 reinterpret_cast<int*>(base + layout.assignments)};
    const int entries = kIntermediate * tokens;
    Tensor gate(base, DType::FP32, {kIntermediate, tokens});
    Tensor up(base + static_cast<std::size_t>(entries) * sizeof(float), DType::FP32,
              {kIntermediate, tokens});
    Tensor gated(base + static_cast<std::size_t>(kHidden) * tokens * sizeof(float), DType::BF16,
                 {kIntermediate, tokens});
    Tensor down(base, DType::FP32, {kHidden, tokens});
    // No descriptor or alias rejection may leave queued writes into the released arena.
    r9700::linear::validate_fp8_a16_projection(x, bank.shared_gate, std::span{&gate, 1U});
    r9700::linear::validate_fp8_a16_projection(x, bank.shared_up, std::span{&up, 1U});
    r9700::linear::validate_fp8_a16_projection(gated, bank.shared_down, std::span{&down, 1U});

    launch_routed(routed, group, layout, tokens, stream);
    linear(x, bank.shared_gate, gate, stream);
    linear(x, bank.shared_up, up, stream);
    hipLaunchKernelGGL(shared_gated, dim3(div_up(entries, kBlock)), dim3(kBlock), 0, stream,
                       static_cast<const float*>(gate.data), static_cast<const float*>(up.data),
                       static_cast<std::uint16_t*>(gated.data), entries);
    HIP_CHECK(hipGetLastError());
    linear(gated, bank.shared_down, down, stream);

    const dim3 grid(kHidden / kBlock, tokens);
    if (tokens <= kFp32Max) {
        hipLaunchKernelGGL((merge<true>), grid, dim3(kBlock), 0, stream, routed.contributions,
                           static_cast<const float*>(down.data),
                           static_cast<const float*>(shared_scale.data),
                           static_cast<std::uint16_t*>(y.data));
    } else {
        hipLaunchKernelGGL((merge<false>), grid, dim3(kBlock), 0, stream, routed.contributions,
                           static_cast<const float*>(down.data),
                           static_cast<const float*>(shared_scale.data),
                           static_cast<std::uint16_t*>(y.data));
    }
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops
