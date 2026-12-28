#include "ninfer/ops/moe_experts.h"

#include "core/device.h"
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
#include <cstdlib>
#include <type_traits>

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
constexpr int kDecodeMax     = 4;
constexpr int kVerifyMax     = 96;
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
    int max_jobs;
    std::size_t schedule;
    std::size_t jobs;
    std::size_t assignments;
    std::size_t phase;
    std::size_t shared_down;
    std::size_t bytes;
};

ScratchLayout scratch_layout(int tokens) {
    const int routes   = tokens * kTop;
    const bool grouped = tokens > kDecodeMax;
    // Sum ceil(count_e/16) <= floor(routes/16) + E; each nonempty job uses at
    // least one assignment. The grid is fixed even when route contents change.
    const int jobs = grouped ? std::min(routes, routes / kTileTokens + kExperts) : 0;
    const auto t   = static_cast<std::size_t>(tokens);
    const auto gated =
        (static_cast<std::size_t>(routes) + t) * kIntermediate * sizeof(std::uint16_t);
    const auto schedule   = gated;
    const auto job_offset = align_up<kAlign>(schedule + sizeof(Schedule));
    const auto assignments =
        align_up<kAlign>(job_offset + static_cast<std::size_t>(jobs) * sizeof(Job));
    const auto routed_end =
        grouped ? assignments + static_cast<std::size_t>(routes) * sizeof(int) : gated;
    const auto phase              = align_up<kAlign>(routed_end);
    const auto contribution_bytes = static_cast<std::size_t>(routes) * kHidden *
                                    (tokens <= kFp32Max ? sizeof(float) : sizeof(std::uint16_t));
    const auto end                = phase + contribution_bytes;
    return {jobs, schedule, job_offset, assignments, phase, end, end + t * kHidden * sizeof(float)};
}

__device__ __forceinline__ int expert_id(int id) { return max(0, min(kExperts - 1, id)); }

// Allocate compact expert-major assignments and fixed-width jobs.
__device__ __forceinline__ int make_jobs(Group g, int count, int tile_tokens) {
    const int expert = static_cast<int>(threadIdx.x);
    const int lane   = expert % kWave;
    const int wave   = expert / kWave;
    __shared__ int2 wave_totals[kBlock / kWave];
    const int jobs = div_up(count, tile_tokens);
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
    const int first = c - count;
    if (expert == kExperts - 1) g.schedule->jobs = j;
    for (int i = 0; i < jobs; ++i) {
        const int offset     = i * tile_tokens;
        g.jobs[j - jobs + i] = {first + offset, min(tile_tokens, count - offset), expert};
    }
    return first;
}

__global__ void plan(Group g, int buckets, int tile_tokens) {
    const int expert = static_cast<int>(threadIdx.x);
    int count        = 0;
    for (int b = 0; b < buckets; ++b) {
        int& cell   = g.hist[b * kExperts + expert];
        const int n = cell;
        cell        = count;
        count += n;
    }
    g.schedule->first[expert] = make_jobs(g, count, tile_tokens);
}

// Verify fits in one bucket. Reserve each route's offset while counting, then
// scatter directly from registers after the expert prefix scan.
__global__ void plan_verify(const int* ids, int routes, Group g) {
    constexpr int parts = div_up(kVerifyMax * kTop, kBlock);
    __shared__ int count[kExperts];
    __shared__ int first[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    int expert[parts];
    int offset[parts];
    count[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int a = part * kBlock + tid;
        if (a < routes) {
            expert[part] = expert_id(ids[a]);
            offset[part] = atomicAdd(&count[expert[part]], 1);
        }
    }
    __syncthreads();
    first[tid] = make_jobs(g, count[tid], kTileTokens);
    __syncthreads();
#pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int a = part * kBlock + tid;
        if (a < routes) g.assignments[first[expert[part]] + offset[part]] = a;
    }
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

// E4M3FN widens exactly to BF16, including subnormals. The gfx1201 builtin
// lowering can miscompile the packed FP8 conversion's second result register.
template <bool Upper>
__device__ __forceinline__ unsigned fp8_pair_to_bf16(unsigned code) {
    unsigned long long fp32;
    // NOLINTNEXTLINE(bugprone-branch-clone): select different source bytes
    if constexpr (Upper) {
        // NOLINTNEXTLINE(portability-no-assembler): explicit two-register result
        asm("v_cvt_pk_f32_fp8_e64 %0, %1 op_sel:[1,0]" : "=v"(fp32) : "v"(code));
    } else {
        // NOLINTNEXTLINE(portability-no-assembler): explicit two-register result
        asm("v_cvt_pk_f32_fp8_e32 %0, %1" : "=v"(fp32) : "v"(code));
    }
    return __builtin_amdgcn_perm(static_cast<unsigned>(fp32 >> 32U), static_cast<unsigned>(fp32),
                                 0x07060302U);
}

__device__ __forceinline__ Bf16Fragment load_fp8(const std::uint8_t* ptr) {
    const auto code = *reinterpret_cast<const U32x2*>(ptr);
    const U32x4 w{fp8_pair_to_bf16<false>(code.x), fp8_pair_to_bf16<true>(code.x),
                  fp8_pair_to_bf16<false>(code.y), fp8_pair_to_bf16<true>(code.y)};
    const auto v = __builtin_bit_cast(Bf16Fragment, w);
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

struct Fp8Rows {
    const std::uint8_t* codes;
    const float* scales;
};

struct Compact {
    Routed routed;
    Fp8Rows gate, up, down;
    int tokens;
    float* shared_down;
    const float* shared_scale;
};

#include "ops/r9700/moe/moe_prefill.h"

__device__ __forceinline__ float dot_bf16(Bf16Fragment x, Bf16Fragment w, float sum) {
    const auto a = __builtin_bit_cast(U32x4, x);
    const auto b = __builtin_bit_cast(U32x4, w);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        // NOLINTNEXTLINE(portability-no-assembler): keep BF16 pairs in packed VGPRs
        asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(sum) : "v"(a[i]), "v"(b[i]));
    }
    return sum;
}

// One workgroup per 32-row tile of each distinct expert, including the shared
// expert. Each lane loads a coalesced 16-byte code vector for four rows and
// accumulates its quarter of K with packed BF16 dots. Split the K chunks across
// waves so T=1 exposes 288 gate/up and 576 down workgroups with short K chains.
template <bool GateUp, int Waves, int Tokens>
__global__ void decode_tiles(Compact p) {
    constexpr int columns = kColumns<GateUp>;
    static_assert(columns % (Waves * kMoeChunkK) == 0 && Tokens <= Waves && Tokens * kTop <= kWave);
    const auto& r      = p.routed;
    const int group_id = static_cast<int>(blockIdx.y);
    const bool shared  = group_id == Tokens * kTop;
    const int expert   = shared ? 0 : expert_id(r.ids[group_id]);
    const int tile     = static_cast<int>(blockIdx.x);
    const int tid      = static_cast<int>(threadIdx.x);
    const int wave     = tid / kWave;
    const int lane     = tid % kWave;
    const int row      = lane / 4;
    const int k0       = (lane % 4) * 32;
    unsigned members{};
    if constexpr (Tokens > 1) {
        if (!shared) {
            // The first route to an expert computes all of its columns. In
            // particular, verification padding doesn't duplicate record reads.
            const bool match = lane < Tokens * kTop && expert_id(r.ids[lane]) == expert;
            members          = static_cast<unsigned>(__ballot(match));
            if (group_id != __ffs(static_cast<int>(members)) - 1) return;
        }
    }
    const auto slot = [&](int t) {
        if constexpr (Tokens == 1) {
            return group_id;
        } else {
            const unsigned mask = (members >> (t * kTop)) & ((1U << kTop) - 1U);
            if (shared) return group_id + t;
            return mask == 0U ? -1 : kTop * t + __ffs(static_cast<int>(mask)) - 1;
        }
    };
    const auto matrix0 = GateUp ? p.gate : p.down;
    const auto matrix1 = GateUp ? p.up : p.down;
    const auto base    = shared ? nullptr : tile_address<GateUp>(r, expert, tile);
    __shared__ ScaleLut lut[128];
    __shared__ float partial[Waves][Tokens][32];
    if (!shared) {
        if (tid < 128) lut[tid] = kScaledLevels.value[tid];
        __syncthreads();
    }
    float sum[Tokens][4]{};
#pragma unroll
    for (int part = 0; part < columns / (Waves * kMoeChunkK); ++part) {
        const int chunk = wave + part * Waves;
        const auto ptr  = shared ? nullptr : base + chunk * kMoeNvfp4ChunkBytes;
        U32x2 scales{};
        if (!shared) scales = record_load<U32x2>(ptr + 8 * lane);
#pragma unroll
        for (int run = 0; run < 4; ++run) {
            const int k = chunk * kMoeChunkK + k0 + 8 * run;
            Bf16Fragment input[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const int s = slot(t);
                if (s >= 0) {
                    const auto* x = GateUp ? r.x + t * kHidden : r.gated + s * kIntermediate;
                    input[t]      = load_activation(x, k);
                }
            }
            U32x4 codes{};
            if (!shared) codes = record_load<U32x4>(ptr + 256 + 16 * (32 * run + lane));
#pragma unroll
            for (int group = 0; group < 4; ++group) {
                Bf16Fragment w;
                if (shared) {
                    const auto matrix = group < 2 ? matrix0 : matrix1;
                    const int index =
                        GateUp ? tile * 16 + 8 * (group % 2) + row : tile * 32 + 8 * group + row;
                    w = load_fp8(matrix.codes + index * columns + k);
                } else {
                    const unsigned s = group < 2 ? scales.x : scales.y;
                    const int shift  = 16 * (group % 2) + 8 * (run / 2);
                    w                = decode(codes[group], s >> shift, lut);
                }
#pragma unroll
                for (int t = 0; t < Tokens; ++t)
                    if (slot(t) >= 0) sum[t][group] = dot_bf16(input[t], w, sum[t][group]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        if (slot(t) < 0) continue;
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            float v = sum[t][group];
            v += __shfl_xor(v, 2, kWave);
            v += __shfl_xor(v, 1, kWave);
            if (lane % 4 == 0) partial[wave][t][8 * group + row] = v;
        }
    }
    __syncthreads();
    if (wave >= Tokens) return;
    const int a = slot(wave);
    if (a < 0) return;
    const auto reduce = [&](int i) {
        float v = partial[0][wave][i];
#pragma unroll
        for (int w = 1; w < Waves; ++w) v += partial[w][wave][i];
        return v;
    };
    if constexpr (GateUp) {
        if (lane < 16) {
            const int dst  = tile * 16 + lane;
            const float gs = shared ? p.gate.scales[dst] : r.scales[3 * expert];
            const float us = shared ? p.up.scales[dst] : r.scales[3 * expert + 1];
            r.gated[a * kIntermediate + dst] =
                narrow(gated_value(reduce(lane) * gs, reduce(lane + 16) * us));
        }
    } else {
        const int dst = tile * 32 + lane;
        const float v = reduce(lane);
        if (shared)
            p.shared_down[wave * kHidden + dst] = v * p.down.scales[dst];
        else
            put<true>(r.contributions, a * kHidden + dst,
                      v * r.scales[3 * expert + 2] * r.weights[a]);
    }
}

// The routed and shared WMMA workgroups use the same fragment geometry,
// but iterate the two physical layouts independently.
template <bool GateUp>
__device__ __forceinline__ void grouped_shared(Compact p, int first, int tile) {
    const int lane  = static_cast<int>(threadIdx.x) % kWave;
    const int n     = lane % 16;
    const int half  = lane / 16;
    const int slots = p.tokens * kTop;
    const int size  = min(kTileTokens, p.tokens - first);
    const int token = first + (n < size ? n : 0);
    const auto* x =
        GateUp ? p.routed.x + token * kHidden : p.routed.gated + (slots + token) * kIntermediate;
    const int row0     = tile * (GateUp ? 16 : 32) + n;
    const int row1     = GateUp ? row0 : row0 + 16;
    const auto matrix0 = GateUp ? p.gate : p.down;
    const auto matrix1 = GateUp ? p.up : p.down;
    F32Fragment v0{};
    F32Fragment v1{};
    for (int k = 8 * half; k < kColumns<GateUp>; k += 16) {
        const auto w0    = load_fp8(matrix0.codes + row0 * kColumns<GateUp> + k);
        const auto w1    = load_fp8(matrix1.codes + row1 * kColumns<GateUp> + k);
        const auto input = load_activation(x, k);
        v0               = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(input, w0, v0);
        v1               = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(input, w1, v1);
    }
    const float s0 = matrix0.scales[row0];
    const float s1 = matrix1.scales[row1];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = 8 * half + i;
        if (t < size) {
            if constexpr (GateUp) {
                p.routed.gated[(slots + first + t) * kIntermediate + row0] =
                    narrow(gated_value(v0[i] * s0, v1[i] * s1));
            } else {
                p.shared_down[(first + t) * kHidden + row0] = v0[i] * s0;
                p.shared_down[(first + t) * kHidden + row1] = v1[i] * s1;
            }
        }
    }
}

// Grouped GEMM: one wave holds 16 assignment rows x 32 output rows (two WMMA
// accumulators). Each 16-K step takes a different scale group. Lane 16*h+n owns
// the input row n and weight row n at K offsets 8*h..8*h+7. The output lane
// owns channel n for assignments 8*h..8*h+7. No inter-wave dependencies.
template <bool GateUp, bool Fp32>
__global__ void verify_experts(Compact args, Group g) {
    const int shared_jobs = div_up(args.tokens, kTileTokens);
    const int j           = static_cast<int>(blockIdx.y) - shared_jobs;
    if (j < 0) {
        grouped_shared<GateUp>(args, (j + shared_jobs) * kTileTokens,
                               static_cast<int>(blockIdx.x) * kWaves +
                                   static_cast<int>(threadIdx.x) / kWave);
        return;
    }
    if (j >= g.schedule->jobs) return;
    const auto& p = args.routed;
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

#include "ops/r9700/moe/moe_fitq.h"
static_assert(kTiles<true> == (2 * kIntermediate / 128) * kWaves &&
              kTiles<false> == (kHidden / 128) * kWaves);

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

void launch_verify(Compact p, Group g, int max_jobs, hipStream_t stream) {
    hipLaunchKernelGGL(plan_verify, dim3(1), dim3(kBlock), 0, stream, p.routed.ids, p.tokens * kTop,
                       g);
    HIP_CHECK(hipGetLastError());
    const auto launch = [&]<bool GateUp, bool Fp32>() {
        const dim3 grid(kTiles<GateUp> / kWaves, max_jobs + div_up(p.tokens, kTileTokens));
        hipLaunchKernelGGL((verify_experts<GateUp, Fp32>), grid, dim3(kWaves * kWave), 0, stream, p,
                           g);
        HIP_CHECK(hipGetLastError());
    };
    launch.template operator()<true, true>();
    if (p.tokens <= kFp32Max)
        launch.template operator()<false, true>();
    else
        launch.template operator()<false, false>();
}

// Decoding a tile costs more than in the NVFP4 path, so jobs widen sooner. Jobs of 128 assignments
// are slower than 64 at every width (measured to 8192 tokens).
constexpr int kFitqTile32At = 512;
constexpr int kFitqTile64At = 1024;

struct FitqLayout {
    int panels;
    int buckets;
    int max_jobs;
    std::size_t hist, schedule, jobs, assignments, ax, sx, gate_up, ag, sg, contributions;
    std::size_t shared_down, bytes;
};

FitqLayout fitq_layout(int tokens) {
    const auto t      = static_cast<std::size_t>(tokens);
    const auto routes = t * kTop;
    const auto value  = tokens <= kFp32Max ? sizeof(float) : sizeof(std::uint16_t);
    FitqLayout l{};
    l.panels         = tokens < kFitqTile32At ? 1 : (tokens < kFitqTile64At ? 2 : 4);
    l.buckets        = div_up(tokens * kTop, kPrefillBucket);
    l.max_jobs       = std::min(tokens * kTop, tokens * kTop / (16 * l.panels) + kExperts);
    const auto alloc = [&](std::size_t size) {
        const auto result = align_up<kAlign>(l.bytes);
        l.bytes           = result + size;
        return result;
    };
    // The shared expert keeps its BF16 gated rows after the routed slots, as in the other paths.
    alloc((routes + t) * kIntermediate * sizeof(std::uint16_t));
    l.hist          = alloc(static_cast<std::size_t>(l.buckets) * kExperts * sizeof(int));
    l.schedule      = alloc(sizeof(Schedule));
    l.jobs          = alloc(static_cast<std::size_t>(l.max_jobs) * sizeof(Job));
    l.assignments   = alloc(routes * sizeof(int));
    l.ax            = alloc(t * kHidden);
    l.sx            = alloc(t * (kHidden / 128) * sizeof(float2));
    l.gate_up       = alloc(routes * 2 * kIntermediate * value);
    l.ag            = alloc(routes * kIntermediate);
    l.sg            = alloc(routes * (kIntermediate / 128) * sizeof(float2));
    l.contributions = alloc(routes * kHidden * value);
    l.shared_down   = alloc(t * kHidden * sizeof(float));
    return l;
}

void launch_fitq(Compact p, const MoeExpertBank& bank, std::byte* base, const FitqLayout& l,
                 std::uint16_t* y, hipStream_t stream) {
    const int routes = p.tokens * kTop;
    Group g{reinterpret_cast<int*>(base + l.hist), reinterpret_cast<Schedule*>(base + l.schedule),
            reinterpret_cast<Job*>(base + l.jobs), reinterpret_cast<int*>(base + l.assignments)};
    if (p.tokens <= kVerifyMax) {
        hipLaunchKernelGGL(plan_verify, dim3(1), dim3(kBlock), 0, stream, p.routed.ids, routes, g);
    } else {
        hipLaunchKernelGGL((prefill_counting_sort<false>), dim3(l.buckets), dim3(kBlock), 0, stream,
                           p.routed.ids, routes, g);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(plan, dim3(1), dim3(kBlock), 0, stream, g, l.buckets, 16 * l.panels);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL((prefill_counting_sort<true>), dim3(l.buckets), dim3(kBlock), 0, stream,
                           p.routed.ids, routes, g);
    }
    HIP_CHECK(hipGetLastError());
    const Fitq f{bank.fitq_side,
                 bank.fitq_base,
                 p.routed.table,
                 p.routed.ids,
                 p.routed.weights,
                 p.routed.x,
                 reinterpret_cast<std::int8_t*>(base + l.ax),
                 reinterpret_cast<float2*>(base + l.sx),
                 base + l.gate_up,
                 reinterpret_cast<std::int8_t*>(base + l.ag),
                 reinterpret_cast<float2*>(base + l.sg),
                 p.routed.contributions,
                 l.max_jobs,
                 p.tokens};
    const int shared_jobs = div_up(p.tokens, kTileTokens);
    const auto run        = [&]<bool Fp32, int Panels>() {
        const auto pass = [&]<bool GateUp>() {
            constexpr int width = GateUp ? kHidden : kIntermediate;
            const int items     = GateUp ? p.tokens : routes;
            hipLaunchKernelGGL(
                (fitq_rotate<!GateUp, Fp32>),
                dim3(width / 128, std::min(items, kFitqRotateRows), div_up(items, kFitqRotateRows)),
                dim3(128), 0, stream, f);
            HIP_CHECK(hipGetLastError());
            hipLaunchKernelGGL(
                (fitq_experts<GateUp, Fp32, Panels>),
                dim3((GateUp ? 2 * kIntermediate : kHidden) / 128, l.max_jobs + shared_jobs),
                dim3(256), 0, stream, f, g, p);
            HIP_CHECK(hipGetLastError());
        };
        pass.template operator()<true>();
        pass.template operator()<false>();
        hipLaunchKernelGGL((merge<Fp32>), dim3(kHidden / kBlock, p.tokens), dim3(kBlock), 0, stream,
                           p.routed.contributions, p.shared_down, p.shared_scale, y);
        HIP_CHECK(hipGetLastError());
    };
    if (p.tokens <= kFp32Max)
        run.template operator()<true, 1>();
    else if (l.panels == 1)
        run.template operator()<false, 1>();
    else if (l.panels == 2)
        run.template operator()<false, 2>();
    else
        run.template operator()<false, 4>();
}

void require_profile(int tokens, MoeActivationProfile profile) {
    if (tokens < 1 || tokens > kMoeMaxTokens ||
        (profile != MoeActivationProfile::A16 && profile != MoeActivationProfile::A8))
        throw std::invalid_argument("moe_experts: requires A16 or A8 and 1 <= T <= 16384");
}

} // namespace

bool moe_fitq_enabled() {
    static const bool enabled = std::getenv("NINFER_FITQ_EXPERTS") != nullptr;
    return enabled;
}

std::size_t moe_experts_workspace_capacity_bytes(const MoeGeometry& geometry,
                                                 std::int32_t min_tokens, std::int32_t max_tokens,
                                                 MoeActivationProfile profile) {
    require_profile(max_tokens, profile);
    if (geometry != kQwen4Moe || min_tokens < 1 || min_tokens > max_tokens)
        throw std::invalid_argument("moe_experts: invalid geometry or workspace interval");
    const bool a8   = profile == MoeActivationProfile::A8;
    const bool fitq = moe_fitq_enabled();
    const auto size = [&](int t) {
        const auto bytes =
            a8 || t > kVerifyMax ? prefill_layout(t, a8).bytes : scratch_layout(t).bytes;
        return fitq ? std::max(bytes, fitq_layout(t).bytes) : bytes;
    };
    // Check both sides of the compact/prefill, contribution and tile-width boundaries.
    auto bytes       = size(max_tokens);
    const auto cover = [&](int boundary) {
        if (min_tokens <= boundary && max_tokens > boundary)
            bytes = std::max(bytes, size(boundary));
    };
    for (const int boundary : {kFp32Max, kVerifyMax, 767, 2047}) cover(boundary);
    if (fitq)
        for (const int boundary : {kFitqTile32At - 1, kFitqTile64At - 1}) cover(boundary);
    return bytes;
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
    const bool a8      = profile == MoeActivationProfile::A8;
    const bool fitq    = bank.fitq_side != nullptr;
    const bool prefill = !fitq && (a8 || tokens > kVerifyMax);
    const auto pf      = prefill ? prefill_layout(tokens, a8) : PrefillLayout{};
    const auto fl      = fitq ? fitq_layout(tokens) : FitqLayout{};
    auto layout        = prefill || fitq ? ScratchLayout{} : scratch_layout(tokens);
    if (fitq) {
        layout.phase       = fl.contributions;
        layout.shared_down = fl.shared_down;
        layout.bytes       = fl.bytes;
    }
    auto scope         = workspace.scope();
    const auto storage = workspace.alloc_bytes(prefill ? pf.bytes : layout.bytes, kAlign);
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
                        base + (prefill ? pf.contributions : layout.phase)};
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

    const auto view = [](const Weight& w) {
        return Fp8Rows{static_cast<const std::uint8_t*>(w.qdata),
                       static_cast<const float*>(w.scales)};
    };
    auto* shared_down = reinterpret_cast<float*>(base + layout.shared_down);
    const Compact p{routed,
                    view(bank.shared_gate),
                    view(bank.shared_up),
                    view(bank.shared_down),
                    tokens,
                    shared_down,
                    static_cast<const float*>(shared_scale.data)};
    if (prefill) {
        launch_prefill(p, base, pf, a8, static_cast<std::uint16_t*>(y.data), stream);
        return;
    }
    if (fitq) {
        launch_fitq(p, bank, base, fl, static_cast<std::uint16_t*>(y.data), stream);
        return;
    }
    if (tokens <= kDecodeMax) {
        const int groups      = tokens * kTop + 1;
        const auto launch_dot = [&]<int T>() {
            hipLaunchKernelGGL((decode_tiles<true, 8, T>), dim3(kTiles<true>, groups),
                               dim3(8 * kWave), 0, stream, p);
            HIP_CHECK(hipGetLastError());
            hipLaunchKernelGGL((decode_tiles<false, 4, T>), dim3(kTiles<false>, groups),
                               dim3(4 * kWave), 0, stream, p);
        };
        if (tokens == 1) {
            launch_dot.template operator()<1>();
        } else if (tokens == 2) {
            launch_dot.template operator()<2>();
        } else if (tokens == 3) {
            launch_dot.template operator()<3>();
        } else {
            launch_dot.template operator()<4>();
        }
        HIP_CHECK(hipGetLastError());
    } else {
        Group group{nullptr, reinterpret_cast<Schedule*>(base + layout.schedule),
                    reinterpret_cast<Job*>(base + layout.jobs),
                    reinterpret_cast<int*>(base + layout.assignments)};
        launch_verify(p, group, layout.max_jobs, stream);
    }

    const dim3 grid(kHidden / kBlock, tokens);
    if (tokens <= kFp32Max) {
        hipLaunchKernelGGL((merge<true>), grid, dim3(kBlock), 0, stream, routed.contributions,
                           shared_down, static_cast<const float*>(shared_scale.data),
                           static_cast<std::uint16_t*>(y.data));
    } else {
        hipLaunchKernelGGL((merge<false>), grid, dim3(kBlock), 0, stream, routed.contributions,
                           shared_down, static_cast<const float*>(shared_scale.data),
                           static_cast<std::uint16_t*>(y.data));
    }
    HIP_CHECK(hipGetLastError());
}

void moe_activation_quantize(const Tensor& x, Tensor& codes, Tensor& scales, hipStream_t stream) {
    constexpr auto shape_error = "moe_activation_quantize: invalid shape, dtype or alignment";
    constexpr auto alias_error = "moe_activation_quantize: overlapping input or outputs";
    const int tokens           = x.ne[1];
    require_profile(tokens, MoeActivationProfile::A8);
    const auto input = detail::moe_tensor(x, DType::BF16, kHidden, tokens, shape_error);
    const auto c     = detail::moe_tensor(codes, DType::FP8_E4M3FN, kHidden, tokens, shape_error);
    const auto s     = detail::moe_tensor(scales, DType::FP32, tokens, 1, shape_error);
    detail::moe_disjoint(input, c, alias_error);
    detail::moe_disjoint(input, s, alias_error);
    detail::moe_disjoint(c, s, alias_error);
    launch_quantize<kHidden>(
        static_cast<const std::uint16_t*>(x.data),
        {static_cast<std::uint8_t*>(codes.data), static_cast<float*>(scales.data)}, tokens, stream);
}

} // namespace ninfer::ops
