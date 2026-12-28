#include "ninfer/ops/hyper_connection.h"

#include "core/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops {
namespace {

constexpr int H                   = kQwen4HyperConnection.hidden;
constexpr int F                   = kQwen4HyperConnection.flat();
constexpr int S                   = kHyperConnectionStreams;
constexpr int R                   = kQwen4HyperConnection.rank;
constexpr int kWave               = 32;
constexpr int kCompactLimit       = 2;
constexpr int kChunk              = 2048;
constexpr int kSmallWmmaLimit     = 96;
constexpr int kSmallDownSplits    = 16;
constexpr int kLargeDownSplits    = 4;
constexpr int kCompactDownThreads = 256;

struct Fp8 {
    const std::uint8_t* codes;
    const float* scales;
};

struct Range {
    std::uintptr_t begin;
    std::uintptr_t end;
};

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

Range range(const void* data, std::size_t bytes) {
    const auto begin = reinterpret_cast<std::uintptr_t>(data);
    require(begin != 0 && begin % 16 == 0 &&
                bytes <= std::numeric_limits<std::uintptr_t>::max() - begin,
            "hyper_connection: invalid or unaligned storage range");
    return {begin, begin + bytes};
}

bool overlaps(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }

Range tensor_range(const Tensor& t, DType type, int n0, int n1, int n2 = 1) {
    require(t.dtype == type && t.ne[0] == n0 && t.ne[1] == n1 && t.ne[2] == n2 && t.ne[3] == 1 &&
                t.is_contiguous(),
            "hyper_connection: incorrect tensor dtype, shape or strides");
    return range(t.data, t.bytes());
}

Range fp8_range(const Weight& w, int n, int k) {
    const auto codes    = static_cast<std::size_t>(n) * k;
    const auto scales   = static_cast<std::size_t>(n) * sizeof(float);
    const Range payload = range(w.payload, codes + scales);
    require(w.qtype == QType::F8E4M3_ROW_F32S && w.layout == QuantLayout::RowScaled &&
                w.ndim == 2 && w.n == n && w.k == k && w.shape[0] == n && w.shape[1] == k &&
                w.padded_shape[0] == n && w.padded_shape[1] == k && w.group_size == 0 &&
                w.group == 0 && w.qhigh == nullptr && w.high_plane_bytes == 0 &&
                w.payload_bytes == codes + scales && w.qdata == w.payload &&
                w.qdata_bytes == codes && w.scale_bytes == scales && w.scale_dtype == DType::FP32 &&
                w.scale_ne[0] == n && w.scale_nb[0] == sizeof(float) &&
                reinterpret_cast<std::uintptr_t>(w.scales) == payload.begin + codes,
            "hyper_connection: expected canonical F8E4M3_ROW_F32S weight");
    return payload;
}

Fp8 planes(const Weight& w) {
    return {static_cast<const std::uint8_t*>(w.qdata), static_cast<const float*>(w.scales)};
}

struct ScratchLayout {
    int chunk;
    bool tiled;

    explicit ScratchLayout(int tokens)
        : chunk(std::min(tokens, kChunk)), tiled(tokens > kCompactLimit) {}

    [[nodiscard]] std::size_t bytes() const {
        const auto t            = static_cast<std::size_t>(chunk);
        const auto padded       = (t + 15) / 16 * 16;
        const auto partial_rows = std::max(
            t * kLargeDownSplits, std::min(t, std::size_t{kSmallWmmaLimit}) * kSmallDownSplits);
        return sizeof(float) * (tiled ? partial_rows * R + t * (S * (1 + S) + 1) + padded * R
                                      : t * S * (R + 1 + S));
    }
};

using Bf16 = hip_bfloat16;

__device__ __forceinline__ float sigmoid(float x) { return __frcp_rn(1.0F + __expf(-x)); }

// Preserve both result VGPRs explicitly: ROCm 10 can mis-lower the packed
// conversion builtin. E4M3FN codes widen exactly, even subnormals.
template <bool Upper>
__device__ __forceinline__ unsigned long long decode_pair(unsigned code) {
    unsigned long long pair;
    if constexpr (Upper) {
        asm("v_cvt_pk_f32_fp8_e64 %0, %1 op_sel:[1,0]" : "=v"(pair) : "v"(code));
    } else {
        asm("v_cvt_pk_f32_fp8_e64 %0, %1" : "=v"(pair) : "v"(code));
    }
    return pair;
}

__global__ __launch_bounds__(256) void broadcast_kernel(const uint4* embedding, uint4* residual,
                                                        unsigned tokens) {
    constexpr int words = H / 8;
    const unsigned j    = threadIdx.x;
    for (std::size_t t = blockIdx.x; t < tokens; t += gridDim.x) {
        const uint4 value = embedding[t * words + j];
#pragma unroll
        for (int s = 0; s < S; ++s) residual[(t * S + s) * words + j] = value;
    }
}

struct Bf16Word {
    Bf16 elems[8];
};

static_assert(sizeof(Bf16Word) == sizeof(uint4));

__global__ __launch_bounds__(256) void inject_kernel(const uint4* residual,
                                                     const uint4* block_output,
                                                     const float* write_scale, uint4* residual_out,
                                                     unsigned tokens) {
    constexpr int words = H / 8;
    const unsigned s    = blockIdx.y;
    const unsigned j    = threadIdx.x;
    for (std::size_t t = blockIdx.x; t < tokens; t += gridDim.x) {
        const auto i      = (t * S + s) * words + j;
        auto input        = __builtin_bit_cast(Bf16Word, residual[i]);
        const auto output = __builtin_bit_cast(Bf16Word, block_output[t * words + j]);
        const float scale = write_scale[t * S + s];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            input.elems[e] = Bf16(fmaf(scale, float(output.elems[e]), float(input.elems[e])));
        }
        residual_out[i] = __builtin_bit_cast(uint4, input);
    }
}

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int step = kWave / 2; step > 0; step /= 2) x += __shfl_down(x, step, kWave);
    return x;
}

__device__ __forceinline__ void dot4(unsigned word, const float4& x, float4& acc) {
    const auto lo = __builtin_bit_cast(float2, decode_pair<false>(word));
    const auto hi = __builtin_bit_cast(float2, decode_pair<true>(word));
    acc.x         = fmaf(lo.x, x.x, acc.x);
    acc.y         = fmaf(lo.y, x.y, acc.y);
    acc.z         = fmaf(hi.x, x.z, acc.z);
    acc.w         = fmaf(hi.y, x.w, acc.w);
}

__device__ __forceinline__ float sum4(const float4& acc) {
    return (acc.x + acc.y) + (acc.z + acc.w);
}

__device__ __forceinline__ float4 dot16(uint4 w, const float4* x) {
    float4 acc{};
    dot4(w.x, x[0], acc);
    dot4(w.y, x[1], acc);
    dot4(w.z, x[2], acc);
    dot4(w.w, x[3], acc);
    return acc;
}

// The side blocks publish per-stream RMS and optional write dots within the
// matrix dispatch. They never share memory or synchronization with its tiles.
// load(i) returns the eight values at i of the flat residual.
template <int Threads, class Load>
__device__ __forceinline__ void prepare_meta(const Load& load, const Bf16* norm, const Bf16* write,
                                             float* inverse, float* write_partial, unsigned ts) {
    __shared__ float sums[1 + S][Threads / kWave];
    const unsigned j = threadIdx.x;
    const unsigned s = ts % S;
    const unsigned t = ts / S;
    const unsigned k = s * H + j * 8;
    float squares    = 0.0F;
    float dots[S]{};
#pragma unroll
    for (int q = 0; q < H / (Threads * 8); ++q) {
        const unsigned d = k + q * Threads * 8;
        const Bf16Word r = load(std::size_t(t) * F + d);
#pragma unroll
        for (int e = 0; e < 8; ++e) squares = fmaf(float(r.elems[e]), float(r.elems[e]), squares);
        if (write) {
            const auto g = __builtin_bit_cast(Bf16Word, *reinterpret_cast<const uint4*>(norm + d));
            float z[8];
#pragma unroll
            for (int e = 0; e < 8; ++e)
                z[e] = fmaf(float(r.elems[e]), float(g.elems[e]), float(r.elems[e]));
#pragma unroll
            for (int p = 0; p < S; ++p) {
                const auto w = __builtin_bit_cast(
                    Bf16Word, *reinterpret_cast<const uint4*>(write + p * F + d));
#pragma unroll
                for (int e = 0; e < 8; ++e) dots[p] = fmaf(float(w.elems[e]), z[e], dots[p]);
            }
        }
    }
    const unsigned lane = j % kWave;
    const unsigned wave = j / kWave;
    squares             = wave_sum(squares);
    if (lane == 0) sums[0][wave] = squares;
    if (write) {
#pragma unroll
        for (int q = 0; q < S; ++q) {
            const float dot = wave_sum(dots[q]);
            if (lane == 0) sums[1 + q][wave] = dot;
        }
    }
    __syncthreads();
    if (j == 0) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < Threads / kWave; ++w) sum += sums[0][w];
        inverse[ts] = rsqrtf(sum * (1.0F / H) + 1.0e-6F);
    }
    if (write && j < S) {
        float sum = 0.0F;
#pragma unroll
        for (int w = 0; w < Threads / kWave; ++w) sum += sums[j + 1][w];
        write_partial[ts * S + j] = sum;
    }
}

template <int Threads>
__device__ void prepare_meta(const Bf16* residual, const Bf16* norm, const Bf16* write,
                             float* inverse, float* write_partial, unsigned ts) {
    prepare_meta<Threads>(
        [&](std::size_t i) {
            return __builtin_bit_cast(Bf16Word, *reinterpret_cast<const uint4*>(residual + i));
        },
        norm, write, inverse, write_partial, ts);
}

// Inject in place and derive the next read's side values from the stored result, so that a wide
// read does not load the whole residual once more for them.
__global__ __launch_bounds__(128) void inject_meta_kernel(Bf16* residual, const Bf16* block_output,
                                                          const float* write_scale,
                                                          const Bf16* norm, const Bf16* write,
                                                          float* inverse, float* write_partial) {
    const unsigned ts = blockIdx.x;
    const float scale = write_scale[ts];
    prepare_meta<128>(
        [&](std::size_t i) {
            auto value =
                __builtin_bit_cast(Bf16Word, *reinterpret_cast<const uint4*>(residual + i));
            const auto output = __builtin_bit_cast(
                Bf16Word,
                *reinterpret_cast<const uint4*>(block_output + std::size_t(ts / S) * H + i % H));
#pragma unroll
            for (int e = 0; e < 8; ++e)
                value.elems[e] = Bf16(fmaf(scale, float(output.elems[e]), float(value.elems[e])));
            *reinterpret_cast<uint4*>(residual + i) = __builtin_bit_cast(uint4, value);
            return value;
        },
        norm, write, inverse, write_partial, ts);
}

// A wave owns one row, with vectorized 16-byte code loads. Transpose the
// four float4s of each K fragment across lanes to avoid strided LDS reads.
template <int Tokens>
__global__ __launch_bounds__(kCompactDownThreads) void down_compact(const Bf16* residual,
                                                                    const Bf16* norm, Fp8 down,
                                                                    const Bf16* write,
                                                                    float* partial, float* inverse,
                                                                    float* write_partial) {
    constexpr unsigned Threads   = kCompactDownThreads;
    constexpr unsigned Rows      = Threads / kWave;
    constexpr unsigned DotBlocks = S * (R / Rows);
    if (blockIdx.x < S * Tokens) {
        prepare_meta<Threads>(residual, norm, write, inverse, write_partial, blockIdx.x);
        return;
    }
    __shared__ float4 inputs[Tokens][H / 4];
    const unsigned j    = threadIdx.x;
    const unsigned tile = blockIdx.x - S * Tokens;
    const unsigned s    = tile / (DotBlocks / S);
    const unsigned row  = tile % (R / Rows) * Rows + j / kWave;
    const unsigned lane = j % kWave;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        for (unsigned i = j; i < H / 8; i += Threads) {
            const unsigned k = s * H + i * 8;
            const auto r =
                __builtin_bit_cast(Bf16Word, *reinterpret_cast<const uint4*>(residual + t * F + k));
            const auto g = __builtin_bit_cast(Bf16Word, *reinterpret_cast<const uint4*>(norm + k));
            const unsigned fragment = i / 2;
            const unsigned dest =
                fragment / kWave * (4 * kWave) + i % 2 * (2 * kWave) + fragment % kWave;
            const auto value = [&](int e) {
                const float v = float(r.elems[e]);
                return fmaf(v, float(g.elems[e]), v);
            };
            inputs[t][dest]         = {value(0), value(1), value(2), value(3)};
            inputs[t][dest + kWave] = {value(4), value(5), value(6), value(7)};
        }
    }
    __syncthreads();
    const auto* w = reinterpret_cast<const uint4*>(down.codes + row * F + s * H);
    float4 acc[Tokens]{};
#pragma nounroll
    for (unsigned k = lane; k < H / 16; k += kWave) {
        const auto code  = w[k];
        const unsigned i = k / kWave * (4 * kWave) + lane;
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            dot4(code.x, inputs[t][i], acc[t]);
            dot4(code.y, inputs[t][i + kWave], acc[t]);
            dot4(code.z, inputs[t][i + 2 * kWave], acc[t]);
            dot4(code.w, inputs[t][i + 3 * kWave], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float v = wave_sum(sum4(acc[t]));
        if (lane == 0) partial[(t * S + s) * R + row] = v;
    }
}

template <int Tokens>
__global__
__launch_bounds__(256) void up_compact(const Bf16* residual, const Bf16* norm, Fp8 down, Fp8 up,
                                       const float* partial, const float* inverse_rms,
                                       const float* write_partial, Bf16* x, float* scale) {
    constexpr int Lanes    = 4;
    constexpr int Threads  = 256;
    constexpr int Features = Threads / (Lanes * S);
    __shared__ float latent[Tokens][R];
    __shared__ float inverse[Tokens][S];
    const unsigned j    = threadIdx.x;
    const unsigned lane = j % Lanes;
    const unsigned s    = j / Lanes % S;
    const unsigned d    = blockIdx.x * Features + j / (Lanes * S);
    const unsigned row  = s * H + d;
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float* p = partial + t * S * R;
        if (j < S) inverse[t][j] = inverse_rms[t * S + j];
        static_assert(Threads == R);
        float sum = 0.0F;
#pragma unroll
        for (int q = 0; q < S; ++q) { sum = fmaf(p[q * R + j], inverse_rms[t * S + q], sum); }
        const float pre = sum * (down.scales[j] * 0.25F);
        latent[t][j]    = pre * sigmoid(pre);
        if (blockIdx.x == 0 && scale && j < S) {
            float v = 0.0F;
#pragma unroll
            for (int q = 0; q < S; ++q) {
                v = fmaf(write_partial[(t * S + q) * S + j], inverse_rms[t * S + q], v);
            }
            scale[t * S + j] = 2.0F * sigmoid(v * 0.25F);
        }
    }
    __syncthreads();
    const auto* w = reinterpret_cast<const uint4*>(up.codes + row * R);
    float4 acc[Tokens]{};
    for (unsigned k = lane; k < R / 16; k += Lanes) {
        const auto code = w[k];
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto a = dot16(code, reinterpret_cast<const float4*>(latent[t]) + k * 4);
            acc[t].x += a.x;
            acc[t].y += a.y;
            acc[t].z += a.z;
            acc[t].w += a.w;
        }
    }
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        float sum = sum4(acc[t]);
#pragma unroll
        for (int step = Lanes / 2; step > 0; step /= 2) sum += __shfl_xor(sum, step, kWave);
        float v = 0.0F;
        if (lane == 0) {
            const float r = float(residual[t * F + row]);
            const float z = fmaf(r, float(norm[row]), r) * inverse[t][s];
            v             = sigmoid(sum * up.scales[row]) * z;
        }
        v += __shfl_xor(v, Lanes, kWave);
        v += __shfl_xor(v, 2 * Lanes, kWave);
        if (j % (Lanes * S) == 0) x[t * H + d] = Bf16(v * 0.25F);
    }
}

using B16x8 = short __attribute__((ext_vector_type(8)));
using F16x8 = _Float16 __attribute__((ext_vector_type(8)));
using U32x2 = unsigned __attribute__((ext_vector_type(2)));
using U32x4 = unsigned __attribute__((ext_vector_type(4)));
using F32x8 = float __attribute__((ext_vector_type(8)));

// Raw 16-bit WMMA operands: BF16 in the down tile, FP16 in the latent tile.
struct Split16 {
    B16x8 hi;
    B16x8 lo;
};

static_assert(sizeof(Split16) == 8 * sizeof(float));

// RNE conversion for finite, in-range operands, returned in the upper 16 bits.
__device__ __forceinline__ unsigned round_bf16(float v) {
    const unsigned bits = __builtin_bit_cast(unsigned, v);
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U;
}

__device__ __forceinline__ void split(float v, short& hi, short& lo) {
    // Even FLT_MAX must not round to BF16 Inf. The exceptional high term is
    // the Inf or already-quiet NaN produced by the FP32 FMA, with no correction.
    constexpr float max_bf16 = 0x1.fep127F;
    const bool finite        = __builtin_isfinite(v);
    const auto high          = round_bf16(__builtin_amdgcn_fmed3f(v, -max_bf16, max_bf16));
    hi = static_cast<short>((finite ? high : __builtin_bit_cast(unsigned, v)) >> 16);
    const float correction = finite ? v - __builtin_bit_cast(float, high) : 0.0F;
    // The top finite interval is wider than an ordinary RNE correction.
    // Keep this split's sum finite too: max_bf16 + 2^120 would overflow.
    constexpr float max_correction = 0x1.fep119F;
    lo                             = static_cast<short>(
        round_bf16(__builtin_amdgcn_fmed3f(correction, -max_correction, max_correction)) >> 16);
}

template <bool Upper>
__device__ __forceinline__ unsigned widen_pair(unsigned code) {
    const auto pair = decode_pair<Upper>(code);
    return __builtin_amdgcn_perm(static_cast<unsigned>(pair >> 32U), static_cast<unsigned>(pair),
                                 0x07060302U);
}

__device__ __forceinline__ U32x2 load_codes(const std::uint8_t* p) {
    return *reinterpret_cast<const U32x2*>(p);
}

__device__ __forceinline__ B16x8 widen_codes(U32x2 code) {
    return __builtin_bit_cast(B16x8,
                              (U32x4{widen_pair<false>(code[0]), widen_pair<true>(code[0]),
                                     widen_pair<false>(code[1]), widen_pair<true>(code[1])}));
}

// Compact widths carry each activation as a rounded value plus its rounding error, two products a
// fragment. Prefill widths round once to the operand type, like the dense projections.
struct Accumulator {
    F32x8 dot{};

    __device__ __forceinline__ void project(B16x8 a, B16x8 w) {
        dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, w, dot);
    }

    __device__ __forceinline__ void project(Split16 a, B16x8 w) {
        dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a.hi, w, dot);
        dot = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a.lo, w, dot);
    }

    __device__ __forceinline__ F32x8 sum() const { return dot; }
};

template <bool Upper>
__device__ __forceinline__ unsigned half_pair(unsigned code) {
    const auto pair = decode_pair<Upper>(code);
    unsigned halves;
    asm("v_cvt_pkrtz_f16_f32 %0, %1, %2"
        : "=v"(halves)
        : "v"(static_cast<unsigned>(pair)), "v"(static_cast<unsigned>(pair >> 32U)));
    return halves;
}

__device__ __forceinline__ F16x8 half_codes(U32x2 code) {
    return __builtin_bit_cast(F16x8, (U32x4{half_pair<false>(code[0]), half_pair<true>(code[0]),
                                            half_pair<false>(code[1]), half_pair<true>(code[1])}));
}

struct HalfAccumulator {
    F32x8 dot{};

    __device__ __forceinline__ void project(B16x8 a, F16x8 w) {
        dot =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(F16x8, a), w, dot);
    }

    __device__ __forceinline__ void project(Split16 a, F16x8 w) {
        dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(F16x8, a.hi), w,
                                                               dot);
        dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(F16x8, a.lo), w,
                                                               dot);
    }

    __device__ __forceinline__ F32x8 sum() const { return dot; }
};

template <int Splits>
using Operand = std::conditional_t<Splits == kLargeDownSplits, B16x8, Split16>;

template <int Tiles, class Input = Split16>
struct DownShared {
    B16x8 weights[64][9];
    Input inputs[Tiles * 16][9];
};

// Weight and norm reads do not depend on the residual: Ahead issues all of them, then
// calls ready() (the one-launch form waits there), then issues all residual reads.
template <int Tiles, int Splits, bool Ahead, class Ready>
__device__ __forceinline__ void
down_body(DownShared<Tiles, Operand<Splits>>& shared, unsigned block, const Bf16* residual,
          const Bf16* norm, Fp8 down, const Bf16* write, float* partial, float* inverse,
          float* write_partial, unsigned tokens, const Ready& ready) {
    constexpr unsigned TileK   = 64;
    constexpr unsigned Stride  = TileK / 8;
    constexpr unsigned TileT   = Tiles * 16;
    constexpr unsigned TileN   = 64;
    const unsigned token_tiles = (tokens + TileT - 1) / TileT;
    const unsigned dot_blocks  = (R / TileN) * token_tiles * Splits;
    if (block >= dot_blocks) {
        ready();
        prepare_meta<128>(residual, norm, write, inverse, write_partial, block - dot_blocks);
        return;
    }
    static_assert(TileN == 64 && Stride == 8);
    auto& weights           = shared.weights;
    auto& inputs            = shared.inputs;
    const unsigned tid      = threadIdx.x;
    const unsigned axis     = tid % 16;
    const unsigned half     = tid % kWave / 16;
    const unsigned row0     = block % (R / TileN) * TileN;
    const unsigned tile_id  = block / (R / TileN);
    const unsigned split_id = tile_id % Splits;
    const unsigned first    = tile_id / Splits * TileT;
    const unsigned row      = tid / kWave * 16 + axis;
    const unsigned start    = split_id * (F / Splits);
    Accumulator acc[Tiles]{};
    constexpr unsigned Steps  = F / Splits / TileK;
    constexpr unsigned Items  = TileN * Stride / 128;
    constexpr unsigned Inputs = TileT * Stride / 128;
    U32x2 codes[Ahead ? Steps : 1][Items];
    U32x4 gamma[Ahead ? Steps : 1][Inputs];
    U32x4 state[Ahead ? Steps : 1][Inputs];
    const auto load_static = [&](unsigned slot, unsigned k0) {
#pragma unroll
        for (unsigned q = 0; q < Items; ++q) {
            const unsigned i = tid + q * 128;
            codes[slot][q] = load_codes(down.codes + (row0 + i / Stride) * F + k0 + i % Stride * 8);
        }
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q)
            gamma[slot][q] =
                *reinterpret_cast<const U32x4*>(norm + k0 + (tid + q * 128) % Stride * 8);
    };
    const auto load_state = [&](unsigned slot, unsigned k0) {
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q) {
            const unsigned i = tid + q * 128, t = first + i / Stride;
            state[slot][q] =
                t < tokens ? *reinterpret_cast<const U32x4*>(residual + t * F + k0 + i % Stride * 8)
                           : U32x4{};
        }
    };
    if constexpr (Ahead) {
#pragma unroll
        for (unsigned n = 0; n < Steps; ++n) load_static(n, start + n * TileK);
        ready();
#pragma unroll
        for (unsigned n = 0; n < Steps; ++n) load_state(n, start + n * TileK);
    } else {
        ready();
    }
    const auto tile_step = [&](unsigned slot, unsigned k0) {
        if constexpr (!Ahead) {
            load_static(slot, k0);
            load_state(slot, k0);
        }
#pragma unroll
        for (unsigned q = 0; q < Items; ++q) {
            const unsigned i                = tid + q * 128;
            weights[i / Stride][i % Stride] = widen_codes(codes[slot][q]);
        }
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q) {
            const unsigned i = tid + q * 128;
            Operand<Splits> packed{};
            if (first + i / Stride < tokens) {
                const auto r = __builtin_bit_cast(Bf16Word, state[slot][q]);
                const auto g = __builtin_bit_cast(Bf16Word, gamma[slot][q]);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float v = float(r.elems[e]);
                    short hi, lo;
                    split(fmaf(v, float(g.elems[e]), v), hi, lo);
                    if constexpr (Splits == kLargeDownSplits) {
                        packed[e] = hi;
                    } else {
                        packed.hi[e] = hi;
                        packed.lo[e] = lo;
                    }
                }
            }
            inputs[i / Stride][i % Stride] = packed;
        }
        __syncthreads();
#pragma unroll
        for (unsigned step = 0; step < TileK / 16; ++step) {
            const unsigned k = step * 2 + half;
            const auto w     = weights[row][k];
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile)
                acc[tile].project(inputs[tile * 16 + axis][k], w);
        }
        __syncthreads();
    };
    if constexpr (Ahead) {
#pragma unroll
        for (unsigned n = 0; n < Steps; ++n) tile_step(n, start + n * TileK);
    } else {
        for (unsigned k0 = start; k0 < start + F / Splits; k0 += TileK) tile_step(0, k0);
    }
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const auto dot = acc[tile].sum();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned t = first + tile * 16 + half * 8 + j;
            if (t < tokens) partial[(t * Splits + split_id) * R + row0 + row] = dot[j];
        }
    }
}

template <int Tiles, int Splits>
__global__ __launch_bounds__(128) void down_wmma(const Bf16* residual, const Bf16* norm, Fp8 down,
                                                 const Bf16* write, float* partial, float* inverse,
                                                 float* write_partial, unsigned tokens) {
    __shared__ DownShared<Tiles, Operand<Splits>> shared;
    down_body<Tiles, Splits, Splits == kSmallDownSplits>(shared, blockIdx.x, residual, norm, down,
                                                         write, partial, inverse, write_partial,
                                                         tokens, [] {});
}

// Prefill widths with the meta already measured. One block holds all rank rows of 64 tokens in
// one stream, so each normalized activation is formed once instead of once per 64 rows, and
// the next slice is read while this one multiplies. Products and their order are down_wmma's.
__global__ __launch_bounds__(256) void down_panel(const Bf16* residual, const Bf16* norm, Fp8 down,
                                                  float* partial, unsigned tokens) {
    constexpr unsigned TileK = 64, Stride = TileK / 8, Tiles = 4, TileT = Tiles * 16, Threads = 256;
    constexpr unsigned Splits = kLargeDownSplits, Items = R * Stride / Threads,
                       Inputs = TileT * Stride / Threads;
    __shared__ B16x8 weights[R][Stride + 1];
    __shared__ B16x8 inputs[TileT][Stride + 1];
    const unsigned tid      = threadIdx.x;
    const unsigned axis     = tid % 16;
    const unsigned half     = tid % kWave / 16;
    const unsigned row      = tid / kWave * 32 + axis;
    const unsigned split_id = blockIdx.x % Splits;
    const unsigned first    = blockIdx.x / Splits * TileT;
    const unsigned start    = split_id * (F / Splits);
    U32x2 codes[Items];
    U32x4 state[Inputs], gamma;
    const auto fetch = [&](unsigned k0) {
#pragma unroll
        for (unsigned q = 0; q < Items; ++q) {
            const unsigned i = tid + q * Threads;
            codes[q] = load_codes(down.codes + std::size_t(i / Stride) * F + k0 + i % Stride * 8);
        }
        gamma = *reinterpret_cast<const U32x4*>(norm + k0 + tid % Stride * 8);
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q) {
            const unsigned i = tid + q * Threads, t = min(first + i / Stride, tokens - 1);
            state[q] = *reinterpret_cast<const U32x4*>(residual + std::size_t(t) * F + k0 +
                                                       i % Stride * 8);
        }
    };
    F32x8 acc[Tiles][2]{};
    fetch(start);
    for (unsigned k0 = start; k0 < start + F / Splits; k0 += TileK) {
#pragma unroll
        for (unsigned q = 0; q < Items; ++q) {
            const unsigned i                = tid + q * Threads;
            weights[i / Stride][i % Stride] = widen_codes(codes[q]);
        }
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q) {
            const unsigned i = tid + q * Threads;
            const auto r     = __builtin_bit_cast(Bf16Word, state[q]);
            const auto g     = __builtin_bit_cast(Bf16Word, gamma);
            B16x8 packed;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v = float(r.elems[e]);
                short hi, lo;
                split(fmaf(v, float(g.elems[e]), v), hi, lo);
                packed[e] = hi;
            }
            inputs[i / Stride][i % Stride] = packed;
        }
        __syncthreads();
        fetch(k0 + TileK < start + F / Splits ? k0 + TileK : k0);
#pragma unroll
        for (unsigned step = 0; step < TileK / 16; ++step) {
            const unsigned k = step * 2 + half;
            const B16x8 w[2]{weights[row][k], weights[row + 16][k]};
#pragma unroll
            for (unsigned tile = 0; tile < Tiles; ++tile) {
                const auto a = inputs[tile * 16 + axis][k];
#pragma unroll
                for (int n = 0; n < 2; ++n)
                    acc[tile][n] =
                        __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, w[n], acc[tile][n]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned t = first + tile * 16 + half * 8 + j;
            if (t >= tokens) continue;
#pragma unroll
            for (int n = 0; n < 2; ++n)
                partial[(std::size_t(t) * Splits + split_id) * R + row + n * 16] = acc[tile][n][j];
        }
    }
}

struct FinishShared {
    alignas(16) short stage[2][R];
};

// One wave per token. The caller's block holds whole waves and enters together.
template <int Splits>
__device__ __forceinline__ void finish_body(FinishShared& shared, unsigned t, unsigned tokens,
                                            Fp8 down, const float* partial, const float* inverse,
                                            const float* write_partial, Operand<Splits>* latent,
                                            int* latent_exponent, float* scale) {
    const unsigned j = threadIdx.x % kWave;
    if (t >= tokens) {
        __syncthreads();
        return;
    }
    float u[8];
    float max_abs = 1.0e-30F;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned r = j + e * kWave;
        float sum        = 0.0F;
#pragma unroll
        for (int s = 0; s < S; ++s) {
            float p = 0.0F;
#pragma unroll
            for (int k = 0; k < Splits / S; ++k)
                p += partial[(t * Splits + s * (Splits / S) + k) * R + r];
            sum = fmaf(p, inverse[t * S + s], sum);
        }
        const float v = sum * (down.scales[r] * 0.25F);
        u[e]          = v * sigmoid(v);
        max_abs       = fmaxf(max_abs, fabsf(u[e]));
    }
#pragma unroll
    for (int k = kWave / 2; k > 0; k /= 2) max_abs = fmaxf(max_abs, __shfl_xor(max_abs, k, kWave));
    // Move the maximum into [8192,16384), flooring the maximum at 1e-30.
    // Cap the Inf exponent so finite peers still have valid FP16 operands.
    const int exponent  = min(254, static_cast<int>(__builtin_bit_cast(unsigned, max_abs) >> 23));
    const float magnify = __builtin_bit_cast(float, static_cast<unsigned>(267 - exponent) << 23);
    if (j == 0) latent_exponent[t] = exponent - 140;
    // Transpose the coalesced rank loads into contiguous K fragments for WMMA.
    auto& stage = shared.stage;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float v = u[e] * magnify;
        const auto hi = static_cast<_Float16>(v);
        const auto lo =
            static_cast<_Float16>(__builtin_isfinite(v) ? v - static_cast<float>(hi) : 0.0F);
        stage[0][j + e * kWave] = __builtin_bit_cast(short, hi);
        stage[1][j + e * kWave] = __builtin_bit_cast(short, lo);
    }
    const auto* hi = reinterpret_cast<const B16x8*>(stage[0]);
    const auto* lo = reinterpret_cast<const B16x8*>(stage[1]);
    __syncthreads();
    auto& slot = latent[(t / 16 * (R / 8) + j) * 16 + t % 16];
    if constexpr (Splits == kLargeDownSplits)
        slot = hi[j];
    else
        slot = {hi[j], lo[j]};
    if (scale && j < S) {
        float v = 0.0F;
#pragma unroll
        for (int s = 0; s < S; ++s)
            v = fmaf(write_partial[(t * S + s) * S + j], inverse[t * S + s], v);
        scale[t * S + j] = 2.0F * sigmoid(v * 0.25F);
    }
}

template <int Splits>
__global__ __launch_bounds__(32) void finish_down(Fp8 down, const float* partial,
                                                  const float* inverse, const float* write_partial,
                                                  Operand<Splits>* latent, int* latent_exponent,
                                                  float* scale) {
    __shared__ FinishShared shared;
    finish_body<Splits>(shared, blockIdx.x, gridDim.x, down, partial, inverse, write_partial,
                        latent, latent_exponent, scale);
}

template <int Tiles>
struct UpShared {
    float mix[S - 1][Tiles * 16][16];
};

// A wave owns one stream of 16 features. Keep gates private and exchange only
// their FP32 products for the four-stream mix, then round once at the output.
template <int Tiles, class Latent, class Ready>
__device__ __forceinline__ void
up_body(UpShared<Tiles>& shared, unsigned feature_block, unsigned token_block, const Bf16* residual,
        const Bf16* norm, Fp8 up, const Latent* latent, const float* inverse,
        const int* latent_exponent, Bf16* x, unsigned tokens, const Ready& ready) {
    auto& mix            = shared.mix;
    const unsigned axis  = threadIdx.x % 16;
    const unsigned half  = threadIdx.x % kWave / 16;
    const unsigned s     = threadIdx.x / kWave;
    const unsigned d     = feature_block * 16 + axis;
    const unsigned row   = s * H + d;
    const unsigned first = token_block * (Tiles * 16);
    const float gamma    = float(norm[row]);
    const float scale    = up.scales[row];
    const float mantissa = __builtin_amdgcn_frexp_mantf(scale);
    const int exponent   = __builtin_amdgcn_frexp_expf(scale);
    U32x2 codes[R / 16];
#pragma unroll
    for (unsigned step = 0; step < R / 16; ++step)
        codes[step] = load_codes(up.codes + row * R + step * 16 + half * 8);
    ready();
    HalfAccumulator acc[Tiles]{};
    F32x8 mixed[Tiles]{};
    {
#pragma unroll
        for (unsigned step = 0; step < R / 16; ++step) {
            const unsigned k = step * 16 + half * 8;
            const auto w     = half_codes(codes[step]);
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const unsigned t = first + tile * 16 + axis;
                const auto a =
                    t < tokens ? latent[(t / 16 * (R / 8) + k / 8) * 16 + t % 16] : Latent{};
                acc[tile].project(a, w);
            }
        }
    }
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const auto dot = acc[tile].sum();
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned local_t = tile * 16 + half * 8 + j;
            const unsigned t       = first + local_t;
            if (t < tokens) {
                const float r = float(residual[t * F + row]);
                const float z = fmaf(r, gamma, r) * inverse[t * S + s];
                // A finite WMMA dot is a multiple of 2^-33 and smaller than 2^32:
                // multiplying by the row mantissa is range-safe. Apply both exponents
                // in one step, so a huge combined scale cannot turn a zero dot into NaN.
                const float pre =
                    __builtin_amdgcn_ldexpf(dot[j] * mantissa, latent_exponent[t] + exponent);
                mixed[tile][j] = sigmoid(pre) * z;
                if (s != 0) mix[s - 1][local_t][axis] = mixed[tile][j];
            }
        }
    }
    __syncthreads();
    if (s != 0) return;
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned local_t = tile * 16 + half * 8 + j;
            const unsigned t       = first + local_t;
            if (t < tokens) {
                float v = mixed[tile][j];
#pragma unroll
                for (int q = 0; q < S - 1; ++q) v += mix[q][local_t][axis];
                x[t * H + d] = Bf16(v * 0.25F);
            }
        }
    }
}

template <int Tiles, class Latent>
__global__ __launch_bounds__(128) void up_wmma(const Bf16* residual, const Bf16* norm, Fp8 up,
                                               const Latent* latent, const float* inverse,
                                               const int* latent_exponent, Bf16* x,
                                               unsigned tokens) {
    __shared__ UpShared<Tiles> shared;
    up_body<Tiles>(shared, blockIdx.x, blockIdx.y, residual, norm, up, latent, inverse,
                   latent_exponent, x, tokens, [] {});
}

// Prefill widths. A wave owns 16 features of all four streams and Tiles * 16 tokens, so the
// stream mix stays in its registers. The block stages the latent fragments once for its eight
// waves, a wave issues every read of a stream before that stream's products, and a lane holds
// eight neighbouring features of one token: residual reads and x writes are whole words.
// The products, their order and every rounding are those of up_wmma.
template <int Tiles>
__global__ __launch_bounds__(256) void up_panel(const Bf16* residual, const Bf16* norm, Fp8 up,
                                                const B16x8* latent, const float* inverse,
                                                const int* latent_exponent, Bf16* x,
                                                unsigned tokens) {
#pragma clang fp contract(off)
    constexpr unsigned TileT = Tiles * 16, Fragments = R / 8, Threads = 256, Steps = R / 16;
    __shared__ B16x8 staged[TileT][Fragments + 1];
    const unsigned tid   = threadIdx.x;
    const unsigned axis  = tid % 16;
    const unsigned half  = tid % kWave / 16;
    const unsigned first = blockIdx.y * TileT;
    const unsigned group = (blockIdx.x * (Threads / kWave) + tid / kWave) * 16;
    const unsigned d     = group + half * 8;
#pragma unroll
    for (unsigned q = 0; q < TileT * Fragments / Threads; ++q) {
        const unsigned i = tid + q * Threads, local = i / (Fragments * 16) * 16 + i % 16;
        staged[local][i / 16 % Fragments] =
            first + local < tokens ? latent[std::size_t(first / 16) * (Fragments * 16) + i]
                                   : B16x8{};
    }
    U32x2 codes[Steps];
    const auto fetch = [&](unsigned s) {
#pragma unroll
        for (unsigned step = 0; step < Steps; ++step)
            codes[step] =
                load_codes(up.codes + std::size_t(s * H + group + axis) * R + step * 16 + half * 8);
    };
    fetch(0);
    int latent_shift[Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const unsigned t   = first + tile * 16 + axis;
        latent_shift[tile] = t < tokens ? latent_exponent[t] : 0;
    }
    __syncthreads();
    float mixed[Tiles][8];
#pragma unroll
    for (unsigned s = 0; s < unsigned(S); ++s) {
        const unsigned row = s * H + d;
        const auto gamma =
            __builtin_bit_cast(Bf16Word, *reinterpret_cast<const uint4*>(norm + row));
        const auto scale = *reinterpret_cast<const F32x8*>(up.scales + row);
        Bf16Word state[Tiles];
        float inverse_rms[Tiles];
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            const unsigned t = min(first + tile * 16 + axis, tokens - 1);
            state[tile]      = __builtin_bit_cast(
                Bf16Word, *reinterpret_cast<const uint4*>(residual + std::size_t(t) * F + row));
            inverse_rms[tile] = inverse[t * S + s];
        }
        HalfAccumulator acc[Tiles]{};
#pragma unroll
        for (unsigned step = 0; step < Steps; ++step) {
            const auto w = half_codes(codes[step]);
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile)
                acc[tile].dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                    w, __builtin_bit_cast(F16x8, staged[tile * 16 + axis][step * 2 + half]),
                    acc[tile].dot);
        }
        // The next stream's weights travel while this one is finished.
        if (s + 1 < unsigned(S)) fetch(s + 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float mantissa = __builtin_amdgcn_frexp_mantf(scale[j]);
            const int exponent   = __builtin_amdgcn_frexp_expf(scale[j]);
            const float g        = float(gamma.elems[j]);
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const float r    = float(state[tile].elems[j]);
                const float z    = fmaf(r, g, r) * inverse_rms[tile];
                const float pre  = __builtin_amdgcn_ldexpf(acc[tile].dot[j] * mantissa,
                                                           latent_shift[tile] + exponent);
                const float term = sigmoid(pre) * z;
                mixed[tile][j]   = s == 0 ? term : mixed[tile][j] + term;
            }
        }
    }
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        const unsigned t = first + tile * 16 + axis;
        if (t >= tokens) continue;
        Bf16Word out;
#pragma unroll
        for (int j = 0; j < 8; ++j) out.elems[j] = Bf16(mixed[tile][j] * 0.25F);
        *reinterpret_cast<uint4*>(x + std::size_t(t) * H + d) = __builtin_bit_cast(uint4, out);
    }
}

// ---- One-launch inject + read ----------------------------------------------------------------
// inject -> down/RMS -> finish -> up as phases of one launch, without the three launch boundaries.
// A block takes a ticket when it starts, and tickets map to phases in order: whatever order the
// hardware starts blocks in, a waiting block depends only on blocks that already run, so no
// co-residency is needed. The last block of the launch returns the counters to zero.
struct Chain {
    unsigned ticket;
    unsigned done[4];
};

static_assert(sizeof(Chain) <= kHyperConnectionChainBytes);

struct ChainArgs {
    Chain* chain;
    Bf16* residual;
    const Bf16* output;
    const Bf16* norm;
    Fp8 down, up;
    const Bf16* write;
    Bf16* x;
    float* scale; // inject reads the previous scales; finish replaces them (null: final read)
    const float* inject_scale;
    Split16* latent;
    float* partial;
    float* inverse;
    float* write_partial;
    int* latent_exponent;
    unsigned tokens;
};

// Release the block's writes to the agent, then count it. Every thread must call these.
__device__ __forceinline__ unsigned chain_complete(unsigned* counter) {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    return threadIdx.x == 0
               ? __hip_atomic_fetch_add(counter, 1U, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) +
                     1U
               : 0U;
}

__device__ __forceinline__ void chain_wait(const unsigned* counter, unsigned target) {
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(counter, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != target)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

struct ChainPlan {
    unsigned inject, down, finish, up;
};

template <int Tiles, int Splits>
__host__ __device__ constexpr ChainPlan chain_plan(unsigned tokens) {
    const unsigned tiles = (tokens + Tiles * 16 - 1) / (Tiles * 16);
    return {tokens * S, R / 64 * tiles * Splits + tokens * S, (tokens + 3) / 4, H / 16 * tiles};
}

template <int Tiles, int Splits>
__global__ __launch_bounds__(128) void inject_read_chain(ChainArgs a) {
    __shared__ union {
        DownShared<Tiles> down;
        FinishShared finish[128 / kWave];
        UpShared<Tiles> up;
    } shared;

    __shared__ unsigned ticket;
    const ChainPlan plan = chain_plan<Tiles, Splits>(a.tokens);
    const unsigned j     = threadIdx.x;
    if (j == 0)
        ticket = __hip_atomic_fetch_add(&a.chain->ticket, 1U, __ATOMIC_RELAXED,
                                        __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    unsigned block = ticket;
    if (block < plan.inject) {
        constexpr unsigned words = H / 8;
        const unsigned t         = block / S;
        const float scale        = a.inject_scale[block];
        auto* residual     = reinterpret_cast<uint4*>(a.residual) + std::size_t(block) * words;
        const auto* output = reinterpret_cast<const uint4*>(a.output) + std::size_t(t) * words;
#pragma unroll
        for (unsigned i = j; i < words; i += 128) {
            auto input       = __builtin_bit_cast(Bf16Word, residual[i]);
            const auto value = __builtin_bit_cast(Bf16Word, output[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e)
                input.elems[e] = Bf16(fmaf(scale, float(value.elems[e]), float(input.elems[e])));
            residual[i] = __builtin_bit_cast(uint4, input);
        }
        chain_complete(&a.chain->done[0]);
        return;
    }
    block -= plan.inject;
    if (block < plan.down) {
        // Two token tiles would hold too many registers for the launch's resident blocks.
        down_body<Tiles, Splits, Tiles == 1>(
            shared.down, block, a.residual, a.norm, a.down, a.write, a.partial, a.inverse,
            a.write_partial, a.tokens, [&] { chain_wait(&a.chain->done[0], plan.inject); });
        chain_complete(&a.chain->done[1]);
        return;
    }
    block -= plan.down;
    if (block < plan.finish) {
        chain_wait(&a.chain->done[1], plan.down);
        finish_body<Splits>(shared.finish[j / kWave], block * 4 + j / kWave, a.tokens, a.down,
                            a.partial, a.inverse, a.write_partial, a.latent, a.latent_exponent,
                            a.scale);
        chain_complete(&a.chain->done[2]);
        return;
    }
    block -= plan.finish;
    up_body<Tiles>(shared.up, block % (H / 16), block / (H / 16), a.residual, a.norm, a.up,
                   a.latent, a.inverse, a.latent_exponent, a.x, a.tokens,
                   [&] { chain_wait(&a.chain->done[2], plan.finish); });
    if (chain_complete(&a.chain->done[3]) == plan.up) *a.chain = {};
}

template <int Tiles, int Splits>
void launch_chain(ChainArgs a, float* scratch, hipStream_t stream) {
    const unsigned count = a.tokens;
    a.latent             = reinterpret_cast<Split16*>(scratch);
    a.partial            = reinterpret_cast<float*>(a.latent + ((count + 15) / 16 * 16) * (R / 8));
    a.inverse            = a.partial + count * Splits * R;
    a.write_partial      = a.inverse + count * S;
    a.latent_exponent    = reinterpret_cast<int*>(a.write_partial + count * S * S);
    const ChainPlan plan = chain_plan<Tiles, Splits>(count);
    inject_read_chain<Tiles, Splits>
        <<<plan.inject + plan.down + plan.finish + plan.up, 128, 0, stream>>>(a);
    HIP_CHECK(hipGetLastError());
}

const Bf16* bf16(const Tensor& t) { return static_cast<const Bf16*>(t.data); }

template <int Tokens>
void launch_compact(const Bf16* residual, const Bf16* norm, Fp8 down, Fp8 up, const Bf16* write,
                    Bf16* x, float* scale, float* scratch, hipStream_t stream) {
    auto* inverse       = scratch + Tokens * S * R;
    auto* write_partial = inverse + Tokens * S;
    down_compact<Tokens>
        <<<(R / (kCompactDownThreads / kWave) + Tokens) * S, kCompactDownThreads, 0, stream>>>(
            residual, norm, down, write, scratch, inverse, write_partial);
    HIP_CHECK(hipGetLastError());
    up_compact<Tokens><<<H / 16, 256, 0, stream>>>(residual, norm, down, up, scratch, inverse,
                                                   write_partial, x, scale);
}

// output, when present, is injected with the current scales before the read replaces them.
template <int Tiles, int Splits>
void launch_wmma(const Bf16* residual, const Bf16* norm, Fp8 down, Fp8 up, const Bf16* write,
                 Bf16* x, float* scale, float* scratch, unsigned count, hipStream_t stream,
                 const Bf16* output = nullptr, const float* inject_scale = nullptr) {
    auto* latent          = reinterpret_cast<Operand<Splits>*>(scratch);
    auto* partial         = reinterpret_cast<float*>(latent + ((count + 15) / 16 * 16) * (R / 8));
    auto* inverse         = partial + count * Splits * R;
    auto* write_partial   = inverse + count * S;
    auto* latent_exponent = reinterpret_cast<int*>(write_partial + count * S * S);
    const unsigned tiles  = (count + Tiles * 16 - 1) / (Tiles * 16);
    if (output != nullptr) {
        inject_meta_kernel<<<count * S, 128, 0, stream>>>(
            const_cast<Bf16*>(residual), output, inject_scale, norm, write, inverse, write_partial);
        HIP_CHECK(hipGetLastError());
    }
    if (Splits == kLargeDownSplits && output != nullptr)
        down_panel<<<tiles * Splits, 256, 0, stream>>>(residual, norm, down, partial, count);
    else
        down_wmma<Tiles, Splits>
            <<<R / 64 * tiles * Splits + (output == nullptr ? count * S : 0), 128, 0, stream>>>(
                residual, norm, down, write, partial, inverse, write_partial, count);
    HIP_CHECK(hipGetLastError());
    finish_down<Splits><<<count, 32, 0, stream>>>(down, partial, inverse, write_partial, latent,
                                                  latent_exponent, scale);
    HIP_CHECK(hipGetLastError());
    if constexpr (Splits == kLargeDownSplits) {
        up_panel<2><<<dim3(H / 128, (count + 31) / 32), 256, 0, stream>>>(
            residual, norm, up, latent, inverse, latent_exponent, x, count);
    } else {
        up_wmma<Tiles><<<dim3(H / 16, (count + Tiles * 16 - 1) / (Tiles * 16)), 128, 0, stream>>>(
            residual, norm, up, latent, inverse, latent_exponent, x, count);
    }
}

void launch_read(const Bf16* residual, const Bf16* norm, Fp8 down, Fp8 up, const Bf16* write,
                 Bf16* x, float* scale, float* scratch, unsigned count, hipStream_t stream) {
    if (count == 1)
        launch_compact<1>(residual, norm, down, up, write, x, scale, scratch, stream);
    else if (count == 2)
        launch_compact<2>(residual, norm, down, up, write, x, scale, scratch, stream);
    else if (count <= 16)
        launch_wmma<1, kSmallDownSplits>(residual, norm, down, up, write, x, scale, scratch, count,
                                         stream);
    else if (count <= kSmallWmmaLimit)
        launch_wmma<2, kSmallDownSplits>(residual, norm, down, up, write, x, scale, scratch, count,
                                         stream);
    else
        launch_wmma<4, kLargeDownSplits>(residual, norm, down, up, write, x, scale, scratch, count,
                                         stream);
    HIP_CHECK(hipGetLastError());
}

} // namespace

void hyper_connection_broadcast(const Tensor& embedding, Tensor& residual, hipStream_t stream) {
    const int tokens = embedding.ne[1];
    require(tokens > 0, "hyper_connection_broadcast: T must be positive");
    require(!overlaps(tensor_range(embedding, DType::BF16, H, tokens),
                      tensor_range(residual, DType::BF16, H, S, tokens)),
            "hyper_connection_broadcast: embedding and residual overlap");
    broadcast_kernel<<<static_cast<unsigned>(std::min(tokens, 65535)), 256, 0, stream>>>(
        static_cast<const uint4*>(embedding.data), static_cast<uint4*>(residual.data),
        static_cast<unsigned>(tokens));
    HIP_CHECK(hipGetLastError());
}

std::size_t hyper_connection_read_workspace_bytes(HyperConnectionGeometry geometry,
                                                  std::int32_t max_tokens) {
    require(geometry == kQwen4HyperConnection && max_tokens > 0,
            "hyper_connection_read_workspace_bytes: unsupported geometry or token count");
    return ScratchLayout(max_tokens).bytes();
}

void hyper_connection_read(const Tensor& residual, const HyperConnectionWeights& weights, Tensor& x,
                           Tensor& write_scale, WorkspaceArena& workspace, hipStream_t stream) {
    const int tokens = residual.ne[2];
    require(tokens > 0, "hyper_connection_read: T must be positive");
    const bool write = weights.write.data != nullptr;
    std::array<Range, 7> views{tensor_range(residual, DType::BF16, H, S, tokens),
                               tensor_range(weights.norm, DType::BF16, F, 1),
                               fp8_range(weights.down, R, F), fp8_range(weights.up, F, R),
                               tensor_range(x, DType::BF16, H, tokens)};
    if (write) {
        views[5] = tensor_range(weights.write, DType::BF16, F, S);
        views[6] = tensor_range(write_scale, DType::FP32, S, tokens);
    }
    for (std::size_t i = 0; i < views.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            require(!overlaps(views[i], views[j]), "hyper_connection_read: overlapping views");
        }
    }

    const ScratchLayout layout(tokens);
    auto scope                = workspace.scope();
    const auto scratch        = workspace.alloc_bytes(layout.bytes());
    const Range scratch_range = range(scratch.data, scratch.bytes);
    for (auto view : views) {
        require(!overlaps(view, scratch_range), "hyper_connection_read: scratch overlaps a view");
    }
    for (int begin = 0; begin < tokens;) {
        const int count   = std::min(layout.chunk, tokens - begin);
        const auto offset = static_cast<std::size_t>(begin);
        launch_read(bf16(residual) + offset * F, bf16(weights.norm), planes(weights.down),
                    planes(weights.up), bf16(weights.write),
                    static_cast<Bf16*>(x.data) + offset * H,
                    write ? static_cast<float*>(write_scale.data) + offset * S : nullptr,
                    static_cast<float*>(scratch.data), static_cast<unsigned>(count), stream);
        begin += count;
    }
}

void hyper_connection_inject_read(Tensor& residual, const Tensor& block_output,
                                  const HyperConnectionWeights& weights, Tensor& x,
                                  Tensor& write_scale, DeviceSpan chain, WorkspaceArena& workspace,
                                  hipStream_t stream) {
    const int tokens = residual.ne[2];
    const bool wide  = tokens > kSmallWmmaLimit;
    if (tokens <= kCompactLimit) {
        hyper_connection_inject(residual, block_output, write_scale, residual, stream);
        hyper_connection_read(residual, weights, x, write_scale, workspace, stream);
        return;
    }
    const bool write = weights.write.data != nullptr;
    require(wide || chain.bytes >= kHyperConnectionChainBytes,
            "hyper_connection_inject_read: chain storage");
    std::array<Range, 9> views{tensor_range(residual, DType::BF16, H, S, tokens),
                               tensor_range(weights.norm, DType::BF16, F, 1),
                               fp8_range(weights.down, R, F),
                               fp8_range(weights.up, F, R),
                               tensor_range(x, DType::BF16, H, tokens),
                               tensor_range(block_output, DType::BF16, H, tokens),
                               tensor_range(write_scale, DType::FP32, S, tokens),
                               wide ? Range{} : range(chain.data, kHyperConnectionChainBytes)};
    if (write) views[8] = tensor_range(weights.write, DType::BF16, F, S);
    for (std::size_t i = 0; i < views.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
            require(!overlaps(views[i], views[j]),
                    "hyper_connection_inject_read: overlapping views");
    auto scope                = workspace.scope();
    const auto scratch        = workspace.alloc_bytes(ScratchLayout(tokens).bytes());
    const Range scratch_range = range(scratch.data, scratch.bytes);
    for (auto view : views)
        require(!overlaps(view, scratch_range),
                "hyper_connection_inject_read: scratch overlaps a view");
    if (wide) {
        // Slice by slice, so that a slice's residual is still cached when it is read.
        auto* scales = static_cast<float*>(write_scale.data);
        for (int begin = 0; begin < tokens; begin += kChunk) {
            const auto offset  = static_cast<std::size_t>(begin);
            const int count    = std::min(kChunk, tokens - begin);
            auto* state        = static_cast<Bf16*>(residual.data) + offset * F;
            const auto* output = bf16(block_output) + offset * H;
            auto* mixed        = static_cast<Bf16*>(x.data) + offset * H;
            auto* next         = write ? scales + offset * S : nullptr;
            auto* storage      = static_cast<float*>(scratch.data);
            if (count > kSmallWmmaLimit) {
                launch_wmma<4, kLargeDownSplits>(state, bf16(weights.norm), planes(weights.down),
                                                 planes(weights.up), bf16(weights.write), mixed,
                                                 next, storage, count, stream, output,
                                                 scales + offset * S);
            } else { // a short last slice reads with the compact kernels
                inject_kernel<<<dim3(count, S), 256, 0, stream>>>(
                    reinterpret_cast<const uint4*>(state), reinterpret_cast<const uint4*>(output),
                    scales + offset * S, reinterpret_cast<uint4*>(state), count);
                HIP_CHECK(hipGetLastError());
                launch_read(state, bf16(weights.norm), planes(weights.down), planes(weights.up),
                            bf16(weights.write), mixed, next, storage, count, stream);
            }
            HIP_CHECK(hipGetLastError());
        }
        return;
    }
    ChainArgs a{};
    a.chain        = static_cast<Chain*>(chain.data);
    a.residual     = static_cast<Bf16*>(residual.data);
    a.output       = bf16(block_output);
    a.norm         = bf16(weights.norm);
    a.down         = planes(weights.down);
    a.up           = planes(weights.up);
    a.write        = bf16(weights.write);
    a.x            = static_cast<Bf16*>(x.data);
    a.inject_scale = static_cast<const float*>(write_scale.data);
    a.scale        = write ? static_cast<float*>(write_scale.data) : nullptr;
    a.tokens       = static_cast<unsigned>(tokens);
    if (tokens <= 16)
        launch_chain<1, kSmallDownSplits>(a, static_cast<float*>(scratch.data), stream);
    else
        launch_chain<2, kSmallDownSplits>(a, static_cast<float*>(scratch.data), stream);
}

void hyper_connection_inject(const Tensor& residual, const Tensor& block_output,
                             const Tensor& write_scale, Tensor& residual_out, hipStream_t stream) {
    const int tokens = residual.ne[2];
    require(tokens > 0, "hyper_connection_inject: T must be positive");
    const Range r     = tensor_range(residual, DType::BF16, H, S, tokens);
    const Range y     = tensor_range(block_output, DType::BF16, H, tokens);
    const Range scale = tensor_range(write_scale, DType::FP32, S, tokens);
    const Range out   = tensor_range(residual_out, DType::BF16, H, S, tokens);
    require((r.begin == out.begin || !overlaps(r, out)) && !overlaps(y, out) &&
                !overlaps(scale, out),
            "hyper_connection_inject: illegal output alias");
    inject_kernel<<<dim3(static_cast<unsigned>(std::min(tokens, 65535)), S), 256, 0, stream>>>(
        static_cast<const uint4*>(residual.data), static_cast<const uint4*>(block_output.data),
        static_cast<const float*>(write_scale.data), static_cast<uint4*>(residual_out.data),
        static_cast<unsigned>(tokens));
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops
