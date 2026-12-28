#include "ninfer/ops/hyper_connection.h"

#include "core/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int H                   = kQwen4HyperConnection.hidden;
constexpr int F                   = kQwen4HyperConnection.flat();
constexpr int S                   = kHyperConnectionStreams;
constexpr int R                   = kQwen4HyperConnection.rank;
constexpr int kWave               = 32;
constexpr int kCompactLimit       = 2;
constexpr int kChunk              = 1024;
constexpr int kSmallWmmaLimit     = 96;
constexpr int kSmallDownSplits    = 16;
constexpr int kLargeDownSplits    = 8;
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
template <int Threads>
__device__ void prepare_meta(const Bf16* residual, const Bf16* norm, const Bf16* write,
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
        const auto r =
            __builtin_bit_cast(Bf16Word, *reinterpret_cast<const uint4*>(residual + t * F + d));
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

__device__ __forceinline__ B16x8 widen_codes(const std::uint8_t* p) {
    const auto code = *reinterpret_cast<const U32x2*>(p);
    return __builtin_bit_cast(B16x8,
                              (U32x4{widen_pair<false>(code[0]), widen_pair<true>(code[0]),
                                     widen_pair<false>(code[1]), widen_pair<true>(code[1])}));
}

struct Accumulator {
    F32x8 dot{};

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

__device__ __forceinline__ F16x8 half_codes(const std::uint8_t* p) {
    const auto code = *reinterpret_cast<const U32x2*>(p);
    return __builtin_bit_cast(F16x8, (U32x4{half_pair<false>(code[0]), half_pair<true>(code[0]),
                                            half_pair<false>(code[1]), half_pair<true>(code[1])}));
}

struct HalfAccumulator {
    F32x8 dot{};

    __device__ __forceinline__ void project(Split16 a, F16x8 w) {
        dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(F16x8, a.hi), w,
                                                               dot);
        dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(__builtin_bit_cast(F16x8, a.lo), w,
                                                               dot);
    }

    __device__ __forceinline__ F32x8 sum() const { return dot; }
};

template <int Tiles, int Splits>
__global__ __launch_bounds__(128) void down_wmma(const Bf16* residual, const Bf16* norm, Fp8 down,
                                                 const Bf16* write, float* partial, float* inverse,
                                                 float* write_partial, unsigned tokens) {
    constexpr unsigned TileK   = 64;
    constexpr unsigned Stride  = TileK / 8;
    constexpr unsigned TileT   = Tiles * 16;
    constexpr unsigned TileN   = 64;
    const unsigned token_tiles = (tokens + TileT - 1) / TileT;
    const unsigned dot_blocks  = (R / TileN) * token_tiles * Splits;
    if (blockIdx.x >= dot_blocks) {
        prepare_meta<128>(residual, norm, write, inverse, write_partial, blockIdx.x - dot_blocks);
        return;
    }
    __shared__ B16x8 weights[TileN][Stride + 1];
    __shared__ Split16 inputs[TileT][Stride + 1];
    const unsigned tid      = threadIdx.x;
    const unsigned axis     = tid % 16;
    const unsigned half     = tid % kWave / 16;
    const unsigned row0     = blockIdx.x % (R / TileN) * TileN;
    const unsigned tile_id  = blockIdx.x / (R / TileN);
    const unsigned split_id = tile_id % Splits;
    const unsigned first    = tile_id / Splits * TileT;
    const unsigned row      = tid / kWave * 16 + axis;
    const unsigned start    = split_id * (F / Splits);
    Accumulator acc[Tiles]{};
    for (unsigned k0 = start; k0 < start + F / Splits; k0 += TileK) {
#pragma nounroll
        for (unsigned i = tid; i < TileN * Stride; i += 128) {
            const unsigned r       = i / Stride;
            const unsigned k       = k0 + i % Stride * 8;
            weights[r][i % Stride] = widen_codes(down.codes + (row0 + r) * F + k);
        }
#pragma nounroll
        for (unsigned i = tid; i < TileT * Stride; i += 128) {
            const unsigned t = first + i / Stride;
            const unsigned k = k0 + i % Stride * 8;
            Split16 packed{};
            if (t < tokens) {
                const auto r = __builtin_bit_cast(
                    Bf16Word, *reinterpret_cast<const uint4*>(residual + t * F + k));
                const auto g =
                    __builtin_bit_cast(Bf16Word, *reinterpret_cast<const uint4*>(norm + k));
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float v = float(r.elems[e]);
                    short hi, lo;
                    split(fmaf(v, float(g.elems[e]), v), hi, lo);
                    packed.hi[e] = hi;
                    packed.lo[e] = lo;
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

template <int Splits>
__global__ __launch_bounds__(32) void finish_down(Fp8 down, const float* partial,
                                                  const float* inverse, const float* write_partial,
                                                  Split16* latent, int* latent_exponent,
                                                  float* scale) {
    const unsigned t = blockIdx.x;
    const unsigned j = threadIdx.x;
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
    alignas(16) __shared__ short stage[2][R];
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
    latent[(t / 16 * (R / 8) + j) * 16 + t % 16] = {hi[j], lo[j]};
    if (scale && j < S) {
        float v = 0.0F;
#pragma unroll
        for (int s = 0; s < S; ++s)
            v = fmaf(write_partial[(t * S + s) * S + j], inverse[t * S + s], v);
        scale[t * S + j] = 2.0F * sigmoid(v * 0.25F);
    }
}

// A wave owns one stream of 16 features. Keep gates private and exchange only
// their FP32 products for the four-stream mix, then round once at the output.
template <int Tiles>
__global__ __launch_bounds__(128) void up_wmma(const Bf16* residual, const Bf16* norm, Fp8 up,
                                               const Split16* latent, const float* inverse,
                                               const int* latent_exponent, Bf16* x,
                                               unsigned tokens) {
    __shared__ float mix[S - 1][Tiles * 16][16];
    const unsigned axis  = threadIdx.x % 16;
    const unsigned half  = threadIdx.x % kWave / 16;
    const unsigned s     = threadIdx.x / kWave;
    const unsigned d     = blockIdx.x * 16 + axis;
    const unsigned row   = s * H + d;
    const unsigned first = blockIdx.y * (Tiles * 16);
    const float gamma    = float(norm[row]);
    const float scale    = up.scales[row];
    const float mantissa = __builtin_amdgcn_frexp_mantf(scale);
    const int exponent   = __builtin_amdgcn_frexp_expf(scale);
    HalfAccumulator acc[Tiles]{};
    F32x8 mixed[Tiles]{};
    for (unsigned k0 = 0; k0 < R; k0 += 64) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            const unsigned k = k0 + step * 16 + half * 8;
            const auto w     = half_codes(up.codes + row * R + k);
#pragma unroll
            for (int tile = 0; tile < Tiles; ++tile) {
                const unsigned t = first + tile * 16 + axis;
                const auto a =
                    t < tokens ? latent[(t / 16 * (R / 8) + k / 8) * 16 + t % 16] : Split16{};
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

template <int Tiles, int Splits>
void launch_wmma(const Bf16* residual, const Bf16* norm, Fp8 down, Fp8 up, const Bf16* write,
                 Bf16* x, float* scale, float* scratch, unsigned count, hipStream_t stream) {
    auto* latent          = reinterpret_cast<Split16*>(scratch);
    auto* partial         = reinterpret_cast<float*>(latent + ((count + 15) / 16 * 16) * (R / 8));
    auto* inverse         = partial + count * Splits * R;
    auto* write_partial   = inverse + count * S;
    auto* latent_exponent = reinterpret_cast<int*>(write_partial + count * S * S);
    const unsigned tiles  = (count + Tiles * 16 - 1) / (Tiles * 16);
    down_wmma<Tiles, Splits><<<R / 64 * tiles * Splits + count * S, 128, 0, stream>>>(
        residual, norm, down, write, partial, inverse, write_partial, count);
    HIP_CHECK(hipGetLastError());
    finish_down<Splits><<<count, 32, 0, stream>>>(down, partial, inverse, write_partial, latent,
                                                  latent_exponent, scale);
    HIP_CHECK(hipGetLastError());
    constexpr int up_tiles = Splits == kLargeDownSplits ? 4 : Tiles;
    up_wmma<up_tiles>
        <<<dim3(H / 16, (count + up_tiles * 16 - 1) / (up_tiles * 16)), 128, 0, stream>>>(
            residual, norm, up, latent, inverse, latent_exponent, x, count);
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
        launch_wmma<2, kLargeDownSplits>(residual, norm, down, up, write, x, scale, scratch, count,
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
