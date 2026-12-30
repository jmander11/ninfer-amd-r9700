#include "ops/r9700/linear/a16_projection.h"

#include "core/device.h"
#include "ninfer/ops/a8_projection.h"
#include "ninfer/ops/bf16_projection.h"
#include "ops/r9700/gdn/gdn_projected_decode.h"
#include "ops/r9700/linear/fitq_dense.h"
#include "ops/r9700/linear/fp8_small_t_linear.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/mman.h>

namespace ninfer::ops {
namespace {

using r9700::linear::Fp8RowScaledWeight;

constexpr unsigned kWave       = 32;
constexpr unsigned kSplitK     = 4;
constexpr unsigned kMaxOutputs = 4;

struct Plane {
    void* data;
    unsigned rows;
};

struct Projection {
    const std::uint16_t* x;
    const std::uint16_t* bf16;
    Fp8RowScaledWeight fp8;
    unsigned columns;
    unsigned rows;
    unsigned tokens;
    unsigned count;
    Plane output[kMaxOutputs];
};

using Bf16Fragment = short __attribute__((ext_vector_type(8)));
using F32Fragment  = float __attribute__((ext_vector_type(8)));
using PackedBf16   = unsigned __attribute__((ext_vector_type(4)));
using PackedFp8    = unsigned __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float widen_bf16(unsigned short word) {
    return __builtin_bit_cast(float, static_cast<unsigned>(word) << 16U);
}

__device__ __forceinline__ Bf16Fragment load_bf16(const std::uint16_t* ptr) {
    return *reinterpret_cast<const Bf16Fragment*>(ptr);
}

// E4M3FN (including subnormals) widens exactly to BF16. ROCm 10's gfx1201 lowering of
// __builtin_amdgcn_cvt_pk_f32_fp8 can use the first result register for both elements.
// Declare the instruction's two-VGPR result explicitly and pack both high halfwords.
template <bool Upper>
__device__ __forceinline__ unsigned long long fp8_pair_to_f32(unsigned code) {
    unsigned long long fp32;
    if constexpr (Upper) {
        asm("v_cvt_pk_f32_fp8_e64 %0, %1 op_sel:[1,0]" : "=v"(fp32) : "v"(code));
    } else {
        asm("v_cvt_pk_f32_fp8_e64 %0, %1" : "=v"(fp32) : "v"(code));
    }
    return fp32;
}

template <bool Upper>
__device__ __forceinline__ unsigned fp8_pair_to_bf16(unsigned code) {
    const auto fp32 = fp8_pair_to_f32<Upper>(code);
    return __builtin_amdgcn_perm(static_cast<unsigned>(fp32 >> 32U), static_cast<unsigned>(fp32),
                                 0x07060302U);
}

// The fused GDN T1 dot uses FP32 FMAs, so packing the exact widened FP8 weights into
// BF16 and unpacking them again is redundant. WMMA still takes the packed representation.
__device__ __forceinline__ F32Fragment load_fp8_f32(const std::uint8_t* ptr) {
    using FloatPair = float __attribute__((ext_vector_type(2)));
    const auto code = *reinterpret_cast<const PackedFp8*>(ptr);
    const auto a    = __builtin_bit_cast(FloatPair, fp8_pair_to_f32<false>(code[0]));
    const auto b    = __builtin_bit_cast(FloatPair, fp8_pair_to_f32<true>(code[0]));
    const auto c    = __builtin_bit_cast(FloatPair, fp8_pair_to_f32<false>(code[1]));
    const auto d    = __builtin_bit_cast(FloatPair, fp8_pair_to_f32<true>(code[1]));
    return {a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}

__device__ __forceinline__ Bf16Fragment widen_weight(Bf16Fragment stored) { return stored; }

__device__ __forceinline__ Bf16Fragment widen_weight(PackedFp8 code) {
    const PackedBf16 w{fp8_pair_to_bf16<false>(code[0]), fp8_pair_to_bf16<true>(code[0]),
                       fp8_pair_to_bf16<false>(code[1]), fp8_pair_to_bf16<true>(code[1])};
    return __builtin_bit_cast(Bf16Fragment, w);
}

// Eight weights as stored.
template <bool Fp8>
__device__ __forceinline__ auto load_stored(const Projection& p, std::size_t offset) {
    if constexpr (Fp8)
        return *reinterpret_cast<const PackedFp8*>(p.fp8.codes + offset);
    else
        return load_bf16(p.bf16 + offset);
}

template <bool Fp8>
__device__ __forceinline__ Bf16Fragment load_weight(const Projection& p, std::size_t offset) {
    return widen_weight(load_stored<Fp8>(p, offset));
}

struct Destination {
    void* data;
    unsigned rows;
    unsigned first_row;
};

// Each store tile is wholly in one plane, including the physical Q|K|gate|V split. Select
// the plane by the uniform CTA row base, not by per-element stores or a later scatter.
template <bool Split>
__device__ __forceinline__ Destination destination(const Projection& p, unsigned row_base) {
    unsigned first = 0;
    if constexpr (Split) {
        for (unsigned i = 0; i + 1U < p.count; ++i) {
            const Plane plane = p.output[i];
            if (row_base < first + plane.rows) return {plane.data, plane.rows, first};
            first += plane.rows;
        }
        const Plane last = p.output[p.count - 1U];
        return {last.data, last.rows, first};
    } else {
        return {p.output[0].data, p.rows, 0U};
    }
}

template <bool Fp8>
__device__ __forceinline__ float row_scale(const Projection& p, unsigned row) {
    if constexpr (Fp8) return p.fp8.scales[row];
    return 1.0F;
}

template <bool Fp32>
__device__ __forceinline__ void store(Destination out, unsigned row, unsigned token, float value) {
    const std::size_t i = static_cast<std::size_t>(token) * out.rows + (row - out.first_row);
    if constexpr (Fp32) {
        static_cast<float*>(out.data)[i] = value;
    } else {
        static_cast<hip_bfloat16*>(out.data)[i] = hip_bfloat16(value);
    }
}

// One wave per output row; T=2 reuses each weight fragment for both columns.
template <bool Fp8, unsigned Tokens, bool DirectFp8 = false>
__device__ __forceinline__ void gemv_reduce(const Projection& p, unsigned row, unsigned lane,
                                            float (&sum)[Tokens]) {
    static_assert(!DirectFp8 || (Fp8 && Tokens == 1));
    for (unsigned k = lane * 8U; k < p.columns; k += kWave * 8U) {
        const auto offset = static_cast<std::size_t>(row) * p.columns + k;
        if constexpr (DirectFp8) {
            const auto w = load_fp8_f32(p.fp8.codes + offset);
            const auto x = load_bf16(p.x + k);
#pragma unroll
            for (unsigned i = 0; i < 8U; ++i) sum[0] = fmaf(w[i], widen_bf16(x[i]), sum[0]);
        } else {
            const auto w = load_weight<Fp8>(p, offset);
#pragma unroll
            for (unsigned t = 0; t < Tokens; ++t) {
                const auto x = load_bf16(p.x + t * p.columns + k);
#pragma unroll
                for (unsigned i = 0; i < 8U; ++i)
                    sum[t] = fmaf(widen_bf16(w[i]), widen_bf16(x[i]), sum[t]);
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) {
#pragma unroll
        for (unsigned delta = kWave / 2U; delta > 0; delta /= 2U)
            sum[t] += __shfl_down(sum[t], delta, kWave);
    }
}

template <bool Fp8, bool Fp32, bool Split, unsigned Tokens>
__global__ __launch_bounds__(4 * kWave) void gemv(Projection p) {
    const unsigned row_base = blockIdx.x * 4U;
    const unsigned row      = row_base + threadIdx.x / kWave;
    const unsigned lane     = threadIdx.x % kWave;
    float sum[Tokens]{};
    gemv_reduce<Fp8>(p, row, lane, sum);
    if (lane != 0U) return;
    const auto out    = destination<Split>(p, row_base);
    const float scale = row_scale<Fp8>(p, row);
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t) store<Fp32>(out, row, t, sum[t] * scale);
}

__global__ __launch_bounds__(4 * kWave) void gdn_decode(Projection p,
                                                        r9700::gdn::ProjectedDecode conv) {
    constexpr unsigned channels = r9700::gdn::kChannels;
    const unsigned row_base     = blockIdx.x * 4U;
    const unsigned row          = row_base + threadIdx.x / kWave;
    const unsigned lane         = threadIdx.x % kWave;
    float sum[1]{};
    gemv_reduce<true, 1, true>(p, row, lane, sum);
    if (lane != 0U) return;
    const auto out     = destination<true>(p, row_base);
    const auto current = hip_bfloat16(sum[0] * row_scale<true>(p, row));
    auto* y            = static_cast<hip_bfloat16*>(out.data) + (row - out.first_row);
    if (row_base >= channels) {
        *y = current;
        return;
    }
    const int initial = conv.initial == nullptr ? 0 : *conv.initial;
    const int dest    = conv.destination == nullptr ? 0 : *conv.destination;
    if (initial < 0 || initial >= conv.slots || dest < 0 || dest >= conv.slots ||
        (conv.valid != nullptr && *conv.valid != 1)) {
        *y = hip_bfloat16(NAN);
        return;
    }
    const auto* history = conv.histories + static_cast<std::size_t>(initial) * (3 * channels) + row;
    const auto h0 = history[0], h1 = history[channels], h2 = history[2 * channels];
    float value = fmaf(float(conv.taps[row]), float(h0), 0.0F);
    value       = fmaf(float(conv.taps[channels + row]), float(h1), value);
    value       = fmaf(float(conv.taps[2 * channels + row]), float(h2), value);
    value       = fmaf(float(conv.taps[3 * channels + row]), float(current), value);
    *y          = hip_bfloat16(value / (1.0F + expf(-value)));
    if (conv.snapshots != nullptr) {
        auto* snapshot     = conv.snapshots + static_cast<std::size_t>(dest) * (3 * channels) + row;
        snapshot[0]        = h1;
        snapshot[channels] = h2;
        snapshot[2 * channels] = current;
    }
    if (conv.record != nullptr) conv.record[row] = current;
}

// Like the existing row-scaled small-T tile, each wave independently covers one K quarter.
// Here the WMMA operands are A16 (BF16 activations and exactly widened codes), not an A8 image.
template <bool Fp8, bool Fp32, bool Split>
__global__ __launch_bounds__(kSplitK* kWave) void small_tile(Projection p) {
    __shared__ F32Fragment partial[kSplitK - 1U][kWave];
    const unsigned lane     = threadIdx.x % kWave;
    const unsigned wave     = threadIdx.x / kWave;
    const unsigned axis     = lane % 16U;
    const unsigned half     = lane / 16U;
    const unsigned row_base = blockIdx.x * 16U;
    const unsigned row      = row_base + axis;
    const auto* x_row       = p.x + (axis < p.tokens ? axis * p.columns : 0U);
    const std::size_t w_row = static_cast<std::size_t>(row) * p.columns;
    const unsigned length   = p.columns / kSplitK;
    const unsigned end      = (wave + 1U) * length;
    F32Fragment accum{};
    for (unsigned base = wave * length; base < end; base += 64U) {
#pragma unroll
        for (unsigned step = 0; step < 4U; ++step) {
            const unsigned k = base + step * 16U + half * 8U;
            const auto x     = axis < p.tokens ? load_bf16(x_row + k) : Bf16Fragment{};
            const auto w     = load_weight<Fp8>(p, w_row + k);
            accum            = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x, w, accum);
        }
    }
    if (wave > 0U) partial[wave - 1U][lane] = accum;
    __syncthreads();
    if (wave != 0U) return;
    const auto out    = destination<Split>(p, row_base);
    const float scale = row_scale<Fp8>(p, row);
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        const unsigned token = half * 8U + j;
        if (token < p.tokens) {
            float sum = accum[j];
#pragma unroll
            for (unsigned q = 0; q < kSplitK - 1U; ++q) sum += partial[q][lane][j];
            store<Fp32>(out, row, token, sum * scale);
        }
    }
}

// Compact verify widths. A workgroup owns 16 weight rows and up to four 16-token tiles; each wave
// streams one K share. A lane reads 32 consecutive K of its row and tokens per 64-K step, so a
// step is a few wide loads instead of eight narrow ones, and the next group of steps is in flight
// while the current one multiplies. Decoded weights serve all token tiles from registers. The
// fragment order only permutes the terms of the FP32 K sum.
template <bool Fp8, unsigned Tiles>
struct StreamStep {
    PackedBf16 w[Fp8 ? 2 : 4];
    PackedBf16 x[Tiles][4];

    __device__ __forceinline__ Bf16Fragment weight(unsigned i) const {
        if constexpr (Fp8) {
            const unsigned lo = w[i / 2U][i % 2U * 2U], hi = w[i / 2U][i % 2U * 2U + 1U];
            const PackedBf16 v{fp8_pair_to_bf16<false>(lo), fp8_pair_to_bf16<true>(lo),
                               fp8_pair_to_bf16<false>(hi), fp8_pair_to_bf16<true>(hi)};
            return __builtin_bit_cast(Bf16Fragment, v);
        } else {
            return __builtin_bit_cast(Bf16Fragment, w[i]);
        }
    }
};

template <bool Fp8, bool Fp32, bool Split, unsigned Tiles, unsigned Shares>
__global__ __launch_bounds__(Shares* kWave) void streamed(Projection p) {
    constexpr unsigned Ahead = Tiles == 1U ? 2U : 1U;
    __shared__ F32Fragment partial[Shares - 1U][Tiles][kWave];
    const unsigned lane       = threadIdx.x % kWave;
    const unsigned wave       = threadIdx.x / kWave;
    const unsigned axis       = lane % 16U;
    const unsigned half       = lane / 16U;
    const unsigned row_base   = blockIdx.y * 16U;
    const unsigned row        = row_base + axis;
    const unsigned token_base = blockIdx.x * (Tiles * 16U);
    const unsigned steps      = p.columns / Shares / 64U;
    const unsigned k0         = wave * steps * 64U + half * 32U;
    const std::size_t w_first = static_cast<std::size_t>(row) * p.columns + k0;
    const auto load           = [&](unsigned step) {
        StreamStep<Fp8, Tiles> s;
        const std::size_t at = w_first + step * 64U;
        const auto* w        = Fp8 ? reinterpret_cast<const PackedBf16*>(p.fp8.codes + at)
                                   : reinterpret_cast<const PackedBf16*>(p.bf16 + at);
#pragma unroll
        for (unsigned i = 0; i < (Fp8 ? 2U : 4U); ++i) s.w[i] = w[i];
#pragma unroll
        for (unsigned tile = 0; tile < Tiles; ++tile) {
            const unsigned t = token_base + tile * 16U + axis;
            const auto* x    = reinterpret_cast<const PackedBf16*>(
                p.x + static_cast<std::size_t>(t) * p.columns + k0 + step * 64U);
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) s.x[tile][i] = t < p.tokens ? x[i] : PackedBf16{};
        }
        return s;
    };
    F32Fragment accum[Tiles]{};
    StreamStep<Fp8, Tiles> now[Ahead];
#pragma unroll
    for (unsigned a = 0; a < Ahead; ++a) now[a] = load(a);
    const auto consume = [&] {
#pragma unroll
        for (unsigned a = 0; a < Ahead; ++a) {
#pragma unroll
            for (unsigned i = 0; i < 4U; ++i) {
                const auto w = now[a].weight(i);
#pragma unroll
                for (unsigned tile = 0; tile < Tiles; ++tile)
                    accum[tile] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        __builtin_bit_cast(Bf16Fragment, now[a].x[tile][i]), w, accum[tile]);
            }
        }
    };
    for (unsigned step = Ahead; step < steps; step += Ahead) {
        StreamStep<Fp8, Tiles> next[Ahead];
#pragma unroll
        for (unsigned a = 0; a < Ahead; ++a) next[a] = load(step + a);
        consume();
#pragma unroll
        for (unsigned a = 0; a < Ahead; ++a) now[a] = next[a];
    }
    consume();
#pragma unroll
    for (unsigned tile = 0; tile < Tiles; ++tile)
        if (wave > 0U) partial[wave - 1U][tile][lane] = accum[tile];
    __syncthreads();
    if (wave != 0U) return;
    const auto out    = destination<Split>(p, row_base);
    const float scale = row_scale<Fp8>(p, row);
#pragma unroll
    for (unsigned tile = 0; tile < Tiles; ++tile) {
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const unsigned token = token_base + tile * 16U + half * 8U + j;
            if (token < p.tokens) {
                float sum = accum[tile][j];
#pragma unroll
                for (unsigned q = 0; q < Shares - 1U; ++q) sum += partial[q][tile][lane][j];
                store<Fp32>(out, row, token, sum * scale);
            }
        }
    }
}

template <bool Fp8, bool Fp32, bool Split>
void launch_streamed(const Projection& p, hipStream_t stream) {
    const auto with = [&]<unsigned Tiles, unsigned Shares>() {
        hipLaunchKernelGGL((streamed<Fp8, Fp32, Split, Tiles, Shares>),
                           dim3((p.tokens + Tiles * 16U - 1U) / (Tiles * 16U), p.rows / 16U),
                           dim3(Shares * kWave), 0, stream, p);
    };
    const auto tiles = [&]<unsigned Shares>() {
        if (p.tokens <= 16U)
            with.template operator()<1U, Shares>();
        else if (p.tokens <= 32U)
            with.template operator()<2U, Shares>();
        else if (p.tokens <= 48U || p.tokens > 64U)
            with.template operator()<3U, Shares>();
        else
            with.template operator()<4U, Shares>();
    };
    // Few row blocks or a long K need more shares to occupy the card.
    if (p.columns == 4096U || p.rows <= 512U)
        tiles.template operator()<8U>();
    else
        tiles.template operator()<4U>();
}

// Same wave32 BF16 fragment map and padded K64 LDS layout as the Vision BF16 tile.
// Stage each input/weight once per tile; share decoded weights across token waves.
template <bool Fp8, bool Fp32, bool Split, unsigned TileT>
__global__ __launch_bounds__(TileT / 16U * 4U * kWave) void tiled(Projection p) {
    constexpr unsigned TileN   = 64;
    constexpr unsigned TileK   = 64;
    constexpr unsigned Chunks  = TileK / 8U;
    constexpr unsigned Threads = TileT / 16U * 4U * kWave;
    __shared__ Bf16Fragment input_tile[TileT][Chunks + 1U];
    __shared__ Bf16Fragment weight_tile[TileN][Chunks + 1U];
    const unsigned thread     = threadIdx.x;
    const unsigned wave       = thread / kWave;
    const unsigned axis       = thread % 16U;
    const unsigned half       = thread % kWave / 16U;
    const unsigned row_base   = blockIdx.x * TileN;
    const unsigned token_base = blockIdx.y * TileT;
    const unsigned row        = wave % 4U * 16U + axis;
    const unsigned input_row  = wave / 4U * 16U;
    F32Fragment accum{};
    for (unsigned base = 0; base < p.columns; base += TileK) {
        for (unsigned i = thread; i < TileN * Chunks; i += Threads) {
            const unsigned r = i / Chunks;
            const unsigned k = base + i % Chunks * 8U;
            weight_tile[r][i % Chunks] =
                row_base + r < p.rows
                    ? load_weight<Fp8>(p, static_cast<std::size_t>(row_base + r) * p.columns + k)
                    : Bf16Fragment{};
        }
        for (unsigned i = thread; i < TileT * Chunks; i += Threads) {
            const unsigned t = i / Chunks;
            const unsigned k = base + i % Chunks * 8U;
            input_tile[t][i % Chunks] =
                token_base + t < p.tokens
                    ? load_bf16(p.x + static_cast<std::size_t>(token_base + t) * p.columns + k)
                    : Bf16Fragment{};
        }
        __syncthreads();
#pragma unroll
        for (unsigned step = 0; step < TileK / 16U; ++step) {
            const unsigned k = step * 2U + half;
            accum            = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                input_tile[input_row + axis][k], weight_tile[row][k], accum);
        }
        __syncthreads();
    }
    const unsigned n = row_base + row;
    if (n >= p.rows) return;
    const auto out    = destination<Split>(p, row_base);
    const float scale = row_scale<Fp8>(p, n);
#pragma unroll
    for (unsigned j = 0; j < 8U; ++j) {
        const unsigned t = token_base + input_row + half * 8U + j;
        if (t < p.tokens) store<Fp32>(out, n, t, accum[j] * scale);
    }
}

// tiled for wide panels: the same products in the same order, so the same bits. A wave holds four
// result tiles, which uses each staged fragment twice, and the next slice is read from memory
// while this one multiplies. A block is TileN rows by TileT tokens; each wave owns 32 rows of a
// quarter of the tokens. More rows a block means fewer reads of the same inputs: 256 rows pay off
// from about 2,048 tokens on matrices with thousands of rows, and cost time on small ones.
constexpr unsigned kPanelMinTokens  = 256;
constexpr unsigned kPanelTallTokens = 2048, kPanelTallRows = 2048;

template <bool Fp8, bool Fp32, bool Split, unsigned TileN = 64, unsigned TileT = 128,
          unsigned TileK = 64>
__global__ __launch_bounds__(TileN * 4U) void paneled(Projection p) {
    constexpr unsigned Chunks = TileK / 8U, Threads = TileN * 4U, RowGroups = TileN / 32U,
                       Panels  = TileT / 64U;
    constexpr unsigned Weights = TileN * Chunks / Threads, Inputs = TileT * Chunks / Threads;
    static_assert(Weights * Threads == TileN * Chunks && Inputs * Threads == TileT * Chunks);
    __shared__ Bf16Fragment input_tile[TileT][Chunks + 1U];
    __shared__ Bf16Fragment weight_tile[TileN][Chunks + 1U];
    const unsigned thread     = threadIdx.x;
    const unsigned wave       = thread / kWave;
    const unsigned axis       = thread % 16U;
    const unsigned half       = thread % kWave / 16U;
    const unsigned row_base   = blockIdx.x * TileN;
    const unsigned token_base = blockIdx.y * TileT;
    const unsigned first_row  = wave % RowGroups * 32U + axis;
    const unsigned first_in   = wave / RowGroups * (Panels * 16U);
    decltype(load_stored<Fp8>(p, 0)) stored[Weights];
    Bf16Fragment input[Inputs];
    const auto fetch = [&](unsigned base) {
#pragma unroll
        for (unsigned q = 0; q < Weights; ++q) {
            const unsigned i = thread + q * Threads, r = min(row_base + i / Chunks, p.rows - 1U);
            stored[q] = load_stored<Fp8>(p, static_cast<std::size_t>(r) * p.columns + base +
                                                i % Chunks * 8U);
        }
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q) {
            const unsigned i = thread + q * Threads,
                           t = min(token_base + i / Chunks, p.tokens - 1U);
            input[q] =
                load_bf16(p.x + static_cast<std::size_t>(t) * p.columns + base + i % Chunks * 8U);
        }
    };
    F32Fragment accum[Panels][2]{};
    fetch(0);
    for (unsigned base = 0; base < p.columns; base += TileK) {
#pragma unroll
        for (unsigned q = 0; q < Weights; ++q) {
            const unsigned i                    = thread + q * Threads;
            weight_tile[i / Chunks][i % Chunks] = widen_weight(stored[q]);
        }
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q) {
            const unsigned i                   = thread + q * Threads;
            input_tile[i / Chunks][i % Chunks] = input[q];
        }
        __syncthreads();
        // The last slice reads itself again, which keeps the loop free of a branch.
        fetch(base + TileK < p.columns ? base + TileK : base);
#pragma unroll
        for (unsigned step = 0; step < TileK / 16U; ++step) {
            const unsigned k = step * 2U + half;
            const Bf16Fragment w[2]{weight_tile[first_row][k], weight_tile[first_row + 16U][k]};
#pragma unroll
            for (unsigned t = 0; t < Panels; ++t) {
                const Bf16Fragment x = input_tile[first_in + t * 16U + axis][k];
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    accum[t][r] =
                        __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x, w[r], accum[t][r]);
            }
        }
        __syncthreads();
    }
    // A wave's 32 rows lie in one plane: planes are multiples of 64 rows.
    const auto out = destination<Split>(p, row_base + first_row - axis);
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const unsigned n = row_base + first_row + r * 16U;
        if (n >= p.rows) continue;
        const float scale = row_scale<Fp8>(p, n);
#pragma unroll
        for (unsigned t = 0; t < Panels; ++t) {
#pragma unroll
            for (unsigned j = 0; j < 8U; ++j) {
                const unsigned token = token_base + first_in + t * 16U + half * 8U + j;
                if (token < p.tokens) store<Fp32>(out, n, token, accum[t][r][j] * scale);
            }
        }
    }
}

template <bool Fp8, bool Fp32, bool Split, unsigned TileT>
void launch_tiled(const Projection& p, hipStream_t stream) {
    hipLaunchKernelGGL((tiled<Fp8, Fp32, Split, TileT>),
                       dim3((p.rows + 63U) / 64U, (p.tokens + TileT - 1U) / TileT),
                       dim3(TileT / 16U * 4U * kWave), 0, stream, p);
}

template <bool Fp8, bool Fp32, bool Split, bool QualifyTile64 = false>
void launch(const Projection& p, hipStream_t stream) {
    if constexpr (QualifyTile64) {
        if (p.tokens != 64U)
            throw std::invalid_argument("64-token tile qualification requires T=64");
        launch_tiled<Fp8, Fp32, Split, 64>(p, stream);
    } else if (p.tokens == 1U) {
        hipLaunchKernelGGL((gemv<Fp8, Fp32, Split, 1>), dim3(p.rows / 4U), dim3(4U * kWave), 0,
                           stream, p);
    } else if (p.tokens == 2U) {
        hipLaunchKernelGGL((gemv<Fp8, Fp32, Split, 2>), dim3(p.rows / 4U), dim3(4U * kWave), 0,
                           stream, p);
    } else if (p.tokens <= 96U && (p.columns == 2048U || p.columns == 4096U)) {
        launch_streamed<Fp8, Fp32, Split>(p, stream);
    } else if (p.tokens <= 16U) {
        hipLaunchKernelGGL((small_tile<Fp8, Fp32, Split>), dim3(p.rows / 16U),
                           dim3(kSplitK * kWave), 0, stream, p);
    } else if (p.tokens <= 96U) {
        launch_tiled<Fp8, Fp32, Split, 32>(p, stream);
    } else if (p.tokens < kPanelMinTokens) {
        launch_tiled<Fp8, Fp32, Split, 64>(p, stream);
    } else {
        // Wide panels of large matrices: four times the rows a block, so a quarter of the input
        // reads.
        if (p.tokens >= kPanelTallTokens && p.rows >= kPanelTallRows)
            hipLaunchKernelGGL((paneled<Fp8, Fp32, Split, 256>),
                               dim3((p.rows + 255U) / 256U, (p.tokens + 127U) / 128U), dim3(1024),
                               0, stream, p);
        else
            hipLaunchKernelGGL((paneled<Fp8, Fp32, Split, 64>),
                               dim3((p.rows + 63U) / 64U, (p.tokens + 127U) / 128U), dim3(256), 0,
                               stream, p);
    }
    HIP_CHECK(hipGetLastError());
}

// ---- FP8 activations -------------------------------------------------------------------------
struct EncodedInput {
    std::uint8_t* codes; // [T][K] E4M3FN
    float* scales;       // [T]
};

template <unsigned Columns>
__global__ __launch_bounds__(256) void encode_input(const std::uint16_t* x, EncodedInput out,
                                                    unsigned tokens) {
    constexpr unsigned Vectors = Columns / (4U * kWave);
    const unsigned token = blockIdx.x * 8U + threadIdx.x / kWave, lane = threadIdx.x % kWave;
    if (token >= tokens) return;
    const auto* src =
        reinterpret_cast<const PackedFp8*>(x + static_cast<std::size_t>(token) * Columns);
    auto* dst = reinterpret_cast<unsigned*>(out.codes + static_cast<std::size_t>(token) * Columns);
    PackedFp8 raw[Vectors];
    unsigned largest = 0;
#pragma unroll
    for (unsigned i = 0; i < Vectors; ++i) {
        raw[i] = src[i * kWave + lane];
#pragma unroll
        for (int half = 0; half < 2; ++half)
            largest = max(largest, max(raw[i][half] & 0x7fffU, raw[i][half] >> 16U & 0x7fffU));
    }
#pragma unroll
    for (unsigned d = kWave / 2U; d > 0; d /= 2U)
        largest = max(largest, __shfl_xor(largest, d, kWave));
    const float scale = widen_bf16(static_cast<unsigned short>(largest)) / 448.0F;
    if (lane == 0) out.scales[token] = scale;
#pragma unroll
    for (unsigned i = 0; i < Vectors; ++i) {
        unsigned bits = 0;
        if (largest != 0) {
            const auto code = [&](unsigned pair, int half) {
                const float v =
                    widen_bf16(static_cast<unsigned short>(half ? pair >> 16U : pair)) / scale;
                return fminf(448.0F, fmaxf(-448.0F, v));
            };
            bits =
                __builtin_amdgcn_cvt_pk_fp8_f32(code(raw[i][0], 0), code(raw[i][0], 1), 0, false);
            bits =
                __builtin_amdgcn_cvt_pk_fp8_f32(code(raw[i][1], 0), code(raw[i][1], 1), bits, true);
        }
        dst[i * kWave + lane] = bits;
    }
}

// paneled with byte operands: the same tiles and read-ahead, twice the columns a slice.
template <bool Split, unsigned TileN = 64>
__global__ __launch_bounds__(TileN * 4U) void paneled_a8(Projection p, EncodedInput x) {
    constexpr unsigned TileT = 128, TileK = 128, Chunks = TileK / 8U, Threads = TileN * 4U,
                       RowGroups = TileN / 32U;
    constexpr unsigned Weights = TileN * Chunks / Threads, Inputs = TileT * Chunks / Threads;
    __shared__ PackedFp8 input_tile[TileT][Chunks + 1U];
    __shared__ PackedFp8 weight_tile[TileN][Chunks + 1U];
    const unsigned thread     = threadIdx.x;
    const unsigned wave       = thread / kWave;
    const unsigned axis       = thread % 16U;
    const unsigned half       = thread % kWave / 16U;
    const unsigned row_base   = blockIdx.x * TileN;
    const unsigned token_base = blockIdx.y * TileT;
    const unsigned first_row  = wave % RowGroups * 32U + axis;
    const unsigned first_in   = wave / RowGroups * 32U;
    PackedFp8 stored[Weights], input[Inputs];
    const auto fetch = [&](unsigned base) {
#pragma unroll
        for (unsigned q = 0; q < Weights; ++q) {
            const unsigned i = thread + q * Threads, r = min(row_base + i / Chunks, p.rows - 1U);
            stored[q] = *reinterpret_cast<const PackedFp8*>(
                p.fp8.codes + static_cast<std::size_t>(r) * p.columns + base + i % Chunks * 8U);
        }
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q) {
            const unsigned i = thread + q * Threads,
                           t = min(token_base + i / Chunks, p.tokens - 1U);
            input[q]         = *reinterpret_cast<const PackedFp8*>(
                x.codes + static_cast<std::size_t>(t) * p.columns + base + i % Chunks * 8U);
        }
    };
    F32Fragment accum[2][2]{};
    fetch(0);
    for (unsigned base = 0; base < p.columns; base += TileK) {
#pragma unroll
        for (unsigned q = 0; q < Weights; ++q) {
            const unsigned i                    = thread + q * Threads;
            weight_tile[i / Chunks][i % Chunks] = stored[q];
        }
#pragma unroll
        for (unsigned q = 0; q < Inputs; ++q) {
            const unsigned i                   = thread + q * Threads;
            input_tile[i / Chunks][i % Chunks] = input[q];
        }
        __syncthreads();
        fetch(base + TileK < p.columns ? base + TileK : base);
#pragma unroll
        for (unsigned step = 0; step < TileK / 16U; ++step) {
            const unsigned k = step * 2U + half;
            const PackedFp8 a[2]{input_tile[first_in + axis][k],
                                 input_tile[first_in + 16U + axis][k]};
            const PackedFp8 w[2]{weight_tile[first_row][k], weight_tile[first_row + 16U][k]};
#pragma unroll
            for (int t = 0; t < 2; ++t)
#pragma unroll
                for (int r = 0; r < 2; ++r)
                    accum[t][r] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a[t], w[r],
                                                                                       accum[t][r]);
        }
        __syncthreads();
    }
    const auto out = destination<Split>(p, row_base + first_row - axis);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (unsigned j = 0; j < 8U; ++j) {
            const unsigned token = token_base + first_in + t * 16U + half * 8U + j;
            if (token >= p.tokens) continue;
            const float token_scale = x.scales[token];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const unsigned n = row_base + first_row + r * 16U;
                if (n < p.rows)
                    store<false>(out, n, token,
                                 accum[t][r][j] * (row_scale<true>(p, n) * token_scale));
            }
        }
    }
}

#include "ops/r9700/linear/fitq_projection.h"

struct Range {
    std::uintptr_t begin;
    std::uintptr_t end;
};

Range aligned_range(const void* pointer, std::size_t bytes) {
    const auto begin = reinterpret_cast<std::uintptr_t>(pointer);
    if (pointer == nullptr || begin % 16U != 0U ||
        bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::invalid_argument("A16 projection: invalid or unaligned storage");
    }
    return {begin, begin + bytes};
}

bool overlaps(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }

Range matrix(const Tensor& t, DType dtype, std::int32_t ne0, std::int32_t ne1) {
    if (t.dtype != dtype || t.ne[0] != ne0 || t.ne[1] != ne1 || t.ne[2] != 1 || t.ne[3] != 1 ||
        !t.is_contiguous()) {
        throw std::invalid_argument("A16 projection: shape, dtype or contiguous-layout mismatch");
    }
    return aligned_range(t.data, t.bytes());
}

unsigned token_count(const Tensor& x) {
    if (x.ne[1] < 1 || x.ne[1] > 16384)
        throw std::invalid_argument("A16 projection: expected 1 <= T <= 16384");
    return static_cast<unsigned>(x.ne[1]);
}

bool fp8_shape(std::int32_t n, std::int32_t k) {
    switch (k) {
    case 2048:
        // 2048: the MTP stem's hidden and embedding projections.
        return n == 12288 || n == 9216 || n == 2048 || n == 512 || n == 248320;
    case 4096:
        return n == 2048;
    case 8192:
        return n == 256;
    case 256:
        return n == 8192;
    case 512:
        return n == 2048;
    default:
        return false;
    }
}

Projection bind_fp8(const Tensor& x, const Weight& w, std::span<const Tensor> outputs) {
    if (w.qtype != QType::F8E4M3_ROW_F32S || w.layout != QuantLayout::RowScaled || w.ndim != 2U ||
        !fp8_shape(w.n, w.k) || w.shape[0] != w.n || w.shape[1] != w.k ||
        w.padded_shape[0] != w.n || w.padded_shape[1] != w.k || w.group != 0 ||
        w.group_size != 0U || w.qhigh != nullptr || w.high_plane_bytes != 0U ||
        w.scale_dtype != DType::FP32 || w.scale_ne[0] != w.n || w.scale_nb[0] != sizeof(float) ||
        outputs.empty() || outputs.size() > kMaxOutputs) {
        throw std::invalid_argument("linear: unsupported row-scaled FP8 A16 projection");
    }
    const unsigned n              = static_cast<unsigned>(w.n);
    const unsigned k              = static_cast<unsigned>(w.k);
    const unsigned tokens         = token_count(x);
    const std::size_t code_bytes  = static_cast<std::size_t>(n) * k;
    const std::size_t scale_bytes = static_cast<std::size_t>(n) * sizeof(float);
    // At the admitted K extents the canonical 256-byte-aligned scale offset is exactly N*K.
    const Range weight = aligned_range(w.payload, code_bytes + scale_bytes);
    if (w.qdata != w.payload || w.qdata_bytes != code_bytes || w.scale_bytes != scale_bytes ||
        w.payload_bytes != code_bytes + scale_bytes ||
        reinterpret_cast<std::uintptr_t>(w.scales) != weight.begin + code_bytes) {
        throw std::invalid_argument("linear: invalid row-scaled FP8 planes");
    }
    const Range input = matrix(x, DType::BF16, w.k, x.ne[1]);
    if (overlaps(weight, input)) throw std::invalid_argument("linear: input overlaps FP8 weight");
    Projection p{
        static_cast<const std::uint16_t*>(x.data),
        nullptr,
        {static_cast<const std::uint8_t*>(w.qdata), static_cast<const float*>(w.scales), n},
        k,
        n,
        tokens,
        static_cast<unsigned>(outputs.size()),
        {}};
    const bool split = outputs.size() > 1U;
    const auto dtype = !split && outputs[0].dtype == DType::FP32 ? DType::FP32 : DType::BF16;
    unsigned rows    = 0;
    Range ranges[kMaxOutputs]{};
    for (unsigned i = 0; i < p.count; ++i) {
        const auto& y = outputs[i];
        if (y.ne[0] <= 0 || static_cast<unsigned>(y.ne[0]) > n - rows ||
            (split && y.ne[0] % 64 != 0)) {
            throw std::invalid_argument("linear: invalid FP8 output row range");
        }
        ranges[i] = matrix(y, dtype, y.ne[0], x.ne[1]);
        if (overlaps(ranges[i], input) || overlaps(ranges[i], weight))
            throw std::invalid_argument("linear: FP8 output overlaps input or weights");
        for (unsigned j = 0; j < i; ++j) {
            if (overlaps(ranges[i], ranges[j]))
                throw std::invalid_argument("linear: overlapping FP8 outputs");
        }
        p.output[i] = {y.data, static_cast<unsigned>(y.ne[0])};
        rows += p.output[i].rows;
    }
    if (rows != n) throw std::invalid_argument("linear: FP8 outputs must cover all parent rows");
    return p;
}

template <bool QualifyTile64 = false>
void project_fp8(const Tensor& x, const Weight& w, std::span<const Tensor> outputs,
                 hipStream_t stream) {
    const auto p    = bind_fp8(x, w, outputs);
    const bool fp32 = outputs.front().dtype == DType::FP32;
    if (w.fitq_dense != nullptr) {
        if (p.count > 1U)
            launch_fitq<false, true>(p, *w.fitq_dense, stream);
        else if (fp32)
            launch_fitq<true, false>(p, *w.fitq_dense, stream);
        else
            launch_fitq<false, false>(p, *w.fitq_dense, stream);
        return;
    }
    if (p.count > 1U)
        launch<true, false, true, QualifyTile64>(p, stream);
    else if (fp32)
        launch<true, true, false, QualifyTile64>(p, stream);
    else
        launch<true, false, false, QualifyTile64>(p, stream);
}

template <bool QualifyTile64 = false>
void project_bf16(const Tensor& x, const Tensor& w, Tensor& y, hipStream_t stream) {
    const auto rows = w.ne[1];
    const bool bf16 = rows == 128 || rows == 512;
    if (w.ne[0] != 2048 || !(bf16 || rows == 64 || rows == 288 || rows == 2048 || rows == 8192))
        throw std::invalid_argument("bf16_projection: unsupported matrix shape");
    const unsigned tokens = token_count(x);
    const Range weight    = matrix(w, DType::BF16, 2048, rows);
    const Range input     = matrix(x, DType::BF16, 2048, x.ne[1]);
    const Range output    = matrix(y, bf16 ? DType::BF16 : DType::FP32, rows, x.ne[1]);
    if (overlaps(output, weight) || overlaps(output, input))
        throw std::invalid_argument("bf16_projection: output overlaps input or weight");
    const auto n = static_cast<unsigned>(rows);
    const Projection p{static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::uint16_t*>(w.data),
                       {},
                       2048,
                       n,
                       tokens,
                       1,
                       {{y.data, n}}};
    if (bf16)
        launch<false, false, false, QualifyTile64>(p, stream);
    else
        launch<false, true, false, QualifyTile64>(p, stream);
}

} // namespace

namespace {
std::vector<char> read_fitq_dense(const std::string& path, bool header) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const std::size_t size = file ? static_cast<std::size_t>(file.tellg()) : 0U;
    std::uint32_t head[4]{};
    std::uint64_t bytes = 0;
    file.seekg(0);
    if (size < 64U || !file.read(reinterpret_cast<char*>(head), 16) ||
        !file.read(reinterpret_cast<char*>(&bytes), 8) || std::memcmp(head, "NIFITQ2D", 8) != 0 ||
        head[2] != 1U || bytes != size || head[3] > 4096U || size < 64U + 128U * head[3])
        throw std::runtime_error("not a FITQ dense file: " + path);
    std::vector<char> data(header ? 64U + 128U * std::size_t{head[3]} : size);
    file.seekg(0);
    if (!file.read(data.data(), static_cast<std::streamsize>(data.size())))
        throw std::runtime_error("cannot read " + path);
    return data;
}
} // namespace

r9700::linear::FitqDenseFile::FitqDenseFile(std::string path) : path_(std::move(path)) {
    const auto data = read_fitq_dense(path_, true);
    try {
        for (std::size_t at = 64; at < data.size(); at += 128) {
            std::uint32_t n[4];
            std::memcpy(n, data.data() + at + 72, sizeof n);
            if (data[at + 71] != 0 || (n[0] != 2048U && n[0] != 4096U) || n[1] != 128U * n[3] ||
                (n[2] != 36U && n[2] != 40U && n[2] != 44U && n[2] != 48U))
                throw std::runtime_error("unsupported matrix in " + path_);
            const auto [entry, inserted] = matrices_.try_emplace(data.data() + at);
            if (!inserted) throw std::runtime_error("repeated matrix in " + path_);
            auto& m        = entry->second;
            m.scratch      = &scratch_;
            m.rows         = static_cast<std::int32_t>(n[1]);
            m.columns      = static_cast<std::int32_t>(n[0]);
            void* reserved = mmap(nullptr, std::size_t{n[1]} * (n[0] + sizeof(float)), PROT_NONE,
                                  MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
            if (reserved == MAP_FAILED)
                throw std::runtime_error("cannot reserve addresses for " + path_);
            m.address = reserved;
        }
    } catch (...) {
        release();
        throw;
    }
}

r9700::linear::FitqDenseFile::~FitqDenseFile() { release(); }

void r9700::linear::FitqDenseFile::release() noexcept {
    for (const auto& [name, m] : matrices_)
        if (m.address != nullptr)
            (void)munmap(const_cast<void*>(m.address),
                         static_cast<std::size_t>(m.rows) * (m.columns + sizeof(float)));
    matrices_.clear();
}

const r9700::linear::FitqDenseMatrix*
r9700::linear::FitqDenseFile::find(const std::string& name) const {
    const auto it = matrices_.find(name);
    return it == matrices_.end() ? nullptr : &it->second;
}

void r9700::linear::FitqDenseFile::upload() {
    auto data = read_fitq_dense(path_, false);
    DeviceBuffer storage(data.size());
    const auto device = reinterpret_cast<std::uint64_t>(storage.data());
    for (std::size_t i = 0; i < matrices_.size(); ++i) {
        const char* head = data.data() + 64 + 128 * i;
        std::uint32_t n[4];
        std::uint64_t at[2];
        std::memcpy(n, head + 72, sizeof n);
        std::memcpy(at, head + 88, sizeof at);
        if (at[0] + n[0] / 8U > data.size() || at[1] + 32ULL * n[3] > data.size())
            throw std::runtime_error("inconsistent offsets in " + path_);
        for (std::uint32_t b = 0; b < n[3]; ++b) {
            char* block = data.data() + at[1] + 32 * static_cast<std::size_t>(b);
            std::uint64_t pointers[3];
            std::uint32_t place[2];
            std::memcpy(pointers, block, sizeof pointers);
            std::memcpy(place, block + 24, sizeof place);
            if (pointers[0] + 4ULL * ((n[0] / 16U - 1U) * std::uint64_t{place[0]} + 8U * n[2]) >
                    data.size() ||
                pointers[1] + 512U > data.size() ||
                (pointers[2] != 0U && pointers[2] + 16U > data.size()) || place[1] != 128U * b)
                throw std::runtime_error("inconsistent block in " + path_);
            for (auto& pointer : pointers)
                if (pointer != 0U) pointer += device;
            std::memcpy(block, pointers, sizeof pointers);
        }
        matrices_.at(head).packed = {reinterpret_cast<const FitqBlock*>(device + at[1]),
                                     reinterpret_cast<const unsigned*>(device + at[0]),
                                     n[0],
                                     n[1],
                                     n[2],
                                     0U};
    }
    storage.copy_from_host(data.data(), data.size());
    storage_ = std::move(storage);
}

namespace {
struct FitqScratchLayout {
    std::size_t scales, codes, weights;
};

FitqScratchLayout fitq_scratch_layout(unsigned tokens) {
    return {std::size_t{tokens} * 32U * sizeof(float2), std::size_t{tokens} * 4096U,
            tokens >= kFitqExpandFrom ? std::size_t{12288} * 2048U : 0U};
}
} // namespace

std::size_t r9700::linear::FitqDenseFile::scratch_bytes(unsigned tokens) {
    const auto n = fitq_scratch_layout(tokens);
    return n.scales + n.codes + n.weights;
}

void r9700::linear::FitqDenseFile::bind_scratch(DeviceSpan storage, unsigned tokens) {
    scratch_ = {};
    if (storage.data == nullptr) return;
    if (storage.bytes < scratch_bytes(tokens))
        throw std::invalid_argument("FITQ projection: scratch is too small");
    const auto n = fitq_scratch_layout(tokens);
    auto* at     = static_cast<char*>(storage.data);
    scratch_     = {reinterpret_cast<std::int8_t*>(at + n.scales), reinterpret_cast<float2*>(at),
                    n.weights != 0U ? reinterpret_cast<std::uint8_t*>(at + n.scales + n.codes)
                                    : nullptr,
                    tokens};
}

void r9700::linear::validate_fp8_a16_projection(const Tensor& x, const Weight& w,
                                                std::span<const Tensor> outputs) {
    (void)bind_fp8(x, w, outputs);
}

void r9700::linear::fp8_a16_projection(const Tensor& x, const Weight& w,
                                       std::span<const Tensor> outputs, hipStream_t stream) {
    project_fp8(x, w, outputs, stream);
}

void r9700::linear::fp8_a16_projection_tile64(const Tensor& x, const Weight& w,
                                              std::span<const Tensor> outputs, hipStream_t stream) {
    project_fp8<true>(x, w, outputs, stream);
}

std::size_t a8_projection_workspace_bytes(std::int32_t tokens, std::int32_t columns) {
    if (tokens < 1 || tokens > 16384 || (columns != 2048 && columns != 4096))
        throw std::invalid_argument("a8_projection: unsupported panel");
    return static_cast<std::size_t>(tokens) * (static_cast<std::size_t>(columns) + sizeof(float));
}

void a8_projection(const Tensor& x, const Weight& w, std::span<const Tensor> outputs,
                   DeviceSpan scratch, hipStream_t stream) {
    if (w.fitq_dense != nullptr)
        return project_fp8(x, w, outputs, stream); // 8-bit activations of its own
    const auto p     = bind_fp8(x, w, outputs);
    const auto bytes = a8_projection_workspace_bytes(x.ne[1], w.k);
    if (outputs[0].dtype != DType::BF16 || scratch.bytes < bytes)
        throw std::invalid_argument(
            "a8_projection: BF16 outputs and a full workspace are required");
    const Range storage = aligned_range(scratch.data, bytes);
    bool alias          = overlaps(storage, aligned_range(x.data, x.bytes())) ||
                          overlaps(storage, aligned_range(w.payload, w.payload_bytes));
    for (const auto& y : outputs) alias |= overlaps(storage, aligned_range(y.data, y.bytes()));
    if (alias) throw std::invalid_argument("a8_projection: workspace overlaps an operand");
    auto* codes = static_cast<std::uint8_t*>(scratch.data);
    const EncodedInput encoded{
        codes, reinterpret_cast<float*>(codes + static_cast<std::size_t>(p.tokens) * p.columns)};
    const dim3 groups((p.tokens + 7U) / 8U);
    if (p.columns == 2048U)
        hipLaunchKernelGGL((encode_input<2048>), groups, dim3(256), 0, stream, p.x, encoded,
                           p.tokens);
    else
        hipLaunchKernelGGL((encode_input<4096>), groups, dim3(256), 0, stream, p.x, encoded,
                           p.tokens);
    HIP_CHECK(hipGetLastError());
    const bool tall          = p.tokens >= kPanelTallTokens && p.rows >= kPanelTallRows;
    const unsigned tile_rows = tall ? 256U : 64U;
    const dim3 tiles((p.rows + tile_rows - 1U) / tile_rows, (p.tokens + 127U) / 128U),
        threads(tile_rows * 4U);
    if (p.count > 1U) {
        if (tall)
            hipLaunchKernelGGL((paneled_a8<true, 256>), tiles, threads, 0, stream, p, encoded);
        else
            hipLaunchKernelGGL((paneled_a8<true, 64>), tiles, threads, 0, stream, p, encoded);
    } else {
        if (tall)
            hipLaunchKernelGGL((paneled_a8<false, 256>), tiles, threads, 0, stream, p, encoded);
        else
            hipLaunchKernelGGL((paneled_a8<false, 64>), tiles, threads, 0, stream, p, encoded);
    }
    HIP_CHECK(hipGetLastError());
}

void r9700::gdn::fp8_projected_decode(const Tensor& x, const Weight& weight, const Tensor& q,
                                      const Tensor& k, const Tensor& v, const Tensor& z,
                                      ProjectedDecode conv, hipStream_t stream) {
    const Tensor outputs[]{q, k, v, z};
    const auto p = bind_fp8(x, weight, outputs);
    hipLaunchKernelGGL(gdn_decode, dim3(kParentRows / 4U), dim3(4U * kWave), 0, stream, p, conv);
    HIP_CHECK(hipGetLastError());
}

void bf16_projection(const Tensor& x, const Tensor& w, Tensor& y, hipStream_t stream) {
    project_bf16(x, w, y, stream);
}

void r9700::linear::bf16_projection_tile64(const Tensor& x, const Tensor& w, Tensor& y,
                                           hipStream_t stream) {
    project_bf16<true>(x, w, y, stream);
}

} // namespace ninfer::ops
