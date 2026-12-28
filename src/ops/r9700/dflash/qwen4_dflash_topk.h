#pragma once

// Qwen4's aligned full-head selector. No shared dispatch with the 27B shortlist/tree.
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace ninfer::ops::detail {

inline constexpr int kQwen4HeadRows      = 248320;
inline constexpr int kQwen4CandidateRows = 248077;
inline constexpr int kQwen4TopkThreads   = 256;
inline constexpr int kQwen4TopkTile      = 8 * kQwen4TopkThreads;
inline constexpr int kQwen4TopkSplits = (kQwen4CandidateRows + kQwen4TopkTile - 1) / kQwen4TopkTile;
inline constexpr int kQwen4Topk       = 16;
static_assert(kQwen4TopkSplits * kQwen4Topk <= kQwen4TopkTile);

#ifdef __HIPCC__
namespace {

template <class Key>
__device__ __forceinline__ Key compare_exchange(Key key, Key other, bool high) {
    return ((key > other) == high) ? key : other;
}

template <class Key>
__device__ __forceinline__ Key sort_wave(Key key, int lane) {
#    pragma unroll
    for (int width = 2; width <= 32; width *= 2) {
#    pragma unroll
        for (int stride = width / 2; stride > 0; stride /= 2) {
            const Key other = __shfl_xor(key, stride, 32);
            key = compare_exchange(key, other, ((lane & width) == 0) == ((lane & stride) == 0));
        }
    }
    return key;
}

template <class Key>
__device__ __forceinline__ Key merge_wave(Key a, Key b, int lane) {
    const Key mirrored = __shfl(b, 31 - lane, 32);
    Key key            = lane < 16 ? a : mirrored;
#    pragma unroll
    for (int stride = 16; stride > 0; stride /= 2) {
        const Key other = __shfl_xor(key, stride, 32);
        key             = compare_exchange(key, other, (lane & stride) == 0);
    }
    return key;
}

template <class Key>
struct TopkShared {
    Key maxima[8][16];
    Key threshold;
    Key pool[16 * 8];
    int count;
};

// Threshold on the 16th thread maximum. With unique nonzero keys, no more
// than 16 threads (128 entries) survive, even for flat logits or all the
// best logits in one subgroup. Rank the survivors without a second input scan.
template <class Key, class Emit>
__device__ __forceinline__ void tile_top16(const Key (&keys)[8], TopkShared<Key>& shared,
                                           Emit emit) {
    const int tid = static_cast<int>(threadIdx.x), wave = tid / 32, lane = tid % 32;
    Key best = 0;
#    pragma unroll
    for (int i = 0; i < 8; ++i) best = max(best, keys[i]);
    best = sort_wave(best, lane);
    if (lane < 16) shared.maxima[wave][lane] = best;
    if (tid == 0) shared.count = 0;
    __syncthreads();
    if (wave == 0) {
        const int l    = lane % 16;
        const Key a    = merge_wave(shared.maxima[0][l], shared.maxima[1][l], lane);
        const Key b    = merge_wave(shared.maxima[2][l], shared.maxima[3][l], lane);
        const Key c    = merge_wave(shared.maxima[4][l], shared.maxima[5][l], lane);
        const Key d    = merge_wave(shared.maxima[6][l], shared.maxima[7][l], lane);
        const Key left = merge_wave(a, b, lane), right = merge_wave(c, d, lane);
        const Key result = merge_wave(left, right, lane);
        if (lane == 15) shared.threshold = result;
    }
    __syncthreads();
#    pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (keys[i] != 0 && keys[i] >= shared.threshold)
            shared.pool[atomicAdd(&shared.count, 1)] = keys[i];
    }
    __syncthreads();
    // Most tiles reduce to one wave. On clustered/flat logits, use a fixed
    // merge network instead of ranking 128 entries by pairwise comparisons.
    const int count = shared.count;
    if (count <= 32) {
        if (wave == 0) {
            const Key sorted = sort_wave(lane < count ? shared.pool[lane] : Key{0}, lane);
            if (lane < 16) emit(lane, sorted);
        }
    } else {
        if (wave < 4) {
            const Key sorted = sort_wave(tid < count ? shared.pool[tid] : Key{0}, lane);
            if (lane < 16) shared.maxima[wave][lane] = sorted;
        }
        __syncthreads();
        if (wave == 0) {
            const int l      = lane % 16;
            const Key a      = merge_wave(shared.maxima[0][l], shared.maxima[1][l], lane);
            const Key b      = merge_wave(shared.maxima[2][l], shared.maxima[3][l], lane);
            const Key merged = merge_wave(a, b, lane);
            if (lane < 16) emit(lane, merged);
        }
    }
}

// Finite BF16 bits in monotone unsigned order. Both signed zeros tie, and
// we retain the original sign separately (never used to break ties).
__device__ __forceinline__ unsigned logit_order(unsigned bits) {
    if (bits == 0x8000U) bits = 0;
    return bits & 0x8000U ? bits ^ 0xffffU : bits | 0x8000U;
}

__global__ __launch_bounds__(kQwen4TopkThreads) void qwen4_topk_split(const std::uint16_t* logits,
                                                                      unsigned* partial) {
    __shared__ TopkShared<unsigned> shared;
    const int split = static_cast<int>(blockIdx.x), column = static_cast<int>(blockIdx.y);
    const unsigned local = threadIdx.x * 8;
    const unsigned row   = split * kQwen4TopkTile + local;
    uint4 v{};
    if (row < kQwen4CandidateRows) {
        const auto* src = logits + column * kQwen4HeadRows + row;
        v               = *reinterpret_cast<const uint4*>(src);
    }
    const unsigned words[4]{v.x, v.y, v.z, v.w};
    unsigned keys[8];
#    pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned bits  = (words[i / 2] >> (16 * (i % 2))) & 0xffffU;
        const unsigned index = kQwen4TopkTile - 1 - (local + i);
        keys[i] = (row + i < kQwen4CandidateRows && (bits & 0x7f80U) != 0x7f80U)
                      ? (logit_order(bits) * kQwen4TopkTile + index) * 2 + (bits == 0x8000U)
                      : 0;
    }
    auto* dst = partial + (column * kQwen4TopkSplits + split) * kQwen4Topk;
    tile_top16(keys, shared, [&](int rank, unsigned key) { dst[rank] = key; });
}

__global__ __launch_bounds__(kQwen4TopkThreads) void qwen4_topk_merge(const unsigned* partial,
                                                                      float* candidates, int* ids) {
    using Key = unsigned long long;
    __shared__ TopkShared<Key> shared;
    constexpr unsigned kRowBits = 18;
    constexpr unsigned kRowMask = (1U << kRowBits) - 1;
    const int column            = static_cast<int>(blockIdx.x);
    Key keys[8];
#    pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned slot   = threadIdx.x + i * kQwen4TopkThreads;
        const unsigned packed = slot < kQwen4TopkSplits * kQwen4Topk
                                    ? partial[column * kQwen4TopkSplits * kQwen4Topk + slot]
                                    : 0;
        const unsigned order  = packed / (2 * kQwen4TopkTile);
        const unsigned rev    = (packed / 2) % kQwen4TopkTile;
        const unsigned row    = slot / kQwen4Topk * kQwen4TopkTile + kQwen4TopkTile - 1 - rev;
        keys[i] = packed == 0 ? 0
                              : ((static_cast<Key>(order) << kRowBits) + (kRowMask - row)) * 2 +
                                    (packed & 1U);
    }
    tile_top16(keys, shared, [&](int rank, Key key) {
        const unsigned order = static_cast<unsigned>(key >> (kRowBits + 1));
        const unsigned bits  = key & 1U ? 0x8000U : order ^ (order & 0x8000U ? 0x8000U : 0xffffU);
        const int dst        = column * kQwen4Topk + rank;
        candidates[dst]      = key != 0 ? __uint_as_float(bits << 16) : -INFINITY;
        ids[dst] = key != 0 ? static_cast<int>(kRowMask - ((key >> 1) & kRowMask)) : rank;
    });
}

} // namespace
#endif
} // namespace ninfer::ops::detail
