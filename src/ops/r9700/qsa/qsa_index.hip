#include "ninfer/ops/qsa.h"

#include "core/device.h"
#include "ops/r9700/kv/fp8_int4_kv_append.h"
#include "ops/r9700/qsa/qsa_rope.h"
#include "ops/r9700/qsa/qsa_validation.h"

#include <hip/hip_bfloat16.h>

namespace ninfer::ops {
namespace {

using namespace qsa_detail;
using namespace r9700::kv;
constexpr int kWave    = 32;
constexpr int kDim     = kQsaIndexHeadDim;
constexpr int kHeads   = kQsaIndexQueryHeads;
constexpr int kQuery   = kHeads * kDim;
constexpr int kPage    = kPagedKVPageSize;
constexpr int kBlock   = kQsaBlockTokens;
constexpr int kThreads = 256, kWaves = kThreads / kWave;
constexpr int kRadix              = 256;
constexpr int kSelectTile         = 4096;
constexpr int kScratchAlignment   = 256;
constexpr std::size_t kScoreBytes = 64U << 20;
constexpr int kPanelQueries = 64, kPanelKeys = 128, kPanelThreads = 512;
constexpr int kDecodeKeys = 64;

constexpr int ceil_div(int n, int d) { return (n + d - 1) / d; }

struct Threshold {
    unsigned key;
    int rank; // one-based rank still sought within key's decided prefix
};

struct TileCount {
    int above, equal;
};

struct Plan {
    int budget, blocks, queries, slab, tiles;
    std::size_t score_offset, hist_offset, tile_offset, threshold_offset, bytes;
};

Plan plan(int width, int rows, int max_visible, QsaSelectBudget budget) {
    const auto k = static_cast<int>(budget);
    if (!qsa_append_shape_supported(width, rows) || max_visible < 1 ||
        max_visible > kQsaMaximumContext || (k != 512 && k != 1024 && k != 2048)) {
        throw std::invalid_argument("QSA index panel, context or budget is invalid");
    }
    Plan p{.budget           = k,
           .blocks           = max_visible / kBlock,
           .queries          = width * rows,
           .slab             = 0,
           .tiles            = 0,
           .score_offset     = 0,
           .hist_offset      = 0,
           .tile_offset      = 0,
           .threshold_offset = 0,
           .bytes            = 0};
    if (p.blocks <= k) return p;
    const auto row_bytes = p.blocks * sizeof(float);
    p.slab               = std::min(p.queries, static_cast<int>(kScoreBytes / row_bytes));
    // All full slabs of a prefill panel consist of whole query tiles. At native context
    // even the smallest multi-slab chunk holds at least 64 queries.
    if (width > kQsaMaximumVerifyWidth && p.slab < p.queries)
        p.slab = (p.slab / kPanelQueries) * kPanelQueries;
    // A shorter envelope can hold more queries per slab, so tiled selector
    // metadata can make total scratch peak before the maximum context.
    p.tiles        = ceil_div(p.blocks, kSelectTile);
    p.score_offset = p.queries * kQuery * sizeof(float);
    p.hist_offset  = p.score_offset + p.slab * row_bytes;
    if (p.tiles == 1) {
        p.bytes = p.hist_offset; // the selector keeps its digits and cutoff in LDS
        return p;
    }
    p.tile_offset      = p.hist_offset + p.slab * p.tiles * kRadix * sizeof(int);
    p.threshold_offset = p.tile_offset + p.slab * p.tiles * sizeof(TileCount);
    p.bytes            = p.threshold_offset + p.slab * sizeof(Threshold);
    return p;
}

struct Columns {
    const int* slots;
    const int* positions;
    const QsaAppendLane* lanes;
    QsaAppendResult* results;
    const int* tables;
    const hip_bfloat16* sealed; // widening a stored key to FP32 is exact
    int width, logical_pages, table_rows, physical_pages, limit;
};

struct Output {
    int* ids;
    int* count;
    int capacity;
};

__device__ int visible(Columns c, int token) {
    const int row = token / c.width;
    return c.results[row].status == 0 && token % c.width < c.results[row].count ? c.slots[token] + 1
                                                                                : 0;
}

__device__ const int* table(Columns c, int row) {
    return c.tables + c.lanes[row].table_row * c.logical_pages;
}

__device__ const hip_bfloat16* key_ptr(Columns c, const int* pages, int block) {
    return c.sealed + (static_cast<std::size_t>(pages[block / kQsaPageBlocks]) * kQsaPageBlocks +
                       block % kQsaPageBlocks) *
                          kDim;
}

// Preparation validates the incoming suffix. Confirm the visibility envelope and the
// *whole* visible table prefix before any consumer can translate it. Unused entitlement and
// pages past the last active column are deliberately not touched.
__global__ void validate_prefix(Columns c) {
    const int row   = static_cast<int>(blockIdx.x);
    const auto lane = c.lanes[row];
    __shared__ QsaAppendResult result;
    if (threadIdx.x == 0) result = c.results[row];
    __syncthreads();
    if (result.status != 0 || result.count == 0) return;
    if (lane.table_row < 0 || lane.table_row >= c.table_rows || lane.mapping_generation == 0 ||
        lane.round_id == 0 || lane.mapped_pages > static_cast<unsigned>(c.logical_pages) ||
        result.count < 0 || result.count > c.width ||
        static_cast<unsigned>(result.count) > lane.max_append ||
        lane.first_position > static_cast<unsigned>(c.limit) ||
        result.count > c.limit - static_cast<int>(lane.first_position)) {
        if (threadIdx.x == 0) c.results[row].status = Fp8Int4KvAppendInvalidPosition;
        return;
    }
    const int end   = static_cast<int>(lane.first_position) + result.count;
    const int pages = (end + kPage - 1) / kPage;
    if (static_cast<unsigned>(pages) > lane.mapped_pages) {
        if (threadIdx.x == 0) c.results[row].status = Fp8Int4KvAppendInvalidAddress;
        return;
    }
    const int* mapping = table(c, row);
    unsigned error     = 0;
    for (int p = static_cast<int>(threadIdx.x); p < pages; p += kThreads) {
        if (static_cast<unsigned>(mapping[p]) >= static_cast<unsigned>(c.physical_pages))
            error = Fp8Int4KvAppendInvalidAddress;
    }
    if (error) atomicOr(&c.results[row].status, error);
}

// Four independent wave32 RMS reductions, one per query head. Validate all ranked Q before
// selection begins so a failure in a late slab also suppresses earlier columns of the row.
__global__ void normalize_q(Columns c, const hip_bfloat16* raw, const hip_bfloat16* weight,
                            int budget, float* normalized) {
    const int token = static_cast<int>(blockIdx.x);
    const int row   = token / c.width;
    const int col   = token % c.width;
    const int head  = static_cast<int>(threadIdx.x) / kWave;
    const int lane  = static_cast<int>(threadIdx.x) % kWave;
    if (col >= c.results[row].count) return;
    unsigned status = 0;
    if (lane == 0) status = atomicOr(&c.results[row].status, 0U);
    if (__shfl(status, 0, kWave) != 0 || (c.slots[token] + 1) / kBlock <= budget) return;
    const int base = token * kQuery + head * kDim + lane;
    float q[4];
    float norm2 = 0.0F;
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        q[v]  = static_cast<float>(raw[base + v * kWave]);
        norm2 = fmaf(q[v], q[v], norm2);
    }
#pragma unroll
    for (int delta = kWave / 2; delta > 0; delta /= 2) norm2 += __shfl_xor(norm2, delta, kWave);
    const float inv = rsqrtf(norm2 / kDim + 1.0e-6F);
#pragma unroll
    for (int v = 0; v < 4; ++v) q[v] *= inv * (1.0F + static_cast<float>(weight[lane + v * kWave]));
    float sine, cosine;
    index_rope_coefficients(c.positions[(row * 3 + lane % 3) * c.width + col], lane, sine, cosine);
    const float x = q[0];
    q[0]          = x * cosine - q[1] * sine;
    q[1]          = q[1] * cosine + x * sine;
    if (__ballot(!isfinite(norm2) || !isfinite(q[0]) || !isfinite(q[1]) || !isfinite(q[2]) ||
                 !isfinite(q[3])) != 0) {
        if (lane == 0) atomicOr(&c.results[row].status, Fp8Int4KvAppendNonfiniteInput);
        return;
    }
#pragma unroll
    for (int v = 0; v < 4; ++v) normalized[base + v * kWave] = q[v];
}

__device__ int ranked(Columns c, int token, int budget) {
    const int blocks = visible(c, token) / kBlock;
    return blocks > budget ? blocks : 0;
}

// Narrow decode/verify: a wave owns one block at a time and amortizes its query
// loads over eight keys. Vector stripes of a sealed key are coalesced.
__global__ void __launch_bounds__(kThreads)
    score_decode(Columns c, const float* normalized, int start, int bound, int budget,
                 float* scores) {
    const int q = static_cast<int>(blockIdx.y), token = q + start;
    const int end   = ranked(c, token, budget);
    const int lane  = static_cast<int>(threadIdx.x) % kWave;
    const int first = static_cast<int>(blockIdx.x) * kDecodeKeys;
    const int wave  = static_cast<int>(threadIdx.x) / kWave;
    if (first + wave >= end) return;
    const int* pages = table(c, token / c.width);
    float query[kHeads][4];
#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
#pragma unroll
        for (int v = 0; v < 4; ++v)
            query[h][v] = normalized[token * kQuery + h * kDim + v * kWave + lane];
    }
    for (int b = first + wave; b < min(first + kDecodeKeys, end); b += kWaves) {
        const hip_bfloat16* key = key_ptr(c, pages, b);
        float dots[kHeads]{};
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const float x = static_cast<float>(key[v * kWave + lane]);
#pragma unroll
            for (int h = 0; h < kHeads; ++h) dots[h] = fmaf(query[h][v], x, dots[h]);
        }
        float sum = 0.0F;
#pragma unroll
        for (int h = 0; h < kHeads; ++h) {
#pragma unroll
            for (int delta = kWave / 2; delta > 0; delta /= 2)
                dots[h] += __shfl_xor(dots[h], delta, kWave);
            sum += fmaxf(0.0F, dots[h]);
        }
        if (lane == 0) scores[q * bound + b] = sum;
    }
}

// One prefill row: a 64-query x 128-key tile, in four 32-feature steps. The size bounds the memory
// traffic: keys are read once per 64 queries, and queries once per 128 keys.
// Each thread owns 2 queries x 4 heads x 8 keys. Transpose on ingress so one vector
// load from each LDS tile feeds sixteen FP32 FMAs per feature.
using Float4 = float __attribute__((ext_vector_type(4)));

__global__ void __launch_bounds__(kPanelThreads)
    score_panel(Columns c, const float* normalized, int start, int count, int bound, int budget,
                float* scores) {
    constexpr int waves     = kPanelThreads / kWave;
    constexpr int wave_keys = kPanelKeys / waves, wave_rows = kPanelQueries * kHeads / waves;
    constexpr int banks = 16, own_queries = 2, own_groups = kPanelKeys / 4 / banks;
    static_assert(kPanelThreads * own_queries * own_groups * 4 == kPanelQueries * kPanelKeys);
    static_assert(kQsaPageBlocks % wave_keys == 0 && wave_rows % kHeads == 0);
    __shared__ alignas(16) float keys[kWave][kPanelKeys];
    __shared__ alignas(16) float queries[kPanelQueries][kWave][kHeads];
    __shared__ int limits[kPanelQueries];
    __shared__ int tile_limit;
    const int q0 = static_cast<int>(blockIdx.y) * kPanelQueries;
    const int b0 = static_cast<int>(blockIdx.x) * kPanelKeys;
    const int t = static_cast<int>(threadIdx.x), lane = t % kWave, wave = t / kWave;
    if (t < kPanelQueries) limits[t] = q0 + t < count ? ranked(c, start + q0 + t, budget) : 0;
    // Causal lengths increase monotonically over the active columns of this row.
    if (t == 0) {
        const int last = min(min(q0 + kPanelQueries, count), c.results[0].count - start) - 1;
        tile_limit     = last >= q0 ? ranked(c, start + last, budget) : 0;
    }
    __syncthreads();
    const int last = tile_limit;
    if (b0 >= last) return;
    const int kg = t % banks, first_query = t / banks * own_queries;
    // A wave reads neighbouring keys of one page and the heads of neighbouring queries.
    const int key0 = wave * wave_keys, row0 = wave * wave_rows;
    const hip_bfloat16* key_src =
        b0 + key0 < last ? key_ptr(c, table(c, 0), b0 + key0) + lane : nullptr;
    const float* q_src = normalized + (start + q0) * kQuery + row0 * kDim + lane;
    Float4 dot[own_queries][kHeads][own_groups]{};
#pragma unroll 1
    for (int f0 = 0; f0 < kDim; f0 += kWave) {
#pragma unroll
        for (int j = 0; j < wave_keys; ++j) {
            const int key = key0 + j, group = key / 4;
            keys[lane][(group ^ (lane % banks)) * 4 + key % 4] =
                b0 + key < last ? static_cast<float>(key_src[j * kDim + f0]) : 0.0F;
        }
#pragma unroll
        for (int j = 0; j < wave_rows; ++j) {
            const int row                  = (row0 + j) / kHeads;
            queries[row][lane][j % kHeads] = q0 + row < count ? q_src[j * kDim + f0] : 0.0F;
        }
        __syncthreads();
#pragma unroll 4
        for (int f = 0; f < kWave; ++f) {
            const auto* key_row = reinterpret_cast<const Float4*>(keys[f]);
            Float4 x[own_queries], y[own_groups];
#pragma unroll
            for (int i = 0; i < own_queries; ++i)
                x[i] = *reinterpret_cast<const Float4*>(queries[first_query + i][f]);
#pragma unroll
            for (int g = 0; g < own_groups; ++g) y[g] = key_row[g * banks + (kg ^ (f % banks))];
#pragma unroll
            for (int i = 0; i < own_queries; ++i)
#pragma unroll
                for (int h = 0; h < kHeads; ++h)
#pragma unroll
                    for (int g = 0; g < own_groups; ++g)
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            dot[i][h][g][k] = fmaf(x[i][h], y[g][k], dot[i][h][g][k]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < own_queries; ++i)
#pragma unroll
        for (int g = 0; g < own_groups; ++g)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = first_query + i, b = b0 + (g * banks + kg) * 4 + k;
                if (b < limits[q]) {
                    float sum = 0.0F;
#pragma unroll
                    for (int h = 0; h < kHeads; ++h) sum += fmaxf(0.0F, dot[i][h][g][k]);
                    scores[(q0 + q) * bound + b] = sum;
                }
            }
}

// score_panel with 16-bit operands: queries are rounded once to BF16 and multiplied with the
// stored BF16 keys by matrix instructions. Scores differ from the FP32 ones in about the fourth
// digit, so a block at the edge of the budget can be exchanged for its neighbour in rank. A wave
// owns four queries' heads and all keys of the tile; a lane holds one key's scores for two queries.
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using Fp32x8 = float __attribute__((ext_vector_type(8)));

__global__ void __launch_bounds__(kPanelThreads)
    score_panel_bf16(Columns c, const float* normalized, int start, int count, int bound,
                     int budget, float* scores) {
    constexpr int waves = kPanelThreads / kWave, slice = kWave;
    constexpr int wave_keys = kPanelKeys / waves, wave_rows = kPanelQueries * kHeads / waves;
    constexpr int key_tiles = kPanelKeys / 16, pitch = slice + 8;
    static_assert(wave_rows == 16 && kHeads == 4 && kQsaPageBlocks % wave_keys == 0);
    __shared__ alignas(16) short keys[kPanelKeys][pitch];
    __shared__ alignas(16) short queries[kPanelQueries * kHeads][pitch];
    __shared__ int limits[kPanelQueries];
    __shared__ int tile_limit;
    const int q0 = static_cast<int>(blockIdx.y) * kPanelQueries;
    const int b0 = static_cast<int>(blockIdx.x) * kPanelKeys;
    const int t = static_cast<int>(threadIdx.x), lane = t % kWave, wave = t / kWave;
    const int axis = lane % 16, half = lane / 16;
    if (t < kPanelQueries) limits[t] = q0 + t < count ? ranked(c, start + q0 + t, budget) : 0;
    if (t == 0) {
        const int last = min(min(q0 + kPanelQueries, count), c.results[0].count - start) - 1;
        tile_limit     = last >= q0 ? ranked(c, start + last, budget) : 0;
    }
    __syncthreads();
    const int last = tile_limit;
    if (b0 >= last) return;
    const auto round = [](float v) { // nearest even; the operands are finite and far from overflow
        const unsigned bits = __float_as_uint(v);
        return static_cast<short>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
    };
    const int key0 = wave * wave_keys, row0 = wave * wave_rows;
    const hip_bfloat16* key_src =
        b0 + key0 < last ? key_ptr(c, table(c, 0), b0 + key0) + lane : nullptr;
    const float* q_src = normalized + (start + q0) * kQuery + row0 * kDim + lane;
    Fp32x8 dot[key_tiles]{};
#pragma unroll 1
    for (int f0 = 0; f0 < kDim; f0 += slice) {
#pragma unroll
        for (int j = 0; j < wave_keys; ++j)
            keys[key0 + j][lane] = // the stored bits: rounding the widened value returns them
                b0 + key0 + j < last ? static_cast<short>(key_src[j * kDim + f0].data) : short(0);
#pragma unroll
        for (int j = 0; j < wave_rows; ++j)
            queries[row0 + j][lane] =
                q0 + (row0 + j) / kHeads < count ? round(q_src[j * kDim + f0]) : short(0);
        __syncthreads();
#pragma unroll
        for (int step = 0; step < slice / 16; ++step) {
            const int k  = step * 16 + half * 8;
            const auto x = *reinterpret_cast<const Bf16x8*>(&queries[row0 + axis][k]);
#pragma unroll
            for (int g = 0; g < key_tiles; ++g)
                dot[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    x, *reinterpret_cast<const Bf16x8*>(&keys[g * 16 + axis][k]), dot[g]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int g = 0; g < key_tiles; ++g) {
        const int b = b0 + g * 16 + axis;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q = wave * (wave_rows / kHeads) + half * 2 + i;
            if (b < limits[q]) {
                float sum = 0.0F;
#pragma unroll
                for (int h = 0; h < kHeads; ++h) sum += fmaxf(0.0F, dot[g][i * kHeads + h]);
                scores[(q0 + q) * bound + b] = sum;
            }
        }
    }
}

__device__ unsigned score_key(float score) { return __float_as_uint(score); }

// Radix-select the exact kth FP32 score without sorting entire rows or storing a
// candidate list per tile. Nonnegative scores have unsigned-lexicographic bit order.
// Each pass scans disjoint score tiles; a second grid reduces digits and chooses
// the next prefix. This replaces CUDA cluster cooperation with ordered HIP launches.
// Threads is the workgroup size: every wave owns one histogram, and thread t < kRadix returns
// the count of digit t.
template <int Threads = kThreads>
__device__ int count_digits(const float* scores, int n, unsigned prefix, int shift,
                            int (&bins)[Threads / kWave][kRadix]) {
    const unsigned mask = 0xffffff00U << shift;
    const int t = static_cast<int>(threadIdx.x), wave = t / kWave, lane = t % kWave;
    for (int i = t; i < Threads / kWave * kRadix; i += Threads) (&bins[0][0])[i] = 0;
    __syncthreads();
    for (int i = t; i < n; i += Threads) {
        const unsigned key    = score_key(scores[i]);
        const unsigned digit  = (key >> shift) & 255U;
        const bool hit        = (key & mask) == prefix;
        const unsigned active = static_cast<unsigned>(__ballot(hit));
        if (active != 0) {
            const int leader      = __ffs(active) - 1;
            const unsigned common = __shfl(digit, leader, kWave);
            // Exponent digits and exact ties commonly collide across the wave.
            if (__ballot(hit && digit != common) == 0) {
                if (lane == leader) atomicAdd(&bins[wave][common], __popc(active));
            } else if (hit) {
                atomicAdd(&bins[wave][digit], 1);
            }
        }
    }
    __syncthreads();
    int sum = 0;
    if (t < kRadix)
        for (int w = 0; w < Threads / kWave; ++w) sum += bins[w][t];
    return sum;
}

__global__ void histogram(Columns c, const float* scores, const Threshold* threshold, int start,
                          int bound, int budget, int tiles, int shift, int* digits) {
    const int tile = static_cast<int>(blockIdx.x), q = static_cast<int>(blockIdx.y);
    const int first = tile * kSelectTile;
    const int end   = min(first + kSelectTile, ranked(c, start + q, budget));
    if (first >= end) return;
    const unsigned prefix = shift == 24 ? 0U : threshold[q].key;
    __shared__ int bins[kWaves][kRadix];
    const int sum = count_digits(scores + q * bound + first, end - first, prefix, shift, bins);
    digits[(q * tiles + tile) * kRadix + threadIdx.x] = sum;
}

// Inclusive sum across a workgroup. Callers can pack two small counters into a
// single word (listing tiles hold <=4096 matches, so there is no low-half carry).
__device__ unsigned inclusive_sum(unsigned x, unsigned* sums) {
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    const int wave = static_cast<int>(threadIdx.x) / kWave;
#pragma unroll
    for (int d = 1; d < kWave; d *= 2) {
        const auto y = __shfl_up(x, d, kWave);
        if (lane >= d) x += y;
    }
    if (lane == kWave - 1) sums[wave] = x;
    __syncthreads();
    for (int w = 0; w < wave; ++w) x += sums[w];
    return x;
}

__device__ void update_threshold(Threshold old, int bin, int sum, int shift, unsigned* waves,
                                 Threshold& next) {
    const int through = static_cast<int>(inclusive_sum(sum, waves));
    if (through - sum < old.rank && old.rank <= through)
        next = {old.key | (static_cast<unsigned>(bin) << shift), old.rank - (through - sum)};
}

__global__ void choose_digit(Columns c, int start, int budget, int tiles, int shift,
                             const int* digits, Threshold* threshold) {
    const int q      = static_cast<int>(blockIdx.x);
    const int blocks = ranked(c, start + q, budget);
    if (blocks == 0) return;
    const auto old = shift == 24 ? Threshold{0, budget} : threshold[q];
    const int bin  = kRadix - 1 - static_cast<int>(threadIdx.x);
    int sum        = 0;
    for (int i = 0; i < (blocks + kSelectTile - 1) / kSelectTile; ++i)
        sum += digits[(q * tiles + i) * kRadix + bin];
    __shared__ unsigned waves[kWaves];
    update_threshold(old, bin, sum, shift, waves, threshold[q]);
}

__global__ void count_matches(Columns c, const float* scores, const Threshold* threshold, int start,
                              int bound, int budget, int tiles, TileCount* counts) {
    const int tile = static_cast<int>(blockIdx.x), q = static_cast<int>(blockIdx.y);
    const int first = tile * kSelectTile;
    const int end   = min(first + kSelectTile, ranked(c, start + q, budget));
    if (first >= end) return;
    const unsigned cut = threshold[q].key;
    int above = 0, equal = 0;
    for (int i = first + static_cast<int>(threadIdx.x); i < end; i += kThreads) {
        const unsigned key = score_key(scores[q * bound + i]);
        above += key > cut;
        equal += key == cut;
    }
    __shared__ unsigned waves[kWaves];
    const unsigned through = inclusive_sum(above + (equal << 16), waves);
    if (threadIdx.x == kThreads - 1)
        counts[q * tiles + tile] = {int(through & 65535U), int(through >> 16)};
}

__device__ void list_suffix(Output out, int token, int visible_tokens, int budget) {
    const int blocks = visible_tokens / kBlock;
    const int listed = blocks > budget ? kBlock * budget : 0;
    const int skip   = max(0, kBlock * (blocks - budget));
    const int count  = visible_tokens - skip;
    if (threadIdx.x == 0) out.count[token] = count;
    int* dst = out.ids + static_cast<std::size_t>(token) * out.capacity;
    for (int i = listed + static_cast<int>(threadIdx.x); i < out.capacity; i += kThreads)
        dst[i] = i < count ? i + skip : -1;
}

// Turn counts into exclusive offsets in logical order; only the first rank ties
// globally may win. In the same dispatch list short prefixes, tails and padding.
__global__ void prepare_output(Columns c, Output out, int start, int budget, int tiles,
                               const Threshold* threshold, TileCount* counts) {
    const int q = static_cast<int>(blockIdx.x), token = q + start;
    const int n = visible(c, token), blocks = n / kBlock;
    const bool rank = blocks > budget;
    if (threadIdx.x == 0 && rank) {
        int before = 0, ties = 0;
        const int keep = threshold[q].rank;
        for (int i = 0; i < (blocks + kSelectTile - 1) / kSelectTile; ++i) {
            auto& entry               = counts[q * tiles + i];
            const auto [above, equal] = entry;
            const int take            = min(equal, keep - ties);
            entry                     = {before, take};
            before += above + take;
            ties += take;
        }
    }
    list_suffix(out, token, n, budget);
}

template <int Threads = kThreads>
__device__ void scatter_tile(int* ids, const float* scores, int first, int blocks, unsigned cut,
                             int before, int ties, unsigned* waves, unsigned& totals) {
    for (int i = 0; i < blocks; i += Threads) {
        const int b      = i + static_cast<int>(threadIdx.x);
        const unsigned x = b < blocks ? score_key(scores[b]) : 0U;
        const bool above = b < blocks && x > cut, equal = b < blocks && x == cut;
        const auto through = inclusive_sum(
            static_cast<unsigned>(above) + (static_cast<unsigned>(equal) << 16), waves);
        const int seen_equal = static_cast<int>(through >> 16);
        if (above || (equal && seen_equal <= ties)) {
            const int offset =
                kBlock * (before + static_cast<int>(through & 65535U) + min(ties, seen_equal) - 1);
#pragma unroll
            for (int s = 0; s < kBlock; ++s) ids[offset + s] = kBlock * (first + b) + s;
        }
        if (threadIdx.x == Threads - 1) totals = through;
        __syncthreads();
        const int consumed = min(ties, static_cast<int>(totals >> 16));
        before += static_cast<int>(totals & 65535U) + consumed;
        ties -= consumed;
        __syncthreads();
    }
}

__global__ void list_matches(Columns c, Output out, const float* scores, const Threshold* threshold,
                             int start, int bound, int budget, int tiles, const TileCount* counts) {
    const int tile = static_cast<int>(blockIdx.x), q = static_cast<int>(blockIdx.y);
    const int first = tile * kSelectTile, token = q + start;
    const int end = min(first + kSelectTile, ranked(c, token, budget));
    if (first >= end) return;
    const auto entry = counts[q * tiles + tile];
    const auto cut   = threshold[q].key;
    int* ids         = out.ids + static_cast<std::size_t>(token) * out.capacity;
    __shared__ unsigned waves[kWaves], totals;
    scatter_tile(ids, scores + q * bound + first, first, end - first, cut, entry.above, entry.equal,
                 waves, totals);
}

// A single score tile needs neither inter-workgroup histograms nor launches for
// the individual radix digits. Keep its score row and cutoff local to the CTA.
__global__ void select_short(Columns c, Output out, const float* scores, int start, int bound,
                             int budget) {
    const int q = static_cast<int>(blockIdx.x), token = q + start;
    const int n = visible(c, token), blocks = n / kBlock;
    list_suffix(out, token, n, budget);
    if (blocks <= budget) return;
    __shared__ float row[kSelectTile];
    __shared__ int bins[kWaves][kRadix];
    __shared__ Threshold threshold;
    __shared__ unsigned waves[kWaves], totals;
    const int t = static_cast<int>(threadIdx.x);
    for (int i = t; i < blocks; i += kThreads) row[i] = scores[q * bound + i];
    if (t == 0) threshold = {0, budget};
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        const auto old        = threshold;
        const int digit_count = count_digits(row, blocks, old.key, shift, bins);
        // The histogram is in ascending order; exchange the digit counts across
        // threads through the histogram to search it from largest to smallest.
        const int bin = kRadix - 1 - t;
        bins[0][t]    = digit_count;
        __syncthreads();
        const int sum = bins[0][bin];
        update_threshold(old, bin, sum, shift, waves, threshold);
        __syncthreads();
    }
    int* dst = out.ids + static_cast<std::size_t>(token) * out.capacity;
    scatter_tile(dst, row, 0, blocks, threshold.key, 0, threshold.rank, waves, totals);
}

// select_short for score rows of any length at decode and verification widths: one workgroup of
// kLocalThreads a query reads its score row in place for the four digit passes and the listing,
// instead of eleven launches over score tiles. The selection is the same.
constexpr int kLocalThreads = 1024;

__global__ __launch_bounds__(kLocalThreads) void select_local(Columns c, Output out,
                                                              const float* scores, int start,
                                                              int bound, int budget) {
    const int q = static_cast<int>(blockIdx.x), token = q + start;
    const int n = visible(c, token), blocks = n / kBlock;
    {
        // list_suffix for this workgroup size
        const int listed = blocks > budget ? kBlock * budget : 0;
        const int skip   = max(0, kBlock * (blocks - budget));
        const int count  = n - skip;
        if (threadIdx.x == 0) out.count[token] = count;
        int* dst = out.ids + static_cast<std::size_t>(token) * out.capacity;
        for (int i = listed + static_cast<int>(threadIdx.x); i < out.capacity; i += kLocalThreads)
            dst[i] = i < count ? i + skip : -1;
    }
    if (blocks <= budget) return;
    __shared__ int bins[kLocalThreads / kWave][kRadix];
    __shared__ Threshold threshold;
    __shared__ unsigned waves[kLocalThreads / kWave], totals;
    const float* row = scores + static_cast<std::size_t>(q) * bound;
    const int t      = static_cast<int>(threadIdx.x);
    if (t == 0) threshold = {0, budget};
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        const auto old        = threshold;
        const int digit_count = count_digits<kLocalThreads>(row, blocks, old.key, shift, bins);
        const int bin         = kRadix - 1 - t;
        if (t < kRadix) bins[0][t] = digit_count;
        __syncthreads();
        const int sum = t < kRadix ? bins[0][bin] : 0;
        update_threshold(old, bin, sum, shift, waves, threshold);
        __syncthreads();
    }
    int* dst = out.ids + static_cast<std::size_t>(token) * out.capacity;
    scatter_tile<kLocalThreads>(dst, row, 0, blocks, threshold.key, 0, threshold.rank, waves,
                                totals);
}

} // namespace

std::size_t qsa_index_select_workspace_bytes(int width, int rows, int max_visible_tokens,
                                             QsaSelectBudget budget) {
    return plan(width, rows, max_visible_tokens, budget).bytes;
}

void qsa_index_select(const Tensor& index_q, const Tensor& q_norm, const QsaAppendPanel& panel,
                      const QsaPagedLayer& layer, QsaSelectBudget budget, int max_visible_tokens,
                      const Tensor& selected_ids, const Tensor& selected_count, DeviceSpan scratch,
                      hipStream_t stream, QsaBlockScore score) {
    const int w = panel.slots.ne[0], b = panel.slots.ne[1];
    const auto p       = plan(w, b, max_visible_tokens, budget);
    const auto& tables = layer.block_tables();
    if (stream == nullptr || max_visible_tokens > tables.ne[0] * kPage || b > tables.ne[1] ||
        panel.lanes == nullptr ||
        reinterpret_cast<std::uintptr_t>(panel.lanes) % alignof(QsaAppendLane) != 0 ||
        panel.results == nullptr ||
        reinterpret_cast<std::uintptr_t>(panel.results) % alignof(QsaAppendResult) != 0 ||
        (p.bytes != 0 &&
         (scratch.data == nullptr || scratch.bytes < p.bytes ||
          reinterpret_cast<std::uintptr_t>(scratch.data) % kScratchAlignment != 0))) {
        throw std::invalid_argument("QSA index table, stream, panel or scratch is invalid");
    }
    const int capacity = qsa_selected_capacity(budget);
    require_tensor(index_q, DType::BF16, {kDim, kHeads, w, b}, alignof(hip_bfloat16));
    require_tensor(q_norm, DType::BF16, {kDim, 1, 1, 1}, alignof(hip_bfloat16));
    require_tensor(panel.slots, DType::I32, {w, b, 1, 1}, alignof(int));
    require_tensor(panel.positions, DType::I32, {w, 3, b, 1}, alignof(int));
    require_tensor(selected_ids, DType::I32, {capacity, w, b, 1}, alignof(int));
    require_tensor(selected_count, DType::I32, {w, b, 1, 1}, alignof(int));
    const auto ingress = panel_inputs(panel);
    const std::array inputs{range(index_q), range(q_norm), ingress[0], ingress[1], ingress[2]};
    const std::array writes{range(selected_ids), range(selected_count), result_range(panel),
                            range(scratch.data, p.bytes)};
    for (std::size_t i = 0; i < writes.size(); ++i) {
        for (auto r : inputs) disjoint(writes[i], r);
        for (std::size_t j = 0; j < i; ++j) disjoint(writes[i], writes[j]);
    }
    check_layer_aliases(*layer.pool_, layer.open_block_storage(), writes);
    check_layer_aliases(*layer.pool_, layer.open_block_storage(), inputs);

    const Columns c{static_cast<const int*>(panel.slots.data),
                    static_cast<const int*>(panel.positions.data),
                    panel.lanes,
                    panel.results,
                    static_cast<const int*>(tables.data),
                    static_cast<const hip_bfloat16*>(layer.block_keys().data),
                    w,
                    tables.ne[0],
                    tables.ne[1],
                    layer.block_keys().ne[2],
                    max_visible_tokens};
    const Output out{static_cast<int*>(selected_ids.data), static_cast<int*>(selected_count.data),
                     capacity};
    hipLaunchKernelGGL(validate_prefix, dim3(b), dim3(kThreads), 0, stream, c);
    HIP_CHECK(hipGetLastError());
    if (p.bytes == 0) {
        hipLaunchKernelGGL(prepare_output, dim3(p.queries), dim3(kThreads), 0, stream, c, out, 0,
                           p.budget, 0, nullptr, nullptr);
        HIP_CHECK(hipGetLastError());
        return;
    }
    auto* storage   = static_cast<std::byte*>(scratch.data);
    auto* query     = reinterpret_cast<float*>(storage);
    auto* scores    = reinterpret_cast<float*>(storage + p.score_offset);
    auto* digits    = reinterpret_cast<int*>(storage + p.hist_offset);
    auto* counts    = reinterpret_cast<TileCount*>(storage + p.tile_offset);
    auto* threshold = reinterpret_cast<Threshold*>(storage + p.threshold_offset);
    hipLaunchKernelGGL(normalize_q, dim3(p.queries), dim3(kHeads * kWave), 0, stream, c,
                       static_cast<const hip_bfloat16*>(index_q.data),
                       static_cast<const hip_bfloat16*>(q_norm.data), p.budget, query);
    HIP_CHECK(hipGetLastError());
    for (int start = 0; start < p.queries; start += p.slab) {
        const int n = std::min(p.slab, p.queries - start);
        if (w > kQsaMaximumVerifyWidth) {
            const dim3 panels(ceil_div(p.blocks, kPanelKeys), ceil_div(n, kPanelQueries));
            if (score == QsaBlockScore::Bf16)
                hipLaunchKernelGGL(score_panel_bf16, panels, dim3(kPanelThreads), 0, stream, c,
                                   query, start, n, p.blocks, p.budget, scores);
            else
                hipLaunchKernelGGL(score_panel, panels, dim3(kPanelThreads), 0, stream, c, query,
                                   start, n, p.blocks, p.budget, scores);
        } else {
            hipLaunchKernelGGL(score_decode, dim3(ceil_div(p.blocks, kDecodeKeys), n),
                               dim3(kThreads), 0, stream, c, query, start, p.blocks, p.budget,
                               scores);
        }
        HIP_CHECK(hipGetLastError());
        if (p.tiles == 1) {
            hipLaunchKernelGGL(select_short, dim3(n), dim3(kThreads), 0, stream, c, out, scores,
                               start, p.blocks, p.budget);
            HIP_CHECK(hipGetLastError());
            continue;
        }
        if (w <= kQsaMaximumVerifyWidth) {
            hipLaunchKernelGGL(select_local, dim3(n), dim3(kLocalThreads), 0, stream, c, out,
                               scores, start, p.blocks, p.budget);
            HIP_CHECK(hipGetLastError());
            continue;
        }
        const dim3 grid(p.tiles, n);
        for (int shift = 24; shift >= 0; shift -= 8) {
            hipLaunchKernelGGL(histogram, grid, dim3(kThreads), 0, stream, c, scores, threshold,
                               start, p.blocks, p.budget, p.tiles, shift, digits);
            HIP_CHECK(hipGetLastError());
            hipLaunchKernelGGL(choose_digit, dim3(n), dim3(kThreads), 0, stream, c, start, p.budget,
                               p.tiles, shift, digits, threshold);
            HIP_CHECK(hipGetLastError());
        }
        hipLaunchKernelGGL(count_matches, grid, dim3(kThreads), 0, stream, c, scores, threshold,
                           start, p.blocks, p.budget, p.tiles, counts);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(prepare_output, dim3(n), dim3(kThreads), 0, stream, c, out, start,
                           p.budget, p.tiles, threshold, counts);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL(list_matches, grid, dim3(kThreads), 0, stream, c, out, scores, threshold,
                           start, p.blocks, p.budget, p.tiles, counts);
        HIP_CHECK(hipGetLastError());
    }
}

} // namespace ninfer::ops
