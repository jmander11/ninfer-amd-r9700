#include "ninfer/ops/qsa.h"

#include "core/device.h"
#include "ops/r9700/kv/fp8_int4_kv_append.h"
#include "ops/r9700/kv/tq_k4v3_device.h"
#include "ops/r9700/qsa/qsa_rope.h"
#include "ops/r9700/qsa/qsa_validation.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp8.h>

namespace ninfer::ops {
namespace {

using namespace qsa_detail;
using namespace r9700::kv;
constexpr int kDim = kQsaHeadDim, kHeads = kQsaQueryHeads, kKv = kQsaKvHeads;
constexpr int kGroup = kHeads / kKv, kWave = 32, kWaves = 4, kThreads = kWave * kWaves;
constexpr int kTile = kWaves * 16, kPage = kPagedKVPageSize, kBlock = kQsaBlockTokens;
constexpr int kAlign = 256;
using H8             = short __attribute__((ext_vector_type(8)));
using F8             = float __attribute__((ext_vector_type(8)));

// Prefill panels attend in groups of neighbouring queries, which select mostly the same blocks:
// each selected block is unpacked once a group, and the queries fill the 16-row WMMA fragments.
// Deep in a context the neighbours select fewer blocks in common and separate attention is faster,
// as it is for panels too narrow to fill the device with groups.
constexpr int kJoin = 16, kJoinMinWidth = 1024, kJoinMaxVisible = 16384;
constexpr int kJoinPanel  = 4096;    // queries a launch, which bounds the merged lists
constexpr int kJoinBlocks = 512 + 1; // one query's selected blocks and its incomplete tail
constexpr int kJoinList   = kJoin * kJoinBlocks;

// One block of a group's merged list: ascending ids, and a bit for each query that selected it.
struct JoinedBlock {
    int id;
    unsigned queries;
};

struct Plan {
    int split_slots, splits;
    std::size_t query_bytes, bytes;
    bool join;
};

constexpr int ceil_div(int n, int d) { return (n + d - 1) / d; }

Plan plan(int width, int rows, int limit, QsaSelectBudget budget) {
    const int blocks = static_cast<int>(budget);
    if (!qsa_append_shape_supported(width, rows) || limit < 1 || limit > kQsaMaximumContext ||
        (blocks != 512 && blocks != 1024 && blocks != 2048)) {
        throw std::invalid_argument("QSA attention panel, context or budget is invalid");
    }
    const int queries = width * rows;
    // For a fixed envelope the worst tail may belong to an earlier column.
    const int tiles               = ceil_div(std::min(limit, qsa_selected_capacity(budget)), kTile);
    const int desired             = std::max(1, 128 / (queries * kKv));
    const int split_tiles         = ceil_div(tiles, desired);
    const int splits              = ceil_div(tiles, split_tiles);
    const std::size_t query_bytes = std::size_t(queries) * kHeads * kDim * sizeof(hip_bfloat16);
    const std::size_t partials    = splits == 1 ? 0 : std::size_t(queries) * kHeads * splits;
    // The lists count at any limit, so that a workspace sized for a longer context also fits here.
    const bool joinable =
        rows == 1 && width >= kJoinMinWidth && budget == QsaSelectBudget::Blocks512;
    const bool join         = joinable && limit <= kJoinMaxVisible;
    const std::size_t lists = joinable ? std::size_t(ceil_div(std::min(width, kJoinPanel), kJoin)) *
                                             (kJoinList * sizeof(JoinedBlock) + sizeof(int))
                                       : 0;
    return {split_tiles * kTile, splits, query_bytes,
            query_bytes + partials * (kDim + 2) * sizeof(float) + lists, join};
}

struct Columns {
    const int* slots;
    const int* positions;
    const QsaAppendLane* lanes;
    QsaAppendResult* results;
    const int* tables;
    const int* ids;
    const int* counts;
    int width, logical_pages, table_rows, pages, budget, capacity, limit;
};

struct Planes {
    const unsigned char* k;
    const unsigned char* v;
    const unsigned char* ks;
    const unsigned char* vs;
};

__device__ __forceinline__ short bf16(float x) { return static_cast<short>(hip_bfloat16(x).data); }

__device__ __forceinline__ const int* ids_for(Columns c, int token) {
    return c.ids + std::size_t(token) * c.capacity;
}

__device__ __forceinline__ const int* table_for(Columns c, QsaAppendLane lane) {
    return c.tables + std::size_t(lane.table_row) * c.logical_pages;
}

// Finish preparation before any column or split reads K/V. CTAs may skip a row another
// CTA has already poisoned; status is a publication guard, not an exhaustive diagnosis.
// One wave per head, with adjacent features owned by each lane for the optional TQ FWHT.
template <bool Tq>
__global__ void prepare(Columns c, const hip_bfloat16* raw, const hip_bfloat16* norm,
                        hip_bfloat16* query) {
    const int token = static_cast<int>(blockIdx.x), row = token / c.width, col = token % c.width;
    const int thread = static_cast<int>(threadIdx.x), l = thread % kWave;
    __shared__ unsigned validation_error;
    __shared__ float sine[32], cosine[32];
    __shared__ int visible;
    const auto lane = c.lanes[row];
    if (thread == 0) {
        unsigned ingress_error = 0;
        int prefix             = 0;
        if (atomicOr(&c.results[row].status, 0U) == 0) {
            const int count = c.results[row].count;
            if (count < 0 || count > c.width || static_cast<unsigned>(count) > lane.max_append) {
                ingress_error = Fp8Int4KvAppendInvalidPosition;
            } else if (col < count) {
                const int slot = c.slots[token];
                if (slot < 0 || slot >= c.limit ||
                    lane.first_position >= static_cast<unsigned>(c.limit) ||
                    slot != static_cast<int>(lane.first_position) + col) {
                    ingress_error = Fp8Int4KvAppendInvalidPosition;
                } else if (lane.table_row < 0 || lane.table_row >= c.table_rows || !lane.round_id ||
                           !lane.mapping_generation ||
                           lane.mapped_pages > static_cast<unsigned>(c.logical_pages) ||
                           static_cast<unsigned>(slot / kPage) >= lane.mapped_pages) {
                    ingress_error = Fp8Int4KvAppendInvalidAddress;
                } else {
                    const int n        = slot + 1;
                    const int expected = min(c.budget, n / kBlock) * kBlock + n % kBlock;
                    if (c.counts[token] == expected)
                        prefix = n;
                    else
                        ingress_error = Fp8Int4KvAppendInvalidPosition;
                }
            }
        }
        if (ingress_error) atomicOr(&c.results[row].status, ingress_error);
        visible = prefix; // immutable CTA-wide skip decision, separate from validation_error
        validation_error = 0;
    }
    __syncthreads();
    if (visible == 0) return;
    const int* ids     = ids_for(c, token);
    const int* table   = table_for(c, lane);
    const int complete = min(c.budget, visible / kBlock) * kBlock;
    const int n        = complete + visible % kBlock;
    unsigned bad       = 0;
    for (int i = thread * kBlock; i < n; i += static_cast<int>(blockDim.x) * kBlock) {
        const int id = ids[i];
        if (i >= complete ? id != visible - visible % kBlock
                          : (id < 0 || id >= visible - visible % kBlock || id % kBlock != 0 ||
                             (i > 0 && id <= ids[i - kBlock]))) {
            bad |= Fp8Int4KvAppendInvalidPosition;
            continue;
        }
        for (int j = 1; j < min(kBlock, n - i); ++j) {
            if (ids[i + j] != id + j) bad |= Fp8Int4KvAppendInvalidPosition;
        }
        if (static_cast<unsigned>(table[id / kPage]) >= static_cast<unsigned>(c.pages))
            bad |= Fp8Int4KvAppendInvalidAddress;
    }
    if (thread < 32) {
        const int pos = c.positions[(row * 3 + thread % 3) * c.width + col];
        if (pos < 0 || pos >= kQsaMaximumContext) bad |= Fp8Int4KvAppendInvalidPosition;
        core_rope_coefficients(pos, thread, sine[thread], cosine[thread]);
    }
    if (bad) atomicOr(&validation_error, bad);
    __syncthreads();
    if (validation_error != 0) {
        if (thread == 0) atomicOr(&c.results[row].status, validation_error);
        return;
    }

    const int head = thread / kWave;
    const int base = (token * kHeads + head) * kDim + l * 8;
    float x[8];
    float norm2 = 0.0F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        x[i]  = static_cast<float>(raw[base + i]);
        norm2 = fmaf(x[i], x[i], norm2);
    }
#pragma unroll
    for (int d = 16; d > 0; d /= 2) norm2 += __shfl_xor(norm2, d, kWave);
    const float inv = rsqrtf(norm2 * (1.0F / kDim) + 1.0e-6F);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float gamma = 1.0F + static_cast<float>(norm[l * 8 + i]);
        x[i]              = static_cast<float>(hip_bfloat16((x[i] * inv) * gamma));
    }
    if (l < 8) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float partner = __shfl_xor(x[i], 4, kWave);
            const int f         = (l % 4) * 8 + i;
            x[i]                = static_cast<float>(
                hip_bfloat16(x[i] * cosine[f] + (l < 4 ? -partner : partner) * sine[f]));
        }
    }
    bool finite = isfinite(norm2);
#pragma unroll
    for (int i = 0; i < 8; ++i) finite &= isfinite(x[i]);
    if (Tq) tq::rotate_wave(x, l);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const hip_bfloat16 value(x[i]);
        finite &= isfinite(static_cast<float>(value));
        query[base + i] = value;
    }
    if (__ballot(!finite) != 0 && l == 0)
        atomicOr(&c.results[row].status, Fp8Int4KvAppendNonfiniteInput);
}

__device__ __forceinline__ unsigned e2m1_high(unsigned codes) {
    return __builtin_amdgcn_perm(0x46444240U, 0x3e3c3800U, codes & 0x07070707U) |
           ((codes & 0x08080808U) << 4U);
}

__device__ __forceinline__ float fp8_scale(unsigned char code) {
    return __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(code), false)[0];
}

__device__ __forceinline__ float tq_scale(const unsigned char* plane, int index) {
    return __half2float(__ushort_as_half(reinterpret_cast<const unsigned short*>(plane)[index]));
}

template <bool Tq>
__device__ __forceinline__ H8 key_operand(Planes p, int head_page, int token_offset, int feature,
                                          int group16) {
    H8 out{};
    if (token_offset < 0) return out;
    // Plane byte offsets can exceed INT32_MAX with 12 native-context lanes.
    const auto page = static_cast<std::size_t>(head_page);
    const auto* key = p.k + kPage * (page * (kDim / 2) + feature / 2) + token_offset;
    float scale     = 1.0F;
    if constexpr (!Tq)
        scale = fp8_scale(p.ks[kPage * (page * (kDim / 16) + group16) + token_offset]);
    unsigned packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) packed |= static_cast<unsigned>(key[i * kPage]) << (i * 8);
    const unsigned low =
        Tq ? tq::key_f16_high_bytes(packed & 0x0f0f0f0fU) : e2m1_high(packed & 0x0f0f0f0fU);
    const unsigned high = Tq ? tq::key_f16_high_bytes(packed >> 4U) : e2m1_high(packed >> 4U);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i]     = bf16(tq::high_byte_float(low >> (i * 8)) * scale);
        out[2 * i + 1] = bf16(tq::high_byte_float(high >> (i * 8)) * scale);
    }
    return out;
}

constexpr int kValuePitch = kTile + 8; // LDS [feature][rank], padded by one WMMA half operand

template <bool Tq>
__device__ __forceinline__ void stage_values(Planes p, int thread, const int* slots, short* vs) {
    for (int item = thread; item < kTile * (kDim / 16); item += kThreads) {
        const int rank = item / (kDim / 16), group = item % (kDim / 16), row = slots[rank];
        short* dst = vs + group * 16 * kValuePitch + rank;
        if (row < 0) {
#pragma unroll
            for (int i = 0; i < 16; ++i) dst[i * kValuePitch] = 0;
        } else if constexpr (Tq) {
            const auto* chunk = reinterpret_cast<const unsigned*>(
                p.v + std::size_t(row) * tq::kValueBytes + (group / 2) * tq::kValueChunk);
            const unsigned magnitude = chunk[group % 2], sign = chunk[2] >> (4 * (group % 2));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned code =
                    tq::value_f16_high_bytes(magnitude >> (2 * i), sign >> i, tq::kValueTable);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    dst[(i * 4 + j) * kValuePitch] = bf16(tq::high_byte_float(code >> (8 * j)));
            }
        } else {
            const float scale = fp8_scale(p.vs[row * (kDim / 16) + group]);
            const auto* codes =
                reinterpret_cast<const unsigned*>(p.v + std::size_t(row) * (kDim / 2) + group * 8);
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const unsigned byte = codes[w];
                const unsigned low = e2m1_high(byte & 0x0f0f0f0fU), high = e2m1_high(byte >> 4U);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dst[(8 * w + 2 * i) * kValuePitch] =
                        bf16(tq::high_byte_float(low >> (8 * i)) * scale);
                    dst[(8 * w + 2 * i + 1) * kValuePitch] =
                        bf16(tq::high_byte_float(high >> (8 * i)) * scale);
                }
            }
        }
    }
}

struct Tile {
    int k_rows[kTile]; // physical token before adding either plane's head stride
    int v_rows[kTile];
    float logits[kGroup][kTile];
    alignas(16) short probabilities[kGroup][kTile];
    alignas(16) short values[kDim][kValuePitch];
};

struct Stats {
    float maximum, mass;
};

// A workgroup owns a query's eight heads sharing a KV head. Each tile loads only listed
// pages. Wave N computes its 16 key logits, then owns a stripe of 64 output features.
// WMMA inputs address row/column by lane%16 and the inner dimension by lane/16 (8 values).
// Output row i belongs to lane/16*8+i, column to lane%16, so only half 0 has live heads.
template <bool Tq, bool Split>
__global__ void __launch_bounds__(kThreads)
    attention(Columns c, Planes p, const hip_bfloat16* query, int split_slots, hip_bfloat16* out,
              float* partials, Stats* stats) {
    const int token = static_cast<int>(blockIdx.x), kv = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z), row = token / c.width;
    const int thread = static_cast<int>(threadIdx.x), wave = thread / kWave, lane = thread % kWave;
    const int axis = lane % 16, half = lane / 16;
    const int group = token * kKv + kv;
    const int part  = group * static_cast<int>(gridDim.z) + split;
    const int begin = split * split_slots;
    const int end   = c.results[row].status == 0 && token % c.width < c.results[row].count
                          ? min(c.counts[token], begin + split_slots)
                          : 0;
    if (end <= begin) {
        if constexpr (Split) {
            if (thread < kGroup) stats[part * kGroup + thread] = {-INFINITY, 0.0F};
        } else {
            for (int i = thread; i < kGroup * kDim; i += kThreads)
                out[group * kGroup * kDim + i] = {};
        }
        return;
    }

    __shared__ union {
        Tile tile;
        float result[kGroup][kDim];
    } lds;

    __shared__ float maximum[kGroup], mass[kGroup], rescale[kGroup];
    auto& t          = lds.tile;
    const int* table = table_for(c, c.lanes[row]);
    const int* ids   = ids_for(c, token);
    const auto* q    = query + group * kGroup * kDim;
    if (thread < kGroup) {
        maximum[thread] = -INFINITY;
        mass[thread]    = 0.0F;
    }
    F8 value[4]{};
    for (int start = begin; start < end; start += kTile) {
        if (thread < kTile) {
            // The listed ranks are aligned groups of four, ending in a possibly short group.
            // Translate once and broadcast its first physical slot to the other three lanes.
            int first = -1;
            if (start + thread < end && thread % kBlock == 0) {
                const int id = ids[start + thread];
                first        = table[id / kPage] * kPage + id % kPage;
            }
            first              = __shfl(first, lane & ~(kBlock - 1), kWave);
            const int physical = start + thread < end ? first + thread % kBlock : -1;
            t.k_rows[thread]   = physical;
            t.v_rows[thread] =
                physical < 0 ? -1 : physical % kPage + kPage * (kv + kKv * (physical / kPage));
        }
        __syncthreads();
        const int rank = wave * 16 + axis, physical = t.k_rows[rank];
        const int head_page = physical / kPage + c.pages * kv;
        const int offset    = physical < 0 ? -1 : physical % kPage;
        F8 dots{};
#pragma unroll
        for (int kt = 0; kt < kDim / 16; ++kt) {
            const int feature = kt * 16 + half * 8;
            H8 qa{};
            if (axis < kGroup) qa = *reinterpret_cast<const H8*>(q + axis * kDim + feature);
            const H8 kb = key_operand<Tq>(p, head_page, offset, feature, kt);
            dots        = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qa, kb, dots);
        }
        if (half == 0) {
            float scale = 0.0625F;
            if constexpr (Tq) {
                if (offset >= 0) scale *= tq_scale(p.ks, head_page * kPage + offset);
            }
#pragma unroll
            for (int h = 0; h < kGroup; ++h)
                t.logits[h][rank] = offset >= 0 ? dots[h] * scale : -INFINITY;
        }
        __syncthreads();
        // Two heads per wave. Online stable softmax, with the origin shared across all
        // feature stripes. The denominator does not cross the private probability cast.
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int h   = 2 * wave + pair;
            const float a = t.logits[h][lane], b = t.logits[h][lane + kWave];
            float next = fmaxf(a, b);
#pragma unroll
            for (int d = 16; d > 0; d /= 2) next = fmaxf(next, __shfl_xor(next, d, kWave));
            const float previous = maximum[h];
            next                 = fmaxf(next, previous);
            const float alpha    = expf(previous - next);
            const float pa = expf(a - next), pb = expf(b - next);
            float sum = pa + pb;
#pragma unroll
            for (int d = 16; d > 0; d /= 2) sum += __shfl_xor(sum, d, kWave);
            if (lane == 0) {
                maximum[h] = next;
                rescale[h] = alpha;
                mass[h]    = fmaf(mass[h], alpha, sum);
            }
            if constexpr (Tq) {
                const int va = t.v_rows[lane], vb = t.v_rows[lane + kWave];
                t.probabilities[h][lane]         = va < 0 ? 0 : bf16(pa * tq_scale(p.vs, va));
                t.probabilities[h][lane + kWave] = vb < 0 ? 0 : bf16(pb * tq_scale(p.vs, vb));
            } else {
                // FP16 would discard terms such as exp(-18) before their V product.
                t.probabilities[h][lane]         = bf16(pa);
                t.probabilities[h][lane + kWave] = bf16(pb);
            }
        }
        stage_values<Tq>(p, thread, t.v_rows, &t.values[0][0]);
        __syncthreads();
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int feature = wave * 64 + 16 * f + axis;
            if (half == 0) {
#pragma unroll
                for (int h = 0; h < kGroup; ++h) value[f][h] *= rescale[h];
            }
#pragma unroll
            for (int st = 0; st < kTile / 16; ++st) {
                const int offset_k = st * 16 + half * 8;
                H8 prob{};
                if (axis < kGroup)
                    prob = *reinterpret_cast<const H8*>(&t.probabilities[axis][offset_k]);
                const H8 vals = *reinterpret_cast<const H8*>(&t.values[feature][offset_k]);
                value[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(prob, vals, value[f]);
            }
        }
        __syncthreads();
    }
    if (half == 0) {
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int feature = wave * 64 + 16 * f + axis;
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                if constexpr (Split)
                    partials[(part * kGroup + h) * kDim + feature] = value[f][h];
                else
                    lds.result[h][feature] = value[f][h] / mass[h];
            }
        }
    }
    if constexpr (Split) {
        if (thread < kGroup) stats[part * kGroup + thread] = {maximum[thread], mass[thread]};
    } else {
        __syncthreads();
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int h = wave * 2 + pair;
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = lds.result[h][lane * 8 + i];
            if constexpr (Tq) tq::unrotate_wave(x, lane);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                out[(group * kGroup + h) * kDim + lane * 8 + i] = hip_bfloat16(x[i]);
        }
    }
}

// ---- NVFP4 route -------------------------------------------------------------------------------
// The same online softmax over the same 64-key tiles as `attention`, organized around the limits
// measured on gfx1201: the staged V codes stay packed in LDS (12 KiB per tile instead of 40 KiB, so
// VGPRs and not LDS bound the resident workgroups), one dword read covers four tokens of a selected
// block, and a tile's K, V and scale reads are all outstanding before its first WMMA.

// dpp8 selectors that swap lanes i and i^S inside every aligned group of four.
consteval unsigned quad_xor(unsigned s) {
    unsigned selector = 0;
    for (unsigned lane = 0; lane < 8; ++lane) selector |= (lane ^ s) << (3 * lane);
    return selector;
}

// Lane q of a quad holds column q as four token bytes. Return token q's bytes of columns 0..3.
// The byte transpose is its own inverse, so it also turns token rows into column words.
__device__ __forceinline__ unsigned quad_transpose(unsigned word) {
    const unsigned q  = __lane_id() % 4U;
    const unsigned x1 = __builtin_amdgcn_mov_dpp8(word, quad_xor(1));
    const unsigned x2 = __builtin_amdgcn_mov_dpp8(word, quad_xor(2));
    const unsigned x3 = __builtin_amdgcn_mov_dpp8(word, quad_xor(3));
    const auto take   = [q](unsigned source, unsigned from) {
        return ((source >> (8U * q)) & 255U) << (8U * from);
    };
    return take(word, q) | take(x1, q ^ 1U) | take(x2, q ^ 2U) | take(x3, q ^ 3U);
}

// The E2M1 x E4M3 product has at most six significant bits: the BF16 truncation is exact.
__device__ __forceinline__ unsigned exact_pair(float low, float high) {
    return __builtin_amdgcn_perm(__builtin_bit_cast(unsigned, high),
                                 __builtin_bit_cast(unsigned, low), 0x07060302U);
}

using U4 = unsigned __attribute__((ext_vector_type(4)));

constexpr int kColumns     = kDim / 2;  // packed bytes of one head's token
constexpr int kColumnPitch = kTile + 8; // padded against LDS bank strides
constexpr int kGroups      = kDim / 16; // E4M3 scale groups

struct PackedTile {
    int rows[kTile]; // physical token before adding either plane's head stride
    float logits[kGroup][kTile];
    alignas(16) short probabilities[kGroup][kTile];
    alignas(16) unsigned char values[kColumns][kColumnPitch]; // two features per byte
    alignas(16) unsigned char scales[kGroups][kColumnPitch];
};

template <bool Split>
__global__ void __launch_bounds__(kThreads)
    attention_nvfp4(Columns c, Planes p, const hip_bfloat16* query, int split_slots,
                    hip_bfloat16* out, float* partials, Stats* stats) {
    const int token = static_cast<int>(blockIdx.x), kv = static_cast<int>(blockIdx.y);
    const int split = static_cast<int>(blockIdx.z), row = token / c.width;
    const int thread = static_cast<int>(threadIdx.x), wave = thread / kWave, lane = thread % kWave;
    const int axis = lane % 16, half = lane / 16;
    const int group = token * kKv + kv;
    const int part  = group * static_cast<int>(gridDim.z) + split;
    const int begin = split * split_slots;
    const int end   = c.results[row].status == 0 && token % c.width < c.results[row].count
                          ? min(c.counts[token], begin + split_slots)
                          : 0;
    if (end <= begin) {
        if constexpr (Split) {
            if (thread < kGroup) stats[part * kGroup + thread] = {-INFINITY, 0.0F};
        } else {
            for (int i = thread; i < kGroup * kDim; i += kThreads)
                out[group * kGroup * kDim + i] = {};
        }
        return;
    }
    __shared__ PackedTile t;
    __shared__ float maximum[kGroup], mass[kGroup], rescale[kGroup];
    // The query is read by every tile. Keep its rows in LDS beside the tile.
    __shared__ alignas(16) short queries[kGroup][kDim];
    const int* table = table_for(c, c.lanes[row]);
    const int* ids   = ids_for(c, token);
    {
        const auto* q = reinterpret_cast<const H8*>(query + group * kGroup * kDim);
        for (int i = thread; i < kGroup * kDim / 8; i += kThreads)
            *reinterpret_cast<H8*>(&queries[0][0] + 8 * i) = q[i];
    }
    if (thread < kGroup) {
        maximum[thread] = -INFINITY;
        mass[thread]    = 0.0F;
    }
    F8 value[4]{};
    // One lane per selected block translates it; the lanes of its quad derive their own token.
    const auto translate = [&](int start) {
        int first = -1;
        if (thread < kTile && thread % kBlock == 0 && start + thread < end) {
            const int id = ids[start + thread];
            first        = table[id / kPage] * kPage + id % kPage;
        }
        return first;
    };
    int first = translate(begin);
    for (int start = begin; start < end; start += kTile) {
        if (thread < kTile && thread % kBlock == 0) {
#pragma unroll
            for (int j = 0; j < kBlock; ++j)
                t.rows[thread + j] = start + thread + j < end ? first + j : -1;
        }
        __syncthreads();
        first = start + kTile < end ? translate(start + kTile) : -1;

        // Keys: lane q of the quad reads four tokens of packed column 4*k+q, then the quad
        // transposes. A partial block may own bytes past the visible prefix; its tokens are masked.
        const int rank = wave * 16 + axis, physical = t.rows[rank];
        const int block_row = t.rows[rank & ~(kBlock - 1)];
        const bool live     = physical >= 0;
        unsigned key[kGroups]{}, key_scale[kGroups]{};
        if (block_row >= 0) {
            const auto page   = static_cast<std::size_t>(block_row / kPage + c.pages * kv);
            const int offset  = block_row % kPage;
            const auto* codes = p.k + kPage * (page * kColumns + 4 * half + axis % 4) + offset;
            const auto* scale = p.ks + kPage * (page * kGroups) + offset + axis % 4;
#pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                key[g]       = *reinterpret_cast<const unsigned*>(codes + g * 8 * kPage);
                key_scale[g] = scale[g * kPage];
            }
        }
        // Values: a lane reads 32 features of one token; the quad holds the block's four tokens.
        constexpr int kItems = kTile * kColumns / 16 / kThreads;
        U4 packed[kItems]{};
        U4 value_scale{};
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int item = thread + i * kThreads;
            const int r    = t.rows[item % kTile];
            if (r >= 0) {
                const auto v_row =
                    static_cast<std::size_t>(r % kPage + kPage * (kv + kKv * (r / kPage)));
                packed[i] =
                    *reinterpret_cast<const U4*>(p.v + v_row * kColumns + item / kTile * 16);
            }
        }
        if (thread < kTile && t.rows[thread] >= 0) {
            const int r = t.rows[thread];
            const auto v_row =
                static_cast<std::size_t>(r % kPage + kPage * (kv + kKv * (r / kPage)));
            value_scale = *reinterpret_cast<const U4*>(p.vs + v_row * kGroups);
        }

        F8 dots{};
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            H8 qa{};
            if (axis < kGroup) qa = *reinterpret_cast<const H8*>(&queries[axis][g * 16 + half * 8]);
            const unsigned bytes = quad_transpose(key[g]);
            const float scale   = live ? fp8_scale(static_cast<unsigned char>(key_scale[g])) : 0.0F;
            const unsigned low  = e2m1_high(bytes & 0x0f0f0f0fU),
                           high = e2m1_high((bytes >> 4U) & 0x0f0f0f0fU);
            U4 kb;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                kb[i] = exact_pair(tq::high_byte_float(low >> (8 * i)) * scale,
                                   tq::high_byte_float(high >> (8 * i)) * scale);
            dots = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qa, __builtin_bit_cast(H8, kb),
                                                                     dots);
        }
        if (half == 0) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h)
                t.logits[h][rank] = live ? dots[h] * 0.0625F : -INFINITY;
        }
#pragma unroll
        for (int i = 0; i < kItems; ++i) {
            const int item       = thread + i * kThreads;
            const int first_rank = item % kTile & ~(kBlock - 1), chunk = item / kTile;
#pragma unroll
            for (int w = 0; w < 4; ++w)
                *reinterpret_cast<unsigned*>(&t.values[chunk * 16 + 4 * w + lane % 4][first_rank]) =
                    quad_transpose(packed[i][w]);
        }
        if (thread < kTile) {
#pragma unroll
            for (int w = 0; w < 4; ++w)
                *reinterpret_cast<unsigned*>(&t.scales[4 * w + lane % 4][thread & ~(kBlock - 1)]) =
                    quad_transpose(value_scale[w]);
        }
        __syncthreads();
        // Two heads per wave, with the softmax origin shared across all feature stripes.
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int h   = 2 * wave + pair;
            const float a = t.logits[h][lane], b = t.logits[h][lane + kWave];
            float next = fmaxf(a, b);
#pragma unroll
            for (int d = 16; d > 0; d /= 2) next = fmaxf(next, __shfl_xor(next, d, kWave));
            const float previous = maximum[h];
            next                 = fmaxf(next, previous);
            const float alpha    = expf(previous - next);
            const float pa = expf(a - next), pb = expf(b - next);
            float sum = pa + pb;
#pragma unroll
            for (int d = 16; d > 0; d /= 2) sum += __shfl_xor(sum, d, kWave);
            if (lane == 0) {
                maximum[h] = next;
                rescale[h] = alpha;
                mass[h]    = fmaf(mass[h], alpha, sum);
            }
            t.probabilities[h][lane]         = bf16(pa);
            t.probabilities[h][lane + kWave] = bf16(pb);
        }
        __syncthreads();
        if (half == 0) {
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                const float alpha = rescale[h];
#pragma unroll
                for (int f = 0; f < 4; ++f) value[f][h] *= alpha;
            }
        }
        // Each WMMA's 16 columns are the features of one scale group.
#pragma unroll
        for (int st = 0; st < kTile / 16; ++st) {
            const int offset_k = st * 16 + half * 8;
            H8 prob{};
            if (axis < kGroup)
                prob = *reinterpret_cast<const H8*>(&t.probabilities[axis][offset_k]);
#pragma unroll
            for (int f = 0; f < 4; ++f) {
                const int g = wave * 4 + f;
                const auto codes =
                    *reinterpret_cast<const uint2*>(&t.values[g * 8 + axis / 2][offset_k]);
                const auto scales    = *reinterpret_cast<const uint2*>(&t.scales[g][offset_k]);
                const unsigned shift = 4U * (axis % 2);
                const unsigned lo    = e2m1_high((codes.x >> shift) & 0x0f0f0f0fU);
                const unsigned hi    = e2m1_high((codes.y >> shift) & 0x0f0f0f0fU);
                float x[8];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    x[i]     = tq::high_byte_float(lo >> (8 * i)) *
                               fp8_scale(static_cast<unsigned char>(scales.x >> (8 * i)));
                    x[i + 4] = tq::high_byte_float(hi >> (8 * i)) *
                               fp8_scale(static_cast<unsigned char>(scales.y >> (8 * i)));
                }
                const U4 vals{exact_pair(x[0], x[1]), exact_pair(x[2], x[3]),
                              exact_pair(x[4], x[5]), exact_pair(x[6], x[7])};
                value[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    prob, __builtin_bit_cast(H8, vals), value[f]);
            }
        }
        __syncthreads();
    }
    if (half == 0) {
#pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int feature = wave * 64 + 16 * f + axis;
#pragma unroll
            for (int h = 0; h < kGroup; ++h) {
                if constexpr (Split)
                    partials[(part * kGroup + h) * kDim + feature] = value[f][h];
                else
                    out[(group * kGroup + h) * kDim + feature] =
                        hip_bfloat16(value[f][h] / mass[h]);
            }
        }
    }
    if constexpr (Split) {
        if (thread < kGroup) stats[part * kGroup + thread] = {maximum[thread], mass[thread]};
    }
}

// Query `token`'s visible slots, or zero when it publishes nothing.
__device__ __forceinline__ int selected_slots(Columns c, int token) {
    return token < c.width && c.results[0].status == 0 && token < c.results[0].count
               ? c.counts[token]
               : 0;
}

// An element belongs to the first list that holds it; its position in the merged list is the
// number of such owners below it, summed over the lists.
__global__ __launch_bounds__(512) void join_blocks(Columns c, JoinedBlock* lists, int* sizes,
                                                   int begin) {
    constexpr int kLanes = 512, kChunk = ceil_div(kJoinList, kLanes);
    __shared__ int blocks[kJoinList];
    __shared__ int size[kJoin];
    __shared__ unsigned short owned[kJoinList + 1], sums[2][kLanes];
    const int thread = static_cast<int>(threadIdx.x), group = static_cast<int>(blockIdx.x);
    const int query = begin + group * kJoin;
    if (thread < kJoin)
        size[thread] = min(ceil_div(selected_slots(c, query + thread), kBlock), kJoinBlocks);
    __syncthreads();
    for (int i = thread; i < kJoinList; i += kLanes) {
        const int q = i / kJoinBlocks, rank = i % kJoinBlocks;
        if (rank < size[q]) blocks[i] = ids_for(c, query + q)[rank * kBlock];
    }
    __syncthreads();
    const auto lower = [&](int q, int id) {
        int lo = 0, hi = size[q];
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if (blocks[q * kJoinBlocks + mid] < id)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo;
    };
    const auto holds = [&](int q, int at, int id) {
        return at < size[q] && blocks[q * kJoinBlocks + at] == id;
    };
    // Exclusive owner counts over the concatenated lists: each thread's chunk, then a scan.
    unsigned own = 0;
    for (int j = 0; j < kChunk; ++j) {
        const int i = thread * kChunk + j, q = i / kJoinBlocks;
        bool mine = i < kJoinList && i % kJoinBlocks < size[q];
        for (int p = 0; mine && p < q; ++p) mine = !holds(p, lower(p, blocks[i]), blocks[i]);
        own |= static_cast<unsigned>(mine) << j;
    }
    const int count = __popc(own);
    int side        = 0;
    sums[0][thread] = static_cast<unsigned short>(count);
    __syncthreads();
    for (int d = 1; d < kLanes; d *= 2, side ^= 1) {
        sums[side ^ 1][thread] = sums[side][thread] + (thread >= d ? sums[side][thread - d] : 0);
        __syncthreads();
    }
    const int below = sums[side][thread] - count;
    for (int j = 0; j < kChunk; ++j) {
        const int i = thread * kChunk + j;
        if (i <= kJoinList)
            owned[i] = static_cast<unsigned short>(below + __popc(own & ((1U << j) - 1U)));
    }
    if (thread == 0) sizes[group] = sums[side][kLanes - 1];
    __syncthreads();
    for (int j = 0; j < kChunk; ++j) {
        if ((own >> j & 1U) == 0) continue;
        const int id     = blocks[thread * kChunk + j];
        unsigned queries = 0;
        int position     = 0;
        for (int q = 0; q < kJoin; ++q) {
            const int at = lower(q, id);
            position += owned[q * kJoinBlocks + at] - owned[q * kJoinBlocks];
            queries |= static_cast<unsigned>(holds(q, at, id)) << q;
        }
        lists[std::size_t(group) * kJoinList + position] = {id, queries};
    }
}

constexpr int kJoinWaves = kJoin * kGroup / 16, kJoinThreads = kJoinWaves * kWave;
constexpr int kJoinTile = 32, kTileBlocks = kJoinTile / kBlock;

struct JoinedTile {
    struct Meta {
        int row[kTileBlocks]; // physical token of the block, or -1
        int id[kTileBlocks];
        unsigned queries[kTileBlocks];
    } meta[2]; // this tile and the next

    alignas(16) short keys[kJoinTile][kDim + 8];   // [token][feature]
    alignas(16) short values[kDim][kJoinTile + 8]; // [feature][token]
};

// attention_nvfp4 for a group of queries on one KV head. Every wave owns two queries' eight heads
// over all features, so scores and probabilities stay in its registers; the unpacked tile is
// shared. A wave skips sixteen tokens that neither of its queries sees.
__global__ void __launch_bounds__(kJoinThreads)
    attention_joined(Columns c, Planes p, const hip_bfloat16* query, const JoinedBlock* lists,
                     const int* sizes, hip_bfloat16* out, int begin) {
    constexpr float kFloor = -3.0e38F; // finite, so that an unseen tile leaves a row's state alone
    const int group = static_cast<int>(blockIdx.x), kv = static_cast<int>(blockIdx.y);
    const int thread = static_cast<int>(threadIdx.x), lane = thread % kWave;
    const int wave = __builtin_amdgcn_readfirstlane(thread / kWave);
    const int axis = lane % 16, half = lane / 16;
    const int member = wave * 2 + axis / kGroup, token = begin + group * kJoin + member;
    const int blocks       = c.results[0].status == 0 ? sizes[group] : 0;
    const int visible      = selected_slots(c, token) != 0 ? c.slots[token] + 1 : 0;
    const std::size_t head = (std::size_t(token) * kKv + kv) * kGroup + axis % kGroup;
    __shared__ JoinedTile t;
    __shared__ int horizon; // slots any query of the group sees
    const int* table        = table_for(c, c.lanes[0]);
    const JoinedBlock* list = lists + std::size_t(group) * kJoinList;
    H8 q[kGroups]{};
    if (visible > 0) {
        const auto* source = reinterpret_cast<const H8*>(query + head * kDim) + half;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) q[g] = source[2 * g];
    }
    if (thread == 0) horizon = 0;
    __syncthreads();
    if (lane % kGroup == 0 && half == 0) atomicMax(&horizon, visible);

    JoinedBlock next{};
    int next_page        = -1;
    const auto translate = [&](int tile) {
        const int i = tile * kTileBlocks + thread;
        next_page   = -1;
        if (thread < kTileBlocks && i < blocks) {
            next      = list[i];
            next_page = table[next.id / kPage];
        }
    };
    const auto publish = [&](int tile) {
        if (thread < kTileBlocks) {
            auto& m           = t.meta[tile & 1];
            m.row[thread]     = next_page < 0 ? -1 : next_page * kPage + next.id % kPage;
            m.id[thread]      = next.id;
            m.queries[thread] = next_page < 0 ? 0U : next.queries;
        }
    };
    // Keys: lane j of a quad reads four tokens of one packed column, and the quad transposes to
    // eight features of token j. Values: lane j reads 32 features of token j, and the quad
    // transposes to the block's four tokens of eight features.
    constexpr int kKeyItems = kJoinTile * kDim / 8 / kJoinThreads;
    static_assert(kJoinTile * kColumns / 16 == kJoinThreads);
    const int quad = thread / 4, member_token = thread % 4;
    unsigned key[kKeyItems], key_scale[kKeyItems], value_scale;
    U4 packed;
    const auto fetch = [&](int tile) {
        const auto& m = t.meta[tile & 1];
#pragma unroll
        for (int i = 0; i < kKeyItems; ++i) {
            const int item = quad + i * (kJoinThreads / 4), columns = item / kTileBlocks;
            const int row = m.row[item % kTileBlocks];
            key[i] = key_scale[i] = 0;
            if (row >= 0) {
                const auto page  = static_cast<std::size_t>(row / kPage + c.pages * kv);
                const int offset = row % kPage;
                key[i]           = *reinterpret_cast<const unsigned*>(
                    p.k + kPage * (page * kColumns + columns * 4 + member_token) + offset);
                key_scale[i] = p.ks[kPage * (page * kGroups + columns / 2) + offset + member_token];
            }
        }
        const int row = m.row[quad % kTileBlocks];
        packed        = {};
        value_scale   = 0;
        // Bytes past the group's horizon are unwritten: they must not reach a zero probability.
        if (row >= 0 && m.id[quad % kTileBlocks] + member_token < horizon) {
            const int r = row + member_token, chunk = quad / kTileBlocks;
            const auto v_row =
                static_cast<std::size_t>(r % kPage + kPage * (kv + kKv * (r / kPage)));
            packed = *reinterpret_cast<const U4*>(p.v + v_row * kColumns + chunk * 16);
            value_scale =
                *reinterpret_cast<const unsigned short*>(p.vs + v_row * kGroups + chunk * 2);
        }
    };
    const auto unpack = [&] {
#pragma unroll
        for (int i = 0; i < kKeyItems; ++i) {
            const int item       = quad + i * (kJoinThreads / 4);
            const unsigned bytes = quad_transpose(key[i]);
            const float scale    = fp8_scale(static_cast<unsigned char>(key_scale[i]));
            const unsigned low   = e2m1_high(bytes & 0x0f0f0f0fU),
                           high  = e2m1_high((bytes >> 4U) & 0x0f0f0f0fU);
            U4 k;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                k[e] = exact_pair(tq::high_byte_float(low >> (8 * e)) * scale,
                                  tq::high_byte_float(high >> (8 * e)) * scale);
            *reinterpret_cast<U4*>(
                &t.keys[item % kTileBlocks * kBlock + member_token][item / kTileBlocks * 8]) = k;
        }
        const int first   = quad % kTileBlocks * kBlock,
                  feature = quad / kTileBlocks * 32 + 2 * member_token;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const unsigned scales = quad_transpose((value_scale >> (8 * g) & 0xffU) * 0x01010101U);
            float scale[4];
#pragma unroll
            for (int j = 0; j < 4; ++j)
                scale[j] = fp8_scale(static_cast<unsigned char>(scales >> (8 * j)));
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const unsigned bytes = quad_transpose(packed[2 * g + w]);
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const unsigned v = e2m1_high((bytes >> (4 * n)) & 0x0f0f0f0fU);
                    const uint2 four =
                        make_uint2(exact_pair(tq::high_byte_float(v) * scale[0],
                                              tq::high_byte_float(v >> 8) * scale[1]),
                                   exact_pair(tq::high_byte_float(v >> 16) * scale[2],
                                              tq::high_byte_float(v >> 24) * scale[3]));
                    *reinterpret_cast<uint2*>(&t.values[feature + 16 * g + 8 * w + n][first]) =
                        four;
                }
            }
        }
    };

    F8 value[kGroups]{};
    float reference = kFloor, mass = 0.0F;
    const int tiles = ceil_div(blocks, kTileBlocks);
    translate(0);
    publish(0);
    translate(1);
    __syncthreads();
    if (tiles > 0) fetch(0);
    for (int tile = 0; tile < tiles; ++tile) {
        __syncthreads();
        unpack();
        publish(tile + 1);
        translate(tile + 2);
        __syncthreads();
        fetch(tile + 1);
        const auto& m = t.meta[tile & 1];
#pragma unroll 1
        for (int part = 0; part < kJoinTile / 16; ++part) {
            const int first = part * 16 + half * 8;
            unsigned seen   = 0;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int block = first / kBlock + b;
                const int count = m.queries[block] >> member & 1U
                                      ? min(max(visible - m.id[block], 0), kBlock)
                                      : 0;
                seen |= ((1U << count) - 1U) << (b * kBlock);
            }
            if (__ballot(seen != 0) == 0) continue;
            F8 score{};
#pragma unroll
            for (int g = 0; g < kGroups; ++g)
                score = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    *reinterpret_cast<const H8*>(&t.keys[part * 16 + axis][g * 16 + half * 8]),
                    q[g], score);
            float largest = -INFINITY;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                score[e] = seen >> e & 1U ? score[e] * 0.0625F : -INFINITY;
                largest  = fmaxf(largest, score[e]);
            }
            // Follow the maximum exactly: the largest probability is then one, free of rounding.
            if (__ballot(largest > reference) != 0) {
                const float raised =
                    fmaxf(reference, fmaxf(largest, __shfl_xor(largest, 16, kWave)));
                const float alpha = expf(reference - raised);
                reference         = raised;
                mass *= alpha;
#pragma unroll
                for (int g = 0; g < kGroups; ++g) value[g] *= alpha;
            }
            U4 probability;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const hip_bfloat16 a(expf(score[2 * e] - reference)),
                    b(expf(score[2 * e + 1] - reference));
                // Normalize by the weights actually applied, so that part of their rounding
                // cancels.
                mass += static_cast<float>(a) + static_cast<float>(b);
                probability[e] = static_cast<unsigned short>(a.data) |
                                 static_cast<unsigned>(static_cast<unsigned short>(b.data)) << 16U;
            }
#pragma unroll
            for (int g = 0; g < kGroups; ++g)
                value[g] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    *reinterpret_cast<const H8*>(&t.values[g * 16 + axis][first]),
                    __builtin_bit_cast(H8, probability), value[g]);
        }
    }
    if (token >= c.width) return;
    mass += __shfl_xor(mass, 16, kWave);
    const float scale = mass > 0.0F ? 1.0F / mass : 0.0F;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
#pragma unroll
        for (int e = 0; e < 8; ++e)
            out[head * kDim + g * 16 + half * 8 + e] = hip_bfloat16(value[g][e] * scale);
    }
}

template <bool Tq>
__global__ void merge(const float* partials, const Stats* stats, int splits, hip_bfloat16* out) {
    const int group = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x) % kWave;
    const int wave  = static_cast<int>(threadIdx.x) / kWave;
    const int h     = wave + kWaves * static_cast<int>(blockIdx.y);
    const int first = group * splits * kGroup + h;
    float max_score = -INFINITY;
    for (int s = 0; s < splits; ++s)
        max_score = fmaxf(max_score, stats[first + s * kGroup].maximum);
    float result[8]{}, mass = 0.0F;
    for (int s = 0; s < splits; ++s) {
        const int item   = first + s * kGroup;
        const Stats stat = stats[item];
        if (stat.mass == 0.0F) continue; // this partial's value storage is not initialized
        const float scale = expf(stat.maximum - max_score);
        mass              = fmaf(scale, stat.mass, mass);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            result[i] = fmaf(scale, partials[item * kDim + lane * 8 + i], result[i]);
    }
    if (mass > 0.0F) {
        const float inv = 1.0F / mass;
#pragma unroll
        for (int i = 0; i < 8; ++i) result[i] *= inv;
        if constexpr (Tq) tq::unrotate_wave(result, lane);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
        out[(group * kGroup + h) * kDim + lane * 8 + i] = hip_bfloat16(result[i]);
}

template <bool Tq>
void launch(Columns c, Planes p, Plan cfg, int queries, const Tensor& q, const Tensor& q_norm,
            const Tensor& out, DeviceSpan scratch, hipStream_t stream) {
    auto* query = static_cast<hip_bfloat16*>(scratch.data);
    auto* dst   = static_cast<hip_bfloat16*>(out.data);
    hipLaunchKernelGGL((prepare<Tq>), dim3(queries), dim3(kHeads * kWave), 0, stream, c,
                       static_cast<const hip_bfloat16*>(q.data),
                       static_cast<const hip_bfloat16*>(q_norm.data), query);
    HIP_CHECK(hipGetLastError());
    if (!Tq && cfg.join) {
        auto* lists =
            reinterpret_cast<JoinedBlock*>(static_cast<std::byte*>(scratch.data) + cfg.query_bytes);
        auto* sizes = reinterpret_cast<int*>(
            lists + std::size_t(ceil_div(std::min(queries, kJoinPanel), kJoin)) * kJoinList);
        for (int begin = 0; begin < queries; begin += kJoinPanel) {
            const int groups = ceil_div(std::min(kJoinPanel, queries - begin), kJoin);
            hipLaunchKernelGGL(join_blocks, dim3(groups), dim3(512), 0, stream, c, lists, sizes,
                               begin);
            HIP_CHECK(hipGetLastError());
            hipLaunchKernelGGL(attention_joined, dim3(groups, kKv), dim3(kJoinThreads), 0, stream,
                               c, p, query, lists, sizes, dst, begin);
            HIP_CHECK(hipGetLastError());
        }
    } else if (cfg.splits == 1) {
        if constexpr (Tq)
            hipLaunchKernelGGL((attention<true, false>), dim3(queries, kKv), dim3(kThreads), 0,
                               stream, c, p, query, cfg.split_slots, dst, nullptr, nullptr);
        else
            hipLaunchKernelGGL((attention_nvfp4<false>), dim3(queries, kKv), dim3(kThreads), 0,
                               stream, c, p, query, cfg.split_slots, dst, nullptr, nullptr);
        HIP_CHECK(hipGetLastError());
    } else {
        auto* partials =
            reinterpret_cast<float*>(static_cast<std::byte*>(scratch.data) + cfg.query_bytes);
        auto* stats = reinterpret_cast<Stats*>(partials + queries * kHeads * cfg.splits * kDim);
        if constexpr (Tq)
            hipLaunchKernelGGL((attention<true, true>), dim3(queries, kKv, cfg.splits),
                               dim3(kThreads), 0, stream, c, p, query, cfg.split_slots, dst,
                               partials, stats);
        else
            hipLaunchKernelGGL((attention_nvfp4<true>), dim3(queries, kKv, cfg.splits),
                               dim3(kThreads), 0, stream, c, p, query, cfg.split_slots, dst,
                               partials, stats);
        HIP_CHECK(hipGetLastError());
        hipLaunchKernelGGL((merge<Tq>), dim3(queries * kKv, kGroup / kWaves), dim3(kThreads), 0,
                           stream, partials, stats, cfg.splits, dst);
        HIP_CHECK(hipGetLastError());
    }
}

} // namespace

std::size_t qsa_selected_attention_workspace_bytes(int width, int rows, int max_visible_tokens,
                                                   QsaSelectBudget budget) {
    return plan(width, rows, max_visible_tokens, budget).bytes;
}

void qsa_selected_attention(const Tensor& q, const Tensor& q_norm, const QsaAppendPanel& panel,
                            const QsaPagedLayer& layer, QsaSelectBudget budget,
                            int max_visible_tokens, const Tensor& selected_ids,
                            const Tensor& selected_count, const Tensor& output, DeviceSpan scratch,
                            hipStream_t stream) {
    const int w = panel.slots.ne[0], b = panel.slots.ne[1];
    const auto cfg     = plan(w, b, max_visible_tokens, budget);
    const auto& tables = layer.block_tables();
    if (stream == nullptr || max_visible_tokens > tables.ne[0] * kPage || b > tables.ne[1] ||
        panel.lanes == nullptr ||
        reinterpret_cast<std::uintptr_t>(panel.lanes) % alignof(QsaAppendLane) != 0 ||
        panel.results == nullptr ||
        reinterpret_cast<std::uintptr_t>(panel.results) % alignof(QsaAppendResult) != 0 ||
        scratch.data == nullptr || scratch.bytes < cfg.bytes ||
        reinterpret_cast<std::uintptr_t>(scratch.data) % kAlign != 0) {
        throw std::invalid_argument("QSA attention table, stream, panel or scratch is invalid");
    }
    const int capacity = qsa_selected_capacity(budget);
    require_tensor(q, DType::BF16, {kDim, kHeads, w, b}, alignof(hip_bfloat16));
    require_tensor(q_norm, DType::BF16, {kDim, 1, 1, 1}, alignof(hip_bfloat16));
    require_tensor(output, DType::BF16, {kDim, kHeads, w, b}, alignof(hip_bfloat16));
    require_tensor(panel.slots, DType::I32, {w, b, 1, 1}, alignof(int));
    require_tensor(panel.positions, DType::I32, {w, 3, b, 1}, alignof(int));
    require_tensor(selected_ids, DType::I32, {capacity, w, b, 1}, alignof(int));
    require_tensor(selected_count, DType::I32, {w, b, 1, 1}, alignof(int));
    const auto ingress = panel_inputs(panel);
    const std::array inputs{range(q),   range(q_norm), range(selected_ids), range(selected_count),
                            ingress[0], ingress[1],    ingress[2]};
    const std::array writes{range(output), result_range(panel), range(scratch.data, cfg.bytes)};
    for (std::size_t i = 0; i < writes.size(); ++i) {
        for (auto r : inputs) disjoint(writes[i], r);
        for (std::size_t j = 0; j < i; ++j) disjoint(writes[i], writes[j]);
    }
    check_pool_aliases(*layer.pool_, inputs);
    check_pool_aliases(*layer.pool_, writes);
    const auto& core = layer.core();
    const Columns c{static_cast<const int*>(panel.slots.data),
                    static_cast<const int*>(panel.positions.data),
                    panel.lanes,
                    panel.results,
                    static_cast<const int*>(tables.data),
                    static_cast<const int*>(selected_ids.data),
                    static_cast<const int*>(selected_count.data),
                    w,
                    tables.ne[0],
                    tables.ne[1],
                    layer.block_keys().ne[2],
                    static_cast<int>(budget),
                    capacity,
                    max_visible_tokens};
    const Planes p{static_cast<const unsigned char*>(core.key_pages.data),
                   static_cast<const unsigned char*>(core.value_pages.data),
                   static_cast<const unsigned char*>(core.key_scale_pages.data),
                   static_cast<const unsigned char*>(core.value_scale_pages.data)};
    if (core.format == KvCacheFormat::TqK4V3)
        launch<true>(c, p, cfg, w * b, q, q_norm, output, scratch, stream);
    else
        launch<false>(c, p, cfg, w * b, q, q_norm, output, scratch, stream);
}

} // namespace ninfer::ops
