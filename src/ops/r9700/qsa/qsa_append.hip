#include "ninfer/ops/qsa.h"

#include "core/device.h"
#include "ops/r9700/kv/fp8_int4_kv_append.h"
#include "ops/r9700/qsa/qsa_rope.h"
#include "ops/r9700/qsa/qsa_validation.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using namespace r9700::kv;
using namespace qsa_detail;
constexpr int kWave              = 32;
constexpr int kAxes              = 3;
constexpr int kValidationThreads = 128;
constexpr int kSealWaves         = 4;
static_assert(kPagedKVPageSize % kQsaBlockTokens == 0);

__device__ float wave_sum(float x) {
    for (int delta = kWave / 2; delta > 0; delta /= 2) x += __shfl_xor(x, delta, kWave);
    return x;
}

struct Columns {
    const std::int32_t* slots;
    const std::int32_t* positions;
    const QsaAppendLane* lanes;
    QsaAppendResult* results;
    const std::int32_t* tables;
    int width;
    int logical_pages;
};

__device__ const std::int32_t* position(const Columns& cols, int row, int col) {
    return cols.positions + row * kAxes * cols.width + col;
}

__device__ int physical_page(const Columns& cols, int table_row, int slot) {
    return cols.tables[table_row * cols.logical_pages + slot / kPagedKVPageSize];
}

// Active columns must be a contiguous prefix. Their declared slots must match their column
// ordinals, so count == last_active+1 proves there is no hole or duplicate. The whole row is
// rejected before any writer runs if a slot, position or page-table address is malformed.
__global__ void validate_panel(Columns cols, int table_rows, int physical_pages) {
    const int row               = static_cast<int>(blockIdx.x);
    const QsaAppendLane control = cols.lanes[row];
    if (control.table_row < 0 || control.table_row >= table_rows || control.round_id == 0 ||
        control.mapping_generation == 0 ||
        control.mapped_pages > static_cast<unsigned>(cols.logical_pages) ||
        control.first_position > control.mapped_pages * kPagedKVPageSize ||
        control.max_append > control.mapped_pages * kPagedKVPageSize - control.first_position ||
        control.max_append > static_cast<unsigned>(cols.width)) {
        if (threadIdx.x == 0) cols.results[row] = {0, Fp8Int4KvAppendInvalidAddress, 0};
        return;
    }
    __shared__ int count;
    __shared__ int end;
    __shared__ unsigned status;
    if (threadIdx.x == 0) {
        count  = 0;
        end    = 0;
        status = 0;
    }
    __syncthreads();
    int local_count = 0;
    int local_end   = 0;
    unsigned flags  = 0;
    for (int col = static_cast<int>(threadIdx.x); col < cols.width; col += kValidationThreads) {
        const int slot = cols.slots[row * cols.width + col];
        if (slot == -1) continue;
        ++local_count;
        local_end = col + 1;
        if (static_cast<unsigned>(col) >= control.max_append ||
            slot != static_cast<int>(control.first_position) + col) {
            flags |= Fp8Int4KvAppendInvalidPosition;
            continue;
        }
        // Within a valid contiguous row, a new page is first touched at column 0
        // or its slot 0. A hole anywhere in the active prefix rejects the row below.
        if (col == 0 || slot % kPagedKVPageSize == 0) {
            const int page = physical_page(cols, control.table_row, slot);
            if (page < 0 || page >= physical_pages) flags |= Fp8Int4KvAppendInvalidAddress;
        }
        const auto* pos = position(cols, row, col);
        for (int axis = 0; axis < kAxes; ++axis) {
            if (static_cast<unsigned>(pos[axis * cols.width]) >= kQsaMaximumContext)
                flags |= Fp8Int4KvAppendInvalidPosition;
        }
    }
    if (local_count != 0) {
        atomicAdd(&count, local_count);
        atomicMax(&end, local_end);
    }
    if (flags != 0) atomicOr(&status, flags);
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned error = status | (count != end ? Fp8Int4KvAppendInvalidPosition : 0U);
        cols.results[row]    = {error == 0 ? count : 0, error, 0};
    }
}

__global__ void complete_append(const QsaAppendLane* lanes, QsaAppendResult* results, int rows) {
    const auto r = static_cast<int>(threadIdx.x);
    if (r < rows) results[r].completed_round = lanes[r].round_id;
}

// Bound device view of one layer's QsaOpenBlocks.
struct Ring {
    std::byte* data;
    std::size_t slot_stride;
    std::size_t row_stride;
};

__device__ std::byte* ring_entry(const Ring& ring, int table_row, int slot) {
    return ring.data + static_cast<std::size_t>(table_row) * ring.row_stride +
           static_cast<std::size_t>(slot % kQsaOpenSlots) * ring.slot_stride;
}

__device__ hip_bfloat16* ring_key(const Ring& ring, int table_row, int slot) {
    return reinterpret_cast<hip_bfloat16*>(ring_entry(ring, table_row, slot));
}

__device__ std::int32_t* ring_position(const Ring& ring, int table_row, int slot) {
    return reinterpret_cast<std::int32_t*>(ring_entry(ring, table_row, slot) +
                                           kQsaIndexHeadDim * sizeof(hip_bfloat16));
}

__global__ void prepare_keys(Columns cols, const hip_bfloat16* k, const hip_bfloat16* k_norm,
                             const hip_bfloat16* index_k, hip_bfloat16* represented_k, Ring ring) {
    const int row   = static_cast<int>(blockIdx.y);
    const int col   = static_cast<int>(blockIdx.x) / kQsaKvHeads;
    const int count = cols.results[row].count;
    if (col >= count) return;
    const int head    = static_cast<int>(blockIdx.x) % kQsaKvHeads;
    const int f       = static_cast<int>(threadIdx.x);
    const int token   = row * cols.width + col;
    const int offset  = (token * kQsaKvHeads + head) * kQsaHeadDim + f;
    const float key   = static_cast<float>(k[offset]);
    const float gamma = 1.0F + static_cast<float>(k_norm[f]);
    const auto* pos   = position(cols, row, col);
    if (head == 0) {
        // The newest columns have distinct ring slots. Sealing has already run.
        const bool keep     = col >= count - kQsaOpenColumns;
        const int slot      = cols.slots[token];
        const int table_row = cols.lanes[row].table_row;
        if (f < kQsaIndexHeadDim) {
            const auto index = index_k[token * kQsaIndexHeadDim + f];
            if (keep) ring_key(ring, table_row, slot)[f] = index;
            if (!isfinite(static_cast<float>(index)))
                atomicOr(&cols.results[row].status, Fp8Int4KvAppendNonfiniteInput);
        }
        if (keep && f < kAxes) ring_position(ring, table_row, slot)[f] = pos[f * cols.width];
    }
    __shared__ float partial[kQsaHeadDim / kWave];
    __shared__ float normed[2 * kWave];
    __shared__ float inverse_rms;
    const float sum = wave_sum(key * key);
    if (f % kWave == 0) partial[f / kWave] = sum;
    __syncthreads();
    if (f == 0) {
        float total = 0.0F;
        for (float x : partial) total += x;
        if (!isfinite(total)) atomicOr(&cols.results[row].status, Fp8Int4KvAppendNonfiniteInput);
        inverse_rms = rsqrtf(total / kQsaHeadDim + 1.0e-6F);
    }
    __syncthreads();
    const hip_bfloat16 norm(key * inverse_rms * gamma);
    if (f < 2 * kWave) normed[f] = static_cast<float>(norm);
    __syncthreads();
    if (f < kWave) {
        float sine, cosine;
        qsa_detail::core_rope_coefficients(pos[(f % kAxes) * cols.width], f, sine, cosine);
        const float x = normed[f], y = normed[f + kWave];
        represented_k[offset]         = hip_bfloat16(x * cosine - y * sine);
        represented_k[offset + kWave] = hip_bfloat16(y * cosine + x * sine);
    } else if (f >= 2 * kWave) {
        represented_k[offset] = norm;
    }
}

// Runs before prepare_keys of the same append: a slot before the row's first position is
// read from the ring as the previous appends left it, a later one from this panel.
__global__ void seal_blocks(Columns cols, const hip_bfloat16* index_k, Ring ring,
                            hip_bfloat16* sealed_pages, const hip_bfloat16* weight) {
    const int row = static_cast<int>(blockIdx.y);
    const int col =
        static_cast<int>(blockIdx.x) * kSealWaves + static_cast<int>(threadIdx.x) / kWave;
    if (col >= cols.results[row].count) return;
    const int slot = cols.slots[row * cols.width + col];
    if (slot % kQsaBlockTokens != kQsaBlockTokens - 1) return;
    const int lane = static_cast<int>(threadIdx.x) % kWave;
    // Sealing itself can reject nonfinite results. Use an atomic observation since
    // another wave may already be reporting that error for this row.
    const unsigned status = lane == 0 ? atomicOr(&cols.results[row].status, 0U) : 0U;
    if (__shfl(status, 0, kWave) != 0) return;
    const int table_row = cols.lanes[row].table_row;
    const auto page     = static_cast<std::size_t>(physical_page(cols, table_row, slot));
    const int first     = slot % kPagedKVPageSize - (kQsaBlockTokens - 1);
    const int first_col = col - (kQsaBlockTokens - 1);
    const hip_bfloat16* raw[kQsaBlockTokens];
#pragma unroll
    for (int j = 0; j < kQsaBlockTokens; ++j) {
        raw[j] = first_col + j >= 0
                     ? index_k + (row * cols.width + first_col + j) * kQsaIndexHeadDim
                     : ring_key(ring, table_row, slot - (kQsaBlockTokens - 1) + j);
    }
    float x[kQsaIndexHeadDim / kWave];
    float norm2 = 0.0F;
#pragma unroll
    for (int group = 0; group < kQsaIndexHeadDim / kWave; ++group) {
        const int f = lane + group * kWave;
        float sum   = static_cast<float>(raw[0][f]);
#pragma unroll
        for (int j = 1; j < kQsaBlockTokens; ++j) sum += static_cast<float>(raw[j][f]);
        x[group] = static_cast<float>(hip_bfloat16(sum * 0.25F));
        norm2    = fmaf(x[group], x[group], norm2);
    }
    norm2           = wave_sum(norm2);
    const float inv = rsqrtf(norm2 / kQsaIndexHeadDim + 1.0e-6F);
#pragma unroll
    for (int group = 0; group < kQsaIndexHeadDim / kWave; ++group)
        x[group] *= inv * (1.0F + static_cast<float>(weight[lane + group * kWave]));
    const int axis = lane % kAxes;
    const std::int32_t first_position =
        first_col >= 0 ? position(cols, row, first_col)[axis * cols.width]
                       : ring_position(ring, table_row, slot - (kQsaBlockTokens - 1))[axis];
    float sine, cosine;
    index_rope_coefficients(first_position, lane, sine, cosine);
    const float first_half = x[0];
    x[0]                   = first_half * cosine - x[1] * sine;
    x[1]                   = x[1] * cosine + first_half * sine;
    // The page keeps BF16_rne of the FP32 key. Rounding keeps a nonfinite value nonfinite, so
    // the test below also covers the FP32 result.
    hip_bfloat16 stored[kQsaIndexHeadDim / kWave];
#pragma unroll
    for (int group = 0; group < kQsaIndexHeadDim / kWave; ++group) {
        stored[group] = hip_bfloat16(x[group]);
        x[group]      = static_cast<float>(stored[group]);
    }
    if (__ballot(!isfinite(norm2) || !isfinite(x[0]) || !isfinite(x[1]) || !isfinite(x[2]) ||
                 !isfinite(x[3])) != 0) {
        if (lane == 0) atomicOr(&cols.results[row].status, Fp8Int4KvAppendNonfiniteInput);
        return;
    }
    auto* sealed =
        sealed_pages + (page * kQsaPageBlocks + first / kQsaBlockTokens) * kQsaIndexHeadDim;
#pragma unroll
    for (int group = 0; group < kQsaIndexHeadDim / kWave; ++group)
        sealed[lane + group * kWave] = stored[group];
}

template <class T>
bool aligned(const void* ptr) {
    return ptr != nullptr && reinterpret_cast<std::uintptr_t>(ptr) % alignof(T) == 0;
}

Columns bind_columns(const QsaAppendPanel& panel, const Tensor& tables, hipStream_t stream) {
    const int w = panel.slots.ne[0], b = panel.slots.ne[1];
    if (!aligned<QsaAppendLane>(panel.lanes) || !aligned<QsaAppendResult>(panel.results) ||
        stream == nullptr || !qsa_append_shape_supported(w, b) || tables.ne[0] < 1 ||
        tables.ne[0] > kQsaMaximumContext / kPagedKVPageSize || b > tables.ne[1] ||
        tables.ne[1] > kQsaMaximumBatch) {
        throw std::invalid_argument("QSA append panel or table bounds are invalid");
    }
    require_tensor(panel.slots, DType::I32, {w, b, 1, 1}, alignof(std::int32_t));
    require_tensor(panel.positions, DType::I32, {w, kAxes, b, 1}, alignof(std::int32_t));
    require_tensor(tables, DType::I32, {tables.ne[0], tables.ne[1], 1, 1}, alignof(std::int32_t));
    return {static_cast<const std::int32_t*>(panel.slots.data),
            static_cast<const std::int32_t*>(panel.positions.data),
            panel.lanes,
            panel.results,
            static_cast<const std::int32_t*>(tables.data),
            w,
            tables.ne[0]};
}

void check_panel_aliases(const std::array<ByteRange, 3>& inputs, ByteRange results) {
    for (auto r : inputs) disjoint(results, r);
    // Lane controls are written by host ingress before the device reads the panel.
    disjoint(inputs[2], inputs[0]);
    disjoint(inputs[2], inputs[1]);
    disjoint(inputs[0], inputs[1]);
}

void check_workspace_aliases(const QsaAppendPanel& panel, const Tensor& rep,
                             const PagedKVPool& pool, DeviceSpan open_blocks) {
    const auto inputs      = panel_inputs(panel);
    const auto represented = range(rep), results = result_range(panel);
    check_panel_aliases(inputs, results);
    disjoint(represented, results);
    for (auto r : inputs) disjoint(represented, r);
    check_layer_aliases(pool, open_blocks,
                        std::array{inputs[0], inputs[1], inputs[2], results, represented});
}

void check_rep(const QsaAppendPanel& panel, const Tensor& rep) {
    require_tensor(rep, DType::BF16,
                   {kQsaHeadDim, kQsaKvHeads, panel.slots.ne[0], panel.slots.ne[1]},
                   alignof(hip_bfloat16));
}

} // namespace

void qsa_prepare_append(const QsaAppendPanel& panel, const PagedKVPool& pool, hipStream_t stream) {
    const auto cols    = bind_columns(panel, pool.block_tables(), stream);
    const auto inputs  = panel_inputs(panel);
    const auto results = result_range(panel);
    check_panel_aliases(inputs, results);
    check_pool_aliases(pool, std::array{inputs[0], inputs[1], inputs[2], results});
    hipLaunchKernelGGL(validate_panel, dim3(panel.slots.ne[1]), dim3(kValidationThreads), 0, stream,
                       cols, pool.table_row_count(), static_cast<int>(pool.page_group_count()));
    HIP_CHECK(hipGetLastError());
}

void qsa_validate_append_workspace(const QsaAppendPanel& panel, const Tensor& represented_k,
                                   const PagedKVPool& pool, DeviceSpan open_blocks,
                                   hipStream_t stream) {
    (void)bind_columns(panel, pool.block_tables(), stream);
    check_rep(panel, represented_k);
    check_workspace_aliases(panel, represented_k, pool, open_blocks);
}

void qsa_complete_append(const QsaAppendPanel& panel, hipStream_t stream) {
    // Called only with the same checked workspace as preparation.
    hipLaunchKernelGGL(complete_append, dim3(1), dim3(kWave), 0, stream, panel.lanes, panel.results,
                       panel.slots.ne[1]);
    HIP_CHECK(hipGetLastError());
}

void qsa_validate_append_layer(const Tensor& k, const Tensor& v, const Tensor& index_k,
                               const Tensor& k_norm, const Tensor& index_k_norm,
                               const QsaAppendPanel& panel, const QsaPagedLayer& layer,
                               const Tensor& represented_k, hipStream_t stream) {
    const auto& tables = layer.block_tables();
    const auto cols    = bind_columns(panel, tables, stream);
    const int w = cols.width, b = panel.slots.ne[1];
    constexpr auto align = alignof(hip_bfloat16);
    require_tensor(k, DType::BF16, {kQsaHeadDim, kQsaKvHeads, w, b}, align);
    require_tensor(v, DType::BF16, {kQsaHeadDim, kQsaKvHeads, w, b}, align);
    check_rep(panel, represented_k);
    require_tensor(index_k, DType::BF16, {kQsaIndexHeadDim, w, b, 1}, align);
    require_tensor(k_norm, DType::BF16, {kQsaHeadDim, 1, 1, 1}, align);
    require_tensor(index_k_norm, DType::BF16, {kQsaIndexHeadDim, 1, 1, 1}, align);
    const auto panel_ranges = panel_inputs(panel);
    const auto rep = range(represented_k), results = result_range(panel);
    check_panel_aliases(panel_ranges, results);
    disjoint(rep, results);
    for (auto r : panel_ranges) disjoint(rep, r);
    const std::array inputs{range(k), range(v), range(index_k), range(k_norm), range(index_k_norm)};
    for (auto r : inputs) {
        disjoint(r, rep);
        disjoint(r, results);
        for (auto p : panel_ranges) disjoint(r, p);
    }
    check_layer_aliases(*layer.pool_, layer.open_block_storage(),
                        std::array{panel_ranges[0], panel_ranges[1], panel_ranges[2], rep, results,
                                   inputs[0], inputs[1], inputs[2], inputs[3], inputs[4]});
}

void qsa_state_append(const Tensor& k, const Tensor& v, const Tensor& index_k, const Tensor& k_norm,
                      const Tensor& index_k_norm, const QsaAppendPanel& panel,
                      const QsaPagedLayer& layer, const Tensor& represented_k, hipStream_t stream) {
    qsa_validate_append_layer(k, v, index_k, k_norm, index_k_norm, panel, layer, represented_k,
                              stream);
    const auto cols = bind_columns(panel, layer.block_tables(), stream);
    const int w = cols.width, b = panel.slots.ne[1];
    constexpr auto dim = kQsaHeadDim, heads = kQsaKvHeads;
    const auto& open = layer.open_blocks();
    const Ring ring{open.data, open.slot_stride, open.row_stride};
    const auto* index  = static_cast<const hip_bfloat16*>(index_k.data);
    const auto& core   = layer.core();
    const auto* values = static_cast<const hip_bfloat16*>(v.data);
    auto* keys         = static_cast<hip_bfloat16*>(represented_k.data);
    std::array<Fp8Int4KvAppendArgs, kQsaMaximumBatch> args{};
    const auto pages = static_cast<std::size_t>(layer.block_keys().ne[2]);
    for (int row = 0; row < b; ++row) {
        const int offset = row * w * heads * dim;
        args[row]        = {
            .keys                  = keys + offset,
            .values                = values + offset,
            .positions             = reinterpret_cast<const std::uint32_t*>(cols.slots + row * w),
            .tokens                = static_cast<std::size_t>(w),
            .token_count           = &cols.results[row].count,
            .first_position_device = &cols.lanes[row].first_position,
            .kv_heads              = heads,
            .page_table            = reinterpret_cast<const std::uint32_t*>(cols.tables),
            .page_table_pages      = static_cast<std::uint32_t>(cols.logical_pages),
            .page_table_row        = &cols.lanes[row].table_row,
            .page_table_row_stride = static_cast<std::uint32_t>(cols.logical_pages),
            .page_table_row_count  = static_cast<std::uint32_t>(layer.block_tables().ne[1]),
            .physical_tokens       = pages * kPagedKVPageSize,
            .key_codes             = static_cast<std::uint8_t*>(core.key_pages.data),
            .value_codes           = static_cast<std::uint8_t*>(core.value_pages.data),
            .value_scale_bits      = static_cast<std::uint16_t*>(core.value_scale_pages.data),
            .status                = &cols.results[row].status,
            .value_group           = 16,
            .key_layout            = Fp8Int4KvPlaneLayout::TokenFastest,
            .value_layout          = Fp8Int4KvPlaneLayout::FeatureFastest,
            .value_scale_layout    = Fp8Int4KvPlaneLayout::FeatureFastest,
            .codec = core.format == KvCacheFormat::Nvfp4 ? KvCodec::Nvfp4 : KvCodec::TqK4V3,
            .key_scale_codes   = static_cast<std::uint8_t*>(core.key_scale_pages.data),
            .value_scale_codes = static_cast<std::uint8_t*>(core.value_scale_pages.data),
            .key_scale_bits    = static_cast<std::uint16_t*>(core.key_scale_pages.data),
        };
    }
    hipLaunchKernelGGL(seal_blocks, dim3((w + kSealWaves - 1) / kSealWaves, b),
                       dim3(kSealWaves * kWave), 0, stream, cols, index, ring,
                       static_cast<hip_bfloat16*>(layer.block_keys().data),
                       static_cast<const hip_bfloat16*>(index_k_norm.data));
    HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(prepare_keys, dim3(w * heads, b), dim3(dim), 0, stream, cols,
                       static_cast<const hip_bfloat16*>(k.data),
                       static_cast<const hip_bfloat16*>(k_norm.data), index, keys, ring);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(fp8_int4_kv_append(std::span(args.data(), static_cast<std::size_t>(b)), stream));
}

} // namespace ninfer::ops
