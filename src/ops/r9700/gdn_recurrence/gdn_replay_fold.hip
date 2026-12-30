// Native wave32 implementation of the all-layer ReplaySSM fold boundary.
#include "ops/r9700/gdn_recurrence/gdn_replay_fold_internal.h"
#include "ops/r9700/gdn_recurrence/gdn_replay_fold_impl.h"
#include "ops/r9700/persistent/persistent_cta.h"

#include "core/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninfer::ops::detail::gated_delta_net {
namespace {

constexpr int kStateDim       = fold::kStateDim;
constexpr int kWaveSize       = fold::kWaveSize;
constexpr int kWavesPerBlock  = fold::kItemThreads / fold::kWaveSize;
constexpr int kValuesPerBlock = fold::kValuesPerItem;

static_assert(sizeof(GdnReplayFoldKernelRow) == 80);
static_assert(alignof(GdnReplayFoldKernelRow) == 8);
static_assert(sizeof(GdnReplayFoldKernelRows) == 80U * kMaximumConcurrency);
static_assert(alignof(GdnReplayFoldKernelRows) == 16);
static_assert(std::is_trivially_copyable_v<GdnReplayFoldKernelRows>);

template <int Layers, int QkHeads, int ValueHeads, int ConvChannels>
struct FoldGeometry {
    static constexpr int kLayers       = Layers;
    static constexpr int kQkHeads      = QkHeads;
    static constexpr int kValueHeads   = ValueHeads;
    static constexpr int kConvChannels = ConvChannels;
    static_assert(QkHeads == fold::kQkHeads);
};

using FoldGeometry48x48 = FoldGeometry<48, 16, 48, 10240>;
using FoldGeometry30x32 = FoldGeometry<30, 16, 32, 8192>;

// `State` is the stored recurrent element: float, or hip_bfloat16 for a Qwen4 BF16 pool.
template <class State>
struct FoldAccess {
    fold::Planes planes;
    State* recurrent_layer0;
    hip_bfloat16* conv_layer0;
    std::int64_t recurrent_layer_stride;
    std::int64_t conv_layer_stride;
    GdnReplayFoldKernelRows rows;
};

static_assert(sizeof(FoldAccess<float>) <= 4096U,
              "replay fold arguments must fit the kernarg segment");

// One CTA per 128-channel block. Small immutable record staging and convolution publication
// precede projection; the large recurrent state stays untouched until the record consumer.
template <int ValueHeads, int ConvChannels>
__device__ __forceinline__ void prepare_layer(fold::LayerArgs args, fold::Planes staged,
                                              fold::Qwen4DeferredArgs checked = {}) {
    constexpr int blocks_per_row = ConvChannels / fold::kStateDim;
    constexpr int group          = ValueHeads / fold::kQkHeads;
    const int batch              = static_cast<int>(blockIdx.x) / blocks_per_row;
    const int head               = static_cast<int>(blockIdx.x) % blocks_per_row;
    const int tid                = static_cast<int>(threadIdx.x);
    const auto source            = args.rows[batch];
    if constexpr (ValueHeads == 32) {
        if (!fold::validate_qwen4_row(args, checked, source, batch, head == 0 && tid == 0)) return;
        args.planes.width = source.writer_width;
    } else if (source.columns <= 0) {
        return;
    }
    const fold::Row row{
        .record_row = source.record_row, .slot = source.slot, .columns = source.columns};
    // publish_conv_history maps (value_head,state_tile) to this channel block.
    fold::publish_conv_history<ConvChannels>(args.planes, args.layer, row, args.conv_layer,
                                             head / fold::kStateTiles, head % fold::kStateTiles,
                                             tid);
    if (head >= ValueHeads) return;
    for (int token = 0; token < source.columns; ++token) {
        const auto input     = fold::record_column(args.planes, args.layer, row, token);
        const auto output    = static_cast<std::int64_t>(batch) * staged.width + token;
        const auto in_value  = (input * ValueHeads + head) * fold::kStateDim + tid;
        const auto out_value = (output * ValueHeads + head) * fold::kStateDim + tid;
        const_cast<hip_bfloat16*>(staged.value)[out_value] = args.planes.value[in_value];
        if (head % group == 0) {
            const auto in_key  = (input * fold::kQkHeads + head / group) * fold::kStateDim + tid;
            const auto out_key = (output * fold::kQkHeads + head / group) * fold::kStateDim + tid;
            const_cast<hip_bfloat16*>(staged.key)[out_key] = args.planes.key[in_key];
        }
        if (tid < 2)
            const_cast<float*>(staged.gate)[(output * ValueHeads + head) * 2 + tid] =
                args.planes.gate[(input * ValueHeads + head) * 2 + tid];
    }
}

__global__ __launch_bounds__(128) void replay_prepare_layer_kernel(fold::LayerArgs args,
                                                                   fold::Planes staged) {
    prepare_layer<48, 10240>(args, staged);
}

__global__ __launch_bounds__(128) void qwen4_prepare_layer_kernel(fold::LayerArgs args,
                                                                  fold::Planes staged,
                                                                  fold::Qwen4DeferredArgs checked) {
    prepare_layer<32, 8192>(args, staged, checked);
}

template <class Geometry, class State = float>
__global__ __launch_bounds__(kWaveSize* kWavesPerBlock,
                             2) void replay_fold_kernel(FoldAccess<State> access) {
    const std::int32_t batch             = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t layer_tile        = static_cast<std::int32_t>(blockIdx.z);
    const std::int32_t layer             = layer_tile / fold::kStateTiles;
    const std::int32_t state_tile        = layer_tile % fold::kStateTiles;
    const std::int32_t value_head        = static_cast<std::int32_t>(blockIdx.x);
    const GdnReplayFoldKernelRow& source = access.rows.row[batch];
    const std::int32_t columns =
        source.path_length >= 0 ? source.path_length : source.commit_columns;
    if (columns == 0) { return; }
    const fold::Row row{.record_row  = batch,
                        .slot        = source.linear_state_slot,
                        .columns     = columns,
                        .path_length = source.path_length,
                        .path        = source.path};
    __shared__ float key[kStateDim];
    __shared__ float reduction[kStateDim];
    fold::fold_item<1, Geometry::kValueHeads, Geometry::kConvChannels>(
        access.planes, layer, row,
        access.recurrent_layer0 + static_cast<std::int64_t>(layer) * access.recurrent_layer_stride,
        access.conv_layer0 + static_cast<std::int64_t>(layer) * access.conv_layer_stride,
        value_head, state_tile,
        static_cast<int>(threadIdx.y) * kWaveSize + static_cast<int>(threadIdx.x), true, key,
        reduction, [] { __syncthreads(); });
}

// One layer's deferred fold (ops::gdn_replay_fold_layer): one 128-thread item per CTA.
__global__
__launch_bounds__(fold::kItemThreads) void replay_fold_layer_kernel(fold::LayerArgs args) {
    __shared__ float key[1][kStateDim];
    __shared__ float reduction[1][kStateDim];
    fold::fold_layer_cta<fold::kItemThreads>(r9700::persistent::LaunchCta{}, args, blockIdx.x, key,
                                             reduction);
}

template <class State>
__global__ __launch_bounds__(fold::kItemThreads) void qwen4_fold_layer_kernel(
    fold::LayerArgs args, fold::Qwen4DeferredArgs checked) {
    constexpr int heads         = FoldGeometry30x32::kValueHeads;
    constexpr auto ctas_per_row = fold::layer_ctas_per_row<heads>(fold::kItemThreads);
    const auto batch            = blockIdx.x / ctas_per_row;
    const auto source           = args.rows[batch];
    if (!fold::validate_qwen4_row(args, checked, source, static_cast<int>(batch),
                                  blockIdx.x % ctas_per_row == 0 && threadIdx.x == 0))
        return;
    args.planes.width = source.writer_width;
    __shared__ float key[1][kStateDim];
    __shared__ float reduction[1][kStateDim];
    fold::fold_layer_cta<fold::kItemThreads, 1, heads, FoldGeometry30x32::kConvChannels, State>(
        r9700::persistent::LaunchCta{}, args, blockIdx.x, key, reduction);
}

template <class Geometry, class State = float>
void launch_fixed(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                  const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                  hipStream_t stream) {
    const FoldAccess<State> access{
        {static_cast<const hip_bfloat16*>(records.key.data),
         static_cast<const hip_bfloat16*>(records.value.data),
         static_cast<const float*>(records.gate.data),
         static_cast<const hip_bfloat16*>(records.conv.data), records.spec.record_capacity,
         records.spec.width},
        static_cast<State*>(states.recurrent_layer0.data),
        static_cast<hip_bfloat16*>(states.conv_layer0.data),
        states.recurrent_layer_stride_bytes / static_cast<std::int64_t>(sizeof(State)),
        states.conv_layer_stride_bytes / static_cast<std::int64_t>(sizeof(hip_bfloat16)),
        rows,
    };
    const dim3 grid(static_cast<unsigned>(Geometry::kValueHeads),
                    static_cast<unsigned>(active_rows),
                    static_cast<unsigned>(Geometry::kLayers * (kStateDim / kValuesPerBlock)));
    const dim3 block(kWaveSize, kWavesPerBlock, 1);
    hipLaunchKernelGGL((replay_fold_kernel<Geometry, State>), grid, block, 0, stream, access);
    HIP_CHECK(hipGetLastError());
}

} // namespace

void launch_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                        const GdnReplayFoldKernelRows& rows, std::int32_t active_rows,
                        hipStream_t stream) {
    if (records.spec.layers == FoldGeometry48x48::kLayers &&
        records.spec.qk_heads == FoldGeometry48x48::kQkHeads &&
        records.spec.value_heads == FoldGeometry48x48::kValueHeads &&
        records.spec.conv_channels == FoldGeometry48x48::kConvChannels) {
        launch_fixed<FoldGeometry48x48>(records, states, rows, active_rows, stream);
        return;
    }
    if (records.spec.layers == FoldGeometry30x32::kLayers &&
        records.spec.qk_heads == FoldGeometry30x32::kQkHeads &&
        records.spec.value_heads == FoldGeometry30x32::kValueHeads &&
        records.spec.conv_channels == FoldGeometry30x32::kConvChannels) {
        if (states.recurrent_layer0.dtype == DType::BF16) {
            launch_fixed<FoldGeometry30x32, hip_bfloat16>(records, states, rows, active_rows,
                                                          stream);
        } else {
            launch_fixed<FoldGeometry30x32>(records, states, rows, active_rows, stream);
        }
        return;
    }
    throw std::invalid_argument("GDN replay fold launcher received an unregistered geometry");
}

void launch_replay_fold_layer(const fold::LayerArgs& args, const fold::Qwen4DeferredArgs& checked,
                              hipStream_t stream, bool bf16_state) {
    const auto batch = static_cast<unsigned>(args.batch);
    if (checked.status != nullptr) {
        constexpr auto ctas = fold::layer_ctas_per_row<32>(fold::kItemThreads);
        if (bf16_state) {
            hipLaunchKernelGGL(qwen4_fold_layer_kernel<hip_bfloat16>, dim3(batch * ctas),
                               dim3(fold::kItemThreads), 0, stream, args, checked);
        } else {
            hipLaunchKernelGGL(qwen4_fold_layer_kernel<float>, dim3(batch * ctas),
                               dim3(fold::kItemThreads), 0, stream, args, checked);
        }
    } else if (bf16_state) {
        throw std::invalid_argument("GDN replay fold layer: BF16 state requires Qwen4");
    } else {
        constexpr auto ctas = fold::layer_ctas_per_row(fold::kItemThreads);
        hipLaunchKernelGGL(replay_fold_layer_kernel, dim3(batch * ctas), dim3(fold::kItemThreads),
                           0, stream, args);
    }
    HIP_CHECK(hipGetLastError());
}

void launch_replay_prepare_layer(const fold::LayerArgs& args, const fold::Planes& staged,
                                 const fold::Qwen4DeferredArgs& checked, hipStream_t stream) {
    const auto batch = static_cast<unsigned>(args.batch);
    if (checked.status != nullptr) {
        hipLaunchKernelGGL(qwen4_prepare_layer_kernel, dim3(batch * (8192 / fold::kStateDim)),
                           dim3(128), 0, stream, args, staged, checked);
    } else {
        hipLaunchKernelGGL(replay_prepare_layer_kernel, dim3(batch * (10240 / fold::kStateDim)),
                           dim3(128), 0, stream, args, staged);
    }
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops::detail::gated_delta_net
