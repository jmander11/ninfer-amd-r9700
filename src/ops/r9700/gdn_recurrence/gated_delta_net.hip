// Native wave32 implementation of the Gated DeltaNet recurrence Tensor boundary.
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/types.h"

#include "core/device.h"
#include "ops/r9700/gdn_recurrence/gdn_prefill_chunked.h"
#include "ops/r9700/gdn_recurrence/gdn_record_kernel.h"
#include "ops/r9700/gdn_recurrence/gdn_verify_profile.h"

#include <hip/hip_bfloat16.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::ops {
namespace {

using namespace detail::gated_delta_net::recurrence;

// Qwen4 32-value-head fold record; private to this translation unit.
template <class State>
__global__ __launch_bounds__(kOrdinaryBlock, 1) void qwen4_fold_record_kernel(
    const hip_bfloat16* q, const hip_bfloat16* k, const hip_bfloat16* v, const float* g,
    const float* beta, const State* states, const std::int32_t* valid_columns,
    const std::int32_t* initial_slots, hip_bfloat16* key_record, hip_bfloat16* value_record,
    float* gate_record, hip_bfloat16* output, int width, int slots, float scale, CacheWarm warm,
    unsigned work_ctas, detail::gated_delta_net::fold::Planes previous,
    const detail::gated_delta_net::fold::DeferredRow* rows, const int* fold_status) {
    __shared__ RecordShared shared;
    record_body<false, true, 32>(r9700::persistent::LaunchCta{}, shared, q, k, v, g, beta, states,
                                 valid_columns, initial_slots, nullptr, nullptr, key_record,
                                 value_record, gate_record, output, width, slots, scale, warm,
                                 work_ctas, previous, rows, fold_status);
}

struct Geometry {
    int width;
    int batch;
    int heads;
};

constexpr int kQwen4ValueHeads   = 32;
constexpr int kQwen4PrefillWidth = 16384;

template <class Launch>
void dispatch_heads(int heads, Launch launch) {
    if (heads == kQwen4ValueHeads) {
        launch.template operator()<kQwen4ValueHeads>();
    } else {
        launch.template operator()<kValueHeads>();
    }
}

template <bool Normalize>
__device__ __forceinline__ void stage_qk(const hip_bfloat16* q, const hip_bfloat16* k,
                                         std::size_t base, float* staged_q, float* staged_k,
                                         float* reduction) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < kDim) {
        const float qv = static_cast<float>(q[base + tid]);
        const float kv = static_cast<float>(k[base + tid]);
        staged_q[tid]  = qv;
        staged_k[tid]  = kv;
        reduction[tid] = qv * qv;
    }
    __syncthreads();
    if constexpr (Normalize) {
        for (int stride = kDim / 2; stride != 0; stride >>= 1) {
            if (tid < stride) { reduction[tid] += reduction[tid + stride]; }
            __syncthreads();
        }
        const float q_scale = rsqrtf(reduction[0] + kEpsilon);
        __syncthreads();
        if (tid < kDim) { reduction[tid] = staged_k[tid] * staged_k[tid]; }
        __syncthreads();
        for (int stride = kDim / 2; stride != 0; stride >>= 1) {
            if (tid < stride) { reduction[tid] += reduction[tid + stride]; }
            __syncthreads();
        }
        const float k_scale = rsqrtf(reduction[0] + kEpsilon);
        if (tid < kDim) {
            staged_q[tid] *= q_scale;
            staged_k[tid] *= k_scale;
        }
        __syncthreads();
    }
}

template <bool Normalize>
__device__ __forceinline__ void stage_qk_ordinary(const hip_bfloat16* q, const hip_bfloat16* k,
                                                  std::size_t base, float* staged_q,
                                                  float* staged_k, float* wave_reductions) {
    const int tid = static_cast<int>(threadIdx.x);
    if constexpr (Normalize) {
        if (tid < 32) {
            float q_sum = 0.0F;
            float k_sum = 0.0F;
#pragma unroll
            for (int item = 0; item < 4; ++item) {
                const int index     = tid + item * 32;
                const float q_value = static_cast<float>(q[base + index]);
                const float k_value = static_cast<float>(k[base + index]);
                staged_q[index]     = q_value;
                staged_k[index]     = k_value;
                q_sum               = fmaf(q_value, q_value, q_sum);
                k_sum               = fmaf(k_value, k_value, k_sum);
            }
            q_sum = wave_sum(q_sum);
            k_sum = wave_sum(k_sum);
            if (tid == 0) {
                wave_reductions[0] = rsqrtf(q_sum + kEpsilon);
                wave_reductions[1] = rsqrtf(k_sum + kEpsilon);
            }
        }
        __syncthreads();
        if (tid < kDim) {
            staged_q[tid] *= wave_reductions[0];
            staged_k[tid] *= wave_reductions[1];
        }
    } else if (tid < kDim) {
        staged_q[tid] = static_cast<float>(q[base + tid]);
        staged_k[tid] = static_cast<float>(k[base + tid]);
    }
    __syncthreads();
}

template <bool Normalize, int kValueHeads, class State = float>
__global__ __launch_bounds__(kOrdinaryBlock, 1) void ordinary_kernel(
    const hip_bfloat16* q, const hip_bfloat16* k, const hip_bfloat16* v, const float* g,
    const float* beta, const State* state_in, State* state_out, hip_bfloat16* output,
    State* prefix_state, int prefix_tokens, int width, float scale) {
    const int value_head = static_cast<int>(blockIdx.x) / kOrdinaryRowTiles;
    const int row_tile   = static_cast<int>(blockIdx.x) % kOrdinaryRowTiles;
    const int tid        = static_cast<int>(threadIdx.x);
    const int value_row  = row_tile * kOrdinaryRowsPerBlock + tid / kThreadsPerRow;
    const int sublane    = tid % kThreadsPerRow;
    const int q_head     = value_head / (kValueHeads / kQHeads);
    __shared__ float staged_q[kDim];
    __shared__ float staged_k[kDim];
    __shared__ float wave_reductions[8];
    __shared__ float controls[2];
    float local[kKeysPerThread];
    const std::size_t state_base = static_cast<std::size_t>(value_head) * kDim * kDim;
    load_state_row(state_in, state_base, value_row, sublane, local);
    __syncthreads();
    for (int token = 0; token < width; ++token) {
        const std::size_t qk_base = (static_cast<std::size_t>(token) * kQHeads + q_head) * kDim;
        const std::size_t vh      = static_cast<std::size_t>(token) * kValueHeads + value_head;
        if (tid == 0) {
            controls[0] = expf(g[vh]);
            controls[1] = beta[vh];
        }
        stage_qk_ordinary<Normalize>(q, k, qk_base, staged_q, staged_k, wave_reductions);
        float value = 0.0F;
        if (sublane == 0) { value = static_cast<float>(v[vh * kDim + value_row]); }
        value = __shfl(value, (tid & 31) & -kThreadsPerRow, 32);
        transition(local, staged_q, staged_k, value, controls[0], controls[1], scale, sublane,
                   output + vh * kDim + value_row);
        __syncthreads();
        if (prefix_state != nullptr && token + 1 == prefix_tokens) {
            store_state_row(prefix_state, state_base, value_row, sublane, local);
        }
    }
    store_state_row(state_out, state_base, value_row, sublane, local);
}

template <bool Normalize>
__global__ __launch_bounds__(kBlock, 1) void snapshot_kernel(
    const hip_bfloat16* q, const hip_bfloat16* k, const hip_bfloat16* v, const float* g,
    const float* beta, float* states, const std::int32_t* valid_columns,
    const std::int32_t* initial_slots, const std::int32_t* snapshot_bases, hip_bfloat16* output,
    int width, int slots, float scale, CacheWarm warm, unsigned work_ctas) {
    if (blockIdx.x >= work_ctas) {
        warm_cache(warm, blockIdx.x - work_ctas, gridDim.x - work_ctas, threadIdx.x, blockDim.x);
        return;
    }
    const int combined            = static_cast<int>(blockIdx.x);
    const int batch               = combined / kValueHeads;
    const int value_head          = combined % kValueHeads;
    const int tid                 = static_cast<int>(threadIdx.x);
    const int value_row           = tid / kThreadsPerRow;
    const int sublane             = tid % kThreadsPerRow;
    const int q_head              = value_head / kGroup;
    const int valid               = valid_columns == nullptr ? width : valid_columns[batch];
    const int initial             = initial_slots[batch];
    const int destination         = snapshot_bases[batch];
    const std::size_t slot_stride = static_cast<std::size_t>(kValueHeads) * kDim * kDim;
    __shared__ float staged_q[kDim];
    __shared__ float staged_k[kDim];
    __shared__ float reduction[kDim];
    float local[kKeysPerThread];
    if (initial < 0 || initial >= slots || destination < 0 || destination > slots - width ||
        valid < 1 || valid > width) {
        for (int token = 0; token < width; ++token) {
            if (sublane == 0) {
                const std::size_t out_index =
                    ((static_cast<std::size_t>(batch) * width + token) * kValueHeads + value_head) *
                        kDim +
                    value_row;
                output[out_index] = hip_bfloat16(NAN);
            }
        }
        return;
    }
    const std::size_t initial_base = static_cast<std::size_t>(initial) * slot_stride +
                                     static_cast<std::size_t>(value_head) * kDim * kDim;
    load_state_row(states, initial_base, value_row, sublane, local);
    __syncthreads();
    for (int token = 0; token < valid; ++token) {
        const std::size_t column  = static_cast<std::size_t>(batch) * width + token;
        const std::size_t qk_base = (column * kQHeads + q_head) * kDim;
        if constexpr (Normalize && r9700::gdn_recurrence::kVerifyWaveQkCandidate) {
            stage_qk_ordinary<true>(q, k, qk_base, staged_q, staged_k, reduction);
        } else {
            stage_qk<Normalize>(q, k, qk_base, staged_q, staged_k, reduction);
        }
        const std::size_t vh = column * kValueHeads + value_head;
        transition(local, staged_q, staged_k, static_cast<float>(v[vh * kDim + value_row]),
                   expf(g[vh]), beta[vh], scale, sublane, output + vh * kDim + value_row);
        const std::size_t snapshot_base =
            static_cast<std::size_t>(destination + token) * slot_stride +
            static_cast<std::size_t>(value_head) * kDim * kDim;
        store_state_row(states, snapshot_base, value_row, sublane, local);
        __syncthreads();
    }
    for (int token = valid; token < width; ++token) {
        if (sublane == 0) {
            const std::size_t vh =
                (static_cast<std::size_t>(batch) * width + token) * kValueHeads + value_head;
            output[vh * kDim + value_row] = hip_bfloat16(0.0F);
        }
    }
}

// Keep Qwen4's normalization independent of the 27B verify profile selector.
template <bool Normalize, class State = float>
__global__ __launch_bounds__(kBlock, 1) void qwen4_snapshot_kernel(
    const hip_bfloat16* q, const hip_bfloat16* k, const hip_bfloat16* v, const float* g,
    const float* beta, State* states, const std::int32_t* valid_columns,
    const std::int32_t* initial_slots, const std::int32_t* snapshot_bases, hip_bfloat16* output,
    int width, int slots, float scale, CacheWarm warm, unsigned work_ctas) {
    if (blockIdx.x >= work_ctas) {
        warm_cache(warm, blockIdx.x - work_ctas, gridDim.x - work_ctas, threadIdx.x, blockDim.x);
        return;
    }
    constexpr int kHeads          = kQwen4ValueHeads;
    const int combined            = static_cast<int>(blockIdx.x);
    const int batch               = combined / kHeads;
    const int value_head          = combined % kHeads;
    const int tid                 = static_cast<int>(threadIdx.x);
    const int value_row           = tid / kThreadsPerRow;
    const int sublane             = tid % kThreadsPerRow;
    const int q_head              = value_head / (kHeads / kQHeads);
    const int valid               = valid_columns == nullptr ? width : valid_columns[batch];
    const int initial             = initial_slots[batch];
    const int destination         = snapshot_bases[batch];
    const std::size_t slot_stride = static_cast<std::size_t>(kHeads) * kDim * kDim;
    __shared__ float staged_q[kDim];
    __shared__ float staged_k[kDim];
    __shared__ float reduction[kDim];
    float local[kKeysPerThread];
    if (initial < 0 || initial >= slots || destination < 0 || destination > slots - width ||
        valid < 1 || valid > width) {
        for (int token = 0; token < width; ++token) {
            if (sublane == 0) {
                const std::size_t out_index =
                    ((static_cast<std::size_t>(batch) * width + token) * kHeads + value_head) *
                        kDim +
                    value_row;
                output[out_index] = hip_bfloat16(NAN);
            }
        }
        return;
    }
    const std::size_t initial_base = static_cast<std::size_t>(initial) * slot_stride +
                                     static_cast<std::size_t>(value_head) * kDim * kDim;
    load_state_row(states, initial_base, value_row, sublane, local);
    __syncthreads();
    for (int token = 0; token < valid; ++token) {
        const std::size_t column  = static_cast<std::size_t>(batch) * width + token;
        const std::size_t qk_base = (column * kQHeads + q_head) * kDim;
        stage_qk<Normalize>(q, k, qk_base, staged_q, staged_k, reduction);
        const std::size_t vh = column * kHeads + value_head;
        transition(local, staged_q, staged_k, static_cast<float>(v[vh * kDim + value_row]),
                   expf(g[vh]), beta[vh], scale, sublane, output + vh * kDim + value_row);
        const std::size_t snapshot_base =
            static_cast<std::size_t>(destination + token) * slot_stride +
            static_cast<std::size_t>(value_head) * kDim * kDim;
        store_state_row(states, snapshot_base, value_row, sublane, local);
        __syncthreads();
    }
    for (int token = valid; token < width; ++token) {
        if (sublane == 0) {
            const std::size_t vh =
                (static_cast<std::size_t>(batch) * width + token) * kHeads + value_head;
            output[vh * kDim + value_row] = hip_bfloat16(0.0F);
        }
    }
}

void require_tensor(const Tensor& tensor, DType dtype, std::initializer_list<std::int32_t> shape,
                    const char* label) {
    Tensor expected(nullptr, dtype, shape);
    if (tensor.data == nullptr || tensor.dtype != dtype || !tensor.is_contiguous() ||
        tensor.bytes() != expected.bytes()) {
        throw std::invalid_argument(std::string("gated_delta_net: invalid ") + label);
    }
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.ne[dim] != expected.ne[dim]) {
            throw std::invalid_argument(std::string("gated_delta_net: invalid ") + label);
        }
    }
}

bool empty(const Tensor& tensor) { return tensor.data == nullptr; }

// The persistent recurrent state is FP32. A Qwen4 (32 value heads) pool may instead be BF16: its
// kernels widen on load and round to nearest even on store, with the recurrence still in FP32.
DType state_dtype(const Tensor& state, int heads) {
    return heads == kQwen4ValueHeads && state.dtype == DType::BF16 ? DType::BF16 : DType::FP32;
}

struct Range {
    std::uintptr_t begin;
    std::uintptr_t end;
};

Range range(const Tensor& tensor) {
    const auto begin = reinterpret_cast<std::uintptr_t>(tensor.data);
    const auto bytes = tensor.bytes();
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error("gated_delta_net: tensor range overflow");
    }
    return {begin, begin + bytes};
}

bool overlaps(Range a, Range b) { return a.begin < b.end && b.begin < a.end; }

void disjoint(const std::vector<const Tensor*>& tensors) {
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        if (tensors[i] == nullptr || empty(*tensors[i])) { continue; }
        for (std::size_t j = i + 1; j < tensors.size(); ++j) {
            if (tensors[j] != nullptr && !empty(*tensors[j]) &&
                overlaps(range(*tensors[i]), range(*tensors[j]))) {
                throw std::invalid_argument("gated_delta_net: tensors must not overlap");
            }
        }
    }
}

void require_scale(float scale) {
    const float expected = 1.0F / std::sqrt(128.0F);
    if (!std::isfinite(scale) || std::abs(scale - expected) > 1.0e-6F) {
        throw std::invalid_argument("gated_delta_net: scale must be 1/sqrt(128)");
    }
}

Geometry validate_inputs(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                         const Tensor& beta, float scale, const Tensor& out, int batch,
                         int maximum_width) {
    const int width  = q.ne[2];
    const int heads  = v.ne[1];
    const bool qwen4 = heads == kQwen4ValueHeads;
    if (!qwen4 && heads != kValueHeads) {
        throw std::invalid_argument("gated_delta_net: unsupported value-head count");
    }
    if (qwen4) maximum_width = maximum_width == kMaximumPrefillWidth ? kQwen4PrefillWidth : 8;
    if (width < 1 || width > maximum_width || batch < 1 || batch > (qwen4 ? 16 : kMaximumBatch)) {
        throw std::invalid_argument("gated_delta_net: unsupported B/W domain");
    }
    require_tensor(q, DType::BF16, {kDim, kQHeads, width, batch}, "q");
    require_tensor(k, DType::BF16, {kDim, kQHeads, width, batch}, "k");
    require_tensor(v, DType::BF16, {kDim, heads, width, batch}, "v");
    require_tensor(g, DType::FP32, {heads, width, batch}, "g");
    require_tensor(beta, DType::FP32, {heads, width, batch}, "beta");
    require_tensor(out, DType::BF16, {kDim, heads, width, batch}, "out");
    require_scale(scale);
    return {width, batch, heads};
}

void require_selector(const Tensor& tensor, int batch, const char* label, bool allow_empty) {
    if (allow_empty && empty(tensor)) { return; }
    require_tensor(tensor, DType::I32, {batch}, label);
}

} // namespace

static_assert(kMaximumPrefillWidth <= r9700::gdn_recurrence::kChunkedMaximumWidth);

std::size_t gated_delta_net_workspace_capacity_bytes(std::int32_t width, bool normalize_qk,
                                                     std::int32_t value_heads) {
    if ((value_heads != kValueHeads && value_heads != kQwen4ValueHeads) || width < 1 ||
        width > (value_heads == kQwen4ValueHeads ? kQwen4PrefillWidth : kMaximumPrefillWidth)) {
        throw std::invalid_argument("gated_delta_net: invalid workspace geometry");
    }
    return normalize_qk ? r9700::gdn_recurrence::prefill_workspace_bytes(width, value_heads) : 0;
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, Tensor& ssm_state,
                     Tensor& out, WorkspaceArena& workspace, hipStream_t stream) {
    gated_delta_net(q, k, v, g, beta, scale, normalize_qk, ssm_state, ssm_state, out, workspace,
                    stream);
}

static void gated_delta_net_impl(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                                 const Tensor& beta, float scale, bool normalize_qk,
                                 const Tensor& state_in, Tensor& state_out, Tensor& out,
                                 WorkspaceArena* workspace, Tensor* prefix_state,
                                 std::int32_t prefix_tokens, hipStream_t stream) {
    const Geometry geometry =
        validate_inputs(q, k, v, g, beta, scale, out, 1, kMaximumPrefillWidth);
    const DType state_type = state_dtype(state_in, geometry.heads);
    const bool bf16_state  = state_type == DType::BF16;
    require_tensor(state_in, state_type, {kDim, kDim, geometry.heads}, "state_in");
    require_tensor(state_out, state_type, {kDim, kDim, geometry.heads}, "state_out");
    const bool same_state = state_in.data == state_out.data;
    disjoint({&q, &k, &v, &g, &beta, &out, &state_in});
    if (!same_state) {
        disjoint({&q, &k, &v, &g, &beta, &out, &state_out});
        if (overlaps(range(state_in), range(state_out))) {
            throw std::invalid_argument("gated_delta_net: states partially overlap");
        }
    }
    if (prefix_state != nullptr) {
        require_tensor(*prefix_state, state_type, {kDim, kDim, geometry.heads}, "prefix_state");
        if (geometry.width != 129 || prefix_tokens != 128) {
            throw std::invalid_argument("gated_delta_net: invalid traced prefix frontier");
        }
        disjoint({&q, &k, &v, &g, &beta, &out, &state_in, prefix_state});
        if (!same_state) { disjoint({&q, &k, &v, &g, &beta, &out, &state_out, prefix_state}); }
    }
    if (stream == nullptr) { throw std::invalid_argument("gated_delta_net: null stream"); }
    // The chunked route reads q/k rows as 16-byte vectors; arena storage always qualifies.
    const bool vector_aligned = reinterpret_cast<std::uintptr_t>(q.data) % 16U == 0U &&
                                reinterpret_cast<std::uintptr_t>(k.data) % 16U == 0U;
    if (normalize_qk && prefix_state == nullptr && vector_aligned &&
        geometry.width >= r9700::gdn_recurrence::kChunkedMinimumWidth) {
        const std::size_t bytes =
            gated_delta_net_workspace_capacity_bytes(geometry.width, true, geometry.heads);
        auto scope    = workspace != nullptr ? std::optional(workspace->scope()) : std::nullopt;
        void* scratch = bytes == 0 ? nullptr : workspace->alloc_bytes(bytes).data;
        HIP_CHECK(r9700::gdn_recurrence::prefill_chunked(
            static_cast<const hip_bfloat16*>(q.data), static_cast<const hip_bfloat16*>(k.data),
            static_cast<const hip_bfloat16*>(v.data), static_cast<const float*>(g.data),
            static_cast<const float*>(beta.data), state_in.data, state_out.data,
            static_cast<hip_bfloat16*>(out.data), geometry.width, scale, scratch, stream,
            geometry.heads, bf16_state));
        return;
    }
#define NINFER_LAUNCH_ORDINARY(NORM, STATE)                                                        \
    hipLaunchKernelGGL(                                                                            \
        (ordinary_kernel<NORM, Heads, STATE>), dim3(Heads* kOrdinaryRowTiles),                     \
        dim3(kOrdinaryBlock), 0, stream, static_cast<const hip_bfloat16*>(q.data),                 \
        static_cast<const hip_bfloat16*>(k.data), static_cast<const hip_bfloat16*>(v.data),        \
        static_cast<const float*>(g.data), static_cast<const float*>(beta.data),                   \
        static_cast<const STATE*>(state_in.data), static_cast<STATE*>(state_out.data),             \
        static_cast<hip_bfloat16*>(out.data),                                                      \
        prefix_state == nullptr ? nullptr : static_cast<STATE*>(prefix_state->data),               \
        prefix_tokens, geometry.width, scale)
    dispatch_heads(geometry.heads, [&]<int Heads> {
        if constexpr (Heads == kQwen4ValueHeads) {
            if (bf16_state) {
                if (normalize_qk) {
                    NINFER_LAUNCH_ORDINARY(true, hip_bfloat16);
                } else {
                    NINFER_LAUNCH_ORDINARY(false, hip_bfloat16);
                }
                return;
            }
        }
        if (normalize_qk) {
            NINFER_LAUNCH_ORDINARY(true, float);
        } else {
            NINFER_LAUNCH_ORDINARY(false, float);
        }
    });
#undef NINFER_LAUNCH_ORDINARY
    HIP_CHECK(hipGetLastError());
}

void gated_delta_net(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                     const Tensor& beta, float scale, bool normalize_qk, const Tensor& ssm_state_in,
                     Tensor& ssm_state_out, Tensor& out, WorkspaceArena& workspace,
                     hipStream_t stream) {
    gated_delta_net_impl(q, k, v, g, beta, scale, normalize_qk, ssm_state_in, ssm_state_out, out,
                         &workspace, nullptr, 0, stream);
}

void gated_delta_net_trace_prefix_state(const Tensor& q, const Tensor& k, const Tensor& v,
                                        const Tensor& g, const Tensor& beta, float scale,
                                        bool normalize_qk, Tensor& ssm_state, Tensor& out,
                                        Tensor& prefix_state, std::int32_t prefix_tokens,
                                        hipStream_t stream) {
    gated_delta_net_impl(q, k, v, g, beta, scale, normalize_qk, ssm_state, ssm_state, out, nullptr,
                         &prefix_state, prefix_tokens, stream);
}

void gated_delta_net_snapshot(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g,
                              const Tensor& beta, float scale, bool normalize_qk,
                              Tensor& ssm_states, const Tensor& valid_columns,
                              const Tensor& initial_state_slots, const Tensor& snapshot_base_slots,
                              Tensor& out, hipStream_t stream, const CacheWarm& warm) {
    const Geometry geometry =
        validate_inputs(q, k, v, g, beta, scale, out, q.ne[3], kMaximumVerifyWidth);
    if (ssm_states.ne[3] < 1) { throw std::invalid_argument("gated_delta_net: empty state pool"); }
    const bool bf16_state = state_dtype(ssm_states, geometry.heads) == DType::BF16;
    require_tensor(ssm_states, bf16_state ? DType::BF16 : DType::FP32,
                   {kDim, kDim, geometry.heads, ssm_states.ne[3]}, "states");
    require_selector(valid_columns, geometry.batch, "valid_columns", true);
    require_selector(initial_state_slots, geometry.batch, "initial_slots", false);
    require_selector(snapshot_base_slots, geometry.batch, "snapshot_bases", false);
    // Both selector vectors are read-only. The ordinary in-place verify path deliberately uses
    // one device slot vector for both the initial and destination base when width is one, so they
    // may alias each other while remaining disjoint from every tensor read or written by the Op.
    disjoint({&q, &k, &v, &g, &beta, &out, &ssm_states, &valid_columns, &initial_state_slots});
    disjoint({&q, &k, &v, &g, &beta, &out, &ssm_states, &valid_columns, &snapshot_base_slots});
    if (stream == nullptr) { throw std::invalid_argument("gated_delta_net: null stream"); }
    const unsigned snapshot_ctas = static_cast<unsigned>(geometry.batch * geometry.heads);
#define NINFER_LAUNCH_SNAPSHOT(KERNEL, STATE)                                                      \
    hipLaunchKernelGGL(                                                                            \
        (KERNEL), dim3(snapshot_ctas + cache_warm_ctas(warm, kBlock, snapshot_ctas)),              \
        dim3(kBlock), 0, stream, static_cast<const hip_bfloat16*>(q.data),                         \
        static_cast<const hip_bfloat16*>(k.data), static_cast<const hip_bfloat16*>(v.data),        \
        static_cast<const float*>(g.data), static_cast<const float*>(beta.data),                   \
        static_cast<STATE*>(ssm_states.data),                                                      \
        empty(valid_columns) ? nullptr : static_cast<const std::int32_t*>(valid_columns.data),     \
        static_cast<const std::int32_t*>(initial_state_slots.data),                                \
        static_cast<const std::int32_t*>(snapshot_base_slots.data),                                \
        static_cast<hip_bfloat16*>(out.data), geometry.width, ssm_states.ne[3], scale, warm,       \
        snapshot_ctas)
    if (bf16_state) {
        if (normalize_qk) {
            NINFER_LAUNCH_SNAPSHOT((qwen4_snapshot_kernel<true, hip_bfloat16>), hip_bfloat16);
        } else {
            NINFER_LAUNCH_SNAPSHOT((qwen4_snapshot_kernel<false, hip_bfloat16>), hip_bfloat16);
        }
    } else if (geometry.heads == kQwen4ValueHeads) {
        if (normalize_qk) {
            NINFER_LAUNCH_SNAPSHOT(qwen4_snapshot_kernel<true>, float);
        } else {
            NINFER_LAUNCH_SNAPSHOT(qwen4_snapshot_kernel<false>, float);
        }
    } else {
        if (normalize_qk) {
            NINFER_LAUNCH_SNAPSHOT(snapshot_kernel<true>, float);
        } else {
            NINFER_LAUNCH_SNAPSHOT(snapshot_kernel<false>, float);
        }
    }
#undef NINFER_LAUNCH_SNAPSHOT
    HIP_CHECK(hipGetLastError());
}

std::size_t gated_delta_net_replay_record_workspace_capacity_bytes(std::int32_t value_heads,
                                                                   std::int32_t batch,
                                                                   std::int32_t width) {
    if (value_heads != kValueHeads || batch < 1 || batch > kMaximumBatch || width < 2 ||
        width > kMaximumVerifyWidth) {
        throw std::invalid_argument("gated_delta_net replay workspace: unsupported profile");
    }
    constexpr std::size_t state_bytes = kValueHeads * kDim * kDim * sizeof(float);
    if (static_cast<std::size_t>(batch) >
        std::numeric_limits<std::size_t>::max() / (static_cast<std::size_t>(width) * state_bytes)) {
        throw std::overflow_error("gated_delta_net replay workspace overflow");
    }
    return static_cast<std::size_t>(batch) * width * state_bytes;
}

void gated_delta_net_replay_record(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& g, const Tensor& beta, float scale,
                                   const Tensor& ssm_states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record,
                                   Tensor& value_record, Tensor& gate_record, Tensor& out,
                                   hipStream_t stream, const Tensor* parent_index,
                                   WorkspaceArena* workspace, const CacheWarm& warm,
                                   const GdnRecordFold* fold) {
    const Geometry geometry =
        validate_inputs(q, k, v, g, beta, scale, out, q.ne[3], kMaximumVerifyWidth);
    const bool qwen4 = geometry.heads == kQwen4ValueHeads;
    if ((!qwen4 && geometry.width < 2) || ssm_states.ne[3] < 1) {
        throw std::invalid_argument("gated_delta_net replay: unsupported width/state pool");
    }
    const bool bf16_state = state_dtype(ssm_states, geometry.heads) == DType::BF16;
    require_tensor(ssm_states, bf16_state ? DType::BF16 : DType::FP32,
                   {kDim, kDim, geometry.heads, ssm_states.ne[3]}, "states");
    require_selector(valid_columns, geometry.batch, "valid_columns", true);
    require_selector(initial_state_slots, geometry.batch, "initial_slots", false);
    require_tensor(key_record, DType::BF16, {kDim, kQHeads, geometry.width, geometry.batch},
                   "key_record");
    require_tensor(value_record, DType::BF16,
                   {kDim, geometry.heads, geometry.width, geometry.batch}, "value_record");
    require_tensor(gate_record, DType::FP32, {2, geometry.heads, geometry.width, geometry.batch},
                   "gate_record");
    const bool tree = parent_index != nullptr && !empty(*parent_index);
    if (tree) {
        if (qwen4)
            throw std::invalid_argument("gated_delta_net replay: Qwen4 requires packed time");
        require_tensor(*parent_index, DType::I32, {geometry.width, geometry.batch}, "parent_index");
        if (workspace == nullptr) {
            throw std::invalid_argument("gated_delta_net replay: tree mode requires workspace");
        }
    }
    std::vector<const Tensor*> tensors{&q,
                                       &k,
                                       &v,
                                       &g,
                                       &beta,
                                       &ssm_states,
                                       &valid_columns,
                                       &initial_state_slots,
                                       &key_record,
                                       &value_record,
                                       &gate_record,
                                       &out};
    if (tree) { tensors.push_back(parent_index); }
    if (fold != nullptr) {
        const int previous_width = fold->key.ne[2];
        if (tree || fold->rows == nullptr || previous_width < (qwen4 ? 1 : 2) ||
            previous_width > (qwen4 ? 8 : kMaximumVerifyWidth))
            throw std::invalid_argument("gated_delta_net replay: invalid staged fold");
        require_tensor(fold->key, DType::BF16, {kDim, kQHeads, previous_width, geometry.batch},
                       "previous key");
        require_tensor(fold->value, DType::BF16,
                       {kDim, geometry.heads, previous_width, geometry.batch}, "previous value");
        require_tensor(fold->gate, DType::FP32, {2, geometry.heads, previous_width, geometry.batch},
                       "previous gate");
        tensors.insert(tensors.end(), {&fold->key, &fold->value, &fold->gate});
        if (qwen4) {
            require_selector(fold->status, geometry.batch, "deferred row status", false);
            if (fold->initial_state_slots.data != initial_state_slots.data) {
                throw std::invalid_argument("gated_delta_net replay: fold uses different slots");
            }
            tensors.push_back(&fold->status);
        }
    }
    disjoint(tensors);
    if (stream == nullptr) { throw std::invalid_argument("gated_delta_net: null stream"); }
    const unsigned record_ctas =
        static_cast<unsigned>(geometry.batch * geometry.heads * kOrdinaryRowTiles);
    const dim3 record_grid(record_ctas + cache_warm_ctas(warm, kOrdinaryBlock, record_ctas));
    if (fold != nullptr) {
        const detail::gated_delta_net::fold::Planes previous{
            static_cast<const hip_bfloat16*>(fold->key.data),
            static_cast<const hip_bfloat16*>(fold->value.data),
            static_cast<const float*>(fold->gate.data),
            nullptr,
            geometry.batch,
            fold->key.ne[2]};
        const auto* rows =
            reinterpret_cast<const detail::gated_delta_net::fold::DeferredRow*>(fold->rows);
#define NINFER_LAUNCH_FOLD_RECORD(KERNEL, STATE, ...)                                              \
    hipLaunchKernelGGL(                                                                            \
        (KERNEL), record_grid, dim3(kOrdinaryBlock), 0, stream,                                    \
        static_cast<const hip_bfloat16*>(q.data), static_cast<const hip_bfloat16*>(k.data),        \
        static_cast<const hip_bfloat16*>(v.data), static_cast<const float*>(g.data),               \
        static_cast<const float*>(beta.data), static_cast<const STATE*>(ssm_states.data),          \
        static_cast<const std::int32_t*>(valid_columns.data),                                      \
        static_cast<const std::int32_t*>(initial_state_slots.data),                                \
        static_cast<hip_bfloat16*>(key_record.data),                                               \
        static_cast<hip_bfloat16*>(value_record.data), static_cast<float*>(gate_record.data),      \
        static_cast<hip_bfloat16*>(out.data), geometry.width, ssm_states.ne[3], scale, warm,       \
        record_ctas, previous, rows __VA_OPT__(, ) __VA_ARGS__)
        if (bf16_state) {
            NINFER_LAUNCH_FOLD_RECORD(qwen4_fold_record_kernel<hip_bfloat16>, hip_bfloat16,
                                      static_cast<const int*>(fold->status.data));
        } else if (qwen4) {
            NINFER_LAUNCH_FOLD_RECORD(qwen4_fold_record_kernel<float>, float,
                                      static_cast<const int*>(fold->status.data));
        } else {
            NINFER_LAUNCH_FOLD_RECORD(fold_record_kernel<true>, float);
        }
#undef NINFER_LAUNCH_FOLD_RECORD
    } else if (tree) {
        auto scope              = workspace->scope();
        const std::size_t bytes = gated_delta_net_replay_record_workspace_capacity_bytes(
            kValueHeads, geometry.batch, geometry.width);
        float* scratch = static_cast<float*>(workspace->alloc_bytes(bytes).data);
        hipLaunchKernelGGL(
            (record_kernel<true>), record_grid, dim3(kOrdinaryBlock), 0, stream,
            static_cast<const hip_bfloat16*>(q.data), static_cast<const hip_bfloat16*>(k.data),
            static_cast<const hip_bfloat16*>(v.data), static_cast<const float*>(g.data),
            static_cast<const float*>(beta.data), static_cast<const float*>(ssm_states.data),
            empty(valid_columns) ? nullptr : static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<const std::int32_t*>(parent_index->data), scratch,
            static_cast<hip_bfloat16*>(key_record.data),
            static_cast<hip_bfloat16*>(value_record.data), static_cast<float*>(gate_record.data),
            static_cast<hip_bfloat16*>(out.data), geometry.width, ssm_states.ne[3], scale, warm,
            record_ctas);
    } else {
#define NINFER_LAUNCH_RECORD(STATE)                                                                \
    hipLaunchKernelGGL(                                                                            \
        (record_kernel<false, Heads, STATE>), record_grid, dim3(kOrdinaryBlock), 0, stream,        \
        static_cast<const hip_bfloat16*>(q.data), static_cast<const hip_bfloat16*>(k.data),        \
        static_cast<const hip_bfloat16*>(v.data), static_cast<const float*>(g.data),               \
        static_cast<const float*>(beta.data), static_cast<const STATE*>(ssm_states.data),          \
        static_cast<const std::int32_t*>(valid_columns.data),                                      \
        static_cast<const std::int32_t*>(initial_state_slots.data), nullptr, nullptr,              \
        static_cast<hip_bfloat16*>(key_record.data),                                               \
        static_cast<hip_bfloat16*>(value_record.data), static_cast<float*>(gate_record.data),      \
        static_cast<hip_bfloat16*>(out.data), geometry.width, ssm_states.ne[3], scale, warm,       \
        record_ctas)
        dispatch_heads(geometry.heads, [&]<int Heads> {
            if constexpr (Heads == kQwen4ValueHeads) {
                if (bf16_state) {
                    NINFER_LAUNCH_RECORD(hip_bfloat16);
                    return;
                }
            }
            NINFER_LAUNCH_RECORD(float);
        });
#undef NINFER_LAUNCH_RECORD
    }
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops
