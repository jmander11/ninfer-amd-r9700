#include "ninfer/ops/moe_route.h"

#include "core/device.h"
#include "ops/r9700/moe/moe_views.h"

#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace ninfer::ops {
namespace {

constexpr int kWave    = 32;
constexpr int kWaves   = 4;
constexpr int kExperts = kQwen4Moe.experts;
constexpr int kTop     = kQwen4Moe.top_k;
constexpr int kRows    = kQwen4Moe.control_rows;

struct Candidate {
    float logit;
    int id;
};

__device__ __forceinline__ Candidate best(Candidate a, Candidate b) {
    return b.logit > a.logit || (b.logit == a.logit && b.id < a.id) ? b : a;
}

// A wave owns one output column. Each lane keeps a strided set of logits and the wave
// selects and removes one winner at a time. This compares the FP32 logits themselves,
// not rounded probabilities (which can introduce ties for very small probabilities).
__global__ void route(const float* logits, int* ids, float* weights, float* shared, int tokens,
                      const int* valid_columns, int width) {
    const int lane  = static_cast<int>(threadIdx.x) % kWave;
    const int token = static_cast<int>(blockIdx.x) * kWaves + static_cast<int>(threadIdx.x) / kWave;
    if (token >= tokens) return;
    int source = token;
    if (valid_columns != nullptr) {
        const int row   = token / width;
        const int valid = max(1, min(width, valid_columns[row]));
        source          = row * width + min(token % width, valid - 1);
    }
    const auto* control = logits + static_cast<std::size_t>(source) * kRows;
    float values[kExperts / kWave];
#pragma unroll
    for (int i = 0; i < kExperts / kWave; ++i) values[i] = control[i * kWave + lane];
    float high      = 0.0F;
    float selected  = 0.0F;
    int selected_id = 0;
#pragma unroll 1
    for (int rank = 0; rank < kTop; ++rank) {
        Candidate winner{-INFINITY, kExperts};
#pragma unroll
        for (int i = 0; i < kExperts / kWave; ++i)
            winner = best(winner, {values[i], i * kWave + lane});
#pragma unroll
        for (int delta = kWave / 2; delta != 0; delta /= 2) {
            const Candidate other{__shfl_xor(winner.logit, delta, kWave),
                                  __shfl_xor(winner.id, delta, kWave)};
            winner = best(winner, other);
        }
        if (rank == 0) high = winner.logit;
        if (lane == rank) {
            selected    = winner.logit;
            selected_id = winner.id;
        }
#pragma unroll
        for (int i = 0; i < kExperts / kWave; ++i)
            if (winner.id == i * kWave + lane) values[i] = -INFINITY;
    }
    // kTop is a subgroup of the wave, with selected logits in its first eight lanes.
    const float numerator = lane < kTop ? expf(selected - high) : 0.0F;
    float total           = numerator;
#pragma unroll
    for (int delta = kTop / 2; delta != 0; delta /= 2) total += __shfl_xor(total, delta, kWave);
    if (lane < kTop) {
        const auto index = static_cast<std::size_t>(token) * kTop + lane;
        ids[index]       = selected_id;
        weights[index]   = numerator / total;
    }
    if (lane == 0) shared[token] = 1.0F / (1.0F + expf(-control[kExperts]));
}

__global__ void count(const int* ids, unsigned assignments, std::uint64_t* layer) {
    __shared__ unsigned set[kExperts / kWave];
    const unsigned expert = threadIdx.x;
    if (expert < kExperts / kWave) set[expert] = 0;
    __syncthreads();
    for (unsigned i = expert; i < assignments; i += kExperts) {
        const unsigned id = static_cast<unsigned>(ids[i]);
        if (id < kExperts) atomicOr(&set[id / kWave], 1U << (id % kWave));
    }
    __syncthreads();
    if (set[expert / kWave] & (1U << (expert % kWave))) layer[expert] += 1;
}

} // namespace

void moe_route(const Tensor& logits, Tensor& expert_ids, Tensor& route_weights,
               Tensor& shared_scale, const Tensor& valid_columns, std::int32_t packed_width,
               hipStream_t stream) {
    constexpr const char* shape_error = "moe_route: invalid shape, dtype or alignment";
    constexpr const char* alias_error = "moe_route: tensors must be pairwise disjoint";
    const int tokens                  = logits.ne[1];
    const bool packed                 = valid_columns.data != nullptr;
    if (tokens < 1 || packed_width < 1 || tokens % packed_width != 0 ||
        (!packed && packed_width != 1))
        throw std::invalid_argument("moe_route: invalid token extent or packed width");
    const std::array ranges{
        detail::moe_tensor(logits, DType::FP32, kRows, tokens, shape_error),
        detail::moe_tensor(expert_ids, DType::I32, kTop, tokens, shape_error),
        detail::moe_tensor(route_weights, DType::FP32, kTop, tokens, shape_error),
        detail::moe_tensor(shared_scale, DType::FP32, tokens, 1, shape_error)};
    for (std::size_t i = 0; i < ranges.size(); ++i)
        for (std::size_t j = 0; j < i; ++j) detail::moe_disjoint(ranges[i], ranges[j], alias_error);
    if (packed) {
        const auto valid =
            detail::moe_tensor(valid_columns, DType::I32, tokens / packed_width, 1, shape_error);
        for (auto range : ranges) detail::moe_disjoint(valid, range, alias_error);
    }
    const auto blocks = (static_cast<unsigned>(tokens) + kWaves - 1U) / kWaves;
    hipLaunchKernelGGL(route, dim3(blocks), dim3(kWave * kWaves), 0, stream,
                       static_cast<const float*>(logits.data), static_cast<int*>(expert_ids.data),
                       static_cast<float*>(route_weights.data),
                       static_cast<float*>(shared_scale.data), tokens,
                       static_cast<const int*>(valid_columns.data), packed_width);
    HIP_CHECK(hipGetLastError());
}

void moe_route_count(const Tensor& expert_ids, Tensor& route_counts, std::int32_t layer,
                     hipStream_t stream) {
    constexpr const char* shape_error = "moe_route_count: invalid shape, dtype or alignment";
    const int tokens                  = expert_ids.ne[1];
    const int layers                  = route_counts.ne[1];
    if (tokens < 1 || tokens > std::numeric_limits<int>::max() / kTop || layer < 0 ||
        layer >= layers)
        throw std::invalid_argument("moe_route_count: invalid token extent or layer index");
    detail::moe_disjoint(
        detail::moe_tensor(expert_ids, DType::I32, kTop, tokens, shape_error),
        detail::moe_tensor(route_counts, DType::I64, kExperts, layers, shape_error),
        "moe_route_count: tensors must be disjoint");
    auto* row =
        static_cast<std::uint64_t*>(route_counts.data) + static_cast<std::size_t>(layer) * kExperts;
    hipLaunchKernelGGL(count, dim3(1), dim3(kExperts), 0, stream,
                       static_cast<const int*>(expert_ids.data),
                       static_cast<unsigned>(tokens * kTop), row);
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops
