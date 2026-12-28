#include "ninfer/ops/normalized_rope_kv_append.h"

#include "core/device.h"
#include "ops/r9700/rope/rope_kernels.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

__device__ __forceinline__ void norm_rotate(const hip_bfloat16* k, const hip_bfloat16* gain,
                                            hip_bfloat16* out, const float* sine,
                                            const float* cosine, int lane, float eps) {
    float lo[2], hi[2];
    float square = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        lo[i]  = static_cast<float>(k[2 * lane + i]);
        hi[i]  = static_cast<float>(k[2 * lane + i + 64]);
        square = fmaf(lo[i], lo[i], square);
        square = fmaf(hi[i], hi[i], square);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) square += __shfl_xor(square, offset, 32);
    const float inverse = rsqrtf(square * (1.0F / 128) + eps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int d = 2 * lane + i;
        const float zlo =
            static_cast<float>(hip_bfloat16(lo[i] * inverse * static_cast<float>(gain[d])));
        const float zhi =
            static_cast<float>(hip_bfloat16(hi[i] * inverse * static_cast<float>(gain[d + 64])));
        out[d]      = hip_bfloat16(zlo * cosine[d] - zhi * sine[d]);
        out[d + 64] = hip_bfloat16(zhi * cosine[d] + zlo * sine[d]);
    }
}

__global__ __launch_bounds__(128) void qwen4_qkv_norm_rope_kernel(
    const hip_bfloat16* fused, const hip_bfloat16* q_gain, const hip_bfloat16* k_gain,
    const int* positions, hip_bfloat16* q, hip_bfloat16* k, std::uint32_t* v, float eps) {
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, wave = tid / 32;
    __shared__ float sine[64], cosine[64];
    if (tid < 64) {
        rope_kernels::coefficient<rope_kernels::Profile::Dflash1D>(positions, 0, t, tid, &sine[tid],
                                                                   &cosine[tid]);
    }
    __syncthreads();
    const auto* x = fused + t * 2560;
    for (int h = wave; h < 16; h += 4) {
        norm_rotate(x + h * 128, q_gain, q + (t * 16 + h) * 128, sine, cosine, lane, eps);
    }
    if (wave < 2) {
        norm_rotate(x + (16 + wave) * 128, k_gain, k + (t * 2 + wave) * 128, sine, cosine, lane,
                    eps);
        const auto* source = reinterpret_cast<const std::uint32_t*>(x + (18 + wave) * 128);
        auto* dest         = v + (t * 2 + wave) * 64;
        dest[lane]         = source[lane];
        dest[lane + 32]    = source[lane + 32];
    }
}

__global__ __launch_bounds__(64) void normalized_rope_kv_append_qwen4_kernel(
    const hip_bfloat16* k, const std::uint16_t* v, const hip_bfloat16* gain, const int* positions,
    const int* counts, const int* lanes, hip_bfloat16* ring_k, std::uint16_t* ring_v, int width,
    int lane_capacity, int padded, float eps) {
    const int t = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y);
    const int cache_lane = lanes[b];
    if (t >= counts[b] || cache_lane < 0 || cache_lane >= lane_capacity) return;
    const int column   = b * width + t;
    const int position = positions[column];
    if (position < 0) return;
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, head = tid / 32;
    const int src = (column * 2 + head) * 128;
    __shared__ float sine[64], cosine[64];
    rope_kernels::coefficient<rope_kernels::Profile::Dflash1D>(positions, 0, column, tid,
                                                               &sine[tid], &cosine[tid]);
    const auto dst =
        ((static_cast<std::int64_t>(cache_lane) * 2 + head) * padded + (position & 2047)) * 128;
    __syncthreads();
    norm_rotate(k + src, gain, ring_k + dst, sine, cosine, lane, eps);
#pragma unroll
    for (int i = 0; i < 4; ++i) ring_v[dst + lane + i * 32] = v[src + lane + i * 32];
}

bool matches(const Tensor& t, DType dtype, int a, int b, int c, int d) {
    return t.dtype == dtype && t.is_contiguous() && t.data != nullptr &&
           reinterpret_cast<std::uintptr_t>(t.data) % 4 == 0 && t.ne[0] == a && t.ne[1] == b &&
           t.ne[2] == c && t.ne[3] == d;
}

template <std::size_t N>
void require_disjoint(const std::array<const Tensor*, N>& operands) {
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = i + 1; j < N; ++j) {
            const auto a = reinterpret_cast<std::uintptr_t>(operands[i]->data);
            const auto b = reinterpret_cast<std::uintptr_t>(operands[j]->data);
            if (a <= b ? b - a < operands[i]->bytes() : a - b < operands[j]->bytes())
                throw std::invalid_argument("Qwen4 DFlash norm/RoPE: overlapping operands");
        }
    }
}

} // namespace

void qwen4_dflash_qkv_norm_rope(const Tensor& fused, const Tensor& q_norm, const Tensor& k_norm,
                                const Tensor& positions, float eps, Tensor& q, Tensor& k, Tensor& v,
                                hipStream_t stream) {
    const int n = fused.ne[1];
    if (n < 1 || n > 96 || !(eps > 0) || !std::isfinite(eps) ||
        !matches(fused, DType::BF16, 2560, n, 1, 1) ||
        !matches(q_norm, DType::BF16, 128, 1, 1, 1) ||
        !matches(k_norm, DType::BF16, 128, 1, 1, 1) ||
        !matches(positions, DType::I32, n, 1, 1, 1) || !matches(q, DType::BF16, 128, 16, n, 1) ||
        !matches(k, DType::BF16, 128, 2, n, 1) || !matches(v, DType::BF16, 128, 2, n, 1)) {
        throw std::invalid_argument("qwen4_dflash_qkv_norm_rope: invalid operands");
    }
    require_disjoint(
        std::array<const Tensor*, 7>{&fused, &q_norm, &k_norm, &positions, &q, &k, &v});
    qwen4_qkv_norm_rope_kernel<<<n, 128, 0, stream>>>(
        static_cast<const hip_bfloat16*>(fused.data), static_cast<const hip_bfloat16*>(q_norm.data),
        static_cast<const hip_bfloat16*>(k_norm.data), static_cast<const int*>(positions.data),
        static_cast<hip_bfloat16*>(q.data), static_cast<hip_bfloat16*>(k.data),
        static_cast<std::uint32_t*>(v.data), eps);
    HIP_CHECK(hipGetLastError());
}

void normalized_rope_kv_append(const Tensor& k, const Tensor& v, const Tensor& key_norm,
                               const Tensor& positions, const Tensor& counts, const Tensor& lanes,
                               float eps, KVCacheAppendPrefixExecutionEnvelope envelope,
                               const CyclicKVCacheLayerView& cache, hipStream_t stream) {
    const int width = k.ne[2], batch = k.ne[3];
    const int padded = static_cast<int>(cache.padded_capacity);
    if (width < 1 || width > 2048 || batch < 1 || batch > 12 || cache.capacity != 2048 ||
        padded < 2048 || cache.head_dim != 128 || cache.num_kv_heads != 2 ||
        cache.lane_capacity < batch || cache.lane_capacity > 12 || !(eps > 0) ||
        !std::isfinite(eps) || envelope.min_count > envelope.max_count ||
        envelope.max_count > static_cast<unsigned>(width) ||
        !matches(k, DType::BF16, 128, 2, width, batch) ||
        !matches(v, DType::BF16, 128, 2, width, batch) ||
        !matches(key_norm, DType::BF16, 128, 1, 1, 1) ||
        !matches(positions, DType::I32, width, batch, 1, 1) ||
        !matches(counts, DType::I32, batch, 1, 1, 1) ||
        !matches(lanes, DType::I32, batch, 1, 1, 1) ||
        !matches(cache.k, DType::BF16, 128, padded, 2, cache.lane_capacity) ||
        !matches(cache.v, DType::BF16, 128, padded, 2, cache.lane_capacity)) {
        throw std::invalid_argument("normalized_rope_kv_append: invalid Qwen4 operands");
    }
    require_disjoint(
        std::array{&k, &v, &key_norm, &positions, &counts, &lanes, &cache.k, &cache.v});
    if (envelope.max_count == 0) return;
    normalized_rope_kv_append_qwen4_kernel<<<dim3(envelope.max_count, batch), 64, 0, stream>>>(
        static_cast<const hip_bfloat16*>(k.data), static_cast<const std::uint16_t*>(v.data),
        static_cast<const hip_bfloat16*>(key_norm.data), static_cast<const int*>(positions.data),
        static_cast<const int*>(counts.data), static_cast<const int*>(lanes.data),
        static_cast<hip_bfloat16*>(cache.k.data), static_cast<std::uint16_t*>(cache.v.data), width,
        cache.lane_capacity, padded, eps);
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops
