// Implements: include/ninfer/ops/qwen4_mtp.h
#include "ninfer/ops/qwen4_mtp.h"

#include "core/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kHidden    = 2048;
constexpr int kStreams   = 4;
constexpr int kThreads   = 256;
constexpr int kPerStream = kHidden / kThreads; // values of one stream per thread

__global__ __launch_bounds__(kThreads) void hidden_norm_kernel(
    const hip_bfloat16* residual, const hip_bfloat16* lead, const std::int32_t* lead_slots,
    const hip_bfloat16* weight, hip_bfloat16* out, int width, int first, float eps) {
    const int t   = first + static_cast<int>(blockIdx.x);
    const int w   = t % width;
    const int row = lead_slots ? lead_slots[t / width] : t / width;
    const auto* x = w == 0 ? lead + static_cast<std::size_t>(row) * kStreams * kHidden
                           : residual + static_cast<std::size_t>(t - 1) * kStreams * kHidden;
    __shared__ float sums[kStreams][kThreads];
    float value[kStreams][kPerStream];
    for (int i = 0; i < kStreams; ++i) {
        float sum = 0.0F;
        for (int n = 0; n < kPerStream; ++n) {
            value[i][n] = static_cast<float>(x[i * kHidden + n * kThreads + threadIdx.x]);
            sum         = fmaf(value[i][n], value[i][n], sum);
        }
        sums[i][threadIdx.x] = sum;
    }
    __syncthreads();
    for (int step = kThreads / 2; step > 0; step >>= 1) {
        if (static_cast<int>(threadIdx.x) < step) {
            for (int i = 0; i < kStreams; ++i) sums[i][threadIdx.x] += sums[i][threadIdx.x + step];
        }
        __syncthreads();
    }
    auto* y = out + static_cast<std::size_t>(blockIdx.x) * kStreams * kHidden;
    for (int i = 0; i < kStreams; ++i) {
        const float inverse = rsqrtf(sums[i][0] / static_cast<float>(kHidden) + eps);
        for (int n = 0; n < kPerStream; ++n) {
            const int d = i * kHidden + n * kThreads + static_cast<int>(threadIdx.x);
            y[d] = hip_bfloat16(value[i][n] * inverse * (1.0F + static_cast<float>(weight[d])));
        }
    }
}

__global__ __launch_bounds__(kThreads) void embedding_norm_kernel(const hip_bfloat16* input,
                                                                  const hip_bfloat16* weight,
                                                                  hip_bfloat16* out, float eps) {
    const auto* x = input + static_cast<std::size_t>(blockIdx.x) * kHidden;
    __shared__ float sums[kThreads];
    float value[kPerStream];
    float sum = 0.0F;
    for (int n = 0; n < kPerStream; ++n) {
        value[n] = static_cast<float>(x[n * kThreads + threadIdx.x]);
        sum      = fmaf(value[n], value[n], sum);
    }
    sums[threadIdx.x] = sum;
    __syncthreads();
    for (int step = kThreads / 2; step > 0; step >>= 1) {
        if (static_cast<int>(threadIdx.x) < step) sums[threadIdx.x] += sums[threadIdx.x + step];
        __syncthreads();
    }
    const float inverse = rsqrtf(sums[0] / static_cast<float>(kHidden) + eps);
    auto* y             = out + static_cast<std::size_t>(blockIdx.x) * kHidden;
    for (int n = 0; n < kPerStream; ++n) {
        const int d = n * kThreads + static_cast<int>(threadIdx.x);
        y[d]        = hip_bfloat16(value[n] * inverse * (1.0F + static_cast<float>(weight[d])));
    }
}

__global__ void stem_add_kernel(const hip_bfloat16* hidden, const hip_bfloat16* embedding,
                                hip_bfloat16* out, std::size_t count) {
    const std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const std::size_t token = index / (kStreams * kHidden), d = index % kHidden;
    out[index] = hip_bfloat16(static_cast<float>(hidden[index]) +
                              static_cast<float>(embedding[token * kHidden + d]));
}

__global__ void draft_panels_kernel(const QsaAppendLane* round, int rows, int steps,
                                    std::int32_t* slots, std::int32_t* positions,
                                    QsaAppendLane* lanes) {
    const int index = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (index >= rows * steps) return;
    const int step = index / rows, row = index % rows;
    QsaAppendLane lane = round[row];
    const bool live    = static_cast<std::uint32_t>(step) + 1U < lane.max_append;
    const auto slot    = static_cast<std::int32_t>(lane.first_position) + step;
    lane.first_position += static_cast<std::uint32_t>(step);
    lane.max_append = live ? 1U : 0U;
    lanes[index]    = lane;
    slots[index]    = live ? slot : -1;
    for (int axis = 0; axis < 3; ++axis) positions[(step * 3 + axis) * rows + row] = slot;
}

bool dense(const Tensor& t, DType type) {
    return t.data != nullptr && t.dtype == type && t.is_contiguous() &&
           reinterpret_cast<std::uintptr_t>(t.data) % 16U == 0U;
}

} // namespace

void qwen4_mtp_embedding_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& out,
                              hipStream_t stream) {
    const int t = x.ne[1];
    if (stream == nullptr || t < 1 || !(eps > 0.0F) || !dense(x, DType::BF16) ||
        !dense(weight, DType::BF16) || !dense(out, DType::BF16) || x.ne[0] != kHidden ||
        x.ne[2] != 1 || weight.ne[0] != kHidden || out.ne[0] != kHidden || out.ne[1] != t ||
        out.ne[2] != 1) {
        throw std::invalid_argument("qwen4_mtp_embedding_norm: invalid operands");
    }
    embedding_norm_kernel<<<dim3(static_cast<unsigned>(t)), kThreads, 0, stream>>>(
        static_cast<const hip_bfloat16*>(x.data), static_cast<const hip_bfloat16*>(weight.data),
        static_cast<hip_bfloat16*>(out.data), eps);
    HIP_CHECK(hipGetLastError());
}

void qwen4_mtp_stem_add(const Tensor& hidden, const Tensor& embedding, Tensor& out,
                        hipStream_t stream) {
    const int t = embedding.ne[1];
    if (stream == nullptr || t < 1 || !dense(hidden, DType::BF16) ||
        !dense(embedding, DType::BF16) || !dense(out, DType::BF16) || hidden.ne[0] != kHidden ||
        hidden.ne[1] != kStreams || hidden.ne[2] != t || embedding.ne[0] != kHidden ||
        out.ne[0] != kHidden || out.ne[1] != kStreams || out.ne[2] != t) {
        throw std::invalid_argument("qwen4_mtp_stem_add: invalid operands");
    }
    const std::size_t count = static_cast<std::size_t>(t) * kStreams * kHidden;
    stem_add_kernel<<<dim3(static_cast<unsigned>((count + 255) / 256)), 256, 0, stream>>>(
        static_cast<const hip_bfloat16*>(hidden.data),
        static_cast<const hip_bfloat16*>(embedding.data), static_cast<hip_bfloat16*>(out.data),
        count);
    HIP_CHECK(hipGetLastError());
}

void qwen4_mtp_hidden_norm(const Tensor& residual, const Tensor& lead, const Tensor* lead_slots,
                           const Tensor& weight, std::int32_t width, std::int32_t first, float eps,
                           Tensor& out, hipStream_t stream) {
    const int count = out.ne[2];
    const int rows  = (first + count + width - 1) / width;
    if (lead_slots != nullptr && (!dense(*lead_slots, DType::I32) || lead_slots->ne[0] < rows)) {
        throw std::invalid_argument("qwen4_mtp_hidden_norm: invalid lead slots");
    }
    if (stream == nullptr || width < 1 || first < 0 || count < 1 || !(eps > 0.0F) ||
        !dense(lead, DType::BF16) || !dense(weight, DType::BF16) || !dense(out, DType::BF16) ||
        lead.ne[0] != kHidden || lead.ne[1] != kStreams || out.ne[0] != kHidden ||
        out.ne[1] != kStreams || weight.ne[0] != kStreams * kHidden ||
        (lead_slots == nullptr && rows > lead.ne[2])) {
        throw std::invalid_argument("qwen4_mtp_hidden_norm: invalid operands");
    }
    if (width > 1 && (!dense(residual, DType::BF16) || residual.ne[0] != kHidden ||
                      residual.ne[1] != kStreams || first + count > residual.ne[2] + 1)) {
        throw std::invalid_argument("qwen4_mtp_hidden_norm: invalid residual panel");
    }
    hidden_norm_kernel<<<dim3(static_cast<unsigned>(count)), kThreads, 0, stream>>>(
        static_cast<const hip_bfloat16*>(residual.data),
        static_cast<const hip_bfloat16*>(lead.data),
        lead_slots ? static_cast<const std::int32_t*>(lead_slots->data) : nullptr,
        static_cast<const hip_bfloat16*>(weight.data), static_cast<hip_bfloat16*>(out.data), width,
        first, eps);
    HIP_CHECK(hipGetLastError());
}

void qwen4_mtp_draft_panels(const QsaAppendLane* round, std::int32_t rows, std::int32_t steps,
                            Tensor& slots, Tensor& positions, QsaAppendLane* lanes,
                            hipStream_t stream) {
    if (stream == nullptr || round == nullptr || lanes == nullptr || rows < 1 || steps < 1 ||
        !dense(slots, DType::I32) || !dense(positions, DType::I32) || slots.ne[0] != rows ||
        slots.ne[1] != steps || positions.ne[0] != 3 * rows || positions.ne[1] != steps) {
        throw std::invalid_argument("qwen4_mtp_draft_panels: invalid operands");
    }
    const int count = rows * steps;
    draft_panels_kernel<<<dim3(static_cast<unsigned>((count + 63) / 64)), 64, 0, stream>>>(
        round, rows, steps, static_cast<std::int32_t*>(slots.data),
        static_cast<std::int32_t*>(positions.data), lanes);
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops
