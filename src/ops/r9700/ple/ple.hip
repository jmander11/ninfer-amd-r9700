#include "ninfer/ops/ple.h"

#include "core/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using Bf16                      = hip_bfloat16;
constexpr int H                 = kPleHidden;
constexpr int C                 = kPleChannels;
constexpr int S                 = kPleStreams;
constexpr int History           = kPleHistory;
constexpr int Wave              = 32;
constexpr int Threads           = 256;
constexpr int ChunkTokens       = 1024;
constexpr std::size_t Alignment = 256;

__global__ void decode(const std::uint8_t* rows, Bf16* out, std::int64_t records) {
    for (auto r = static_cast<std::int64_t>(blockIdx.x); r < records; r += gridDim.x) {
        const auto* rec                     = rows + r * kPleRecordBytes;
        const float scale                   = __half2float(*reinterpret_cast<const __half*>(rec));
        const int code                      = static_cast<std::int8_t>(rec[2 + threadIdx.x]);
        out[r * kPleRowWidth + threadIdx.x] = Bf16(scale * static_cast<float>(code));
    }
}

struct Chunk {
    int width, begin, columns, slots, slots_per_lane;
    const std::int32_t* valid;
    const std::int32_t* initial;

    __device__ int count(int row) const {
        const int prefix = valid ? min(max(valid[row], 0), width) : width;
        return min(max(prefix - begin, 0), columns);
    }

    __device__ std::int64_t column(int row, int local) const {
        return static_cast<std::int64_t>(row) * width + begin + local;
    }

    __device__ bool has_slot(int slot) const { return slot >= 0 && slot < slots; }
};

__device__ float4 wave_sum(float4 x) {
#pragma unroll
    for (int step = Wave / 2; step > 0; step /= 2) {
        x.x += __shfl_down(x.x, step, Wave);
        x.y += __shfl_down(x.y, step, Wave);
        x.z += __shfl_down(x.z, step, Wave);
        x.w += __shfl_down(x.w, step, Wave);
    }
    return x;
}

__device__ float sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// One workgroup per token and residual stream. Reduce key/query/value squares and the
// gamma-weighted dot together; the normalization factors commute with the dot reduction.
__global__ __launch_bounds__(Threads) void prepare(const Bf16* residual, const float* key,
                                                   const float* value, const Bf16* norm_key,
                                                   const Bf16* norm_query, const Bf16* norm_conv,
                                                   Bf16* conv_input, float* gates, Chunk chunk) {
    const int t     = static_cast<int>(blockIdx.y);
    const int row   = t / chunk.columns;
    const int local = t % chunk.columns;
    if (local >= chunk.count(row)) { return; }
    const int stream = static_cast<int>(blockIdx.x);
    const auto token = chunk.column(row, local);
    const auto base  = token * C + stream * H;
    const int lane   = static_cast<int>(threadIdx.x) % Wave;
    const int wave   = static_cast<int>(threadIdx.x) / Wave;
    __shared__ float4 sums[Threads / Wave];
    __shared__ float gate, inv_rms;
    float4 acc{};
#pragma unroll
    for (int j = 0; j < H / Threads; ++j) {
        const int d   = static_cast<int>(threadIdx.x) + j * Threads;
        const float k = key[base + d], q = float(residual[base + d]), v = value[token * H + d];
        const float kg = 1.0F + float(norm_key[stream * H + d]);
        const float qg = 1.0F + float(norm_query[stream * H + d]);
        acc.x          = fmaf(k, k, acc.x);
        acc.y          = fmaf(q, q, acc.y);
        acc.z          = fmaf(k * kg, q * qg, acc.z);
        acc.w          = fmaf(v, v, acc.w);
    }
    acc = wave_sum(acc);
    if (lane == 0) { sums[wave] = acc; }
    __syncthreads();
    if (wave == 0) {
        acc = wave_sum(lane < Threads / Wave ? sums[lane] : float4{});
        if (lane == 0) {
            const float s = (acc.z * rsqrtf(static_cast<float>(H))) * rsqrtf(acc.x / H + 1.0e-6F) *
                            rsqrtf(acc.y / H + 1.0e-6F);
            const float g = s == 0.0F ? 0.0F : copysignf(sqrtf(fmaxf(fabsf(s), 1.0e-6F)), s);
            gate          = sigmoid(g);
            inv_rms       = rsqrtf(gate * gate * (acc.w / H) + 1.0e-6F);
            gates[t * S + stream] = gate;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < H / Threads; ++j) {
        const int d = static_cast<int>(threadIdx.x) + j * Threads;
        const int c = stream * H + d;
        conv_input[t * C + c] =
            Bf16(gate * value[token * H + d] * inv_rms * (1.0F + float(norm_conv[c])));
    }
}

__device__ std::int64_t history_index(int slot, int channel) {
    return (static_cast<std::int64_t>(slot) * C + channel) * History;
}

__global__ __launch_bounds__(Threads) void inject_conv(Bf16* residual, const float* value,
                                                       const Bf16* weights, const Bf16* conv_input,
                                                       const float* gates, const Bf16* states,
                                                       Chunk chunk) {
    const int t     = static_cast<int>(blockIdx.y);
    const int row   = t / chunk.columns;
    const int local = t % chunk.columns;
    if (local >= chunk.count(row)) { return; }
    const int slot = chunk.initial[row];
    if (!chunk.has_slot(slot)) { return; }
    const int c         = static_cast<int>(blockIdx.x * Threads + threadIdx.x);
    const auto* history = states + history_index(slot, c);
    float conv          = 0.0F;
#pragma unroll
    for (int tap = 0; tap < kPleTaps; ++tap) {
        const int source = local - History + tap * kPleDilation;
        const Bf16 x =
            source < 0 ? history[History + source] : conv_input[(t - local + source) * C + c];
        conv = fmaf(float(x), float(weights[c * kPleTaps + tap]), conv);
    }
    const auto token  = chunk.column(row, local);
    const float gated = gates[t * S + c / H] * value[token * H + c % H];
    auto& out         = residual[token * C + c];
    out               = Bf16(float(out) + (gated + conv * sigmoid(conv)));
}

template <bool Snapshot>
__global__ __launch_bounds__(Threads) void publish_history(const Bf16* conv_input, Bf16* states,
                                                           Chunk chunk) {
    const int row   = static_cast<int>(blockIdx.y);
    const int count = chunk.count(row);
    if (count == 0) { return; }
    const int initial = chunk.initial[row];
    if (!chunk.has_slot(initial)) { return; }
    const int c = static_cast<int>(blockIdx.x * Threads + threadIdx.x);
    Bf16 previous[History];
#pragma unroll
    for (int j = 0; j < History; ++j) { previous[j] = states[history_index(initial, c) + j]; }
    for (int end = Snapshot ? 1 : count; end <= count; ++end) {
        int destination = initial;
        if constexpr (Snapshot) {
            const int offset = initial % chunk.slots_per_lane;
            destination      = initial - offset + (offset + end) % chunk.slots_per_lane;
        }
        auto* dst = states + history_index(destination, c);
#pragma unroll
        for (int j = 0; j < History; ++j) {
            const int source = end - History + j;
            dst[j]           = source < 0 ? previous[History + source]
                                          : conv_input[(row * chunk.columns + source) * C + c];
        }
    }
}

void require(bool ok, const char* message) {
    if (!ok) { throw std::invalid_argument(message); }
}

bool shaped(const Tensor& x, DType type, int a, int b = 1, int c = 1, int d = 1,
            std::size_t align = 16) {
    return x.data && x.dtype == type && x.ne[0] == a && x.ne[1] == b && x.ne[2] == c &&
           x.ne[3] == d && reinterpret_cast<std::uintptr_t>(x.data) % align == 0 &&
           x.is_contiguous();
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.data);
    const auto y = reinterpret_cast<std::uintptr_t>(b.data);
    return x <= y ? y - x < a.bytes() : x - y < b.bytes();
}

const Bf16* bf16(const Tensor& t) { return static_cast<const Bf16*>(t.data); }

const std::int32_t* i32(const Tensor& t) { return static_cast<const std::int32_t*>(t.data); }

constexpr std::size_t conv_bytes(int tokens) { return std::size_t(tokens) * C * sizeof(Bf16); }

constexpr std::size_t gate_bytes(int tokens) { return std::size_t(tokens) * S * sizeof(float); }

template <bool Snapshot>
void inject(Tensor& residual, const Tensor& key, const Tensor& value, const PleWeights& weights,
            Tensor& states, const Tensor& valid, const Tensor& initial, int slots_per_lane,
            WorkspaceArena& workspace, hipStream_t stream) {
    const int width = residual.ne[2], batch = residual.ne[3], slots = states.ne[2];
    require(width > 0 && batch > 0 && batch <= 16 && (!Snapshot || width <= 16) &&
                shaped(residual, DType::BF16, H, S, width, batch),
            "PLE: invalid residual shape");
    require(shaped(key, DType::FP32, C, width, batch) &&
                shaped(value, DType::FP32, H, width, batch),
            "PLE: invalid FP32 projection shapes");
    require(shaped(weights.norm_key, DType::BF16, C) &&
                shaped(weights.norm_query, DType::BF16, C) &&
                shaped(weights.norm_conv, DType::BF16, C) &&
                shaped(weights.conv, DType::BF16, kPleTaps, C),
            "PLE: invalid weight shapes");
    const auto selector = [batch](const Tensor& t) {
        return shaped(t, DType::I32, batch, 1, 1, 1, 4);
    };
    require(slots > 0 && shaped(states, DType::BF16, History, C, slots) && selector(initial) &&
                (!valid.data || selector(valid)),
            "PLE: invalid state or selectors");
    if constexpr (Snapshot) {
        require(slots_per_lane > width && slots % slots_per_lane == 0 &&
                    slots / slots_per_lane >= batch,
                "PLE: invalid snapshot banks");
    }
    require(!overlaps(residual, states), "PLE: residual overlaps states");
    for (const auto* input : {&key, &value, &weights.norm_key, &weights.norm_query,
                              &weights.norm_conv, &weights.conv, &valid, &initial}) {
        require(!input->data || (!overlaps(residual, *input) && !overlaps(states, *input)),
                "PLE: input aliases a writable tensor");
    }
    const int columns = std::min(width, ChunkTokens / batch);
    const auto frame  = workspace.scope();
    auto* conv_input =
        static_cast<Bf16*>(workspace.alloc_bytes(conv_bytes(columns * batch), Alignment).data);
    auto* gates =
        static_cast<float*>(workspace.alloc_bytes(gate_bytes(columns * batch), Alignment).data);
    Chunk chunk{width, 0, 0, slots, slots_per_lane, i32(valid), i32(initial)};
    for (; chunk.begin < width; chunk.begin += chunk.columns) {
        chunk.columns     = std::min(columns, width - chunk.begin);
        const auto tokens = static_cast<unsigned>(chunk.columns * batch);
        auto* out         = static_cast<Bf16*>(residual.data);
        const auto* v     = static_cast<const float*>(value.data);
        prepare<<<dim3(S, tokens), Threads, 0, stream>>>(
            out, static_cast<const float*>(key.data), v, bf16(weights.norm_key),
            bf16(weights.norm_query), bf16(weights.norm_conv), conv_input, gates, chunk);
        HIP_CHECK(hipGetLastError());
        inject_conv<<<dim3(C / Threads, tokens), Threads, 0, stream>>>(
            out, v, bf16(weights.conv), conv_input, gates, bf16(states), chunk);
        HIP_CHECK(hipGetLastError());
        publish_history<Snapshot>
            <<<dim3(C / Threads, static_cast<unsigned>(batch)), Threads, 0, stream>>>(
                conv_input, static_cast<Bf16*>(states.data), chunk);
        HIP_CHECK(hipGetLastError());
    }
}

} // namespace

void ple_decode_rows(const Tensor& rows, Tensor& embedding, hipStream_t stream) {
    const int tokens = rows.ne[2];
    require(tokens > 0 && shaped(rows, DType::U8, kPleRecordBytes, kPleHeads, tokens, 1, 2) &&
                shaped(embedding, DType::BF16, H, tokens) && !overlaps(rows, embedding),
            "PLE: invalid or overlapping row/embedding tensors");
    const auto records = static_cast<std::int64_t>(tokens) * kPleHeads;
    const auto blocks  = static_cast<unsigned>(std::min<std::int64_t>(records, 1 << 20));
    decode<<<blocks, kPleRowWidth, 0, stream>>>(static_cast<const std::uint8_t*>(rows.data),
                                                static_cast<Bf16*>(embedding.data), records);
    HIP_CHECK(hipGetLastError());
}

std::size_t ple_inject_workspace_bytes(std::int32_t max_tokens) {
    require(max_tokens > 0, "PLE: workspace needs a positive token count");
    const auto tokens = std::min(max_tokens, ChunkTokens);
    return conv_bytes(tokens) + (gate_bytes(tokens) + Alignment - 1) / Alignment * Alignment;
}

void ple_inject(Tensor& residual, const Tensor& key, const Tensor& value, const PleWeights& weights,
                Tensor& states, const Tensor& valid, const Tensor& slots, WorkspaceArena& workspace,
                hipStream_t stream) {
    inject<false>(residual, key, value, weights, states, valid, slots, 0, workspace, stream);
}

void ple_inject_snapshot(Tensor& residual, const Tensor& key, const Tensor& value,
                         const PleWeights& weights, Tensor& states, const Tensor& valid,
                         const Tensor& initial, std::int32_t slots_per_lane,
                         WorkspaceArena& workspace, hipStream_t stream) {
    inject<true>(residual, key, value, weights, states, valid, initial, slots_per_lane, workspace,
                 stream);
}

} // namespace ninfer::ops
