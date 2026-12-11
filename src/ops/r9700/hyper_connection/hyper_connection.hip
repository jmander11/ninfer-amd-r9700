#include "ninfer/ops/hyper_connection.h"

#include "core/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int H = kQwen4HyperConnection.hidden;
constexpr int F = kQwen4HyperConnection.flat();
constexpr int S = kHyperConnectionStreams;
constexpr int R = kQwen4HyperConnection.rank;
constexpr int kWave = 32;
constexpr int kCompactLimit = 4;
constexpr int kChunk = 256;
constexpr int kSplit = S; // The tiled down projection partitions K into stream-sized slices.

struct Fp8 {
    const std::uint8_t* codes;
    const float* scales;
};

struct Range {
    std::uintptr_t begin;
    std::uintptr_t end;
};

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

Range range(const void* data, std::size_t bytes) {
    const auto begin = reinterpret_cast<std::uintptr_t>(data);
    require(begin != 0 && begin % 16 == 0 && bytes <= std::numeric_limits<std::uintptr_t>::max() - begin,
            "hyper_connection: invalid or unaligned storage range");
    return {begin, begin + bytes};
}

bool overlaps(Range a, Range b) {
    return a.begin < b.end && b.begin < a.end;
}

Range tensor_range(const Tensor& t, DType type, int n0, int n1, int n2 = 1) {
    require(t.dtype == type && t.ne[0] == n0 && t.ne[1] == n1 && t.ne[2] == n2 &&
                t.ne[3] == 1 && t.is_contiguous(),
            "hyper_connection: incorrect tensor dtype, shape or strides");
    return range(t.data, t.bytes());
}

Range fp8_range(const Weight& w, int n, int k) {
    const auto codes = static_cast<std::size_t>(n) * k;
    const auto scales = static_cast<std::size_t>(n) * sizeof(float);
    const Range payload = range(w.payload, codes + scales);
    require(w.qtype == QType::F8E4M3_ROW_F32S && w.layout == QuantLayout::RowScaled &&
                w.ndim == 2 && w.n == n && w.k == k && w.shape[0] == n && w.shape[1] == k &&
                w.padded_shape[0] == n && w.padded_shape[1] == k && w.group_size == 0 &&
                w.group == 0 && w.qhigh == nullptr && w.high_plane_bytes == 0 &&
                w.payload_bytes == codes + scales && w.qdata == w.payload && w.qdata_bytes == codes &&
                w.scale_bytes == scales && w.scale_dtype == DType::FP32 && w.scale_ne[0] == n &&
                w.scale_nb[0] == sizeof(float) &&
                reinterpret_cast<std::uintptr_t>(w.scales) == payload.begin + codes,
            "hyper_connection: expected canonical F8E4M3_ROW_F32S weight");
    return payload;
}

Fp8 planes(const Weight& w) {
    return {static_cast<const std::uint8_t*>(w.qdata), static_cast<const float*>(w.scales)};
}

struct ScratchLayout {
    int chunk;
    bool tiled;

    explicit ScratchLayout(int tokens) : chunk(std::min(tokens, kChunk)), tiled(tokens > kCompactLimit) {}

    [[nodiscard]] std::size_t latent_offset() const { return static_cast<std::size_t>(chunk) * F; }
    [[nodiscard]] std::size_t partial_offset() const { return latent_offset() + chunk * R; }
    [[nodiscard]] std::size_t bytes() const {
        return (partial_offset() + (tiled ? chunk * kSplit * R : 0)) * sizeof(float);
    }
};
static_assert(F * sizeof(float) % 256 == 0 && R * sizeof(float) % 256 == 0);

using Bf16 = hip_bfloat16;

__device__ __forceinline__ float sigmoid(float x) {
    return 1.0F / (1.0F + expf(-x));
}

// gfx1201's E4M3 conversion widens each finite code (including subnormals) exactly.
template <int Byte = 0>
__device__ __forceinline__ float decode(unsigned word) {
    return __builtin_amdgcn_cvt_f32_fp8(static_cast<int>(word), Byte);
}

__global__ __launch_bounds__(256) void broadcast_kernel(const uint4* embedding, uint4* residual,
                                                        unsigned tokens) {
    constexpr int words = H / 8;
    const unsigned j = threadIdx.x;
    for (std::size_t t = blockIdx.x; t < tokens; t += gridDim.x) {
        const uint4 value = embedding[t * words + j];
#pragma unroll
        for (int s = 0; s < S; ++s) residual[(t * S + s) * words + j] = value;
    }
}

struct Bf16Word {
    Bf16 elems[8];
};
static_assert(sizeof(Bf16Word) == sizeof(uint4));

__global__ __launch_bounds__(256) void inject_kernel(const uint4* residual, const uint4* block_output,
                                                     const float* write_scale, uint4* residual_out,
                                                     unsigned tokens) {
    constexpr int words = H / 8;
    const unsigned s = blockIdx.y;
    const unsigned j = threadIdx.x;
    for (std::size_t t = blockIdx.x; t < tokens; t += gridDim.x) {
        const auto i = (t * S + s) * words + j;
        auto input = __builtin_bit_cast(Bf16Word, residual[i]);
        const auto output = __builtin_bit_cast(Bf16Word, block_output[t * words + j]);
        const float scale = write_scale[t * S + s];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            input.elems[e] = Bf16(fmaf(scale, float(output.elems[e]), float(input.elems[e])));
        }
        residual_out[i] = __builtin_bit_cast(uint4, input);
    }
}

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int step = kWave / 2; step > 0; step /= 2) x += __shfl_down(x, step, kWave);
    return x;
}

// Returns the sum in thread 0. Other threads may only consume it via shared memory.
template <int Threads>
__device__ __forceinline__ float block_sum(float x, float* wave_sums) {
    const unsigned lane = threadIdx.x % kWave;
    const unsigned wave = threadIdx.x / kWave;
    x = wave_sum(x);
    if (lane == 0) wave_sums[wave] = x;
    __syncthreads();
    if (wave == 0) x = wave_sum(lane < Threads / kWave ? wave_sums[lane] : 0.0F);
    return x;
}

__global__ __launch_bounds__(256) void normalize(const Bf16* residual, const Bf16* norm, float* z) {
    constexpr int Threads = 256;
    __shared__ float wave_sums[Threads / kWave];
    __shared__ float inverse;
    const unsigned s = blockIdx.y;
    const unsigned base = blockIdx.x * F + s * H;
    const unsigned j = threadIdx.x;
    float squares = 0.0F;
    float values[H / Threads];
#pragma unroll
    for (int e = 0; e < H / Threads; ++e) {
        const float v = float(residual[base + j + e * Threads]);
        values[e] = v;
        squares = fmaf(v, v, squares);
    }
    const float total = block_sum<Threads>(squares, wave_sums);
    if (j == 0) inverse = rsqrtf(total * (1.0F / H) + 1.0e-6F);
    __syncthreads();
#pragma unroll
    for (int e = 0; e < H / Threads; ++e) {
        const unsigned d = j + e * Threads;
        z[base + d] = values[e] * inverse * (1.0F + float(norm[s * H + d]));
    }
}

__device__ __forceinline__ void dot4(unsigned word, const float4& x, float4& acc) {
    acc.x = fmaf(decode<0>(word), x.x, acc.x);
    acc.y = fmaf(decode<1>(word), x.y, acc.y);
    acc.z = fmaf(decode<2>(word), x.z, acc.z);
    acc.w = fmaf(decode<3>(word), x.w, acc.w);
}

__device__ __forceinline__ float sum4(const float4& acc) {
    return (acc.x + acc.y) + (acc.z + acc.w);
}

// Small-width down/write: one block per row. On the tiled route, the small write
// projection doubles as the finish stage for the ordered split-K down reductions.
template <bool Tiled>
__global__ __launch_bounds__(128) void down_finish(const float* z, Fp8 down, const Bf16* write,
                                                   const float* partial, float* u, float* scale) {
    constexpr int Threads = 128;
    __shared__ float wave_sums[Threads / kWave];
    const unsigned t = blockIdx.x;
    const unsigned row = blockIdx.y;
    if constexpr (Tiled) {
        if (row == 0) {
            for (unsigned r = threadIdx.x; r < R; r += Threads) {
                float sum = 0.0F;
#pragma unroll
                for (int s = 0; s < kSplit; ++s) sum += partial[(t * kSplit + s) * R + r];
                const float v = sum * (down.scales[r] * 0.25F);
                u[t * R + r] = v * sigmoid(v);
            }
        }
    } else if (row < R) {
        const auto* w = reinterpret_cast<const unsigned*>(down.codes + row * F);
        const auto* x = reinterpret_cast<const float4*>(z + t * F);
        float4 acc{};
        for (unsigned k = threadIdx.x; k < F / 4; k += Threads) dot4(w[k], x[k], acc);
        const float sum = block_sum<Threads>(sum4(acc), wave_sums);
        if (threadIdx.x == 0) {
            const float v = sum * (down.scales[row] * 0.25F);
            u[t * R + row] = v * sigmoid(v);
        }
        return;
    }
    if (!write) return;
    const unsigned s = Tiled ? row : row - R;
    float acc = 0.0F;
    for (unsigned k = threadIdx.x; k < F; k += Threads) {
        acc = fmaf(float(write[s * F + k]), z[t * F + k], acc);
    }
    const float sum = block_sum<Threads>(acc, wave_sums);
    if (threadIdx.x == 0) scale[t * S + s] = 2.0F * sigmoid(sum * 0.25F);
}

// One wave owns one hidden feature at small T. Each lane group of eight forms
// the up projection for one of its four streams; no global image of gates.
__global__ __launch_bounds__(128) void up_compact(const float* z, const float* u, Fp8 up, Bf16* x) {
    constexpr int subgroup = kWave / S;
    const unsigned t = blockIdx.x;
    const unsigned d = blockIdx.y * (128 / kWave) + threadIdx.x / kWave;
    const unsigned s = (threadIdx.x % kWave) / subgroup;
    const unsigned row = s * H + d;
    const unsigned lane = threadIdx.x % subgroup;
    const auto* w = reinterpret_cast<const unsigned*>(up.codes + row * R);
    const auto* latent = reinterpret_cast<const float4*>(u + t * R);
    float4 acc{};
    for (unsigned k = lane; k < R / 4; k += subgroup) dot4(w[k], latent[k], acc);
    float sum = sum4(acc);
#pragma unroll
    for (int step = subgroup / 2; step > 0; step /= 2) sum += __shfl_xor(sum, step, kWave);
    float value = lane == 0 ? sigmoid(sum * up.scales[row]) * z[t * F + row] : 0.0F;
    value += __shfl_xor(value, subgroup, kWave);
    value += __shfl_xor(value, 2 * subgroup, kWave);
    if (threadIdx.x % kWave == 0) x[t * H + d] = Bf16(value * 0.25F);
}

// Larger widths reuse exact FP32 activations and widened codes across a 16-token
// x 64-row tile. The up tile groups the four streams of 16 features so the FP32
// gate and normalized-stream mix can be fused, with only the BF16 x stored.
template <bool Up>
__global__ __launch_bounds__(128) void project_tiled(const float* z, const float* u, Fp8 weights,
                                                    float* partial, Bf16* x, unsigned tokens) {
    constexpr unsigned TileK = 16;
    constexpr unsigned TileT = 16;
    constexpr unsigned Features = 16;
    constexpr unsigned TileRows = Features * S;
    constexpr unsigned Threads = 128;
    constexpr unsigned Dot = Up ? R : F;
    constexpr unsigned Length = Up ? R : F / kSplit;
    // The extra column avoids serializing the transposed LDS stores at a power-of-two stride.
    __shared__ float w[TileK][TileRows + 1];
    __shared__ float a[TileK][TileT + 1];
    const unsigned j = threadIdx.x;
    const unsigned d = j % Features;
    const unsigned t0 = blockIdx.x * TileT;
    const unsigned r0 = blockIdx.y * (Up ? Features : TileRows);
    const unsigned k0 = Up ? 0U : blockIdx.z * Length;
    const unsigned t = t0 + j / Features;
    const float* activations = Up ? u : z;
    float acc[S][2]{};
    for (unsigned start = k0; start < k0 + Length; start += TileK) {
        for (unsigned i = j; i < TileRows * TileK; i += Threads) {
            const unsigned r = i / TileK;
            const unsigned k = i % TileK;
            const unsigned row = r0 + (Up ? r % Features + r / Features * H : r);
            w[k][r] = decode(weights.codes[row * Dot + start + k]);
        }
        for (unsigned i = j; i < TileT * TileK; i += Threads) {
            const unsigned token = t0 + i / TileK;
            const unsigned k = i % TileK;
            a[k][i / TileK] = token < tokens ? activations[token * Dot + start + k] : 0.0F;
        }
        __syncthreads();
#pragma unroll
        for (unsigned k = 0; k < TileK; ++k) {
            const float a0 = a[k][j / Features];
            const float a1 = a[k][j / Features + TileT / 2];
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const float code = w[k][s * Features + d];
                acc[s][0] = fmaf(code, a0, acc[s][0]);
                acc[s][1] = fmaf(code, a1, acc[s][1]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned token = t + i * (TileT / 2);
        if (token >= tokens) continue;
        if constexpr (Up) {
            float mixed = 0.0F;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                const unsigned row = s * H + r0 + d;
                mixed = fmaf(sigmoid(acc[s][i] * weights.scales[row]), z[token * F + row], mixed);
            }
            x[token * H + r0 + d] = Bf16(mixed * 0.25F);
        } else {
            auto* out = partial + (token * kSplit + blockIdx.z) * R + r0 + d;
#pragma unroll
            for (int s = 0; s < S; ++s) out[s * Features] = acc[s][i];
        }
    }
}

const Bf16* bf16(const Tensor& t) { return static_cast<const Bf16*>(t.data); }

void launch_read(const Bf16* residual, const Bf16* norm, Fp8 down, Fp8 up, const Bf16* write,
                 Bf16* x, float* scale, float* z, float* u, float* partial, bool tiled,
                 unsigned count, hipStream_t stream) {
    normalize<<<dim3(count, S), 256, 0, stream>>>(residual, norm, z);
    HIP_CHECK(hipGetLastError());
    if (tiled) {
        const unsigned tiles = (count + 15) / 16;
        project_tiled<false><<<dim3(tiles, R / 64, kSplit), 128, 0, stream>>>(z, nullptr, down,
                                                                             partial, nullptr, count);
        HIP_CHECK(hipGetLastError());
        down_finish<true><<<dim3(count, write ? S : 1), 128, 0, stream>>>(z, down, write, partial, u,
                                                                         scale);
        HIP_CHECK(hipGetLastError());
        project_tiled<true><<<dim3(tiles, H / 16), 128, 0, stream>>>(z, u, up, nullptr, x, count);
    } else {
        down_finish<false><<<dim3(count, R + (write ? S : 0)), 128, 0, stream>>>(z, down, write, nullptr,
                                                                                 u, scale);
        HIP_CHECK(hipGetLastError());
        up_compact<<<dim3(count, H / 4), 128, 0, stream>>>(z, u, up, x);
    }
    HIP_CHECK(hipGetLastError());
}

} // namespace

void hyper_connection_broadcast(const Tensor& embedding, Tensor& residual, hipStream_t stream) {
    const int tokens = embedding.ne[1];
    require(tokens > 0, "hyper_connection_broadcast: T must be positive");
    require(!overlaps(tensor_range(embedding, DType::BF16, H, tokens),
                      tensor_range(residual, DType::BF16, H, S, tokens)),
            "hyper_connection_broadcast: embedding and residual overlap");
    broadcast_kernel<<<static_cast<unsigned>(std::min(tokens, 65535)), 256, 0, stream>>>(
        static_cast<const uint4*>(embedding.data), static_cast<uint4*>(residual.data),
        static_cast<unsigned>(tokens));
    HIP_CHECK(hipGetLastError());
}

std::size_t hyper_connection_read_workspace_bytes(HyperConnectionGeometry geometry,
                                                  std::int32_t max_tokens) {
    require(geometry == kQwen4HyperConnection && max_tokens > 0,
            "hyper_connection_read_workspace_bytes: unsupported geometry or token count");
    return ScratchLayout(max_tokens).bytes();
}

void hyper_connection_read(const Tensor& residual, const HyperConnectionWeights& weights, Tensor& x,
                           Tensor& write_scale, WorkspaceArena& workspace, hipStream_t stream) {
    const int tokens = residual.ne[2];
    require(tokens > 0, "hyper_connection_read: T must be positive");
    const bool write = weights.write.data != nullptr;
    std::array<Range, 7> views{tensor_range(residual, DType::BF16, H, S, tokens),
                               tensor_range(weights.norm, DType::BF16, F, 1),
                               fp8_range(weights.down, R, F), fp8_range(weights.up, F, R),
                               tensor_range(x, DType::BF16, H, tokens)};
    if (write) {
        views[5] = tensor_range(weights.write, DType::BF16, F, S);
        views[6] = tensor_range(write_scale, DType::FP32, S, tokens);
    }
    for (std::size_t i = 0; i < views.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            require(!overlaps(views[i], views[j]), "hyper_connection_read: overlapping views");
        }
    }

    const ScratchLayout layout(tokens);
    auto scope = workspace.scope();
    const auto scratch = workspace.alloc_bytes(layout.bytes());
    const Range scratch_range = range(scratch.data, scratch.bytes);
    for (auto view : views) {
        require(!overlaps(view, scratch_range), "hyper_connection_read: scratch overlaps a view");
    }
    auto* z = static_cast<float*>(scratch.data);
    auto* u = z + layout.latent_offset();
    auto* partial = layout.tiled ? z + layout.partial_offset() : nullptr;
    for (int begin = 0; begin < tokens;) {
        const int count = std::min(layout.chunk, tokens - begin);
        const auto offset = static_cast<std::size_t>(begin);
        launch_read(bf16(residual) + offset * F, bf16(weights.norm), planes(weights.down),
                    planes(weights.up), bf16(weights.write), static_cast<Bf16*>(x.data) + offset * H,
                    write ? static_cast<float*>(write_scale.data) + offset * S : nullptr,
                    z, u, partial, layout.tiled, static_cast<unsigned>(count), stream);
        begin += count;
    }
}

void hyper_connection_inject(const Tensor& residual, const Tensor& block_output,
                             const Tensor& write_scale, Tensor& residual_out, hipStream_t stream) {
    const int tokens = residual.ne[2];
    require(tokens > 0, "hyper_connection_inject: T must be positive");
    const Range r = tensor_range(residual, DType::BF16, H, S, tokens);
    const Range y = tensor_range(block_output, DType::BF16, H, tokens);
    const Range scale = tensor_range(write_scale, DType::FP32, S, tokens);
    const Range out = tensor_range(residual_out, DType::BF16, H, S, tokens);
    require((r.begin == out.begin || !overlaps(r, out)) && !overlaps(y, out) && !overlaps(scale, out),
            "hyper_connection_inject: illegal output alias");
    inject_kernel<<<dim3(static_cast<unsigned>(std::min(tokens, 65535)), S), 256, 0, stream>>>(
        static_cast<const uint4*>(residual.data), static_cast<const uint4*>(block_output.data),
        static_cast<const float*>(write_scale.data), static_cast<uint4*>(residual_out.data),
        static_cast<unsigned>(tokens));
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops
