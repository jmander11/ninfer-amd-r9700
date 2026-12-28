#include "ninfer/ops/draft_head_q4.h"
#include "ninfer/ops/sampling.h"

#include "core/device.h"

#include <cstdint>
#include <stdexcept>

namespace ninfer::ops {
namespace {

constexpr int kK = 2048, kRowBytes = kK / 2, kMaxT = 16, kWave = 32;
constexpr int kBlockRows = 1024, kCandidates = 256, kRescoreThreads = 1024;
constexpr int kSelect = kDraftHeadQ4Candidates;

using U2 = unsigned __attribute__((ext_vector_type(2)));
using U4 = unsigned __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));

// Both byte planes are laid out for the reader: the 64 columns of a group are four tiles of
// sixteen; a group stores the first eight columns of its four tiles, then the second eight.
struct Scratch {
    std::int8_t act[kMaxT][kK]; // hidden states in 8 bits, zero beyond T
    float scale[kMaxT];
    int sum[kMaxT];
};

__device__ __forceinline__ float e4m3(unsigned b) {
    const unsigned e = (b >> 3U) & 15U, m = b & 7U;
    const float v = e == 0U ? static_cast<float>(m) * 0x1p-9F
                            : static_cast<float>(8U + m) * __uint_as_float((e + 117U) << 23U);
    return (b & 128U) ? -v : v;
}

__device__ __forceinline__ float bf16(std::uint16_t x) {
    return __uint_as_float(static_cast<unsigned>(x) << 16U);
}

__device__ __forceinline__ std::uint16_t to_bf16(float v) {
    return static_cast<std::uint16_t>((__float_as_uint(v) + 0x8000U) >> 16U);
}

// The draw of dflash2_path_select: keyed by seed, the round's first position and the hop.
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float uniform(unsigned long long seed, int position, unsigned hop) {
    constexpr unsigned long long purpose = 16; // kDflash2PathSelectRngPurpose
    unsigned long long key =
        splitmix64(seed ^ (static_cast<unsigned long long>(static_cast<unsigned>(position)) *
                           0xD1B54A32D192ED03ull));
    key = splitmix64(key ^ (purpose << 21) ^
                     (static_cast<unsigned long long>(hop) * 0x2545F4914F6CDD1Dull));
    return static_cast<float>(static_cast<unsigned>(key >> 40)) * (1.0F / 16777216.0F);
}

template <class T, class Op>
__device__ __forceinline__ T wave_reduce(T v, Op op) {
#pragma unroll
    for (int d = kWave / 2; d != 0; d /= 2) v = op(v, __shfl_xor(v, d, kWave));
    return v;
}

// One workgroup a row, a thread per eight columns (half h of tile q in group g). A half takes
// four bytes, byte b holding column b in its low and column b+4 in its high four bits.
__global__ __launch_bounds__(256) void build(const std::uint8_t* fp8, const float* row_scale,
                                             std::uint8_t* codes, float* scales) {
    const std::size_t row = blockIdx.x;
    const int t           = static_cast<int>(threadIdx.x);
    __shared__ float peaks[8];
    float v[8];
    float peak      = 0.0F;
    const auto word = *reinterpret_cast<const unsigned long long*>(fp8 + row * kK + t * 8);
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = e4m3(static_cast<unsigned>(word >> (8 * e)) & 255U);
        peak = fmaxf(peak, fabsf(v[e]));
    }
    peak = wave_reduce(peak, [](float a, float b) { return fmaxf(a, b); });
    if (t % kWave == 0) peaks[t / kWave] = peak;
    __syncthreads();
    peak = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) peak = fmaxf(peak, peaks[w]);
    const float step = peak > 0.0F ? peak / 7.0F : 1.0F;
    unsigned packed  = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int q = static_cast<int>(fminf(7.0F, fmaxf(-7.0F, rintf(v[e] / step)))) + 8;
        packed |= static_cast<unsigned>(q) << (e < 4 ? 8 * e : 8 * (e - 4) + 4);
    }
    // Tile-major: the sixteen rows of a tile interleave, so that a wave (lane = h*16 + row)
    // reads 512 consecutive bytes a group.
    const int g = t / 8, q = t / 2 % 4, h = t % 2;
    *reinterpret_cast<unsigned*>(codes + (row / 16) * (16 * kRowBytes) + g * 512 +
                                 (h * 16 + row % 16) * 16 + q * 4) = packed;
    if (t == 0) scales[row] = row_scale[row] * step;
}

__global__ __launch_bounds__(256) void quantize(const std::uint16_t* hidden, int tokens,
                                                Scratch* out) {
    const int j = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    __shared__ float peaks[8];
    __shared__ int sums[8];
    float v[8];
    float peak = 0.0F;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        v[e] = j < tokens ? bf16(hidden[static_cast<std::size_t>(j) * kK + t * 8 + e]) : 0.0F;
        peak = fmaxf(peak, fabsf(v[e]));
    }
    peak = wave_reduce(peak, [](float a, float b) { return fmaxf(a, b); });
    if (t % kWave == 0) peaks[t / kWave] = peak;
    __syncthreads();
    peak = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) peak = fmaxf(peak, peaks[w]);
    const float step          = peak > 0.0F ? peak / 127.0F : 1.0F;
    int sum                   = 0;
    unsigned long long packed = 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int q = static_cast<int>(rintf(v[e] / step));
        sum += q;
        packed |= static_cast<unsigned long long>(static_cast<unsigned>(q) & 255U) << (8 * e);
    }
    const int g = t / 8, q = t / 2 % 4, h = t % 2;
    *reinterpret_cast<unsigned long long*>(&out->act[j][g * 64 + h * 32 + q * 8]) = packed;
    sum = wave_reduce(sum, [](int a, int b) { return a + b; });
    if (t % kWave == 0) sums[t / kWave] = sum;
    __syncthreads();
    if (t == 0) {
        int total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += sums[w];
        out->sum[j]   = total;
        out->scale[j] = step;
    }
}

// A wave multiplies sixteen rows by sixteen columns: codes are unsigned (code + 8), so the
// column's sum of hidden codes times eight is taken off at the end. Columns holds the staged
// hidden states: 8 keeps four workgroups resident on a compute unit, 16 two.
template <int Columns>
__global__ __launch_bounds__(256) void approximate(const std::uint8_t* codes, const float* scales,
                                                   const Scratch* in, int rows, int tokens,
                                                   std::uint16_t* logits) {
    __shared__ unsigned act[Columns * kK / 4];
    const int t = static_cast<int>(threadIdx.x), lane = t % kWave, wave = t / kWave;
    for (int i = t; i < Columns * kK / 4; i += 256)
        act[i] = reinterpret_cast<const unsigned*>(in->act)[i];
    __syncthreads();
    const int axis = lane % 16, half = lane / 16;
    const bool live = axis < Columns;
    const auto* column =
        reinterpret_cast<const std::uint8_t*>(act) + (live ? axis : 0) * kK + half * 32;
#pragma unroll 1
    for (int tile = 0; tile < kBlockRows / (8 * 16); ++tile) {
        const int r0 = static_cast<int>(blockIdx.x) * kBlockRows + (tile * 8 + wave) * 16;
        if (r0 >= rows) break;
        const auto* row = codes + static_cast<std::size_t>(r0) * kRowBytes + lane * 16;
        I8 acc{};
#pragma unroll 2
        for (int g = 0; g < kK / 64; ++g) {
            const U4 w = *reinterpret_cast<const U4*>(row + g * 512);
            U4 b0{}, b1{};
            if (live) {
                b0 = *reinterpret_cast<const U4*>(column + g * 64);
                b1 = *reinterpret_cast<const U4*>(column + g * 64 + 16);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const U2 a{w[q] & 0x0f0f0f0fU, (w[q] >> 4U) & 0x0f0f0f0fU};
                const U2 b =
                    q < 2 ? U2{b0[2 * q], b0[2 * q + 1]} : U2{b1[2 * q - 4], b1[2 * q - 3]};
                acc =
                    __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, true, b, acc, false);
            }
        }
        if (axis < tokens) {
            const float s         = in->scale[axis];
            const int bias        = 8 * in->sum[axis];
            unsigned long long lo = 0, hi = 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float v = scales[r0 + half * 8 + e] * s * static_cast<float>(acc[e] - bias);
                const auto x  = static_cast<unsigned long long>(to_bf16(v));
                if (e < 4)
                    lo |= x << (16 * e);
                else
                    hi |= x << (16 * (e - 4));
            }
            auto* dst = reinterpret_cast<unsigned long long*>(
                logits + static_cast<std::size_t>(axis) * rows + r0 + half * 8);
            dst[0] = lo;
            dst[1] = hi;
        }
    }
}

// A workgroup a column: rows within `margin` of the column's largest approximate logit get the
// exact FP32 dot of their FP8 weights and the BF16 hidden state.
__global__ __launch_bounds__(kRescoreThreads) void rescore(
    const std::uint8_t* fp8, const float* row_scale, const std::uint16_t* hidden, int rows,
    int eligible, float margin, std::uint16_t* logits, int* ids, const SamplingConfig* configs,
    const int* positions, int hop, int* selector_ids, float* selector_q, int selector_stride) {
    __shared__ float x[kK];
    __shared__ float exact[kCandidates];
    __shared__ float top_value[kSelect];
    __shared__ int top_row[kSelect];
    __shared__ float peaks[kRescoreThreads / kWave];
    __shared__ int list[kCandidates];
    __shared__ int count;
    const int j = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int lane = t % kWave, wave = t / kWave;
    auto* column = logits + static_cast<std::size_t>(j) * rows;
    for (int k = t; k < kK; k += kRescoreThreads)
        x[k] = bf16(hidden[static_cast<std::size_t>(j) * kK + k]);
    if (t == 0) count = 0;
    // A wave scans a contiguous run of rows, 128 a step (four a lane); rows is a multiple of 16
    // and the column is 16-byte aligned, so a word past `eligible` is still inside the column.
    constexpr int waves = kRescoreThreads / kWave;
    const int run       = ((eligible + waves - 1) / waves + 127) / 128 * 128;
    const int first = wave * run + lane * 4, last = min(eligible, (wave + 1) * run);
    float peak = -INFINITY;
    for (int n = first; n < last; n += 128) {
        const auto word = *reinterpret_cast<const unsigned long long*>(column + n);
#pragma unroll
        for (int e = 0; e < 4; ++e)
            if (n + e < last)
                peak = fmaxf(peak, bf16(static_cast<std::uint16_t>(word >> (16 * e))));
    }
    peak = wave_reduce(peak, [](float a, float b) { return fmaxf(a, b); });
    if (lane == 0) peaks[wave] = peak;
    __syncthreads();
    peak = -INFINITY;
    for (int w = 0; w < kRescoreThreads / kWave; ++w) peak = fmaxf(peak, peaks[w]);
    const float cut = peak - margin;
    for (int n = first; n < last; n += 128) {
        const auto word = *reinterpret_cast<const unsigned long long*>(column + n);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            if (n + e < last && bf16(static_cast<std::uint16_t>(word >> (16 * e))) >= cut) {
                const int slot = atomicAdd(&count, 1);
                if (slot < kCandidates) list[slot] = n + e;
            }
        }
    }
    __syncthreads();
    const int found = min(count, kCandidates);
    for (int c = wave; c < found; c += kRescoreThreads / kWave) {
        const int n     = list[c];
        const auto* row = fp8 + static_cast<std::size_t>(n) * kK;
        float sum       = 0.0F;
#pragma unroll 8
        for (int k = lane; k < kK; k += kWave) sum = fmaf(e4m3(row[k]), x[k], sum);
        sum = wave_reduce(sum, [](float a, float b) { return a + b; });
        if (lane == 0) {
            const auto word = to_bf16(row_scale[n] * sum);
            column[n]       = word;
            exact[c]        = bf16(word);
        }
    }
    if (ids == nullptr) return;
    // The column's leading rows are among the re-scored ones. A thread a candidate counts the
    // candidates ahead of it (larger logit, lower row on ties) and files itself by that rank.
    __syncthreads();
    if (t < found) {
        const float v = exact[t];
        const int row = list[t];
        int rank      = 0;
        for (int c = 0; c < found; ++c) rank += exact[c] > v || (exact[c] == v && list[c] < row);
        if (rank < kSelect) top_value[rank] = v, top_row[rank] = row;
    }
    __syncthreads();
    if (t != 0) return;
    const int n = min(found, kSelect);
    float q[kSelect];
    int pick          = 0;
    float temperature = 0.0F;
    if (configs != nullptr && selector_q != nullptr)
        temperature =
            configs[j].p_less != 0 ? configs[j].draft_temperature : configs[j].temperature;
    if (temperature > 0.0F && n > 1) {
        float total = 0.0F;
        for (int c = 0; c < n; ++c)
            total += q[c] = expf((top_value[c] - top_value[0]) / temperature);
        const float u =
            uniform(configs[j].seed, positions[j] + 1, static_cast<unsigned>(hop)) * total;
        float below = 0.0F;
        pick        = n - 1;
        for (int c = 0; c < n; ++c) {
            below += q[c];
            if (u < below) {
                pick = c;
                break;
            }
        }
        for (int c = 0; c < n; ++c) q[c] /= total;
    } else {
        for (int c = 0; c < n; ++c) q[c] = c == 0 ? 1.0F : 0.0F;
    }
    ids[j] = n > 0 ? top_row[pick] : 0;
    if (selector_ids == nullptr) return;
    auto* out_ids = selector_ids + static_cast<std::size_t>(j) * selector_stride;
    auto* out_q   = selector_q + static_cast<std::size_t>(j) * selector_stride;
    for (int c = 0; c < n; ++c) out_ids[c] = top_row[c], out_q[c] = q[c];
    if (n == 0) out_ids[0] = 0, out_q[0] = 1.0F;
    // Unused entries name distinct rows outside the candidates, with no proposal mass.
    int pad = 0;
    for (int c = max(n, 1); c < kSelect; ++c) {
        for (bool used = true; used; pad += used) {
            used = false;
            for (int e = 0; e < c; ++e) used |= out_ids[e] == pad;
        }
        out_ids[c] = pad++;
        out_q[c]   = 0.0F;
    }
}

void require_head(const Weight& head) {
    if (head.qtype != QType::F8E4M3_ROW_F32S || head.k != kK || head.n < 16 || head.n % 16 != 0 ||
        head.qdata == nullptr || head.scales == nullptr)
        throw std::invalid_argument("draft_head_q4: unsupported head");
}

} // namespace

std::size_t draft_head_q4_storage_bytes(const Weight& head) {
    require_head(head);
    return static_cast<std::size_t>(head.n) * (kRowBytes + sizeof(float));
}

std::size_t draft_head_q4_scratch_bytes() { return sizeof(Scratch); }

void draft_head_q4_build(const Weight& head, DeviceSpan storage, hipStream_t stream) {
    if (storage.data == nullptr || storage.bytes < draft_head_q4_storage_bytes(head))
        throw std::invalid_argument("draft_head_q4: storage is too small");
    auto* codes  = static_cast<std::uint8_t*>(storage.data);
    auto* scales = reinterpret_cast<float*>(codes + static_cast<std::size_t>(head.n) * kRowBytes);
    hipLaunchKernelGGL(build, dim3(head.n), dim3(256), 0, stream,
                       static_cast<const std::uint8_t*>(head.qdata),
                       static_cast<const float*>(head.scales), codes, scales);
    HIP_CHECK(hipGetLastError());
}

void draft_head_q4(const Tensor& hidden, const Weight& head, DeviceSpan storage, int eligible_rows,
                   float margin, Tensor& logits, DeviceSpan scratch, hipStream_t stream) {
    Tensor none;
    draft_head_q4_argmax(hidden, head, storage, eligible_rows, margin, logits, none, scratch,
                         stream);
}

void draft_head_q4_argmax(const Tensor& hidden, const Weight& head, DeviceSpan storage,
                          int eligible_rows, float margin, Tensor& logits, Tensor& ids,
                          DeviceSpan scratch, hipStream_t stream) {
    draft_head_q4_sample(hidden, head, storage, eligible_rows, margin, logits, ids, nullptr, {}, 0,
                         nullptr, nullptr, 0, scratch, stream);
}

void draft_head_q4_sample(const Tensor& hidden, const Weight& head, DeviceSpan storage,
                          int eligible_rows, float margin, Tensor& logits, Tensor& ids,
                          const SamplingConfig* configs, const Tensor& positions, int hop,
                          std::int32_t* selector_ids, float* selector_q, int selector_stride,
                          DeviceSpan scratch, hipStream_t stream) {
    require_head(head);
    if ((selector_ids == nullptr) != (selector_q == nullptr) ||
        (selector_ids != nullptr &&
         (configs == nullptr || ids.data == nullptr || selector_stride < kDraftHeadQ4Candidates ||
          hop < 0 || positions.dtype != DType::I32 ||
          positions.bytes() != static_cast<std::size_t>(hidden.ne[1]) * sizeof(std::int32_t))))
        throw std::invalid_argument("draft_head_q4_sample: invalid proposal operands");
    const int tokens = hidden.ne[1];
    if (hidden.dtype != DType::BF16 || hidden.ne[0] != kK || tokens < 1 || tokens > kMaxT ||
        logits.dtype != DType::BF16 || logits.ne[0] != head.n || logits.ne[1] != tokens ||
        eligible_rows < 1 || eligible_rows > head.n || !(margin >= 0.0F) ||
        storage.data == nullptr || storage.bytes < draft_head_q4_storage_bytes(head) ||
        scratch.data == nullptr || scratch.bytes < sizeof(Scratch) || stream == nullptr ||
        (ids.data != nullptr && (ids.dtype != DType::I32 || ids.bytes() != tokens * sizeof(int))))
        throw std::invalid_argument("draft_head_q4: invalid operands");
    const auto* codes = static_cast<const std::uint8_t*>(storage.data);
    const auto* scales =
        reinterpret_cast<const float*>(codes + static_cast<std::size_t>(head.n) * kRowBytes);
    auto* staged  = static_cast<Scratch*>(scratch.data);
    const auto* x = static_cast<const std::uint16_t*>(hidden.data);
    auto* out     = static_cast<std::uint16_t*>(logits.data);
    hipLaunchKernelGGL(quantize, dim3(kMaxT), dim3(256), 0, stream, x, tokens, staged);
    HIP_CHECK(hipGetLastError());
    const dim3 grid((head.n + kBlockRows - 1) / kBlockRows);
    if (tokens <= 8)
        hipLaunchKernelGGL((approximate<8>), grid, dim3(256), 0, stream, codes, scales, staged,
                           head.n, tokens, out);
    else
        hipLaunchKernelGGL((approximate<16>), grid, dim3(256), 0, stream, codes, scales, staged,
                           head.n, tokens, out);
    HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(
        rescore, dim3(tokens), dim3(kRescoreThreads), 0, stream,
        static_cast<const std::uint8_t*>(head.qdata), static_cast<const float*>(head.scales), x,
        head.n, eligible_rows, margin, out, static_cast<int*>(ids.data), configs,
        static_cast<const int*>(positions.data), hop, selector_ids, selector_q, selector_stride);
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops
