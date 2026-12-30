#include "ninfer/ops/dflash_linear.h"

#include "core/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using Bf16x8         = short __attribute__((ext_vector_type(8)));
using F32x8          = float __attribute__((ext_vector_type(8)));
constexpr int kWaves = 4;
constexpr int kTileN = kWaves * 16;
constexpr int kTileT = 16;

// Each wave computes [16 columns, 16 weight rows], four waves per CTA.
// The swizzled scale tile is [N/128,K/64,32,4,4]. E2M1 * E4M3 is
// exactly representable in BF16; the matrix-wide divisor stays in the epilogue.
template <bool KvOnly>
__global__ __launch_bounds__(32 * kWaves) void dflash_linear_kernel(
    const short* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, hip_bfloat16* __restrict__ out,
    hip_bfloat16* __restrict__ value, int n, int k, int columns, float divisor) {
    const int tid         = static_cast<int>(threadIdx.x);
    const int row         = static_cast<int>(blockIdx.x) * kTileN + (tid / 32) * 16 + tid % 16;
    const int weight_row  = row + (KvOnly ? 2048 : 0);
    const int half        = (tid % 32) / 16;
    const int column_base = static_cast<int>(blockIdx.y) * kTileT;
    const int column      = column_base + tid % 16;
    const auto* row_codes = reinterpret_cast<const std::uint32_t*>(codes + weight_row * (k / 2));
    const auto* row_scale = scales + (weight_row / 128) * (k / 64) * 512 + (weight_row % 32) * 16 +
                            ((weight_row % 128) / 32) * 4;
    F32x8 acc{};
    for (int g = 0; g < k / 16; ++g) {
        const std::uint32_t packed = row_codes[g * 2 + half];
        const auto s               = row_scale[(g / 4) * 512 + g % 4];
        const float scale          = __builtin_amdgcn_cvt_f32_fp8(s, 0) * 0.5F;
        Bf16x8 weights;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned code      = (packed >> (4 * i)) & 15U;
            const unsigned magnitude = (0xc8643210U >> (4 * (code & 7U))) & 15U;
            const float decoded      = scale * static_cast<float>(magnitude);
            weights[i] = static_cast<short>((__float_as_uint(decoded) >> 16) ^ ((code & 8U) << 12));
        }
        const auto input =
            column < columns ? *reinterpret_cast<const Bf16x8*>(x + column * k + g * 16 + half * 8)
                             : Bf16x8{};
        acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(input, weights, acc);
    }
    auto* destination = out;
    int stride        = n;
    int output_row    = row;
    if constexpr (KvOnly) {
        stride = 256;
        if (row >= 256) destination = value;
        output_row = row % 256;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = column_base + half * 8 + i;
        if (t < columns) destination[t * stride + output_row] = hip_bfloat16(acc[i] / divisor);
    }
}

// E2M1 magnitude times an E4M3FN group scale is exactly representable in BF16.
// Store the two BF16 byte planes separately for v_perm, not expanded weights.
struct DecodeTable {
    uint4 levels[128];
};

consteval DecodeTable make_table() {
    DecodeTable table{};
    constexpr float magnitude[]{0, .5F, 1, 1.5F, 2, 3, 4, 6};
    for (unsigned s = 0; s < 127; ++s) {
        const unsigned e = s / 8, m = s % 8;
        const float scale = e ? (8 + m) * (1U << e) * 0x1p-10F : m * 0x1p-9F;
        unsigned bytes[4]{};
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned bits  = std::bit_cast<unsigned>(scale * magnitude[i]) >> 16;
            const unsigned shift = 8 * (i % 4);
            bytes[i / 4] |= (bits & 255U) << shift;
            bytes[2 + i / 4] |= (bits >> 8) << shift;
        }
        table.levels[s] = {bytes[0], bytes[1], bytes[2], bytes[3]};
    }
    table.levels[127] = {0xc0c0c0c0U, 0xc0c0c0c0U, 0x7f7f7f7fU, 0x7f7f7f7fU};
    return table;
}

__device__ const DecodeTable kDecodeTable = make_table();

template <bool EvenOdd>
__device__ __forceinline__ Bf16x8 decode_e2m1(unsigned packed, unsigned scale, const uint4* lut) {
    const uint4 table = lut[scale & 127U];
    const unsigned a = packed & 0x07070707U, b = (packed >> 4) & 0x07070707U;
    const unsigned sign = (scale & 128U) ? 0x80808080U : 0U;
    const unsigned al   = __builtin_amdgcn_perm(table.y, table.x, a);
    const unsigned bl   = __builtin_amdgcn_perm(table.y, table.x, b);
    const unsigned ah =
        __builtin_amdgcn_perm(table.w, table.z, a) ^ ((packed << 4) & 0x80808080U) ^ sign;
    const unsigned bh = __builtin_amdgcn_perm(table.w, table.z, b) ^ (packed & 0x80808080U) ^ sign;
    using U32x4       = unsigned __attribute__((ext_vector_type(4)));
    if constexpr (EvenOdd) {
        return __builtin_bit_cast(Bf16x8, (U32x4{__builtin_amdgcn_perm(ah, al, 0x05010400U),
                                                 __builtin_amdgcn_perm(ah, al, 0x07030602U),
                                                 __builtin_amdgcn_perm(bh, bl, 0x05010400U),
                                                 __builtin_amdgcn_perm(bh, bl, 0x07030602U)}));
    }
    const unsigned hi0 = __builtin_amdgcn_perm(bh, ah, 0x05010400U);
    const unsigned lo0 = __builtin_amdgcn_perm(bl, al, 0x05010400U);
    const unsigned hi1 = __builtin_amdgcn_perm(bh, ah, 0x07030602U);
    const unsigned lo1 = __builtin_amdgcn_perm(bl, al, 0x07030602U);
    return __builtin_bit_cast(Bf16x8, (U32x4{__builtin_amdgcn_perm(hi0, lo0, 0x05010400U),
                                             __builtin_amdgcn_perm(hi0, lo0, 0x07030602U),
                                             __builtin_amdgcn_perm(hi1, lo1, 0x05010400U),
                                             __builtin_amdgcn_perm(hi1, lo1, 0x07030602U)}));
}

// Materialize the coalesced BF16 A-fragment layout for gate/up B12xW8.
// Within each half-fragment use the same even/odd order as the E2M1 decoder.
__global__ __launch_bounds__(256) void pack_gate_up_activation(const uint4* x, uint4* out) {
    constexpr int K = 2048, Tiles = 6;
    const int tid  = static_cast<int>(threadIdx.x);
    const int tile = static_cast<int>(blockIdx.x), chunk = static_cast<int>(blockIdx.y);
    const int col = tid / 16, segment = chunk * 16 + tid % 16;
    const auto a                                  = x[(tile * 16 + col) * (K / 8) + segment];
    const int lane                                = col + 16 * (segment % 2);
    out[(segment / 2 * Tiles + tile) * 32 + lane] = {
        __builtin_amdgcn_perm(a.y, a.x, 0x05040100U), __builtin_amdgcn_perm(a.w, a.z, 0x05040100U),
        __builtin_amdgcn_perm(a.y, a.x, 0x07060302U), __builtin_amdgcn_perm(a.w, a.z, 0x07060302U)};
}

// Gate/up stream: each wave keeps all of its column tiles live. A row's
// packed K64 strip and its four scales are loaded once and decoded once.
template <int Tiles, int Rows, bool Full>
__global__ __launch_bounds__(32 * Rows) void dflash_gate_up_kernel(
    const short* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, hip_bfloat16* __restrict__ out, int columns,
    float reciprocal) {
    constexpr int K = 2048, N = 12288;
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32;
    const int tile_row     = tid / 32;
    const int row          = static_cast<int>(blockIdx.x) * (16 * Rows) + tile_row * 16 + lane % 16;
    const int half         = lane / 16;
    const auto* row_codes  = reinterpret_cast<const uint4*>(codes + row * (K / 2)) + half;
    const auto* row_scales = reinterpret_cast<const unsigned*>(
        scales + (row / 128) * (K / 64) * 512 + (row % 32) * 16 + ((row / 32) % 4) * 4);
    __shared__ uint4 lut[128];
    for (int i = tid; i < 128; i += 32 * Rows) lut[i] = kDecodeTable.levels[i];
    __syncthreads();
    F32x8 acc[Tiles]{};
#pragma unroll 2
    for (int block = 0; block < K / 64; ++block) {
        const uint4 raw        = row_codes[block * 2];
        const unsigned s       = row_scales[block * 128];
        const unsigned cross02 = __shfl_xor(half ? raw.x : raw.y, 16, 32);
        const unsigned cross13 = __shfl_xor(half ? raw.z : raw.w, 16, 32);
        const unsigned packed[4]{half ? cross02 : raw.x, half ? cross13 : raw.z,
                                 half ? raw.y : cross02, half ? raw.w : cross13};
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            const auto w = decode_e2m1<Full>(packed[group], s >> (8 * group), lut);
#pragma unroll
            for (int t = 0; t < Tiles; ++t) {
                const int column = t * 16 + lane % 16;
                Bf16x8 a;
                if constexpr (Full) {
                    a = reinterpret_cast<const Bf16x8*>(
                        x)[((block * 4 + group) * Tiles + t) * 32 + lane];
                } else {
                    a = (t < Tiles - 1 || column < columns)
                            ? *reinterpret_cast<const Bf16x8*>(x + column * K + block * 64 +
                                                               group * 16 + half * 8)
                            : Bf16x8{};
                }
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, w, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int column = t * 16 + half * 8 + i;
            if (Full || t < Tiles - 1 || column < columns)
                out[column * N + row] = hip_bfloat16(acc[t][i] * reciprocal);
        }
    }
}

// Compact proposal widths. Sixteen weight rows per workgroup, one K share per wave. A lane reads
// 32 consecutive K of its row (16 code bytes) and of its tokens per 64-K step, with the next group
// of steps in flight while the current one multiplies; the fragment order only permutes the terms
// of the FP32 K sum.
template <bool KvOnly, int Tiles, int Shares>
__global__ __launch_bounds__(32 * Shares) void dflash_streamed_kernel(
    const short* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, hip_bfloat16* __restrict__ out,
    hip_bfloat16* __restrict__ value, int n, int k, int columns, float divisor) {
    constexpr int Ahead = Tiles == 1 ? 4 : Tiles == 2 ? 2 : 1;
    __shared__ uint4 lut[128];
    __shared__ F32x8 partial[Shares - 1][Tiles][32];
    const int tid = static_cast<int>(threadIdx.x), wave = tid / 32, lane = tid % 32;
    const int axis = lane % 16, half = lane / 16;
    const int row         = static_cast<int>(blockIdx.y) * 16 + axis;
    const int weight_row  = row + (KvOnly ? 2048 : 0);
    const int column_base = static_cast<int>(blockIdx.x) * (Tiles * 16);
    const int steps = k / 64 / Shares, first = wave * steps;
    const auto* row_codes = reinterpret_cast<const uint4*>(codes + weight_row * (k / 2)) + half;
    const auto* row_scales =
        reinterpret_cast<const unsigned*>(scales + (weight_row / 128) * (k / 64) * 512 +
                                          (weight_row % 32) * 16 + ((weight_row % 128) / 32) * 4);

    struct Step {
        uint4 code;
        unsigned scale;
        uint4 input[Tiles][4];
    };

    const auto load = [&](int step) {
        Step v;
        const int block = first + step;
        v.code          = row_codes[block * 2];
        v.scale         = row_scales[block * 128] >> (16 * half);
#pragma unroll
        for (int t = 0; t < Tiles; ++t) {
            const int column = column_base + t * 16 + axis;
            const auto* a = reinterpret_cast<const uint4*>(x + column * k + block * 64 + half * 32);
#pragma unroll
            for (int i = 0; i < 4; ++i) v.input[t][i] = column < columns ? a[i] : uint4{};
        }
        return v;
    };
    Step now[Ahead];
#pragma unroll
    for (int a = 0; a < Ahead; ++a) now[a] = load(a);
    for (int i = tid; i < 128; i += 32 * Shares) lut[i] = kDecodeTable.levels[i];
    __syncthreads();
    F32x8 acc[Tiles]{};
    const auto consume = [&] {
#pragma unroll
        for (int a = 0; a < Ahead; ++a) {
            const unsigned packed[4]{now[a].code.x, now[a].code.y, now[a].code.z, now[a].code.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const auto w = decode_e2m1<false>(packed[i], now[a].scale >> (8 * (i / 2)), lut);
#pragma unroll
                for (int t = 0; t < Tiles; ++t)
                    acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        __builtin_bit_cast(Bf16x8, now[a].input[t][i]), w, acc[t]);
            }
        }
    };
    for (int step = Ahead; step < steps; step += Ahead) {
        Step next[Ahead];
#pragma unroll
        for (int a = 0; a < Ahead; ++a) next[a] = load(step + a);
        consume();
#pragma unroll
        for (int a = 0; a < Ahead; ++a) now[a] = next[a];
    }
    consume();
    if (wave > 0) {
#pragma unroll
        for (int t = 0; t < Tiles; ++t) partial[wave - 1][t][lane] = acc[t];
    }
    __syncthreads();
    if (wave != 0) return;
    auto* destination = out;
    int stride        = n;
    int output_row    = row;
    if constexpr (KvOnly) {
        stride = 256;
        if (row >= 256) destination = value;
        output_row = row % 256;
    }
#pragma unroll
    for (int t = 0; t < Tiles; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int column = column_base + t * 16 + half * 8 + i;
            if (column < columns) {
                float sum = acc[t][i];
#pragma unroll
                for (int q = 0; q < Shares - 1; ++q) sum += partial[q][t][lane][i];
                destination[column * stride + output_row] = hip_bfloat16(sum / divisor);
            }
        }
    }
}

bool registered(int n, int k) {
    return (n == 2048 && (k == 10240 || k == 6144 || k == 2048)) ||
           (k == 2048 && (n == 2560 || n == 12288 || n == 512 || n == 256));
}

void require_weight(const Weight& w) {
    if (!registered(w.n, w.k)) throw std::invalid_argument("DFlash linear: unsupported matrix");
    const auto elements = static_cast<std::size_t>(w.n) * w.k;
    if (w.qtype != QType::NVFP4 || w.layout != QuantLayout::BlockScaleK16M128x4 ||
        w.scale_dtype != DType::FP8_E4M3FN || w.group_size != 16 || w.group != 16 || w.ndim != 2 ||
        w.shape[0] != w.n || w.shape[1] != w.k || w.padded_shape[0] != w.n ||
        w.padded_shape[1] != w.k || w.qhigh != nullptr || w.payload == nullptr ||
        reinterpret_cast<std::uintptr_t>(w.payload) % 16 != 0 || w.qdata != w.payload ||
        w.qdata_bytes != elements / 2 ||
        w.scales != static_cast<const std::byte*>(w.payload) + elements / 2 ||
        w.scale_bytes != elements / 16 || w.payload_bytes < elements * 9 / 16 + sizeof(float) ||
        !std::isfinite(w.weight_scale_divisor) || w.weight_scale_divisor <= 0.0F) {
        throw std::invalid_argument("DFlash linear: invalid NVFP4 planes or divisor");
    }
}

void require_matrix(const Tensor& t, int n, int columns) {
    if (t.dtype != DType::BF16 || t.ne[0] != n || t.ne[1] != columns || t.ne[2] != 1 ||
        t.ne[3] != 1 || !t.is_contiguous() || t.data == nullptr ||
        reinterpret_cast<std::uintptr_t>(t.data) % 16 != 0) {
        throw std::invalid_argument("DFlash linear: invalid BF16 matrix");
    }
}

bool overlaps(const Tensor& t, const void* data, std::size_t bytes) {
    const auto a = reinterpret_cast<std::uintptr_t>(t.data);
    const auto b = reinterpret_cast<std::uintptr_t>(data);
    return a <= b ? b - a < t.bytes() : a - b < bytes;
}

template <bool KvOnly>
void project(const Tensor& x, const Weight& w, Tensor& out, Tensor* v, WorkspaceArena* workspace,
             hipStream_t stream, int width) {
    require_weight(w);
    const int columns = x.ne[1];
    if (columns <= 0 || width < 1 || width > 2048 || columns % width != 0 || columns / width > 12 ||
        (columns != width && width > 8)) {
        throw std::invalid_argument("DFlash linear: invalid packed extent");
    }
    require_matrix(x, w.k, columns);
    require_matrix(out, KvOnly ? 256 : w.n, columns);
    if (overlaps(out, x.data, x.bytes()) || overlaps(out, w.payload, w.payload_bytes)) {
        throw std::invalid_argument("DFlash linear: output overlaps inputs");
    }
    if constexpr (KvOnly) {
        require_matrix(*v, 256, columns);
        if (overlaps(*v, x.data, x.bytes()) || overlaps(*v, w.payload, w.payload_bytes) ||
            overlaps(*v, out.data, out.bytes())) {
            throw std::invalid_argument("DFlash linear: value output overlaps operands");
        }
    }
    if constexpr (!KvOnly) {
        const float reciprocal = 1.0F / w.weight_scale_divisor;
        if (w.n == 12288 && columns > 16 && columns <= 96 && std::isfinite(reciprocal)) {
            auto scratch           = workspace->scope();
            const auto* activation = static_cast<const short*>(x.data);
            if (columns == 96) {
                const auto packed =
                    workspace->alloc_bytes(dflash_linear_workspace_capacity_bytes(w.n, columns));
                pack_gate_up_activation<<<dim3(6, 16), 256, 0, stream>>>(
                    static_cast<const uint4*>(x.data), static_cast<uint4*>(packed.data));
                HIP_CHECK(hipGetLastError());
                activation = static_cast<const short*>(packed.data);
            }
            const auto launch = [&]<int Tiles, bool Full = false>() {
                constexpr int rows = Full ? 2 : 4;
                dflash_gate_up_kernel<Tiles, rows, Full>
                    <<<12288 / (16 * rows), 32 * rows, 0, stream>>>(
                        activation, static_cast<const std::uint8_t*>(w.qdata),
                        static_cast<const std::uint8_t*>(w.scales),
                        static_cast<hip_bfloat16*>(out.data), columns, reciprocal);
            };
            switch ((columns + 15) / 16) {
            case 2:
                launch.template operator()<2>();
                break;
            case 3:
                launch.template operator()<3>();
                break;
            case 4:
                launch.template operator()<4>();
                break;
            case 5:
                launch.template operator()<5>();
                break;
            case 6:
                if (columns == 96)
                    launch.template operator()<6, true>();
                else
                    launch.template operator()<6>();
                break;
            }
            HIP_CHECK(hipGetLastError());
            return;
        }
    }
    const int n = KvOnly ? 512 : w.n;
    if (columns <= 96) {
        const auto launch = [&]<int Tiles, int Shares>() {
            dflash_streamed_kernel<KvOnly, Tiles, Shares>
                <<<dim3((columns + Tiles * 16 - 1) / (Tiles * 16), n / 16), 32 * Shares, 0,
                   stream>>>(static_cast<const short*>(x.data),
                             static_cast<const std::uint8_t*>(w.qdata),
                             static_cast<const std::uint8_t*>(w.scales),
                             static_cast<hip_bfloat16*>(out.data),
                             KvOnly ? static_cast<hip_bfloat16*>(v->data) : nullptr, n, w.k,
                             columns, w.weight_scale_divisor);
        };
        const auto tiles = [&]<int Shares>() {
            if (columns <= 16)
                launch.template operator()<1, Shares>();
            else if (columns <= 32)
                launch.template operator()<2, Shares>();
            else if (columns <= 48 || columns > 64)
                launch.template operator()<3, Shares>();
            else
                launch.template operator()<4, Shares>();
        };
        // K must split into whole groups of steps: 2048 -> 4 x 8 or 8 x 4, 6144 -> 8 x 12,
        // 10240 -> 8 x 20.
        if (n == 12288)
            tiles.template operator()<4>();
        else
            tiles.template operator()<8>();
        HIP_CHECK(hipGetLastError());
        return;
    }
    const dim3 grid(n / kTileN, (columns + kTileT - 1) / kTileT);
    dflash_linear_kernel<KvOnly><<<grid, 32 * kWaves, 0, stream>>>(
        static_cast<const short*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
        static_cast<const std::uint8_t*>(w.scales), static_cast<hip_bfloat16*>(out.data),
        KvOnly ? static_cast<hip_bfloat16*>(v->data) : nullptr, n, w.k, columns,
        w.weight_scale_divisor);
    HIP_CHECK(hipGetLastError());
}

} // namespace

std::size_t dflash_linear_workspace_capacity_bytes(int n, int max_columns) {
    return n == 12288 && max_columns >= 96 ? 96 * 2048 * sizeof(short) : 0;
}

void linear_packed_sequences(const Tensor& x, const Weight& w, Tensor& out,
                             WorkspaceArena& workspace, hipStream_t stream,
                             std::int32_t sequence_width) {
    project<false>(x, w, out, nullptr, &workspace, stream, sequence_width);
}

void linear_kv_projection(const Tensor& x, const Weight& w, Tensor& key, Tensor& value,
                          hipStream_t stream, std::int32_t sequence_width) {
    if (w.n != 2560 || w.k != 2048) {
        throw std::invalid_argument("DFlash KV projection: expected original [2560,2048] QKV");
    }
    project<true>(x, w, key, &value, nullptr, stream, sequence_width);
}

} // namespace ninfer::ops
