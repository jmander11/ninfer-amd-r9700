// FITQ 2.0 dense projections, included by a16_projection.hip in its anonymous namespace. A matrix
// is a table of blocks of 128 output rows, so parents that hold several matrices of a checkpoint
// (Q|K|gate|V, QKV|Z) are one launch. Input rotation and 8-bit activations as in the routed experts
// (moe_fitq.h).

using FitqWords   = const unsigned __attribute__((address_space(1)))*;
using U32x2       = unsigned __attribute__((ext_vector_type(2)));
using I32Fragment = int __attribute__((ext_vector_type(8)));

using r9700::linear::FitqBlock;
using r9700::linear::FitqDense;

struct FitqProjection {
    Projection p;
    FitqDense m;
    std::int8_t* codes;          // [T][K] rotated inputs
    const std::uint8_t* weights; // fitq_expand's codes
    float2* scales;              // [T][K / 128] scale, scale * sum of the block's codes
};

constexpr float kFitqHadamard = 0.08838834764831845F;

__global__ __launch_bounds__(128) void fitq_rotate_input(FitqProjection f) {
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32, block = blockIdx.x,
              i             = 128 * block + tid;
    const std::size_t token = blockIdx.y;
    const int columns       = f.p.columns;
    float v                 = widen_bf16(f.p.x[token * columns + i]);
    if (((f.m.sign_in[i / 32] >> (i % 32)) & 1U) != 0U) v = -v;
#pragma unroll
    for (int h = 1; h < 32; h *= 2) {
        const float o = __shfl_xor(v, h, 32);
        v             = (lane & h) != 0 ? o - v : v + o;
    }
    __shared__ float buf[128], wave_max[4];
    __shared__ int wave_sum[4];
#pragma unroll
    for (int h = 32; h < 128; h *= 2) {
        buf[tid] = v;
        __syncthreads();
        const float o = buf[tid ^ h];
        v             = (tid & h) != 0 ? o - v : v + o;
        __syncthreads();
    }
    v *= kFitqHadamard;
    float m = fabsf(v);
#pragma unroll
    for (int d = 16; d > 0; d /= 2) m = fmaxf(m, __shfl_xor(m, d, 32));
    if (lane == 0) wave_max[wave] = m;
    __syncthreads();
    const float amax =
        fmaxf(fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3])), 1e-8F);
    const int q = static_cast<int>(fminf(fmaxf(rintf(v * (127.0F / amax)), -127.0F), 127.0F));
    f.codes[token * columns + i] = static_cast<std::int8_t>(q);
    int sum                      = q;
#pragma unroll
    for (int d = 16; d > 0; d /= 2) sum += __shfl_xor(sum, d, 32);
    if (lane == 0) wave_sum[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        const float scale = amax / 127.0F;
        f.scales[token * (columns / 128) + block] =
            make_float2(scale, scale * static_cast<float>(wave_sum[0] + wave_sum[1] + wave_sum[2] +
                                                          wave_sum[3]));
    }
}

__device__ __forceinline__ unsigned dense_k0(int phase) {
    return phase == 0   ? 0xA4B0A0D3U
           : phase == 1 ? 0x56A38BFBU
           : phase == 2 ? 0x67BC822DU
                        : 0xED744423U;
}

__device__ __forceinline__ unsigned dense_k1(int phase) {
    return phase == 0   ? 0xCA260199U
           : phase == 1 ? 0xE0A3BAE7U
           : phase == 2 ? 0x30541CA5U
                        : 0x6764AA37U;
}

// One wave: 16 rows of one row tile against Panels x 16 activation rows, all K. Lane 16 * kh + n
// decodes row n, k = 8 kh .. 8 kh + 7 of each tile (trellis steps 4 n + 2 kh and the next) once,
// and supplies the same k of activation row n of every panel. Leaves sum_b scale[b] * acc - centre
// * sum_b scale[b] * sum_a[b] for rows 8 kh .. 8 kh + 7 of activation row n of each panel. L: state
// bits, KS: coarse bits a step, Q3: second codeword, F: fine bits, q = SC * c + DELTA * f. Expand:
// instead of multiplying, writes the tile's 8-bit codes (16 rows x 16 columns, 256 bytes a tile) to
// `codes`.
template <int L, int KS, int Second, int F, int SC, int DELTA, int W, int C256, int Cols,
          int Panels, bool Expand = false>
__device__ __forceinline__ void dense_rows(FitqWords tile, const std::int8_t* const* rows,
                                           const float2* const* scale, int lane, int stride,
                                           F32Fragment* out, std::uint8_t* codes = nullptr) {
    constexpr int coarse = 64 * KS / 32;
    constexpr int bits   = 64 * KS;
    static_assert(bits % 32 == 0 && coarse + (F == 4   ? 32
                                              : F == 3 ? 24
                                              : F == 2 ? 16
                                              : F == 1 ? 8
                                                       : 0) ==
                                        W);
    const int row = lane % 16;
    const int kh  = lane / 16;
    const int t0  = 4 * row + 2 * kh;
    int wi[2];
    int wn[2];
    unsigned lo[2];
    unsigned hi[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int start = ((t0 + s + 1) * KS - L + bits) % bits;
        wi[s]           = start >> 5;
        wn[s]           = (wi[s] + 1) % coarse;
        lo[s]           = static_cast<unsigned>(start & 31);
        hi[s]           = static_cast<unsigned>(32 - (start & 31));
    }
    const unsigned ka[2] = {dense_k0(t0 & 3), dense_k0((t0 + 1) & 3)};
    const unsigned kb[2] = {dense_k1(t0 & 3), dense_k1((t0 + 1) & 3)};
    const int group      = t0 >> 3;
    const int pair       = (t0 & 7) >> 1;
    const std::int8_t* a[Panels];
    F32Fragment f[Panels]{};
    float cs[Panels]{};
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) a[panel] = rows[panel] + 8 * kh;

    // The words this lane needs from a tile: coarse words of both steps, then the fine words.
    struct Words {
        unsigned c[4];
        unsigned f[3];
    };

    const auto load = [&](FitqWords t) {
        Words w{};
        if constexpr (KS == 8 && L == 32) {
            // With 8 coarse bits a step and a 32-bit state, both steps read the same two words.
            w.c[0] = t[(row + 15) % 16];
            w.c[1] = t[row];
        } else {
            w.c[0] = t[wi[0]];
            w.c[1] = t[wn[0]];
            w.c[2] = t[wi[1]];
            w.c[3] = t[wn[1]];
        }
        if constexpr (F == 1) {
            w.f[0] = t[coarse + (t0 >> 3)];
        } else if constexpr (F == 2) {
            w.f[0] = t[coarse + (t0 >> 2)];
        } else if constexpr (F == 4) {
            w.f[0] = t[coarse + (t0 >> 1)];
        } else if constexpr (F == 3) {
            w.f[0] = t[coarse + 3 * group];
            w.f[1] = t[coarse + 3 * group + 1];
            w.f[2] = t[coarse + 3 * group + 2];
        }
        return w;
    };
    // All reads of a block of 8 tiles are issued before any of it is decoded: the loop is bound
    // by the latency of those reads, not by arithmetic. Two blocks at once are slower again.
    for (int b = 0; b < Cols / 128; ++b) {
        Words words[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) words[i] = load(tile + i * stride);
        tile += 8 * stride;
        {
            I32Fragment acc[Panels]{};
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const Words w = words[kt];
                unsigned fine[2]{};
                if constexpr (F == 1) {
                    fine[0] = (w.f[0] >> static_cast<unsigned>(t0 & 7)) & 0x01010101U;
                    fine[1] = (w.f[0] >> static_cast<unsigned>((t0 + 1) & 7)) & 0x01010101U;
                } else if constexpr (F == 2) {
                    fine[0] = (w.f[0] >> static_cast<unsigned>(2 * (t0 & 3))) & 0x03030303U;
                    fine[1] = (w.f[0] >> static_cast<unsigned>(2 * (t0 & 3) + 2)) & 0x03030303U;
                } else if constexpr (F == 4) {
                    fine[0] = w.f[0] & 0x0F0F0F0FU;
                    fine[1] = (w.f[0] >> 4U) & 0x0F0F0F0FU;
                } else if constexpr (F == 3) {
                    // Eight steps share three words: six 3-bit planes, the last two steps from the
                    // top bits.
                    if (pair == 3) {
                        fine[0] = ((w.f[0] >> 6U) & 0x03030303U) | ((w.f[1] >> 4U) & 0x04040404U);
                        fine[1] = ((w.f[1] >> 7U) & 0x01010101U) | ((w.f[2] >> 5U) & 0x06060606U);
                    } else {
                        const unsigned plane = pair == 0 ? w.f[0] : pair == 1 ? w.f[1] : w.f[2];
                        fine[0]              = plane & 0x07070707U;
                        fine[1]              = (plane >> 3U) & 0x07070707U;
                    }
                }
                U32x2 q;
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    unsigned state;
                    if constexpr (KS == 8 && L == 32) {
                        const int j = 2 * kh + s;
                        state       = j == 3 ? w.c[1]
                                             : (w.c[0] << static_cast<unsigned>(8 * j + 8)) |
                                                   (w.c[1] >> static_cast<unsigned>(24 - 8 * j));
                    } else {
                        const unsigned next_bits = lo[s] != 0U ? w.c[2 * s + 1] >> hi[s] : 0U;
                        state =
                            ((w.c[2 * s] << lo[s]) | next_bits) >> static_cast<unsigned>(32 - L);
                    }
                    const unsigned x0 = state * ka[s];
                    unsigned c        = x0 - 15U * ((x0 >> 4U) & 0x0F0F0F0FU);
                    if constexpr (Second == 1) c += (state * kb[s]) & 0x0F0F0F0FU;
                    if constexpr (Second == 2) {
                        const unsigned y = state * kb[s];
                        c += y - 15U * ((y >> 4U) & 0x0F0F0F0FU);
                    }
                    q[s] = static_cast<unsigned>(SC) * c + static_cast<unsigned>(DELTA) * fine[s];
                }
                if constexpr (Expand) {
                    *reinterpret_cast<U32x2*>(codes + 256 * (8 * b + kt) + 16 * row + 8 * kh) = q;
                    continue;
                }
#pragma unroll
                for (int panel = 0; panel < Panels; ++panel) {
                    const auto in = *reinterpret_cast<const U32x2*>(a[panel]);
                    acc[panel]    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        false, q, true, in, acc[panel], false);
                    a[panel] += 16;
                }
            }
            if constexpr (Expand) continue;
#pragma unroll
            for (int panel = 0; panel < Panels; ++panel) {
                const float2 sc = scale[panel][b];
                f[panel] += sc.x * __builtin_convertvector(acc[panel], F32Fragment);
                cs[panel] += sc.y;
            }
        }
    }
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel)
        out[panel] = f[panel] - (static_cast<float>(C256) / 256.0F) * cs[panel];
}

// Decodes a matrix once for wide batches: [block][row tile][column tile][16 rows][16 columns] 8-bit
// codes.
template <int Words, int Columns>
__global__ __launch_bounds__(256) void fitq_expand(FitqDense m, std::uint8_t* codes) {
    constexpr int cols = 256;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const FitqBlock b    = m.blocks[blockIdx.y];
    const std::size_t kt = static_cast<std::size_t>(blockIdx.x) * (cols / 16);
    const auto words     = reinterpret_cast<FitqWords>(reinterpret_cast<std::uint64_t>(b.words)) +
                           wave * Words + kt * b.stride;
    codes += 256 * ((static_cast<std::size_t>(blockIdx.y) * 8 + wave) * (Columns / 16) + kt);
    const std::int8_t* a[1]{};
    const float2* sc[1]{};
    F32Fragment sums[1];
    const int stride = b.stride;
    if constexpr (Words == 36)
        dense_rows<32, 10, 1, 2, 1, 4, 36, 7296, cols, 1, true>(words, a, sc, lane, stride, sums,
                                                                codes);
    else if constexpr (Words == 40)
        dense_rows<32, 8, 1, 3, 4, 7, 40, 29312, cols, 1, true>(words, a, sc, lane, stride, sums,
                                                                codes);
    else if constexpr (Words == 44)
        dense_rows<24, 6, 1, 4, 3, 4, 44, 24960, cols, 1, true>(words, a, sc, lane, stride, sums,
                                                                codes);
    else
        dense_rows<32, 8, 2, 4, 3, 4, 48, 30720, cols, 1, true>(words, a, sc, lane, stride, sums,
                                                                codes);
}

// The first four of the seven butterflies of the output rotation: rows within a tile.
__device__ __forceinline__ F32Fragment rotate_rows16(F32Fragment v, int kh) {
    v = __builtin_shufflevector(v, v, 0, 0, 2, 2, 4, 4, 6, 6) +
        __builtin_shufflevector(v, v, 1, 1, 3, 3, 5, 5, 7, 7) *
            F32Fragment{1, -1, 1, -1, 1, -1, 1, -1};
    v = __builtin_shufflevector(v, v, 0, 1, 0, 1, 4, 5, 4, 5) +
        __builtin_shufflevector(v, v, 2, 3, 2, 3, 6, 7, 6, 7) *
            F32Fragment{1, 1, -1, -1, 1, 1, -1, -1};
    v = __builtin_shufflevector(v, v, 0, 1, 2, 3, 0, 1, 2, 3) +
        __builtin_shufflevector(v, v, 4, 5, 6, 7, 4, 5, 6, 7) *
            F32Fragment{1, 1, 1, 1, -1, -1, -1, -1};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const float o = __shfl_xor(v[e], 16, 32);
        v[e]          = kh != 0 ? o - v[e] : v[e] + o;
    }
    return v;
}

__device__ __forceinline__ PackedBf16 pack_bf16(F32Fragment y) {
    PackedBf16 o;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const auto word = [](float x) {
            const unsigned u = __builtin_bit_cast(unsigned, x);
            return (u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U;
        };
        o[e] = word(y[2 * e]) | word(y[2 * e + 1]) << 16U;
    }
    return o;
}

// Wide batches from fitq_expand's codes. A workgroup is one block of 128 rows; a wave multiplies
// Tiles row tiles by Panels x 16 tokens, so each read of the activations serves Tiles products and
// each read of the codes Panels.
template <int Words, int Columns, int Panels, int Tiles, bool Split>
__global__ __launch_bounds__(256 / Tiles) void fitq_project_wide(FitqProjection f) {
    constexpr int centre = Words == 36 ? 7296 : Words == 40 ? 29312 : Words == 44 ? 24960 : 30720;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, n = lane % 16, kh = lane / 16,
              tokens  = f.p.tokens;
    const int t0      = static_cast<int>(blockIdx.x) * 16 * Panels;
    const FitqBlock b = f.m.blocks[blockIdx.y];
    const std::int8_t* a[Panels];
    const float2* sc[Panels];
#pragma unroll
    for (int i = 0; i < Panels; ++i) {
        const int t = min(t0 + 16 * i + n, tokens - 1);
        a[i]        = f.codes + static_cast<std::size_t>(t) * Columns + 8 * kh;
        sc[i]       = f.scales + static_cast<std::size_t>(t) * (Columns / 128);
    }
    const std::uint8_t* tile =
        f.weights +
        256 * (static_cast<std::size_t>(blockIdx.y) * 8 + wave * Tiles) * (Columns / 16) + 16 * n +
        8 * kh;
    F32Fragment sum[Tiles][Panels]{};
    float cs[Panels]{};
    for (int c = 0; c < Columns / 128; ++c) {
        I32Fragment acc[Tiles][Panels]{};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            U32x2 q[Tiles], in[Panels];
#pragma unroll
            for (int r = 0; r < Tiles; ++r)
                q[r] = *reinterpret_cast<const U32x2*>(
                    tile + static_cast<std::size_t>(r) * (16 * Columns) + 256 * kt);
#pragma unroll
            for (int i = 0; i < Panels; ++i)
                in[i] = *reinterpret_cast<const U32x2*>(a[i] + 16 * kt);
#pragma unroll
            for (int r = 0; r < Tiles; ++r)
#pragma unroll
                for (int i = 0; i < Panels; ++i)
                    acc[r][i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        false, q[r], true, in[i], acc[r][i], false);
        }
        tile += 8 * 256;
#pragma unroll
        for (int i = 0; i < Panels; ++i) {
            a[i] += 128;
            const float2 s = sc[i][c];
            cs[i] += s.y;
#pragma unroll
            for (int r = 0; r < Tiles; ++r)
                sum[r][i] += s.x * __builtin_convertvector(acc[r][i], F32Fragment);
        }
    }
    const bool rotated = b.out_signs != nullptr;
    __shared__ F32Fragment part[Panels][8][32];
#pragma unroll
    for (int r = 0; r < Tiles; ++r) {
        const F32Fragment rs =
            *reinterpret_cast<const F32Fragment*>(b.row_scale + 16 * (Tiles * wave + r) + 8 * kh);
#pragma unroll
        for (int i = 0; i < Panels; ++i) {
            F32Fragment v = (sum[r][i] - (static_cast<float>(centre) / 256.0F) * cs[i]) * rs;
            part[i][Tiles * wave + r][lane] = rotated ? rotate_rows16(v, kh) : v;
        }
    }
    __syncthreads();
    const auto out = destination<Split>(f.p, b.row);
#pragma unroll
    for (int r = 0; r < Tiles; ++r) {
        const int row = Tiles * wave + r, first = 16 * row + 8 * kh;
        const unsigned sign = rotated ? b.out_signs[2 * row + kh] : 0U;
#pragma unroll
        for (int i = 0; i < Panels; ++i) {
            const int t = t0 + 16 * i + n;
            if (t >= tokens) continue;
            F32Fragment y{};
            if (rotated) {
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    y += (__popc(static_cast<unsigned>(row & k)) & 1) != 0 ? -part[i][k][lane]
                                                                           : part[i][k][lane];
#pragma unroll
                for (int e = 0; e < 8; ++e)
                    y[e] *= ((sign >> static_cast<unsigned>(e)) & 1U) != 0U ? -kFitqHadamard
                                                                            : kFitqHadamard;
            } else {
                y = part[i][row][lane];
            }
            *reinterpret_cast<PackedBf16*>(static_cast<hip_bfloat16*>(out.data) +
                                           static_cast<std::size_t>(t) * out.rows +
                                           (b.row + first - out.first_row)) = pack_bf16(y);
        }
    }
}

// A workgroup is one block of 128 rows (8 waves of 16) times Shares parts of K.
template <int Words, int Columns, int Panels, int Shares, bool Fp32, bool Split>
__global__ __launch_bounds__(256 * Shares) void fitq_project(FitqProjection f) {
    constexpr int cols = Columns / Shares;
    const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32 % 8, share = tid / 256,
              n = lane % 16, kh = lane / 16;
    const int t0      = static_cast<int>(blockIdx.x) * 16 * Panels;
    const FitqBlock b = f.m.blocks[blockIdx.y];
    const int tokens  = f.p.tokens;
    const int stride  = b.stride;
    const std::int8_t* a[Panels];
    const float2* sc[Panels];
#pragma unroll
    for (int i = 0; i < Panels; ++i) {
        const int t = min(t0 + 16 * i + n, tokens - 1);
        a[i]        = f.codes + static_cast<std::size_t>(t) * Columns + share * cols;
        sc[i] = f.scales + static_cast<std::size_t>(t) * (Columns / 128) + share * (cols / 128);
    }
    const auto words = reinterpret_cast<FitqWords>(reinterpret_cast<std::uint64_t>(b.words)) +
                       wave * Words + static_cast<std::size_t>(share * (cols / 16)) * stride;
    F32Fragment sums[Panels];
    if constexpr (Words == 36)
        dense_rows<32, 10, 1, 2, 1, 4, 36, 7296, cols, Panels>(words, a, sc, lane, stride, sums);
    else if constexpr (Words == 40)
        dense_rows<32, 8, 1, 3, 4, 7, 40, 29312, cols, Panels>(words, a, sc, lane, stride, sums);
    else if constexpr (Words == 44)
        dense_rows<24, 6, 1, 4, 3, 4, 44, 24960, cols, Panels>(words, a, sc, lane, stride, sums);
    else
        dense_rows<32, 8, 2, 4, 3, 4, 48, 30720, cols, Panels>(words, a, sc, lane, stride, sums);
    const int first      = 16 * wave + 8 * kh;
    const F32Fragment rs = *reinterpret_cast<const F32Fragment*>(b.row_scale + first);
    const bool rotated   = b.out_signs != nullptr;
    const unsigned sign  = rotated ? b.out_signs[2 * wave + kh] : 0U;
    __shared__ F32Fragment part[Shares][Panels][8][32];
#pragma unroll
    for (int i = 0; i < Panels; ++i) {
        F32Fragment v = sums[i] * rs;
        if (rotated) { v = rotate_rows16(v, kh); }
        part[share][i][wave][lane] = v;
    }
    __syncthreads();
    if (share != 0) return;
    const auto out = destination<Split>(f.p, b.row);
#pragma unroll
    for (int i = 0; i < Panels; ++i) {
        const int t = t0 + 16 * i + n;
        if (t >= tokens) continue;
        F32Fragment y{};
        if (rotated) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                F32Fragment o = part[0][i][k][lane];
#pragma unroll
                for (int s = 1; s < Shares; ++s) o += part[s][i][k][lane];
                y += (__popc(static_cast<unsigned>(wave & k)) & 1) != 0 ? -o : o;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e)
                y[e] *= ((sign >> static_cast<unsigned>(e)) & 1U) != 0U ? -kFitqHadamard
                                                                        : kFitqHadamard;
        } else {
#pragma unroll
            for (int s = 0; s < Shares; ++s) y += part[s][i][wave][lane];
        }
        const std::size_t at =
            static_cast<std::size_t>(t) * out.rows + (b.row + first - out.first_row);
        if constexpr (Fp32) {
            *reinterpret_cast<F32Fragment*>(static_cast<float*>(out.data) + at) = y;
        } else {
            *reinterpret_cast<PackedBf16*>(static_cast<hip_bfloat16*>(out.data) + at) =
                pack_bf16(y);
        }
    }
}

constexpr unsigned kFitqExpandFrom = 256; // tokens from which a matrix is expanded first

template <bool Fp32, bool Split>
void launch_fitq(const Projection& p, const r9700::linear::FitqDenseMatrix& m, hipStream_t stream) {
    const auto& r = *m.scratch;
    if (p.tokens > r.max_tokens)
        throw std::invalid_argument("FITQ projection: more tokens than reserved");
    const FitqProjection f{p, m.packed, r.codes, r.weights, r.scales};
    hipLaunchKernelGGL(fitq_rotate_input, dim3(p.columns / 128U, p.tokens), dim3(128), 0, stream,
                       f);
    HIP_CHECK(hipGetLastError());
    const int n = static_cast<int>(p.tokens + 15U) / 16;
    if (r.weights != nullptr && p.tokens >= kFitqExpandFrom && !Fp32) {
        const auto wide = [&]<int Words, int Columns>() {
            hipLaunchKernelGGL((fitq_expand<Words, Columns>), dim3(Columns / 256, p.rows / 128U),
                               dim3(256), 0, stream, f.m, r.weights);
            constexpr int Panels = 2, Tiles = 4; // 4x2 and 3x2 are 5-9% slower, 4x1 19-45%
            hipLaunchKernelGGL((fitq_project_wide<Words, Columns, Panels, Tiles, Split>),
                               dim3((p.tokens + 16U * Panels - 1U) / (16U * Panels), p.rows / 128U),
                               dim3(256 / Tiles), 0, stream, f);
        };
        const auto columns = [&]<int Words>() {
            if (p.columns == 4096U)
                wide.template operator()<Words, 4096>();
            else
                wide.template operator()<Words, 2048>();
        };
        switch (f.m.words) {
        case 36:
            columns.template operator()<36>();
            break;
        case 40:
            columns.template operator()<40>();
            break;
        case 44:
            columns.template operator()<44>();
            break;
        default:
            columns.template operator()<48>();
            break;
        }
        HIP_CHECK(hipGetLastError());
        return;
    }
    const bool narrow = p.columns == 4096U;
    const int panels  = n <= 2 ? n : (narrow ? (n <= 4 ? 2 : 3) : (n <= 5 ? n : 3));
    const int shares  = narrow ? 4 : (p.rows <= 12288U && n == 1 ? 2 : 1);
    const auto go     = [&]<int Words, int Columns, int Panels, int Shares>() {
        if constexpr (Panels * Shares <= 8) {
            hipLaunchKernelGGL((fitq_project<Words, Columns, Panels, Shares, Fp32, Split>),
                               dim3((p.tokens + 16U * Panels - 1U) / (16U * Panels), p.rows / 128U),
                               dim3(256 * Shares), 0, stream, f);
        }
    };
    const auto with_shares = [&]<int Words, int Columns, int Panels>() {
        int s = shares;
        while (s * Panels > 8 || (s > 1 && s * Panels > 6)) s /= 2;
        if (s >= 4)
            go.template operator()<Words, Columns, Panels, 4>();
        else if (s == 2)
            go.template operator()<Words, Columns, Panels, 2>();
        else
            go.template operator()<Words, Columns, Panels, 1>();
    };
    const auto with_panels = [&]<int Words, int Columns>() {
        if (panels == 1)
            with_shares.template operator()<Words, Columns, 1>();
        else if (panels == 2)
            with_shares.template operator()<Words, Columns, 2>();
        else if (panels == 3)
            with_shares.template operator()<Words, Columns, 3>();
        else if (panels == 4)
            with_shares.template operator()<Words, Columns, 4>();
        else
            with_shares.template operator()<Words, Columns, 5>();
    };
    const auto with_columns = [&]<int Words>() {
        if (p.columns == 4096U)
            with_panels.template operator()<Words, 4096>();
        else
            with_panels.template operator()<Words, 2048>();
    };
    switch (f.m.words) {
    case 36:
        with_columns.template operator()<36>();
        break;
    case 40:
        with_columns.template operator()<40>();
        break;
    case 44:
        with_columns.template operator()<44>();
        break;
    default:
        with_columns.template operator()<48>();
        break;
    }
    HIP_CHECK(hipGetLastError());
}
