// FITQ 2.0 routed experts (trellis codes fq2p5 .. fq5, rotated basis, block-128 8-bit activations).
// Included by moe_experts.hip inside its anonymous namespace.
//
// A record holds the gate_up streams of one expert, then its down streams, in the file's own order
// (tile (kt, rt) of W words at (kt * rows / 16 + rt) * W). Everything else is in the layer's side
// block:
//   [256] FitqExpert, 256 bytes of gate_up input signs, [256][1024] and [256][2048] FP32 row
//   scales, [256] x 128 and [256] x 256 bytes of output signs, [256] x 64 bytes of down input
//   signs.
// Sign bit i is bit i % 32 of little-endian word i / 32; 1 negates.
//
// With W = diag(s_out) Had W~ Had diag(s_in) (Had = blocks of H_128 / sqrt(128)) and W~[r,k] =
// (q[r,k] - centre) * unit * s_row[r], a product is: rotate the input, quantize each block of 128
// to int8 with its own scale, accumulate q * a in integers per block, then
//   z[r] = s_row[r] * unit * (sum_b scale[b] * acc[r,b] - centre * sum_b scale[b] * sum_a[b]),
// and rotate the output rows.

inline constexpr float kFitqHadamard = 0.08838834764831845F; // 1 / sqrt(128)

struct FitqExpert {
    std::uint8_t code_gate_up, code_down, down_in_blob, pad;
    float unit_gate_up, unit_down;
    std::uint32_t down_offset; // in the record, or from the start of the side buffer
    std::uint32_t reserved[4];
};

static_assert(sizeof(FitqExpert) == 32);

inline constexpr std::size_t kFitqSignIn     = kExperts * sizeof(FitqExpert);
inline constexpr std::size_t kFitqRowsGateUp = kFitqSignIn + kHidden / 8;
inline constexpr std::size_t kFitqRowsDown =
    kFitqRowsGateUp + std::size_t{kExperts} * 2 * kIntermediate * 4;
inline constexpr std::size_t kFitqOutSignGateUp =
    kFitqRowsDown + std::size_t{kExperts} * kHidden * 4;
inline constexpr std::size_t kFitqOutSignDown =
    kFitqOutSignGateUp + kExperts * (2 * kIntermediate / 8);
inline constexpr std::size_t kFitqInSignDown = kFitqOutSignDown + kExperts * (kHidden / 8);
inline constexpr std::size_t kFitqSideBytes  = kFitqInSignDown + kExperts * (kIntermediate / 8);
static_assert(kFitqSideBytes == 3268864);

struct Fitq {
    const std::uint8_t* side; // this layer's block
    const std::uint8_t* blob; // the side buffer, for down streams kept outside their record
    const std::uint64_t* table;
    const int* ids;
    const float* weights;
    const std::uint16_t* x;
    std::int8_t* ax;     // [T][2048] rotated, quantized inputs
    float2* sx;          // [T][16] scale, scale * sum of the block's codes
    void* gate_up;       // [routes][1024], FP32 or BF16 like the contributions
    std::int8_t* ag;     // [routes][512]
    float2* sg;          // [routes][4]
    void* contributions; // [routes][2048]
    int max_jobs;        // grid rows from here on are the shared expert's jobs of 16 tokens
    int tokens;
};

// Rows of a rotate launch a grid layer: a grid dimension holds at most 65,535.
inline constexpr int kFitqRotateRows = 32768;

using FitqWords   = const unsigned __attribute__((address_space(1)))*;
using I32Fragment = int __attribute__((ext_vector_type(8)));

// One 128-wide block of one row: sign, Hadamard, int8 with the block's scale.
// Mid: the row is SiLU(gate) * up of a route, else a token's input.
template <bool Mid, bool Fp32>
__global__ __launch_bounds__(128) void fitq_rotate(Fitq p) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid % kWave;
    const int wave  = tid / kWave;
    const int block = static_cast<int>(blockIdx.x);
    const auto item = static_cast<std::size_t>(blockIdx.z) * kFitqRotateRows + blockIdx.y;
    if (item >= static_cast<std::size_t>(p.tokens) * (Mid ? kTop : 1)) return;
    const int i = 128 * block + tid;
    float v;
    const std::uint8_t* signs;
    if constexpr (Mid) {
        const int first = static_cast<int>(item) * 2 * kIntermediate + i;
        v = gated_value(get<Fp32>(p.gate_up, first), get<Fp32>(p.gate_up, first + kIntermediate));
        signs = p.side + kFitqInSignDown + expert_id(p.ids[item]) * (kIntermediate / 8);
    } else {
        v     = widen(p.x[item * kHidden + i]);
        signs = p.side + kFitqSignIn;
    }
    const unsigned word = *reinterpret_cast<const unsigned*>(signs + 4 * (i / 32));
    if (((word >> (i % 32)) & 1U) != 0U) v = -v;
#pragma unroll
    for (int h = 1; h < kWave; h *= 2) {
        const float o = __shfl_xor(v, h, kWave);
        v             = (lane & h) != 0 ? o - v : v + o;
    }
    __shared__ float buf[128];
    __shared__ float wave_max[4];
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
    for (int d = 16; d > 0; d /= 2) m = fmaxf(m, __shfl_xor(m, d, kWave));
    if (lane == 0) wave_max[wave] = m;
    __syncthreads();
    const float amax =
        fmaxf(fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3])), 1e-8F);
    const int q = static_cast<int>(fminf(fmaxf(rintf(v * (127.0F / amax)), -127.0F), 127.0F));
    constexpr int width                   = Mid ? kIntermediate : kHidden;
    (Mid ? p.ag : p.ax)[item * width + i] = static_cast<std::int8_t>(q);
    int sum                               = q;
#pragma unroll
    for (int d = 16; d > 0; d /= 2) sum += __shfl_xor(sum, d, kWave);
    if (lane == 0) wave_sum[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        const float scale = amax / 127.0F;
        const int total   = wave_sum[0] + wave_sum[1] + wave_sum[2] + wave_sum[3];
        (Mid ? p.sg : p.sx)[item * (width / 128) + block] =
            make_float2(scale, scale * static_cast<float>(total));
    }
}

__device__ __forceinline__ unsigned fitq_k0(int phase) {
    return phase == 0   ? 0xA4B0A0D3U
           : phase == 1 ? 0x56A38BFBU
           : phase == 2 ? 0x67BC822DU
                        : 0xED744423U;
}

__device__ __forceinline__ unsigned fitq_k1(int phase) {
    return phase == 0   ? 0xCA260199U
           : phase == 1 ? 0xE0A3BAE7U
           : phase == 2 ? 0x30541CA5U
                        : 0x6764AA37U;
}

// One wave: 16 rows of one row tile against Panels x 16 activation rows, all K. Lane 16 * kh + n
// decodes row n, k = 8 kh .. 8 kh + 7 of each tile (trellis steps 4 n + 2 kh and the next) once,
// and supplies the same k of activation row n of every panel. Leaves sum_b scale[b] * acc - centre
// * sum_b scale[b] * sum_a[b] for rows 8 kh .. 8 kh + 7 of activation row n of each panel. L: state
// bits, KS: coarse bits a step, Q3: second codeword, F: fine bits, q = SC * c + DELTA * f.
template <int L, int KS, bool Q3, int F, int SC, int DELTA, int W, int C256, int Rows, int Cols,
          int Panels>
__device__ __forceinline__ void fitq_rows(FitqWords tile, const std::int8_t* const* rows,
                                          const float2* const* scale, int lane, F32Fragment* out) {
    constexpr int coarse = 64 * KS / 32;
    constexpr int bits   = 64 * KS;
    constexpr int stride = (Rows / 16) * W;
    static_assert(bits % 32 == 0 && coarse + (F == 3 ? 24 : F == 2 ? 16 : F == 1 ? 8 : 0) == W);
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
    const unsigned ka[2] = {fitq_k0(t0 & 3), fitq_k0((t0 + 1) & 3)};
    const unsigned kb[2] = {fitq_k1(t0 & 3), fitq_k1((t0 + 1) & 3)};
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
                    if constexpr (Q3) c += (state * kb[s]) & 0x0F0F0F0FU;
                    q[s] = static_cast<unsigned>(SC) * c + static_cast<unsigned>(DELTA) * fine[s];
                }
#pragma unroll
                for (int panel = 0; panel < Panels; ++panel) {
                    const auto in = *reinterpret_cast<const U32x2*>(a[panel]);
                    acc[panel]    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        false, q, true, in, acc[panel], false);
                    a[panel] += 16;
                }
            }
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

// Grouped jobs as in verify_experts and the prefill GEMM: up to 16 * Panels assignments of one
// expert. Requires kTiles<GateUp> == (rows / 128) * kWaves for the shared jobs. A workgroup is 128
// output rows (8 waves of 16), so the output rotation stays inside it. Larger workgroups, and
// several sets of waves sharing a job's columns, are slower.
template <bool GateUp, bool Fp32, int Panels>
__global__ __launch_bounds__(256) void fitq_experts(Fitq p, Group g, Compact shared) {
    constexpr int rows = GateUp ? 2 * kIntermediate : kHidden;
    constexpr int cols = GateUp ? kHidden : kIntermediate;
    const int j        = static_cast<int>(blockIdx.y);
    if (j >= p.max_jobs) {
        // The shared expert (FP8 rows) rides in the same launch: four waves cover a block's tiles.
        const int w = static_cast<int>(threadIdx.x) / kWave;
        if (w < kWaves)
            grouped_shared<GateUp>(shared, (j - p.max_jobs) * kTileTokens,
                                   static_cast<int>(blockIdx.x) * kWaves + w);
        return;
    }
    if (j >= g.schedule->jobs) return;
    const Job job          = g.jobs[j];
    const int tid          = static_cast<int>(threadIdx.x);
    const int lane         = tid % kWave;
    const int wave         = tid / kWave;
    const int n            = lane % 16;
    const int kh           = lane / 16;
    const int rt           = 8 * static_cast<int>(blockIdx.x) + wave;
    const int* assignments = g.assignments + job.first;
    const auto head =
        *reinterpret_cast<const FitqExpert*>(p.side + sizeof(FitqExpert) * job.expert);
    std::uint64_t address = p.table[job.expert];
    int code              = head.code_gate_up;
    float unit            = head.unit_gate_up;
    if constexpr (!GateUp) {
        if (head.down_in_blob != 0) address = reinterpret_cast<std::uint64_t>(p.blob);
        address += head.down_offset;
        code = head.code_down;
        unit = head.unit_down;
    }
    int slot[Panels];
    const std::int8_t* a[Panels];
    const float2* scale[Panels];
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        // A masked column repeats the first assignment and is not stored.
        const int index = 16 * panel + n;
        slot[panel]     = assignments[index < job.size ? index : 0];
        const auto s    = static_cast<std::size_t>(slot[panel]);
        if constexpr (GateUp) {
            a[panel]     = p.ax + (s / kTop) * kHidden;
            scale[panel] = p.sx + (s / kTop) * (kHidden / 128);
        } else {
            a[panel]     = p.ag + s * kIntermediate;
            scale[panel] = p.sg + s * (kIntermediate / 128);
        }
    }
    // NOLINTNEXTLINE(performance-no-int-to-ptr): the resident table stores addresses as bits.
    const auto streams = reinterpret_cast<FitqWords>(address);
    F32Fragment sums[Panels];
    switch (code) {
    case 0:
        fitq_rows<32, 10, true, 0, 1, 0, 20, 5760, rows, cols, Panels>(streams + rt * 20, a, scale,
                                                                       lane, sums);
        break;
    case 1:
        fitq_rows<32, 8, false, 1, 1, 8, 24, 4864, rows, cols, Panels>(streams + rt * 24, a, scale,
                                                                       lane, sums);
        break;
    case 2:
        fitq_rows<24, 6, false, 2, 1, 4, 28, 5376, rows, cols, Panels>(streams + rt * 28, a, scale,
                                                                       lane, sums);
        break;
    case 3:
        fitq_rows<32, 8, true, 2, 1, 4, 32, 7296, rows, cols, Panels>(streams + rt * 32, a, scale,
                                                                      lane, sums);
        break;
    case 4:
        fitq_rows<32, 10, true, 2, 1, 4, 36, 7296, rows, cols, Panels>(streams + rt * 36, a, scale,
                                                                       lane, sums);
        break;
    case 6:
        fitq_rows<32, 8, true, 0, 1, 0, 16, 5760, rows, cols, Panels>(streams + rt * 16, a, scale,
                                                                      lane, sums);
        break;
    case 7:
        fitq_rows<32, 7, false, 0, 1, 0, 14, 3840, rows, cols, Panels>(streams + rt * 14, a, scale,
                                                                       lane, sums);
        break;
    default:
        fitq_rows<32, 8, true, 3, 4, 7, 40, 29312, rows, cols, Panels>(streams + rt * 40, a, scale,
                                                                       lane, sums);
        break;
    }
    const std::size_t row_scales = GateUp ? kFitqRowsGateUp : kFitqRowsDown;
    const std::size_t out_signs  = GateUp ? kFitqOutSignGateUp : kFitqOutSignDown;
    const int first_row          = 16 * rt + 8 * kh;
    const auto* s_row            = reinterpret_cast<const float*>(
        p.side + row_scales + (static_cast<std::size_t>(job.expert) * rows + first_row) * 4);
    const F32Fragment row_scale = unit * *reinterpret_cast<const F32Fragment*>(s_row);
    const unsigned sign =
        (p.side + out_signs + static_cast<std::size_t>(job.expert) * (rows / 8))[2 * rt + kh];
    static_assert(Panels <= 4);
    __shared__ F32Fragment part[Panels][8][kWave];
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        // Hadamard over the 128 rows: row bits 0..2 are the fragment's elements, bit 3 the lane
        // half, bits 4..6 the wave.
        F32Fragment v        = sums[panel] * row_scale;
        const F32Fragment a1 = __builtin_shufflevector(v, v, 0, 0, 2, 2, 4, 4, 6, 6);
        const F32Fragment b1 = __builtin_shufflevector(v, v, 1, 1, 3, 3, 5, 5, 7, 7);
        v                    = a1 + b1 * F32Fragment{1, -1, 1, -1, 1, -1, 1, -1};
        const F32Fragment a2 = __builtin_shufflevector(v, v, 0, 1, 0, 1, 4, 5, 4, 5);
        const F32Fragment b2 = __builtin_shufflevector(v, v, 2, 3, 2, 3, 6, 7, 6, 7);
        v                    = a2 + b2 * F32Fragment{1, 1, -1, -1, 1, 1, -1, -1};
        const F32Fragment a4 = __builtin_shufflevector(v, v, 0, 1, 2, 3, 0, 1, 2, 3);
        const F32Fragment b4 = __builtin_shufflevector(v, v, 4, 5, 6, 7, 4, 5, 6, 7);
        v                    = a4 + b4 * F32Fragment{1, 1, 1, 1, -1, -1, -1, -1};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor(v[i], 16, kWave);
            v[i]          = kh != 0 ? o - v[i] : v[i] + o;
        }
        part[panel][wave][lane] = v;
    }
    __syncthreads();
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
        if (16 * panel + n >= job.size) continue;
        F32Fragment y{};
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const F32Fragment o = part[panel][w][lane];
            y += (__popc(static_cast<unsigned>(wave & w)) & 1) != 0 ? -o : o;
        }
        float factor = kFitqHadamard;
        if constexpr (!GateUp) factor *= p.weights[slot[panel]];
        const int first = slot[panel] * rows + first_row;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            y[i] *= ((sign >> static_cast<unsigned>(i)) & 1U) != 0U ? -factor : factor;
        // One aligned store of the lane's eight rows.
        void* out = GateUp ? p.gate_up : p.contributions;
        if constexpr (Fp32) {
            *reinterpret_cast<F32Fragment*>(static_cast<float*>(out) + first) = y;
        } else {
            U32x4 packed;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                packed[i] = static_cast<unsigned>(narrow(y[2 * i])) |
                            (static_cast<unsigned>(narrow(y[2 * i + 1])) << 16U);
            *reinterpret_cast<U32x4*>(static_cast<std::uint16_t*>(out) + first) = packed;
        }
    }
}
