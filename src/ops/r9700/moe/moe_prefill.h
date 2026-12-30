// Included by moe_experts.hip after the common gfx1201 fragment helpers.

constexpr int kPrefillBucket   = 512;
constexpr int kStripes         = kPrefillBucket / kWave;
constexpr int kPrefillTile32At = 768;
constexpr int kPrefillTile64At = 2048;

struct PrefillLayout {
    int buckets;
    int tile_tokens;
    int max_jobs;
    std::size_t hist, schedule, jobs, assignments, contributions;
    std::size_t x_codes, x_scales, gated_codes, gated_scales, bytes;
};

PrefillLayout prefill_layout(int tokens, bool a8) {
    const int routes = tokens * kTop;
    const int rows   = routes + tokens;
    // With spread routing, an expert averages T/32 assignments. Widening too
    // early wastes WMMA rows; widening at large T amortizes weight decoding.
    const int tile_tokens = tokens < kPrefillTile32At ? 16 : (tokens < kPrefillTile64At ? 32 : 64);
    PrefillLayout l{};
    l.buckets        = div_up(routes, kPrefillBucket);
    l.tile_tokens    = tile_tokens;
    l.max_jobs       = std::min(routes, routes / tile_tokens + kExperts);
    const auto alloc = [&](std::size_t size) {
        const auto result = align_up<kAlign>(l.bytes);
        l.bytes           = result + size;
        return result;
    };
    alloc(static_cast<std::size_t>(rows) * kIntermediate * sizeof(std::uint16_t));
    l.hist          = alloc(static_cast<std::size_t>(l.buckets) * kExperts * sizeof(int));
    l.schedule      = alloc(sizeof(Schedule));
    l.jobs          = alloc(static_cast<std::size_t>(l.max_jobs) * sizeof(Job));
    l.assignments   = alloc(static_cast<std::size_t>(routes) * sizeof(int));
    l.contributions = alloc(static_cast<std::size_t>(rows) * kHidden *
                            (tokens <= kFp32Max ? sizeof(float) : sizeof(std::uint16_t)));
    if (a8) {
        l.x_codes      = alloc(static_cast<std::size_t>(tokens) * kHidden);
        l.x_scales     = alloc(static_cast<std::size_t>(tokens) * sizeof(float));
        l.gated_codes  = alloc(static_cast<std::size_t>(rows) * kIntermediate);
        l.gated_scales = alloc(static_cast<std::size_t>(rows) * sizeof(float));
    }
    return l;
}

// Bucket masks encode membership in original token/slot order. The bucket prefix
// gives the first position, and popcounts of earlier bits give a stable rank,
// independent of how the integer atomics are arbitrated.
template <bool Scatter>
__global__ void prefill_counting_sort(const int* ids, int routes, Group g) {
    __shared__ unsigned masks[kStripes][kExperts];
    const int tid   = static_cast<int>(threadIdx.x);
    const int begin = static_cast<int>(blockIdx.x) * kPrefillBucket;
#pragma unroll
    for (int stripe = 0; stripe < kStripes; ++stripe) masks[stripe][tid] = 0;
    __syncthreads();
    int experts[kPrefillBucket / kBlock];
#pragma unroll
    for (int i = 0; i < kPrefillBucket / kBlock; ++i) {
        const int pos = tid + i * kBlock;
        if (begin + pos < routes) {
            experts[i] = expert_id(ids[begin + pos]);
            atomicOr(&masks[pos / kWave][experts[i]], 1U << (tid % kWave));
        }
    }
    __syncthreads();
    if constexpr (Scatter) {
#pragma unroll
        for (int i = 0; i < kPrefillBucket / kBlock; ++i) {
            const int pos = tid + i * kBlock;
            if (begin + pos < routes) {
                const int e = experts[i];
                int rank    = g.schedule->first[e] + g.hist[blockIdx.x * kExperts + e];
                for (int stripe = 0; stripe < pos / kWave; ++stripe)
                    rank += __popc(masks[stripe][e]);
                rank += __popc(masks[pos / kWave][e] & ((1U << (tid % kWave)) - 1));
                g.assignments[rank] = begin + pos;
            }
        }
    } else {
        int count = 0;
#pragma unroll
        for (int stripe = 0; stripe < kStripes; ++stripe) count += __popc(masks[stripe][tid]);
        g.hist[blockIdx.x * kExperts + tid] = count;
    }
}

struct EncodedRows {
    std::uint8_t* codes;
    float* scales;
};

template <int K>
__global__ void quantize_a8(const std::uint16_t* input, EncodedRows out, int rows) {
    constexpr int kWarps = kBlock / kWave;
    constexpr int kVecs  = K / (4 * kWave);
    const int row = static_cast<int>(blockIdx.x) * kWarps + static_cast<int>(threadIdx.x) / kWave;
    if (row >= rows) return;
    const int lane     = static_cast<int>(threadIdx.x) % kWave;
    const auto* src    = reinterpret_cast<const U32x2*>(input + row * K);
    auto* dst          = reinterpret_cast<unsigned*>(out.codes + row * K);
    unsigned magnitude = 0;
    U32x2 raw[kVecs];
#pragma unroll
    for (int i = 0; i < kVecs; ++i) {
        const auto x = src[i * kWave + lane];
        raw[i]       = x;
        magnitude    = max(magnitude, max(x.x & 0x7fffU, (x.x >> 16) & 0x7fffU));
        magnitude    = max(magnitude, max(x.y & 0x7fffU, (x.y >> 16) & 0x7fffU));
    }
#pragma unroll
    for (int d = kWave / 2; d > 0; d /= 2)
        magnitude = max(magnitude, __shfl_xor(magnitude, d, kWave));
    const float scale = __fdiv_rn(widen(static_cast<std::uint16_t>(magnitude)), 448.0F);
    if (lane == 0) out.scales[row] = scale;
#pragma unroll
    for (int i = 0; i < kVecs; ++i) {
        unsigned bits = 0;
        if (magnitude != 0) {
            const auto x   = raw[i];
            const auto cvt = [&](unsigned packed) {
                const float lo = __fdiv_rn(widen(static_cast<std::uint16_t>(packed)), scale);
                const float hi = __fdiv_rn(widen(static_cast<std::uint16_t>(packed >> 16)), scale);
                return float2{fminf(448.0F, fmaxf(-448.0F, lo)), fminf(448.0F, fmaxf(-448.0F, hi))};
            };
            const auto lo = cvt(x.x);
            const auto hi = cvt(x.y);
            bits          = __builtin_amdgcn_cvt_pk_fp8_f32(lo.x, lo.y, 0, false);
            bits          = __builtin_amdgcn_cvt_pk_fp8_f32(hi.x, hi.y, bits, true);
        }
        dst[i * kWave + lane] = bits;
    }
}

template <int K>
void launch_quantize(const std::uint16_t* input, EncodedRows output, int rows, hipStream_t stream) {
    hipLaunchKernelGGL((quantize_a8<K>), dim3(div_up(rows, kBlock / kWave)), dim3(kBlock), 0,
                       stream, input, output, rows);
    HIP_CHECK(hipGetLastError());
}

// E2M1 is exactly representable in E4M3. Expand eight adjacent nibbles without
// changing their order. The weight block scale is not an FP8 operand.
__device__ __forceinline__ U32x2 expand_fp4(unsigned word) {
    constexpr unsigned low  = 0x3c383000U;
    constexpr unsigned high = 0x4c484440U;
    const unsigned even =
        __builtin_amdgcn_perm(high, low, word & 0x07070707U) | ((word << 4U) & 0x80808080U);
    const unsigned odd =
        __builtin_amdgcn_perm(high, low, (word >> 4U) & 0x07070707U) | (word & 0x80808080U);
    return {__builtin_amdgcn_perm(odd, even, 0x05010400U),
            __builtin_amdgcn_perm(odd, even, 0x07030602U)};
}

__device__ __forceinline__ float e4m3_scale(unsigned code) {
    return __builtin_amdgcn_cvt_f32_fp8(code, 0);
}

template <bool A8, bool GateUp, bool Fp32, int Panels, int W = kWaves>
__global__ __launch_bounds__(W* kWave) void prefill_gemm(Compact p, Group g, EncodedRows encoded) {
    using Fragment        = std::conditional_t<A8, U32x2, Bf16Fragment>;
    constexpr int Tile    = Panels * kTileTokens;
    constexpr int Columns = kColumns<GateUp>;
    const int j           = static_cast<int>(blockIdx.y);
    const int shared_jobs = div_up(p.tokens, Tile);
    const bool shared     = j < shared_jobs;
    if (!shared && j - shared_jobs >= g.schedule->jobs) return;
    const int routes = p.tokens * kTop;
    const Job job =
        shared ? Job{j * Tile, min(Tile, p.tokens - j * Tile), 0} : g.jobs[j - shared_jobs];
    const auto& r  = p.routed;
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid % kWave, n = lane % 16, half = lane / 16;
    const int tile    = static_cast<int>(blockIdx.x) * W + tid / kWave;
    const int row0    = tile * (GateUp ? 16 : 32) + n;
    const int row1    = GateUp ? row0 : row0 + 16;
    const auto m0     = GateUp ? p.gate : p.down;
    const auto m1     = GateUp ? p.up : p.down;
    const auto* chunk = shared ? nullptr : tile_address<GateUp>(r, job.expert, tile);
    __shared__ ScaleLut lut[A8 ? 1 : 128];
    // K8-major LDS. Coalesced global loads gather the chunk once for all four
    // output waves; each vector is permuted only once, also amortized across waves.
    __shared__ Fragment x_tile[kMoeChunkK / 8][Tile];
    __shared__ int x_offsets[Tile];
    if constexpr (!A8) {
        if (!shared && tid < 128) lut[tid] = kScaledLevels.value[tid];
    }
    if (tid < Tile) {
        // Fill the remainder with the first valid row, avoiding masked LDS
        // accesses and branches inside the WMMA loop. Do not publish those rows.
        const int t    = tid < job.size ? tid : 0;
        x_offsets[tid] = GateUp ? (shared ? job.first + t : g.assignments[job.first + t] / kTop)
                                : ((shared ? routes : 0) + job.first + t);
    }
    __syncthreads();
    F32Fragment v0[Panels]{};
    F32Fragment v1[Panels]{};
    for (int k = 0; k < Columns; k += kMoeChunkK) {
#pragma unroll
        for (int i = tid; i < Tile * (kMoeChunkK / 8); i += W * kWave) {
            const int t = i / (kMoeChunkK / 8);
            const int c = i % (kMoeChunkK / 8);
            const int x = x_offsets[t] * Columns + k + 8 * c;
            if constexpr (A8)
                x_tile[c][t] = *reinterpret_cast<const U32x2*>(encoded.codes + x);
            else
                x_tile[c][t] = load_activation(GateUp ? r.x : r.gated, x);
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int l = 4 * (n % 8) + c;
            U32x2 s{};
            if (!shared) s = record_load<U32x2>(chunk + 8 * l);
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int run     = 2 * u + half;
                const int local_k = 4 * c + run;
                Fragment w0, w1;
                float s0 = 0, s1 = 0;
                if (shared) {
                    const auto* d0 = m0.codes + row0 * Columns + k + 8 * local_k;
                    const auto* d1 = m1.codes + row1 * Columns + k + 8 * local_k;
                    if constexpr (A8) {
                        w0 = *reinterpret_cast<const U32x2*>(d0);
                        w1 = *reinterpret_cast<const U32x2*>(d1);
                    } else {
                        w0 = load_fp8(d0);
                        w1 = load_fp8(d1);
                    }
                } else {
                    const int shift    = 16 * (n / 8) + 8 * u;
                    const auto* codes  = chunk + 256 + 16 * (32 * run + l) + 4 * (n / 8);
                    const auto packed0 = record_load<unsigned>(codes);
                    const auto packed1 = record_load<unsigned>(codes + 8);
                    if constexpr (A8) {
                        w0 = expand_fp4(packed0);
                        w1 = expand_fp4(packed1);
                        s0 = e4m3_scale(s.x >> shift);
                        s1 = e4m3_scale(s.y >> shift);
                    } else {
                        w0 = decode(packed0, s.x >> shift, lut);
                        w1 = decode(packed1, s.y >> shift, lut);
                    }
                }
#pragma unroll
                for (int panel = 0; panel < Panels; ++panel) {
                    const int t      = panel * kTileTokens + n;
                    const Fragment a = x_tile[local_k][t];
                    if constexpr (A8) {
                        if (shared) {
                            v0[panel] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                                a, w0, v0[panel]);
                            v1[panel] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                                a, w1, v1[panel]);
                        } else {
                            const auto part0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                                a, w0, F32Fragment{});
                            const auto part1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                                a, w1, F32Fragment{});
                            v0[panel] =
                                __builtin_elementwise_fma(part0, F32Fragment(s0), v0[panel]);
                            v1[panel] =
                                __builtin_elementwise_fma(part1, F32Fragment(s1), v1[panel]);
                        }
                    } else {
                        v0[panel] =
                            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, w0, v0[panel]);
                        v1[panel] =
                            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, w1, v1[panel]);
                    }
                }
            }
        }
        if (!shared) chunk += kMoeNvfp4ChunkBytes;
        __syncthreads();
    }
    const float s0 = shared ? m0.scales[row0] : r.scales[3 * job.expert + (GateUp ? 0 : 2)];
    const float s1 = shared ? m1.scales[row1] : (GateUp ? r.scales[3 * job.expert + 1] : s0);
#pragma unroll
    for (int panel = 0; panel < Panels; ++panel) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = panel * kTileTokens + 8 * half + i;
            if (t >= job.size) break;
            float a = v0[panel][i], b = v1[panel][i];
            if constexpr (A8) {
                const float scale = encoded.scales[x_offsets[t]];
                a *= scale;
                b *= scale;
            }
            if constexpr (GateUp) {
                const int dst                       = (shared ? routes : 0) + job.first + t;
                r.gated[dst * kIntermediate + row0] = narrow(gated_value(a * s0, b * s1));
            } else {
                const int slot     = shared ? routes + job.first + t : g.assignments[job.first + t];
                const float weight = shared ? p.shared_scale[slot - routes] : r.weights[slot];
                put<Fp32>(r.contributions, slot * kHidden + row0, a * s0 * weight);
                put<Fp32>(r.contributions, slot * kHidden + row1, b * s1 * weight);
            }
        }
    }
}

template <bool Fp32>
__global__ void prefill_merge(const void* contributions, int tokens, std::uint16_t* y) {
    const int token = static_cast<int>(blockIdx.y);
    const int row   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    float sum       = 0.0F;
#pragma unroll
    for (int s = 0; s < kTop; ++s)
        sum += get<Fp32>(contributions, (token * kTop + s) * kHidden + row);
    sum += get<Fp32>(contributions, (tokens * kTop + token) * kHidden + row);
    y[token * kHidden + row] = narrow(sum);
}

void launch_prefill(Compact p, std::byte* scratch, const PrefillLayout& l, bool a8,
                    std::uint16_t* y, hipStream_t stream) {
    const int routes = p.tokens * kTop;
    Group g{
        reinterpret_cast<int*>(scratch + l.hist), reinterpret_cast<Schedule*>(scratch + l.schedule),
        reinterpret_cast<Job*>(scratch + l.jobs), reinterpret_cast<int*>(scratch + l.assignments)};
    hipLaunchKernelGGL((prefill_counting_sort<false>), dim3(l.buckets), dim3(kBlock), 0, stream,
                       p.routed.ids, routes, g);
    HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL(plan, dim3(1), dim3(kBlock), 0, stream, g, l.buckets, l.tile_tokens);
    HIP_CHECK(hipGetLastError());
    hipLaunchKernelGGL((prefill_counting_sort<true>), dim3(l.buckets), dim3(kBlock), 0, stream,
                       p.routed.ids, routes, g);
    HIP_CHECK(hipGetLastError());
    const EncodedRows x{reinterpret_cast<std::uint8_t*>(scratch + l.x_codes),
                        reinterpret_cast<float*>(scratch + l.x_scales)};
    const EncodedRows gated{reinterpret_cast<std::uint8_t*>(scratch + l.gated_codes),
                            reinterpret_cast<float*>(scratch + l.gated_scales)};
    const auto run = [&]<bool A8, bool Fp32, int Panels>() {
        const auto pass = [&]<bool GateUp>(EncodedRows input) {
            const int jobs = l.max_jobs + div_up(p.tokens, l.tile_tokens);
            // Eight waves share a 64-token input tile; four are better for the narrower ones, and
            // sixteen are slower than either.
            constexpr int waves = Panels == 4 ? 2 * kWaves : kWaves;
            hipLaunchKernelGGL((prefill_gemm < A8, GateUp, Fp32 && !GateUp, Panels, waves >),
                               dim3(kTiles<GateUp> / waves, jobs), dim3(waves * kWave), 0, stream,
                               p, g, input);
            HIP_CHECK(hipGetLastError());
        };
        if constexpr (A8) launch_quantize<kHidden>(p.routed.x, x, p.tokens, stream);
        pass.template operator()<true>(x);
        if constexpr (A8)
            launch_quantize<kIntermediate>(p.routed.gated, gated, routes + p.tokens, stream);
        pass.template operator()<false>(gated);
        hipLaunchKernelGGL((prefill_merge<Fp32>), dim3(kHidden / kBlock, p.tokens), dim3(kBlock), 0,
                           stream, p.routed.contributions, p.tokens, y);
        HIP_CHECK(hipGetLastError());
    };
    if (a8) {
        if (p.tokens <= kFp32Max)
            run.template operator()<true, true, 1>();
        else if (l.tile_tokens == 16)
            run.template operator()<true, false, 1>();
        else if (l.tile_tokens == 32)
            run.template operator()<true, false, 2>();
        else
            run.template operator()<true, false, 4>();
    } else {
        if (l.tile_tokens == 16)
            run.template operator()<false, false, 1>();
        else if (l.tile_tokens == 32)
            run.template operator()<false, false, 2>();
        else
            run.template operator()<false, false, 4>();
    }
}
