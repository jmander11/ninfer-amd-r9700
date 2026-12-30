// FITQ 2.0 routed experts: the kernels of src/ops/r9700/moe/moe_fitq.h outside the engine.
//   fitq_experts_check SIDE check VECTOR [PANELS]   compare with a vector from
//   tools/convert/qwen4_35b_a3b/fitq2_experts.py
//                                                   (the 8-bit activation path emulated on the
//                                                   host, and exact weights)
//   fitq_experts_check SIDE time LAYER T [PANELS]   timing with random records (every stream is a
//   valid code) and random routes
// PANELS 1, 2 or 4: jobs of 16, 32 or 64 assignments. Jobs are planned on the host unless PANELS is
// 1 and T <= 96. BF16=1 keeps gate_up and the contributions as BF16, as the engine does past 48
// tokens. The shared expert is not run. Build: clang++ -x hip --offload-arch=gfx1201 -O3
// --rocm-path=$ROCM -Isrc/ops/r9700/moe tools/r9700/fitq_experts_check.hip
//        -o fitq_experts_check -L$ROCM/lib -lamdhip64
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {
// The parts of moe_experts.hip the FITQ kernels use.
constexpr int kExperts = 256, kTop = 8, kHidden = 2048, kIntermediate = 512, kWave = 32,
              kTileTokens = 16, kBlock = 256;
constexpr int kVerifyMax = 96;

constexpr int div_up(int a, int b) { return (a + b - 1) / b; }

struct Job {
    int first, size, expert;
};

struct Schedule {
    int first[kExperts];
    int jobs;
};

struct Group {
    int* hist;
    Schedule* schedule;
    Job* jobs;
    int* assignments;
};

using U32x2       = unsigned __attribute__((ext_vector_type(2)));
using U32x4       = unsigned __attribute__((ext_vector_type(4)));
using F32Fragment = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int expert_id(int id) { return max(0, min(kExperts - 1, id)); }

__device__ __forceinline__ float widen(std::uint16_t bits) {
    return __builtin_bit_cast(float, static_cast<unsigned>(bits) << 16U);
}

__device__ __forceinline__ std::uint16_t narrow(float x) {
    return static_cast<std::uint16_t>((__builtin_bit_cast(unsigned, x) + 0x7fffU +
                                       ((__builtin_bit_cast(unsigned, x) >> 16U) & 1U)) >>
                                      16U);
}

template <bool Fp32>
__device__ __forceinline__ void put(void* base, int index, float value) {
    if constexpr (Fp32)
        static_cast<float*>(base)[index] = value;
    else
        static_cast<std::uint16_t*>(base)[index] = narrow(value);
}

template <bool Fp32>
__device__ __forceinline__ float get(const void* base, int index) {
    if constexpr (Fp32)
        return static_cast<const float*>(base)[index];
    else
        return widen(static_cast<const std::uint16_t*>(base)[index]);
}

__device__ __forceinline__ float gated_value(float gate, float up) {
    return (gate / (1.0F + expf(-gate))) * up;
}

__device__ __forceinline__ int make_jobs(Group g, int count, int tile_tokens) {
    const int expert = static_cast<int>(threadIdx.x), lane = expert % kWave, wave = expert / kWave;
    __shared__ int2 wave_totals[kBlock / kWave];
    const int jobs = div_up(count, tile_tokens);
    int c = count, j = jobs;
#pragma unroll
    for (int delta = 1; delta < kWave; delta *= 2) {
        const int dc = __shfl_up(c, delta, kWave), dj = __shfl_up(j, delta, kWave);
        if (lane >= delta) {
            c += dc;
            j += dj;
        }
    }
    if (lane == kWave - 1) wave_totals[wave] = make_int2(c, j);
    __syncthreads();
    for (int w = 0; w < wave; ++w) {
        c += wave_totals[w].x;
        j += wave_totals[w].y;
    }
    const int first = c - count;
    if (expert == kExperts - 1) g.schedule->jobs = j;
    for (int i = 0; i < jobs; ++i)
        g.jobs[j - jobs + i] = {first + i * tile_tokens, min(tile_tokens, count - i * tile_tokens),
                                expert};
    return first;
}

__global__ void plan_verify(const int* ids, int routes, Group g) {
    constexpr int parts = div_up(kVerifyMax * kTop, kBlock);
    __shared__ int count[kExperts];
    __shared__ int first[kExperts];
    const int tid = static_cast<int>(threadIdx.x);
    int expert[parts], offset[parts];
    count[tid] = 0;
    __syncthreads();
#pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int a = part * kBlock + tid;
        if (a < routes) {
            expert[part] = expert_id(ids[a]);
            offset[part] = atomicAdd(&count[expert[part]], 1);
        }
    }
    __syncthreads();
    first[tid] = make_jobs(g, count[tid], kTileTokens);
    __syncthreads();
#pragma unroll
    for (int part = 0; part < parts; ++part) {
        const int a = part * kBlock + tid;
        if (a < routes) g.assignments[first[expert[part]] + offset[part]] = a;
    }
}

struct Compact {
    int tokens;
}; // the shared expert's jobs are not launched here

constexpr int kWaves = 4;

template <bool GateUp>
__device__ __forceinline__ void grouped_shared(Compact, int, int) {}

#include "moe_fitq.h"

#define CHK(x)                                                                                     \
    do {                                                                                           \
        if ((x) != hipSuccess) {                                                                   \
            std::fprintf(stderr, "hip error line %d\n", __LINE__);                                 \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

std::vector<char> slurp(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path);
        std::exit(1);
    }
    std::vector<char> data(static_cast<std::size_t>(f.tellg()));
    f.seekg(0);
    f.read(data.data(), static_cast<std::streamsize>(data.size()));
    return data;
}

template <typename T>
T* dev(std::size_t count) {
    T* p;
    CHK(hipMalloc(&p, std::max<std::size_t>(count, 1) * sizeof(T)));
    return p;
}

template <typename T>
T* upload(const void* src, std::size_t count) {
    T* p = dev<T>(count);
    CHK(hipMemcpy(p, src, count * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

constexpr std::size_t kRecord = 1769472, kSideHeader = 256;
} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: fitqexp SIDE check VECTOR | SIDE time LAYER T\n");
        return 2;
    }
    const auto side  = slurp(argv[1]);
    const bool check = std::string(argv[2]) == "check";
    hipStream_t stream;
    CHK(hipStreamCreate(&stream));
    auto* dside = upload<std::uint8_t>(side.data(), side.size());
    int layer, tokens;
    std::vector<std::uint64_t> table(kExperts, 0);
    std::vector<std::uint16_t> x;
    std::vector<int> ids;
    std::vector<float> weights, want_gu, want, exact;
    if (check) {
        const auto v  = slurp(argv[3]);
        const char* p = v.data();
        std::uint32_t head[4];
        std::memcpy(head, p + 8, 16);
        p += 24;
        layer          = int(head[0]);
        tokens         = int(head[1]);
        const int used = int(head[2]);
        std::vector<int> experts(used);
        std::memcpy(experts.data(), p, 4 * used);
        p += 4 * used;
        auto* records = upload<std::uint8_t>(p, kRecord * used);
        p += kRecord * used;
        for (int i = 0; i < used; ++i)
            table[experts[i]] = reinterpret_cast<std::uint64_t>(records) + kRecord * i;
        const std::size_t routes = std::size_t(tokens) * kTop;
        auto take                = [&](auto& dst, std::size_t count) {
            dst.resize(count);
            std::memcpy(dst.data(), p, count * sizeof(dst[0]));
            p += count * sizeof(dst[0]);
        };
        take(x, std::size_t(tokens) * kHidden);
        take(ids, routes);
        take(weights, routes);
        take(want_gu, routes * 2 * kIntermediate);
        take(want, routes * kHidden);
        take(exact, routes * kHidden);
    } else {
        layer              = std::atoi(argv[3]);
        tokens             = std::atoi(argv[4]);
        std::uint32_t seed = 12345;
        auto next          = [&] {
            seed = seed * 1664525u + 1013904223u;
            return seed >> 8;
        };
        std::vector<std::uint32_t> words(kExperts * kRecord / 4);
        for (auto& w : words) w = (next() << 8) ^ next();
        auto* records = upload<std::uint8_t>(words.data(), kExperts * kRecord);
        for (int e = 0; e < kExperts; ++e)
            table[e] = reinterpret_cast<std::uint64_t>(records) + kRecord * e;
        x.resize(std::size_t(tokens) * kHidden);
        for (auto& b : x) {
            const float f = (float(next() % 2001) - 1000.0F) / 500.0F;
            std::uint32_t u;
            std::memcpy(&u, &f, 4);
            b = std::uint16_t(u >> 16);
        }
        for (int t = 0; t < tokens; ++t) {
            int got[kTop];
            for (int j = 0; j < kTop;) {
                const int e = int(next() % kExperts);
                if (std::find(got, got + j, e) == got + j) {
                    got[j++] = e;
                    ids.push_back(e);
                    weights.push_back(0.125F);
                }
            }
        }
    }
    const int panels     = argc > (check ? 4 : 5) ? std::atoi(argv[check ? 4 : 5]) : 1;
    const bool host_plan = panels > 1 || tokens > kVerifyMax;
    const bool bf16 =
        std::getenv("BF16") !=
        nullptr; // gate_up and contributions kept as BF16, as the engine does past 48 tokens
    const int tile   = 16 * panels;
    const int routes = tokens * kTop, max_jobs = std::min(routes, routes / tile + kExperts);
    Fitq p{};
    p.side              = dside + kSideHeader + std::size_t(layer) * kFitqSideBytes;
    p.blob              = dside;
    p.table             = upload<std::uint64_t>(table.data(), kExperts);
    p.ids               = upload<int>(ids.data(), routes);
    p.weights           = upload<float>(weights.data(), routes);
    p.x                 = upload<std::uint16_t>(x.data(), x.size());
    p.ax                = dev<std::int8_t>(std::size_t(tokens) * kHidden);
    p.sx                = dev<float2>(std::size_t(tokens) * 16);
    auto* gate_up       = dev<float>(std::size_t(routes) * 2 * kIntermediate);
    p.gate_up           = gate_up;
    p.ag                = dev<std::int8_t>(std::size_t(routes) * kIntermediate);
    p.sg                = dev<float2>(std::size_t(routes) * 4);
    auto* contributions = dev<float>(std::size_t(routes) * kHidden);
    p.contributions     = contributions;
    p.max_jobs          = max_jobs;
    p.tokens            = tokens;
    Group g{nullptr, dev<Schedule>(1), dev<Job>(max_jobs), dev<int>(routes)};
    if (host_plan) {
        std::vector<std::vector<int>> by(kExperts);
        for (int a = 0; a < routes; ++a) by[ids[a]].push_back(a);
        Schedule sc{};
        std::vector<Job> jobs;
        std::vector<int> assignments;
        for (int e = 0; e < kExperts; ++e) {
            sc.first[e] = int(assignments.size());
            for (std::size_t i = 0; i < by[e].size(); i += tile)
                jobs.push_back({int(assignments.size() + i),
                                int(std::min<std::size_t>(tile, by[e].size() - i)), e});
            assignments.insert(assignments.end(), by[e].begin(), by[e].end());
        }
        sc.jobs = int(jobs.size());
        CHK(hipMemcpy(g.schedule, &sc, sizeof sc, hipMemcpyHostToDevice));
        CHK(hipMemcpy(g.jobs, jobs.data(), jobs.size() * sizeof(Job), hipMemcpyHostToDevice));
        CHK(hipMemcpy(g.assignments, assignments.data(), assignments.size() * 4,
                      hipMemcpyHostToDevice));
    }
    const auto experts = [&]<bool GateUp>() {
        const dim3 grid((GateUp ? 2 * kIntermediate : kHidden) / 128, max_jobs), block(256);
        const Compact c{tokens};
        const auto go = [&]<bool Fp32>() {
            if (panels == 1)
                hipLaunchKernelGGL((fitq_experts<GateUp, Fp32, 1>), grid, block, 0, stream, p, g,
                                   c);
            else if (panels == 2)
                hipLaunchKernelGGL((fitq_experts<GateUp, Fp32, 2>), grid, block, 0, stream, p, g,
                                   c);
            else
                hipLaunchKernelGGL((fitq_experts<GateUp, Fp32, 4>), grid, block, 0, stream, p, g,
                                   c);
        };
        if (bf16)
            go.template operator()<false>();
        else
            go.template operator()<true>();
    };
    const auto step = [&](int which) {
        switch (which) {
        case 0:
            if (!host_plan)
                hipLaunchKernelGGL(plan_verify, dim3(1), dim3(kBlock), 0, stream, p.ids, routes, g);
            break;
        case 1:
            hipLaunchKernelGGL((fitq_rotate<false, true>),
                               dim3(kHidden / 128, std::min(tokens, kFitqRotateRows),
                                    div_up(tokens, kFitqRotateRows)),
                               dim3(128), 0, stream, p);
            break;
        case 2:
            experts.template operator()<true>();
            break;
        case 3:
            if (bf16)
                hipLaunchKernelGGL((fitq_rotate<true, false>),
                                   dim3(kIntermediate / 128, std::min(routes, kFitqRotateRows),
                                        div_up(routes, kFitqRotateRows)),
                                   dim3(128), 0, stream, p);
            else
                hipLaunchKernelGGL((fitq_rotate<true, true>),
                                   dim3(kIntermediate / 128, std::min(routes, kFitqRotateRows),
                                        div_up(routes, kFitqRotateRows)),
                                   dim3(128), 0, stream, p);
            break;
        default:
            experts.template operator()<false>();
            break;
        }
        CHK(hipGetLastError());
    };
    for (int s = 0; s < 5; ++s) step(s);
    CHK(hipStreamSynchronize(stream));
    Schedule schedule;
    CHK(hipMemcpy(&schedule, g.schedule, sizeof schedule, hipMemcpyDeviceToHost));
    std::printf("layer %d, %d tokens, %d routes, %d jobs of %d\n", layer, tokens, routes,
                schedule.jobs, tile);
    if (check) {
        const auto compare = [&](const char* name, const float* device,
                                 const std::vector<float>& ref, int width) {
            std::vector<float> got(ref.size());
            CHK(hipMemcpy(got.data(), device, got.size() * 4, hipMemcpyDeviceToHost));
            if (bf16) {
                const auto* half = reinterpret_cast<const std::uint16_t*>(got.data());
                for (std::size_t i = got.size(); i-- > 0;) {
                    const std::uint32_t u = std::uint32_t(half[i]) << 16;
                    std::memcpy(&got[i], &u, 4);
                }
            }
            double num = 0, den = 0, worst = 0;
            int worst_slot = -1;
            for (int s = 0; s < routes; ++s) {
                double n = 0, d = 0;
                for (int i = 0; i < width; ++i) {
                    const double e =
                        double(got[std::size_t(s) * width + i]) - ref[std::size_t(s) * width + i];
                    n += e * e;
                    d += double(ref[std::size_t(s) * width + i]) * ref[std::size_t(s) * width + i];
                }
                num += n;
                den += d;
                if (std::sqrt(n / d) > worst) {
                    worst      = std::sqrt(n / d);
                    worst_slot = s;
                }
            }
            std::printf("%-34s relative error %.6f, worst route %.6f (slot %d, expert %d)\n", name,
                        std::sqrt(num / den), worst, worst_slot, ids[worst_slot]);
        };
        compare("gate_up against emulation", gate_up, want_gu, 2 * kIntermediate);
        compare("contributions against emulation", contributions, want, kHidden);
        compare("contributions against exact W", contributions, exact, kHidden);
        return 0;
    }
    const char* names[] = {"plan", "rotate in", "gate_up", "rotate mid", "down"};
    double total        = 0;
    for (int s = 0; s < 5; ++s) {
        const int n = 300;
        CHK(hipStreamSynchronize(stream));
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) step(s);
        CHK(hipStreamSynchronize(stream));
        const double us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a)
                .count() /
            n;
        std::printf("%-10s %8.1f us\n", names[s], us);
        total += us;
    }
    const int n  = 300;
    const auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i)
        for (int s = 0; s < 5; ++s) step(s);
    CHK(hipStreamSynchronize(stream));
    std::printf(
        "sum %8.1f us, chain %8.1f us\n", total,
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() /
            n);
}
