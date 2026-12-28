#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/dflash2_path_select.h"
#include "ninfer/ops/dflash_linear.h"
#include "ninfer/ops/grouped_dynamic_conv.h"
#include "ninfer/ops/normalized_rope_kv_append.h"
#include "ninfer/ops/prepare_masked_block.h"
#include "ninfer/ops/swa.h"
#include "ninfer/ops/speculative_round.h"

#include "../../tools/r9700/qualification_device_guard.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;

namespace {
namespace op = ninfer::ops;

struct BF {
    std::uint16_t data;
};

constexpr int W = 8, H = 2048, D = 128, Win = 2048;
constexpr float Scale = 0.08838834764831844F;

void check(bool ok, const char* label) {
    if (!ok) throw std::runtime_error(label);
}

double f(BF word) { return std::bit_cast<float>(static_cast<std::uint32_t>(word.data) << 16); }

BF bf(double value) {
    const auto bits = std::bit_cast<std::uint32_t>(static_cast<float>(value));
    return {static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16)};
}

void near(double got, double want, double abs, double rel, const char* label) {
    if (!(std::abs(got - want) <= abs + rel * std::abs(want)))
        throw std::runtime_error(std::string(label) + ": got " + std::to_string(got) +
                                 ", expected " + std::to_string(want));
}

std::vector<BF> random_bf(std::size_t n, float scale, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<BF> v(n);
    for (auto& x : v) x = bf(scale * (static_cast<int>(rng() % 2001) - 1000) / 1000);
    return v;
}

template <typename T>
void put(const Tensor& t, const std::vector<T>& x) {
    check(x.size() * sizeof(T) == t.bytes(), "upload shape");
    HIP_CHECK(hipMemcpy(t.data, x.data(), t.bytes(), hipMemcpyHostToDevice));
}

template <typename T>
std::vector<T> get(const Tensor& t, const DeviceContext& dev) {
    dev.synchronize();
    std::vector<T> out(t.bytes() / sizeof(T));
    HIP_CHECK(hipMemcpy(out.data(), t.data, t.bytes(), hipMemcpyDeviceToHost));
    return out;
}

struct Matrix {
    Tensor storage;
    std::vector<std::uint8_t> raw;
    Weight view{};
    float divisor;

    Matrix(DeviceArena& mem, int n, int k)
        : storage(mem.alloc(DType::U8, {n * k * 9 / 16 + 4})), raw(storage.bytes()),
          divisor(137.25F * std::sqrt(static_cast<float>(k))) {
        std::mt19937 rng(static_cast<unsigned>(k + n));
        const int code_bytes = n * k / 2;
        for (int i = 0; i < code_bytes; ++i) raw[i] = rng() & 255;
        for (int i = code_bytes; i < code_bytes * 9 / 8; ++i) raw[i] = rng() % 127;
        std::memcpy(raw.data() + code_bytes * 9 / 8, &divisor, sizeof(divisor));
        put(storage, raw);
        view.qtype   = QType::NVFP4;
        view.layout  = QuantLayout::BlockScaleK16M128x4;
        view.payload = view.qdata = storage.data;
        view.scales               = static_cast<std::byte*>(storage.data) + code_bytes;
        view.ndim                 = 2;
        view.n = view.shape[0] = view.padded_shape[0] = n;
        view.k = view.shape[1] = view.padded_shape[1] = k;
        view.group = view.group_size = 16;
        view.scale_dtype             = DType::FP8_E4M3FN;
        view.qdata_bytes             = code_bytes;
        view.scale_bytes             = code_bytes / 8;
        view.payload_bytes           = raw.size();
        view.weight_scale_divisor    = divisor;
    }

    // Independent byte-index formula in linear coordinates. IEEE-style E4M3FN
    // (finite code 0x7e included) and E2M1 are decoded in double precision.
    double dot(int r, const BF* x) const {
        constexpr double levels[]{0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};
        double sum         = 0;
        const int k        = view.k;
        const auto* scales = raw.data() + view.qdata_bytes;
        for (int g = 0; g < k / 16; ++g) {
            const int tile = (r / 128) * (k / 64) + g / 4;
            const int slot = 4 * (4 * (r % 32) + (r / 32) % 4) + g % 4;
            const int code = scales[tile * 512 + slot];
            const int e = code / 8, m = code % 8;
            const double s = e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m, -9);
            for (int i = 0; i < 16; ++i) {
                const int nibble = (raw[r * k / 2 + g * 8 + i / 2] >> (4 * (i % 2))) & 15;
                sum += (s * levels[nibble]) * f(x[g * 16 + i]);
            }
        }
        return sum / divisor;
    }
};

template <class Run>
double timing(const DeviceContext& dev, Run run) {
    DeviceEventTimer timer(dev);
    static const auto power =
        r9700_qualification::configured_pci_path() / "power_dpm_force_performance_level";
    const auto require_auto = [] {
        std::ifstream in(power);
        std::string mode;
        check((in >> mode) && mode == "auto", "R9700 power profile must remain auto");
    };
    require_auto(); // after the case's numerical qualification
    for (int i = 0; i < 3; ++i) run();
    timer.start();
    for (int i = 0; i < 30; ++i) run();
    const double us = timer.stop_ms() * (1000.0 / 30);
    require_auto();
    return us;
}

void projections(const DeviceContext& dev) {
    DeviceArena mem(56ULL << 20);
    for (const auto [n, k] : std::array<std::array<int, 2>, 7>{
             {{2048, 10240}, {2560, H}, {H, H}, {12288, H}, {H, 6144}, {512, H}, {256, H}}}) {
        const auto scope = mem.scope();
        const Matrix m(mem, n, k);
        for (int b = 1; b <= 12; ++b) {
            const auto frame = mem.scope();
            const int cols   = b * W;
            Tensor x         = mem.alloc(DType::BF16, {k, cols});
            Tensor y         = mem.alloc(DType::BF16, {n, cols});
            auto in          = random_bf(x.numel(), 1.F, b);
            put(x, in);
            const auto scratch = op::dflash_linear_workspace_capacity_bytes(n, cols);
            WorkspaceArena ws(std::max<std::size_t>(256, scratch));
            const auto run = [&] { op::linear_packed_sequences(x, m.view, y, ws, dev.stream, W); };
            if (scratch > 0) {
                DecodeGraphDefinition graph;
                graph.capture(dev.stream, run);
                DecodeGraphExecutable exec;
                exec.instantiate(graph);
                exec.launch(dev.stream);
                dev.synchronize();
                in = random_bf(x.numel(), 1.F, b + 911);
                put(x, in);
                exec.launch(dev.stream);
                dev.synchronize();
            } else {
                run();
            }
            const auto got = get<BF>(y, dev);
            for (int t = 0; t < cols; ++t) {
                for (int r : {0, 17, 32, 127, 128, (t * 131) % n, n - 1})
                    near(f(got[t * n + r]), m.dot(r, in.data() + t * k), 2e-5, .004,
                         "NVFP4 linear");
            }
            const bool timed = b == 1 || b == 4 || b == 12;
            if (n == 2560) {
                Tensor key    = mem.alloc(DType::BF16, {256, cols});
                Tensor value  = mem.alloc(DType::BF16, {256, cols});
                const auto kv = [&] {
                    op::linear_kv_projection(x, m.view, key, value, dev.stream, W);
                };
                kv();
                for (int p = 0; p < 2; ++p) {
                    const auto data = get<BF>(p == 0 ? key : value, dev);
                    for (int t = 0; t < cols; ++t)
                        for (int r : {0, 67, 96, 127, 128, 255})
                            near(f(data[t * 256 + r]), m.dot(2048 + p * 256 + r, in.data() + t * k),
                                 2e-5, .004, "NVFP4 KV-only linear");
                }
                if (timed) std::cout << "KV-only B" << b << " us=" << timing(dev, kv) << '\n';
            }
            if (timed)
                std::cout << "linear " << n << 'x' << k << " B" << b << " us=" << timing(dev, run)
                          << '\n';
        }
    }
}

void conv(const DeviceContext& dev) {
    DeviceArena mem(10ULL << 20);
    const Matrix m(mem, 512, H);
    Tensor base  = mem.alloc(DType::BF16, {H, 2, 2});
    Tensor gain  = mem.alloc(DType::BF16, {H});
    const auto a = random_bf(base.numel(), .25F, 8), gamma = random_bf(gain.numel(), 1.F, 9);
    put(base, a);
    put(gain, gamma);
    for (int b = 1; b <= 12; ++b) {
        const auto frame = mem.scope();
        const int cols   = W * b;
        auto x           = mem.alloc(DType::BF16, {H, W, b});
        auto p           = mem.alloc(DType::BF16, {H, W, b});
        auto r           = mem.alloc(DType::BF16, {H, W, b});
        auto y           = mem.alloc(DType::BF16, {H, W, b});
        auto dyn         = mem.alloc(DType::BF16, {H / 16, 2, W, b});
        const auto in    = random_bf(x.numel(), 1.F, b + 29);
        const auto old   = random_bf(x.numel(), 1.F, b + 47);
        put(x, in);
        put(r, old);
        WorkspaceArena work(op::grouped_dynamic_conv_prepare_workspace_capacity_bytes(W, b));
        const auto prep = [&] {
            op::grouped_dynamic_conv_prepare(x, base, m.view, p, dyn, work, dev.stream);
        };
        const auto finish = [&] {
            op::grouped_dynamic_conv_finish_residual_rmsnorm(x, base, dyn, r, gain, 1e-6F, y,
                                                             dev.stream);
        };
        prep();
        finish();
        const auto got = get<BF>(p, dev), d = get<BF>(dyn, dev);
        const auto res = get<BF>(r, dev), normalized = get<BF>(y, dev);
        put(r, old);
        op::grouped_dynamic_conv_finish(x, base, dyn, r, dev.stream);
        const auto last = get<BF>(r, dev);
        for (int t = 0; t < cols; ++t) {
            const int g     = (t * 17) % 128;
            const double c0 = m.dot(g, in.data() + t * H), c1 = m.dot(128 + g, in.data() + t * H);
            double squares = 0;
            for (int i = 0; i < H; ++i) squares += f(res[t * H + i]) * f(res[t * H + i]);
            const double inv = 1 / std::sqrt(squares / H + 1e-6);
            for (int tap = 0; tap < 2; ++tap)
                near(f(d[t * 256 + tap * 128 + g]), m.dot(256 + tap * 128 + g, in.data() + t * H),
                     2e-5, .004, "conv stash");
            for (int i = g * 16; i < (g + 1) * 16; ++i) {
                const int j       = t * H + i;
                const double prev = t % W ? f(in[j - H]) : 0;
                // The projection has a private BF16 staging cast. Bound its
                // error by the individual terms, including near cancellation.
                const double staging = .004 * (std::abs(c0 * f(in[j])) + std::abs(c1 * prev));
                near(f(got[j]), (f(a[i]) + c0) * f(in[j]) + (f(a[H + i]) + c1) * prev,
                     2e-5 + staging, .004, "conv prepare");
                const double delta          = (f(a[2 * H + i]) + f(d[t * 256 + g])) * f(in[j]) +
                                              (f(a[3 * H + i]) + f(d[t * 256 + 128 + g])) * prev;
                const double finish_staging = 2e-5 + .004 * std::abs(delta);
                near(f(res[j]), f(old[j]) + delta, finish_staging, .004, "conv residual");
                near(f(last[j]), f(old[j]) + delta, finish_staging, .004, "conv final");
                near(f(normalized[j]), f(res[j]) * inv * f(gamma[i]), 2e-5, .004, "conv norm");
            }
        }
        if (b == 1 || b == 4 || b == 12) {
            HIP_CHECK(hipMemset(r.data, 0, r.bytes()));
            std::cout << "conv B" << b << " prepare_us=" << timing(dev, prep)
                      << " finish_norm_us=" << timing(dev, finish) << '\n';
        }
    }
}

std::array<double, D> rotate(const BF* x, const BF* gain, int pos) {
    double squares = 0;
    for (int i = 0; i < D; ++i) squares += f(x[i]) * f(x[i]);
    const double inv = 1 / std::sqrt(squares / D + 1e-6);
    std::array<double, D> r{};
    for (int i = 0; i < D / 2; ++i) {
        const double angle = pos * std::pow(1e7, -2.0 * i / D);
        const double a = f(x[i]) * f(gain[i]) * inv, b = f(x[i + D / 2]) * f(gain[i + D / 2]) * inv;
        r[i]         = a * std::cos(angle) - b * std::sin(angle);
        r[i + D / 2] = b * std::cos(angle) + a * std::sin(angle);
    }
    return r;
}

void context(const DeviceContext& dev) {
    DeviceArena mem(40ULL << 20);
    for (int b = 1; b <= 12; ++b) {
        const auto frame = mem.scope();
        auto tensor      = [&](int heads) { return mem.alloc(DType::BF16, {D, heads, W, b}); };
        auto q = tensor(16), k = tensor(2), v = tensor(2), o = tensor(16);
        auto rk = mem.alloc(DType::BF16, {D, Win, 2, b});
        auto rv = mem.alloc(DType::BF16, {D, Win, 2, b});
        CyclicKVCacheLayerView ring{rk, rv, Win, Win, 2, D, b};
        auto pos = mem.alloc(DType::I32, {W, b}), ids = mem.alloc(DType::I32, {W, b});
        auto counts = mem.alloc(DType::I32, {b}), fronts = mem.alloc(DType::I32, {b});
        auto anchors = mem.alloc(DType::I32, {b}), lanes = mem.alloc(DType::I32, {b});
        auto fused = mem.alloc(DType::BF16, {2560, W * b});
        auto kg = mem.alloc(DType::BF16, {D}), qg = mem.alloc(DType::BF16, {D});
        auto raw  = random_bf(fused.numel(), 1, b + 7);
        auto kg_h = random_bf(D, 1, 41), qg_h = random_bf(D, 1, 42);
        auto rk_h = random_bf(rk.numel(), 1, b + 23), rv_h = random_bf(rv.numel(), 1, b + 13);
        std::vector<int> n(b), front(b), ids_h(b), lane(b);
        for (int row = 0; row < b; ++row) {
            n[row]     = W - row % W;
            front[row] = row % 3 == 0 ? 1046525 : row % 3 == 1 ? 0 : 2048;
            lane[row]  = b - 1 - row;
            ids_h[row] = 90 + row;
        }
        put(counts, n);
        put(fronts, front);
        put(lanes, lane);
        put(anchors, ids_h);
        put(kg, kg_h);
        put(qg, qg_h);
        put(fused, raw);
        put(rk, rk_h);
        put(rv, rv_h);
        const auto mask = [&] {
            op::prepare_masked_block(anchors, fronts, counts, 248077, ids, pos, dev.stream);
        };
        mask();
        const auto ps = get<int>(pos, dev), is = get<int>(ids, dev);
        for (int t = 0; t < W * b; ++t) {
            check(ps[t] == front[t / W] + std::min(t % W, n[t / W] - 1), "packed positions");
            check(is[t] == (t % W == 0 ? ids_h[t / W] : 248077), "mask ids");
        }
        auto q_flat = q.view({D, 16, W * b}), k_flat = k.view({D, 2, W * b});
        auto v_flat    = v.view({D, 2, W * b});
        const auto qkv = [&] {
            op::qwen4_dflash_qkv_norm_rope(fused, qg, kg, pos.view({W * b}), 1e-6F, q_flat, k_flat,
                                           v_flat, dev.stream);
        };
        qkv();
        const auto q_h = get<BF>(q, dev), k_h = get<BF>(k, dev), v_h = get<BF>(v, dev);
        for (int t = 0; t < W * b; ++t) {
            for (int h = 0; h < 20; ++h) {
                const BF* x = raw.data() + t * 2560 + h * D;
                if (h < 18) {
                    const auto expected = rotate(x, (h < 16 ? qg_h : kg_h).data(), ps[t]);
                    const BF* got =
                        h < 16 ? q_h.data() + (t * 16 + h) * D : k_h.data() + (t * 2 + h - 16) * D;
                    for (int i = 0; i < D; ++i)
                        near(f(got[i]), expected[i], .006, .006, "QKV norm/RoPE");
                } else {
                    for (int i = 0; i < D; ++i)
                        check(v_h[(t * 2 + h - 18) * D + i].data == x[i].data, "QKV exact V");
                }
            }
        }
        const op::SwaContextExecutionEnvelope env{0, 1048576};
        WorkspaceArena work(op::causal_swa_workspace_capacity_bytes(env, W, W, b));
        const auto swa = [&] {
            op::causal_swa(q, k, v, pos, counts, lanes, Scale, ring, env, work, o, dev.stream);
        };
        swa();
        const auto got = get<BF>(o, dev);
        // All live columns and both GQA groups, representative heads/features.
        for (int row = 0; row < b; ++row)
            for (int t = 0; t < W; ++t) {
                for (int h : {0, 7, 8, 15}) {
                    const int base = ((row * W + t) * 16 + h) * D;
                    if (t >= n[row]) {
                        for (int i = 0; i < D; ++i) check(got[base + i].data == 0, "SWA padding");
                        continue;
                    }
                    double den = 0;
                    std::array<double, D> num{}, mass{};
                    for (int p = std::max(0, front[row] + t - Win + 1); p <= front[row] + t; ++p) {
                        const bool committed = p < front[row];
                        const int j   = committed ? ((lane[row] * 2 + h / 8) * Win + p % Win) * D
                                                  : ((row * W + p - front[row]) * 2 + h / 8) * D;
                        const BF* key = (committed ? rk_h : k_h).data() + j;
                        const BF* val = (committed ? rv_h : v_h).data() + j;
                        double score  = 0;
                        for (int i = 0; i < D; ++i) score += f(q_h[base + i]) * f(key[i]);
                        const double w = std::exp(score * Scale);
                        den += w;
                        for (int i = 0; i < D; ++i) {
                            num[i] += w * f(val[i]);
                            mass[i] += w * std::abs(f(val[i]));
                        }
                    }
                    for (int i = 0; i < D; ++i)
                        near(f(got[base + i]), num[i] / den, 1e-5 + .004 * mass[i] / den, .008,
                             "causal SWA");
                }
            }
        // Early rows with no committed history must also agree with the direct route.
        if (b == 1) {
            put(fronts, std::vector<int>{0});
            op::prepare_masked_block(anchors, fronts, counts, 248077, ids, pos, dev.stream);
            const auto direct = [&] {
                op::causal_swa(q, k, v, pos, counts, lanes, Scale, ring, {0, 0}, work, o,
                               dev.stream);
            };
            direct();
            const auto short_out = get<BF>(o, dev);
            for (int h = 0; h < 16; ++h)
                for (int i = 0; i < D; ++i)
                    check(short_out[h * D + i].data == v_h[(h / 8) * D + i].data,
                          "direct SWA first column only sees itself");
            put(fronts, front);
            op::prepare_masked_block(anchors, fronts, counts, 248077, ids, pos, dev.stream);
        }
        const bool timed    = b == 1 || b == 4 || b == 12;
        const double swa_us = timed ? timing(dev, swa) : 0;
        if (timed) {
            std::cout << "proposal front B" << b << " masked_pack_us=" << timing(dev, mask)
                      << " qkv_norm_rope_us=" << timing(dev, qkv) << '\n';
        }
        for (int row = 0; row < b; ++row) n[row] = row % 3 == 2 ? 0 : std::min(n[row], 5 + row % 4);
        put(counts, n);
        const auto append = [&] {
            op::normalized_rope_kv_append(k, v, kg, pos, counts, lanes, 1e-6F, {0, W}, ring,
                                          dev.stream);
        };
        append();
        const auto out_k = get<BF>(rk, dev), out_v = get<BF>(rv, dev);
        std::vector<bool> written(rk.numel());
        for (int row = 0; row < b; ++row)
            for (int t = 0; t < n[row]; ++t) {
                for (int h = 0; h < 2; ++h) {
                    const int src       = ((row * W + t) * 2 + h) * D;
                    const int p         = ps[row * W + t];
                    const int dest      = ((lane[row] * 2 + h) * Win + p % Win) * D;
                    const auto expected = rotate(k_h.data() + src, kg_h.data(), p);
                    for (int i = 0; i < D; ++i) {
                        near(f(out_k[dest + i]), expected[i], .006, .006, "ring K norm/RoPE");
                        check(out_v[dest + i].data == v_h[src + i].data, "ring V bytes");
                        written[dest + i] = true;
                    }
                }
            }
        for (std::size_t i = 0; i < written.size(); ++i)
            if (!written[i])
                check(out_k[i].data == rk_h[i].data && out_v[i].data == rv_h[i].data,
                      "unwritten ring bytes");
        if (timed) {
            std::cout << "context B" << b << " append_us=" << timing(dev, append)
                      << " swa_us=" << swa_us << '\n';
        }
    }
}

// Three dominant keys separate distance 2048, distance 2047 and the future.
// Make mistakes visible even when an off-by-one error is diluted by 2048 keys.
void window_edges(const DeviceContext& dev) {
    DeviceArena mem(3ULL << 20);
    auto q = mem.alloc(DType::BF16, {D, 16, W, 1});
    auto k = mem.alloc(DType::BF16, {D, 2, W, 1}), v = mem.alloc(DType::BF16, {D, 2, W, 1});
    auto o  = mem.alloc(DType::BF16, {D, 16, W, 1});
    auto rk = mem.alloc(DType::BF16, {D, Win, 2, 1});
    auto rv = mem.alloc(DType::BF16, {D, Win, 2, 1});
    CyclicKVCacheLayerView ring{rk, rv, Win, Win, 2, D, 1};
    std::vector<BF> query(q.numel()), keys(k.numel()), values(v.numel());
    std::vector<BF> ring_keys(rk.numel()), ring_values(rv.numel());
    for (std::size_t offset = 0; offset < query.size(); offset += D) query[offset] = bf(1);
    for (int h = 0; h < 2; ++h) {
        ring_keys[(Win * h) * D] = ring_keys[(Win * h + 1) * D] = bf(512);
        ring_values[(Win * h) * D]                              = bf(4);
        ring_values[(Win * h + 1) * D]                          = bf(1);
        keys[(4 + h) * D]                                       = bf(512);
        values[(4 + h) * D]                                     = bf(-1);
    }
    put(q, query);
    put(k, keys);
    put(v, values);
    put(rk, ring_keys);
    put(rv, ring_values);
    auto pos = mem.alloc(DType::I32, {W, 1}), count = mem.alloc(DType::I32, {1});
    auto lane = mem.alloc(DType::I32, {1});
    put(pos, std::vector<int>{2048, 2049, 2050, 2051, 2051, 2051, 2051, 2051});
    put(count, std::vector<int>{4});
    put(lane, std::vector<int>{0});
    const op::SwaContextExecutionEnvelope env{2048, 2048};
    WorkspaceArena work(op::causal_swa_workspace_capacity_bytes(env, W, W, 1));
    op::causal_swa(q, k, v, pos, count, lane, Scale, ring, env, work, o, dev.stream);
    const auto out = get<BF>(o, dev);
    constexpr double expected[W]{1, 0, -1, -1, 0, 0, 0, 0};
    for (int t = 0; t < W; ++t)
        for (int h = 0; h < 16; ++h)
            check(f(out[(t * 16 + h) * D]) == expected[t], "SWA exact causal/window edge");
}

double selector_uniform(std::uint64_t seed, int position, int hop) {
    const auto mix = [](std::uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = ((x >> 30) ^ x) * 0xbf58476d1ce4e5b9ULL;
        x = ((x >> 27) ^ x) * 0x94d049bb133111ebULL;
        return (x >> 31) ^ x;
    };
    auto key = mix(seed ^ (static_cast<std::uint64_t>(position) * 0xd1b54a32d192ed03ULL));
    key      = mix(key ^ (16ULL << 21) ^ (static_cast<std::uint64_t>(hop) * 0x2545f4914f6cdd1dULL));
    return static_cast<double>(key >> 40) / 16777216.0;
}

void selector(const DeviceContext& dev) {
    DeviceArena mem(55ULL << 20);
    const Matrix m(mem, 256, H);
    constexpr int vocab = 248077, book = 248320, T = W - 1, R = 256;
    // Sparse hot rows, real full logits extent and real full codebook strides.
    for (int b = 1; b <= 12; ++b) {
        const auto frame = mem.scope();
        auto hidden      = mem.alloc(DType::BF16, {H, T, b});
        auto logits      = mem.alloc(DType::BF16, {book, T, b});
        const auto x     = random_bf(hidden.numel(), 1.F, b);
        put(hidden, x);
        std::vector<BF> scores(logits.numel(), bf(-20));
        std::array<int, 24> hot{};
        for (int j = 0; j < 24; ++j) hot[j] = vocab - 1 - 10507 * j;
        for (int j = 0; j < T * b; ++j) {
            for (int i = 0; i < 24; ++i) {
                const int tier            = (i + j) % 24 / 8;
                const int value           = j == 0 ? tier - 1 : tier;
                scores[j * book + hot[i]] = bf(value == 0 && i % 2 ? -0.0 : value);
            }
            // Non-finite values cannot become candidates even when positive infinity.
            scores[j * book + 1] = BF{0x7f80};
            scores[j * book + 2] = BF{0x7fc0};
            std::fill(scores.begin() + j * book + vocab, scores.begin() + (j + 1) * book, bf(100));
        }
        put(logits, scores);
        // Full tensors are not needed on every width fixture; include all candidate
        // token indices, with a single represented codebook per chain position.
        const auto pred_small = random_bf(hot.size() * R, .4F, 54);
        const auto succ_small = random_bf(hot.size() * R, .4F, 55);
        // Allocate sparse backing up to the top token using the actual BF16 addressing.
        DeviceArena books(2ULL * book * R * sizeof(BF) + 512);
        auto pred = books.alloc(DType::BF16, {R, book}), succ = books.alloc(DType::BF16, {R, book});
        for (std::size_t i = 0; i < hot.size(); ++i) {
            HIP_CHECK(hipMemcpy(static_cast<BF*>(pred.data) + hot[i] * R, pred_small.data() + i * R,
                                R * sizeof(BF), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(static_cast<BF*>(succ.data) + hot[i] * R, succ_small.data() + i * R,
                                R * sizeof(BF), hipMemcpyHostToDevice));
        }
        auto anchors = mem.alloc(DType::I32, {b}), pos = mem.alloc(DType::I32, {b});
        auto paths = mem.alloc(DType::I32, {T, b}), candidates = mem.alloc(DType::I32, {16, T, b});
        auto probabilities = mem.alloc(DType::FP32, {16, T, b});
        put(anchors, std::vector<int>(b, hot[0]));
        put(pos, std::vector<int>(b, 2048));
        auto config = mem.alloc(DType::U8, {static_cast<int>(sizeof(op::SamplingConfig)) * b});
        std::vector<op::SamplingConfig> cfg(b);
        for (int row = 0; row < b; ++row) {
            cfg[row].seed              = 345U + row;
            cfg[row].temperature       = 0.7F;
            cfg[row].p_less            = row % 2;
            cfg[row].draft_temperature = 1.5F;
        }
        put(config, cfg);
        WorkspaceArena ws(
            op::dflash2_path_select_workspace_capacity_bytes(QType::NVFP4, H, T, T, b));
        const auto run = [&] {
            op::dflash2_path_select(logits, hidden, m.view, pred, succ, anchors, pos,
                                    static_cast<const op::SamplingConfig*>(config.data), paths, ws,
                                    dev.stream, nullptr, &candidates, &probabilities);
        };
        run();
        const auto paths_h = get<int>(paths, dev), ids_h = get<int>(candidates, dev);
        const auto q_h = get<float>(probabilities, dev);
        for (int row = 0; row < b; ++row) {
            int previous = 0;
            for (int t = 0; t < T; ++t) {
                const int j = row * T + t;
                std::array<int, 24> rank{};
                std::iota(rank.begin(), rank.end(), 0);
                std::sort(rank.begin(), rank.end(), [&](int a, int b2) {
                    const double av = f(scores[j * book + hot[a]]),
                                 bv = f(scores[j * book + hot[b2]]);
                    return av != bv ? av > bv : hot[a] < hot[b2];
                });
                std::array<double, R> proj{};
                for (int r = 0; r < R; ++r) proj[r] = m.dot(r, x.data() + j * H);
                std::array<double, 16> probability{};
                double total = 0;
                for (int i = 0; i < 16; ++i) {
                    check(ids_h[j * 16 + i] == hot[rank[i]], "selector top16/tie");
                    double score = f(scores[j * book + hot[rank[i]]]);
                    for (int r = 0; r < R; ++r)
                        score += proj[r] * f(pred_small[previous * R + r]) *
                                 f(succ_small[rank[i] * R + r]);
                    probability[i] = std::exp(score / (cfg[row].p_less ? 1.5F : .7F));
                    total += probability[i];
                }
                for (int i = 0; i < 16; ++i)
                    near(q_h[j * 16 + i], probability[i] / total, .0012, .004, "selector chain q");
                const double goal  = selector_uniform(cfg[row].seed, 2049, t);
                double cdf         = 0;
                int pick           = 15;
                bool near_boundary = false;
                for (int i = 0; i < 16; ++i) {
                    cdf += probability[i] / total;
                    near_boundary |= std::abs(cdf - goal) < .0012;
                    if (goal < cdf) {
                        pick = i;
                        break;
                    }
                }
                if (!near_boundary)
                    check(paths_h[j] == hot[rank[pick]], "seeded rank-order selector CDF");
                check(std::find(ids_h.begin() + j * 16, ids_h.begin() + (j + 1) * 16, paths_h[j]) !=
                          ids_h.begin() + (j + 1) * 16,
                      "selector path in shortlist");
                previous =
                    static_cast<int>(std::find(hot.begin(), hot.end(), paths_h[j]) - hot.begin());
            }
        }
        if (b == 1 || b == 4 || b == 12)
            std::cout << "selector B" << b << " us=" << timing(dev, run) << '\n';
    }
}

// K1 isolates the accept/correction law. Both Qwen4 samplers must publish the target
// marginal, including when the selected proposal's q is far above target mass.
void verification_law(DeviceContext& dev) {
    constexpr int Rows = 248320, Domain = 248077, B = 12, Repeats = 640;
    constexpr std::array<int, 3> hot{41, 768, 248076};
    constexpr std::array<float, 3> proposal{.12F, .26F, .62F};
    constexpr std::array<double, 3> z{0, -.125, -.25};
    DeviceArena mem(16U << 20);
    auto logits   = mem.alloc(DType::BF16, {Rows, 2, B});
    auto targets  = mem.alloc(DType::I32, {2, B});
    auto drafts   = mem.alloc(DType::I32, {1, B});
    auto extents  = mem.alloc(DType::I32, {B});
    auto lengths  = mem.alloc(DType::I32, {B});
    auto anchors  = mem.alloc(DType::I32, {B});
    auto licensed = mem.alloc(DType::I32, {2, B});
    auto counts   = mem.alloc(DType::I32, {B});
    auto accepted = mem.alloc(DType::I32, {B});
    auto q_ids    = mem.alloc(DType::I32, {3, 1, B});
    auto q        = mem.alloc(DType::FP32, {3, 1, B});
    auto config   = mem.alloc(DType::U8, {sizeof(op::SamplingConfig) * B});
    WorkspaceArena scratch(
        op::speculative_accept_greedy_drafts_workspace_capacity_bytes(Domain, 1, 1, B, B));
    std::vector<BF> panel(Rows * 2 * B, bf(-100));
    std::vector<int> q_id, target;
    std::vector<float> q_prob;
    for (int row = 0; row < B; ++row) {
        for (int i = 0; i < 3; ++i) {
            panel[(row * 2) * Rows + hot[i]]     = bf(z[i]);
            panel[(row * 2 + 1) * Rows + hot[i]] = bf(z[2 - i]);
        }
        q_id.insert(q_id.end(), hot.begin(), hot.end());
        q_prob.insert(q_prob.end(), proposal.begin(), proposal.end());
        target.push_back(hot[0]);
        target.push_back(hot[2]);
    }
    put(logits, panel);
    put(targets, target);
    put(q_ids, q_id);
    put(q, q_prob);
    put(extents, std::vector<int>(B, 1));
    std::mt19937 rng(46871);
    std::discrete_distribution<int> choose(proposal.begin(), proposal.end());
    for (int p_less : {0, 1}) {
        std::array<double, 3> p{};
        for (int i = 0; i < 3; ++i) p[i] = std::exp(f(bf(z[i])));
        auto normalize = [&] {
            const auto sum = std::accumulate(p.begin(), p.end(), 0.0);
            for (auto& v : p) v /= sum;
        };
        normalize();
        if (p_less) {
            const auto cut =
                std::max(1.0 / 1024,
                         std::inner_product(p.begin(), p.end(), p.begin(), 0.0) * std::exp(-.125));
            for (auto& v : p)
                if (v < cut) v = 0;
            normalize();
        }
        std::array<int, 3> first{}, correction{}, bonus{};
        int accepted_total = 0;
        for (int iter = 0; iter < Repeats; ++iter) {
            std::vector<op::SamplingConfig> cfg(B);
            std::vector<int> draft(B);
            for (int row = 0; row < B; ++row) {
                draft[row] = hot[choose(rng)];
                cfg[row]   = {.temperature       = 1.0F,
                              .top_k             = 3,
                              .p_less            = p_less,
                              .draft_temperature = .4F,
                              .seed              = static_cast<unsigned long long>(rng())};
            }
            HIP_CHECK(hipMemcpy(config.data, cfg.data(), config.bytes(), hipMemcpyHostToDevice));
            put(drafts, draft);
            put(anchors, std::vector<int>(B, 12));
            put(lengths, std::vector<int>(B, 257));
            op::speculative_accept_greedy_drafts(
                targets, logits, drafts, extents, lengths, anchors, licensed, counts, accepted,
                Domain, static_cast<const op::SamplingConfig*>(config.data), scratch, dev.stream,
                &q_ids, &q);
            const auto ids = get<int>(licensed, dev), kept = get<int>(accepted, dev);
            const auto rank = [&](int id) {
                const auto it = std::ranges::find(hot, id);
                check(it != hot.end(), "speculative sample escaped its target support");
                return it - hot.begin();
            };
            for (int row = 0; row < B; ++row) {
                ++first[rank(ids[2 * row])];
                if (kept[row]) {
                    ++accepted_total;
                    check(ids[2 * row] == draft[row], "accepted proposal was not emitted");
                    ++bonus[rank(ids[2 * row + 1])];
                } else
                    ++correction[rank(ids[2 * row])];
            }
        }
        const double n         = B * Repeats;
        double expected_accept = 0;
        for (int i = 0; i < 3; ++i) {
            near(first[i] / n, p[i], .022, 0, "target marginal");
            near(correction[i] / n, std::max(0.0, p[i] - proposal[i]), .022, 0,
                 "correction subprobability");
            near(double(bonus[i]) / accepted_total, p[2 - i], .032, 0, "bonus law");
            expected_accept += std::min(p[i], double(proposal[i]));
        }
        near(accepted_total / n, expected_accept, .022, 0, "proposal acceptance probability");
        std::cout << (p_less ? "p-less" : "sampled") << " Qwen4 verification law: " << n
                  << " trials, accept=" << accepted_total / n << " oracle=" << expected_accept
                  << '\n';
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        auto& guard = r9700_qualification::device_guard();
        DeviceContext dev(guard.select());
        if (argc == 2 && std::string_view(argv[1]) == "--verify-law") {
            verification_law(dev);
            return 0;
        }
        if (argc != 1) throw std::invalid_argument("expected no args or --verify-law");
        projections(dev);
        conv(dev);
        context(dev);
        window_edges(dev);
        selector(dev);
        guard.check("after-qualification-and-timing");
        std::cout << "Qwen4 DFlash Ops PASS: B1..12, W8, independent FP64 and exact state bytes\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
