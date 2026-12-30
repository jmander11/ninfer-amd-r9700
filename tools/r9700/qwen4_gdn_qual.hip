#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/linear_attention_state.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gated_rmsnorm.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/gdn_replay.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace ninfer;
namespace op = ninfer::ops;
using Bf     = hip_bfloat16;

constexpr int D = 128, Hq = 16, Hv = 32, Q = Hq * D, V = Hv * D, C = 2 * Q + V;
constexpr int Layers = 30, S = Hv * D * D;
const float scale   = 1.0F / std::sqrt(float(D));
constexpr float eps = 1.0e-6F;

struct Stream {
    hipStream_t s = nullptr;

    Stream() { HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking)); }

    ~Stream() { (void)hipStreamDestroy(s); }

    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;
};

void upload(Tensor dst, const auto& src, hipStream_t stream) {
    if (dst.bytes() != std::span(src).size_bytes()) throw std::logic_error("upload size");
    HIP_CHECK(hipMemcpyAsync(dst.data, src.data(), dst.bytes(), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
}

template <class T>
std::vector<T> read(Tensor src, hipStream_t stream) {
    std::vector<T> out(src.bytes() / sizeof(T));
    HIP_CHECK(hipMemcpyAsync(out.data(), src.data, src.bytes(), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    return out;
}

void copy(Tensor dst, Tensor src, hipStream_t stream) {
    if (dst.bytes() != src.bytes()) throw std::logic_error("copy size");
    HIP_CHECK(hipMemcpyAsync(dst.data, src.data, dst.bytes(), hipMemcpyDeviceToDevice, stream));
}

void poison(Tensor dst, hipStream_t stream) {
    HIP_CHECK(hipMemsetAsync(dst.data, 0xff, dst.bytes(), stream));
}

void require_poison(const auto& buffer, const char* label) {
    if (!std::ranges::all_of(std::as_bytes(std::span(buffer)),
                             [](std::byte b) { return b == std::byte{0xff}; })) {
        throw std::runtime_error(label);
    }
}

struct Graph {
    hipGraph_t graph               = nullptr;
    hipGraphExec_t exec            = nullptr;
    Graph()                        = default;
    Graph(const Graph&)            = delete;
    Graph& operator=(const Graph&) = delete;

    ~Graph() {
        if (exec != nullptr) (void)hipGraphExecDestroy(exec);
        if (graph != nullptr) (void)hipGraphDestroy(graph);
    }
};

void exact(const auto& expected, const auto& actual, const char* label) {
    const auto a = std::as_bytes(std::span(expected));
    const auto b = std::as_bytes(std::span(actual));
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size()) != 0) {
        throw std::runtime_error(label);
    }
}

void near(std::span<const double> expected, const auto& actual, double l2, double max_abs,
          const char* label) {
    if (expected.size() != actual.size()) throw std::logic_error("oracle size");
    double error = 0.0, power = 0.0, peak = 0.0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double delta = double(float(actual[i])) - expected[i];
        if (!std::isfinite(delta)) throw std::runtime_error(label);
        error += delta * delta;
        power += expected[i] * expected[i];
        peak = std::max(peak, std::abs(delta));
    }
    if (peak > max_abs || std::sqrt(error / std::max(power, 1e-30)) > l2) {
        std::cerr << label << ": max abs " << peak << ", relative L2 " << std::sqrt(error / power)
                  << '\n';
        throw std::runtime_error(label);
    }
}

struct Inputs {
    std::mt19937 rng{0x51444e34};
    std::vector<Bf> x, taps, history, gamma, z;
    std::vector<float> initial, ab, a_log, dt;

    template <class T>
    std::vector<T> sample(std::size_t n, float mag) {
        std::vector<T> out(n);
        for (auto& v : out) v = T(float(int(rng() % 2049U) - 1024) * (mag / 1024.0F));
        return out;
    }

    Inputs(int width, int batch)
        : x(sample<Bf>(C * width * batch, 0.7F)), taps(sample<Bf>(C * 4, 0.6F)),
          history(sample<Bf>(3 * C * batch, 0.7F)), gamma(sample<Bf>(D, 1.2F)),
          z(sample<Bf>(V * width * batch, 4.0F)), initial(sample<float>(S * batch, 0.015F)),
          ab(sample<float>(2 * Hv * width * batch, 2.0F)), a_log(sample<float>(Hv, 1.5F)),
          dt(sample<float>(Hv, 2.0F)) {
        // Distinguish packed FP32 controls from a BF16 projection boundary.
        for (std::size_t i = 0; i < ab.size(); i += 3) ab[i] += 0.00137F;
        // Give the final Q/K head small but nonzero norms, making epsilon observable.
        for (int tap = 0; tap < 4; ++tap) {
            for (int d = 0; d < D; ++d) {
                for (int base : {Q - D, 2 * Q - D}) {
                    auto& w = taps[tap * C + base + d];
                    w       = Bf(float(w) * 0.0003F);
                }
            }
        }
    }

    Bf raw(int row, int width, int t, int c) const {
        return t < 0 ? history[(row * 3 + t + 3) * C + c] : x[(row * width + t) * C + c];
    }

    std::vector<Bf> window(int row, int width, int count) const {
        std::vector<Bf> out(3 * C);
        for (int t = 0; t < 3; ++t)
            for (int c = 0; c < C; ++c) out[t * C + c] = raw(row, width, count - 3 + t, c);
        return out;
    }
};

struct Mixer {
    Tensor x, taps, q, k, v, g, beta, out;
    int width, batch;

    Mixer(DeviceArena& arena, const Inputs& in, int w, int b, hipStream_t st)
        : x(arena.alloc(DType::BF16, {C, w, b})), taps(arena.alloc(DType::BF16, {C, 4})),
          q(arena.alloc(DType::BF16, {Q, w, b})), k(arena.alloc(DType::BF16, {Q, w, b})),
          v(arena.alloc(DType::BF16, {V, w, b})), g(arena.alloc(DType::FP32, {Hv, w, b})),
          beta(arena.alloc(DType::FP32, {Hv, w, b})), out(arena.alloc(DType::BF16, {D, Hv, w, b})),
          width(w), batch(b) {
        upload(x, in.x, st);
        upload(taps, in.taps, st);
        auto ab    = arena.alloc(DType::FP32, {2 * Hv, w * b});
        auto a_log = arena.alloc(DType::FP32, {Hv});
        auto dt    = arena.alloc(DType::FP32, {Hv});
        upload(ab, in.ab, st);
        upload(a_log, in.a_log, st);
        upload(dt, in.dt, st);
        auto gt = g.view({Hv, w * b}), bt = beta.view({Hv, w * b});
        const auto check_gates = [&](bool packed) {
            std::vector<double> decay(Hv * w * b), update(Hv * w * b);
            for (int t = 0; t < w * b; ++t) {
                for (int h = 0; h < Hv; ++h) {
                    const float ar     = in.ab[t * 2 * Hv + h];
                    const float br     = in.ab[t * 2 * Hv + Hv + h];
                    const double a     = double(packed ? ar : float(Bf(ar))) + in.dt[h];
                    const double z     = packed ? br : float(Bf(br));
                    decay[t * Hv + h]  = -std::exp(double(in.a_log[h])) * std::log1p(std::exp(a));
                    update[t * Hv + h] = 1.0 / (1.0 + std::exp(-z));
                }
            }
            near(decay, read<float>(g, st), 4e-7, 1.2e-5, "decay gate");
            near(update, read<float>(beta, st), 4e-7, 5e-7, "update gate");
        };
        if (w == 1 && b == 12) {
            auto a = arena.alloc(DType::BF16, {Hv, b}), bt_in = arena.alloc(DType::BF16, {Hv, b});
            std::vector<Bf> ha(Hv * b), hb(Hv * b);
            for (int t = 0; t < b; ++t) {
                for (int h = 0; h < Hv; ++h) {
                    ha[t * Hv + h] = Bf(in.ab[t * 2 * Hv + h]);
                    hb[t * Hv + h] = Bf(in.ab[t * 2 * Hv + Hv + h]);
                }
            }
            upload(a, ha, st);
            upload(bt_in, hb, st);
            op::gdn_gating(a, bt_in, a_log, dt, gt, bt, st);
            check_gates(false);
        }
        op::gdn_gating_packed(ab, a_log, dt, gt, bt, st);
        check_gates(true);
    }

    Tensor query() const { return q.view({D, Hq, width, batch}); }

    Tensor key() const { return k.view({D, Hq, width, batch}); }

    Tensor value() const { return v.view({D, Hv, width, batch}); }
};

struct Oracle {
    std::vector<Bf> q, k, v;
    std::vector<float> g, beta;
    int width;

    explicit Oracle(int w)
        : q(w * Q), k(w * Q), v(w * V, Bf(0.75F)), g(w * Hv, -0.02F), beta(w * Hv, 0.25F),
          width(w) {}

    Oracle(const Inputs& in, const Mixer& m, std::span<const int> valid, hipStream_t st)
        : q(read<Bf>(m.q, st)), k(read<Bf>(m.k, st)), v(read<Bf>(m.v, st)), g(read<float>(m.g, st)),
          beta(read<float>(m.beta, st)), width(m.width) {
        std::vector<double> want_q(q.size()), want_k(k.size()), want_v(v.size());
        for (int row = 0; row < m.batch; ++row) {
            for (int t = 0; t < width; ++t) {
                const int col = row * width + t;
                for (int c = 0; c < C; ++c) {
                    double sum = 0.0;
                    if (t < valid[row]) {
                        for (int tap = 0; tap < 4; ++tap) {
                            sum += double(float(in.taps[tap * C + c])) *
                                   float(in.raw(row, width, t - 3 + tap, c));
                        }
                    }
                    const double y = sum / (1.0 + std::exp(-sum));
                    if (c < Q)
                        want_q[col * Q + c] = y;
                    else if (c < 2 * Q)
                        want_k[col * Q + c - Q] = y;
                    else
                        want_v[col * V + c - 2 * Q] = y;
                }
            }
        }
        near(want_q, q, 0.002, 0.004, "conv Q");
        near(want_k, k, 0.002, 0.004, "conv K");
        near(want_v, v, 0.002, 0.004, "conv V");
    }

    // Naive FP64 delta rule from the represented conv outputs, FP32 gates and initial state.
    void advance(std::span<double> state, std::span<double> out, int col) const {
        for (int h = 0; h < Hv; ++h) {
            const int head = h / 2;
            const Bf* qr   = q.data() + col * Q + head * D;
            const Bf* kr   = k.data() + col * Q + head * D;
            std::array<double, D> qn{}, kn{};
            double qq = 0.0, kk = 0.0;
            for (int d = 0; d < D; ++d) {
                qn[d] = float(qr[d]);
                kn[d] = float(kr[d]);
                qq += qn[d] * qn[d];
                kk += kn[d] * kn[d];
            }
            for (int d = 0; d < D; ++d) {
                qn[d] /= std::sqrt(qq + 1e-6);
                kn[d] /= std::sqrt(kk + 1e-6);
            }
            const double alpha = std::exp(double(g[col * Hv + h]));
            for (int j = 0; j < D; ++j) {
                double* s         = state.data() + (h * D + j) * D;
                double prediction = 0.0, dot = 0.0;
                for (int d = 0; d < D; ++d) {
                    s[d] *= alpha;
                    prediction += s[d] * kn[d];
                }
                const double delta =
                    beta[col * Hv + h] * (float(v[col * V + h * D + j]) - prediction);
                for (int d = 0; d < D; ++d) {
                    s[d] += delta * kn[d];
                    dot += s[d] * qn[d];
                }
                out[h * D + j] = dot / std::sqrt(double(D));
            }
        }
    }
};

void norm(const Mixer& m, const Inputs& in, DeviceArena& arena, hipStream_t st) {
    auto gamma = arena.alloc(DType::BF16, {D}), z = arena.alloc(DType::BF16, {D, Hv, m.width});
    auto normed = arena.alloc(DType::BF16, {D, Hv, m.width});
    upload(gamma, in.gamma, st);
    upload(z, in.z, st);
    op::gated_rmsnorm(m.out, gamma, z, op::RmsNormGate::Sigmoid, eps, normed, st);
    const auto x = read<Bf>(m.out, st);
    std::vector<double> want(x.size());
    for (int row = 0; row < m.width * Hv; ++row) {
        double square = 0.0;
        for (int d = 0; d < D; ++d) square += double(float(x[row * D + d])) * float(x[row * D + d]);
        const double inv = 1.0 / std::sqrt(square / D + 1e-6);
        for (int d = 0; d < D; ++d) {
            const int i          = row * D + d;
            const double z_value = float(in.z[i]);
            want[i] = float(x[i]) * inv * float(in.gamma[d]) / (1.0 + std::exp(-z_value));
        }
    }
    near(want, read<Bf>(normed, st), 0.002, 0.016, "sigmoid gated RMSNorm, plain gamma");
}

void prefill(hipStream_t st) {
    constexpr int width = 129;
    const Inputs in(width, 1);
    DeviceArena arena(12U << 20);
    Mixer m(arena, in, width, 1, st);
    auto history = arena.alloc(DType::BF16, {C, 3});
    auto state   = arena.alloc(DType::FP32, {D, D, Hv});
    WorkspaceArena work(op::gated_delta_net_workspace_capacity_bytes(width, true, Hv));

    const auto run = [&](std::span<const int> splits, double state_tol) {
        for (auto t : {m.q, m.k, m.v, m.out}) poison(t, st);
        upload(history, in.history, st);
        upload(state, in.initial, st);
        int first = 0;
        for (int n : splits) {
            auto q = m.q.slice(1, first, n), k = m.k.slice(1, first, n), v = m.v.slice(1, first, n);
            const auto x = m.x.slice(1, first, n);
            op::causal_conv1d_silu_split(x, m.taps, history, q, k, v, st);
            auto y = m.out.slice(2, first, n);
            op::gated_delta_net(q.view({D, Hq, n}), k.view({D, Hq, n}), v.view({D, Hv, n}),
                                m.g.slice(1, first, n), m.beta.slice(1, first, n), scale, true,
                                state, y, work, st);
            first += n;
            exact(in.window(0, width, first), read<Bf>(history, st), "prefill history");
        }
        const Oracle ref(in, m, std::array{width}, st);
        std::vector<double> expected(in.initial.begin(), in.initial.end()), out(V * width);
        for (int t = 0; t < width; ++t) ref.advance(expected, std::span(out).subspan(t * V, V), t);
        near(out, read<Bf>(m.out, st), 0.0035, 0.0003, "prefill recurrent output");
        near(expected, read<float>(state, st), state_tol, 0.00035, "prefill final state");
    };
    run(std::array{width}, 0.002);
    const auto whole_core = read<Bf>(m.out, st);
    run(std::array{2, 64, 63}, 0.002);
    run(std::vector<int>(width, 1), 2e-6);
    const auto step_core = read<Bf>(m.out, st);
    std::vector<double> expected(step_core.size());
    std::ranges::transform(step_core, expected.begin(), [](Bf x) { return double(float(x)); });
    near(expected, whole_core, 0.004, 0.0004, "prepared prefill vs step");
    norm(m, in, arena, st);
}

void query_overflow(hipStream_t st) {
    // The same represented row has raw Q0=65536 (> FP16 max) and normalized Q.K near one.
    // T=1, 16 and 65 force the step, direct chunk and prepared chunk paths respectively.
    for (int width : {1, 16, 65}) {
        Oracle ref(width);
        for (int t = 0; t < width; ++t) {
            for (int h = 0; h < Hq; ++h) {
                ref.q[t * Q + h * D] = Bf(t == 0 ? 65536.0F : 1.0F);
                ref.k[t * Q + h * D] = Bf(1.0F);
            }
        }
        DeviceArena arena(8U << 20);
        auto q     = arena.alloc(DType::BF16, {D, Hq, width});
        auto k     = arena.alloc(DType::BF16, {D, Hq, width});
        auto v     = arena.alloc(DType::BF16, {D, Hv, width});
        auto g     = arena.alloc(DType::FP32, {Hv, width});
        auto beta  = arena.alloc(DType::FP32, {Hv, width});
        auto out   = arena.alloc(DType::BF16, {D, Hv, width});
        auto state = arena.alloc(DType::FP32, {D, D, Hv});
        WorkspaceArena work(op::gated_delta_net_workspace_capacity_bytes(65, true, Hv));
        upload(q, ref.q, st);
        upload(k, ref.k, st);
        upload(v, ref.v, st);
        upload(g, ref.g, st);
        upload(beta, ref.beta, st);
        constexpr float initial = 0.001F;
        upload(state, std::vector<float>(S, initial), st);
        poison(out, st);
        op::gated_delta_net(q, k, v, g, beta, scale, true, state, out, work, st);
        std::vector<double> want(S, initial), y(width * V);
        for (int t = 0; t < width; ++t) ref.advance(want, std::span(y).subspan(t * V, V), t);
        near(y, read<Bf>(out, st), 0.004, 0.0004, "overflow Q output");
        near(want, read<float>(state, st), 0.002, 0.001, "overflow Q state");
        std::cout << "finite BF16 query above FP16 range T=" << width << " OK\n";
    }
}

void verify(int batch, int width, bool all_layers, hipStream_t st) {
    const Inputs in(width, batch);
    constexpr int layer = Layers - 1;
    LayoutBuilder layout;
    const auto bank_layout =
        plan_gdn_replay_records(layout, {Layers, batch, width, C, Hq, Hv, D, D});
    const auto pool_layout =
        plan_linear_attention_state_pool(layout, {all_layers ? Layers : 1U, C, 3, Hv, D, D, batch});
    const bool snapshots = width == 1 || (width == 8 && batch == 3);
    DeviceArena arena(layout.finish() + (snapshots ? 64U << 20 : 16U << 20));
    const auto storage = arena.alloc_bytes(layout.finish());
    LinearAttentionStatePool pool(storage, pool_layout);
    const GdnReplayRecords bank(storage, bank_layout);
    auto& conv  = pool.conv.back();
    auto& state = pool.recurrent.back();
    upload(conv, in.history, st);
    upload(state, in.initial, st);
    Mixer m(arena, in, width, batch, st);
    std::vector<int> valid(batch), slots(batch), accepted(batch);
    std::vector<op::GdnReplayFoldRow> rows(batch);
    op::GdnDeferredFoldRows descriptors{};
    for (int b = 0; b < batch; ++b) {
        slots[b]           = batch - 1 - b;
        valid[b]           = (b % 3 == 2) ? std::max(1, width - 1) : width;
        accepted[b]        = std::min(b == 0 ? width : (b - 1) % (width + 1), valid[b]);
        rows[b]            = {.linear_state_slot = slots[b], .commit_columns = accepted[b]};
        descriptors.row[b] = {slots[b], accepted[b], b, width};
    }
    // Input histories are indexed by state slot, while projection/control columns use packed rows.
    Inputs logical = in;
    for (int b = 0; b < batch; ++b)
        std::copy_n(in.history.begin() + slots[b] * 3 * C, 3 * C,
                    logical.history.begin() + b * 3 * C);
    auto sel = arena.alloc(DType::I32, {batch}), lens = arena.alloc(DType::I32, {batch});
    auto meta   = arena.alloc(DType::I32, {4, static_cast<int>(kMaximumConcurrency)});
    auto status = arena.alloc(DType::I32, {batch});
    HIP_CHECK(hipMemsetAsync(status.data, 0, status.bytes(), st));
    upload(sel, slots, st);
    upload(lens, valid, st);
    upload(meta, descriptors.row, st);
    auto rec = bank.layer(layer, batch);
    for (Tensor t : {rec.conv, rec.key, rec.value, rec.gate}) {
        HIP_CHECK(hipMemsetAsync(t.data, 0x55, t.bytes(), st));
    }
    for (auto t : {m.q, m.k, m.v, m.out}) poison(t, st);
    op::causal_conv1d_silu_split_record(m.x, m.taps, conv, lens, sel, rec.conv, m.q, m.k, m.v, st);
    op::gated_delta_net_replay_record(m.query(), m.key(), m.value(), m.g, m.beta, scale, state,
                                      lens, sel, rec.key, rec.value, rec.gate, m.out, st);
    const Oracle ref(logical, m, valid, st);
    exact(in.history, read<Bf>(conv, st), "verify left conv unchanged");
    exact(in.initial, read<float>(state, st), "verify left FP32 state unchanged");
    const auto rc = read<Bf>(rec.conv, st), rk = read<Bf>(rec.key, st),
               rv   = read<Bf>(rec.value, st);
    const auto rg   = read<float>(rec.gate, st);
    const auto core = read<Bf>(m.out, st);
    std::vector<double> committed(in.initial.begin(), in.initial.end()), expected_out(core.size());
    std::vector<double> working(S);
    for (int b = 0; b < batch; ++b) {
        auto boundary = std::span(committed).subspan(slots[b] * S, S);
        std::copy(boundary.begin(), boundary.end(), working.begin());
        for (int t = 0; t < width; ++t) {
            const int col    = b * width + t;
            const auto* gate = rg.data() + col * 2 * Hv;
            if (t < valid[b]) {
                ref.advance(working, std::span(expected_out).subspan(col * V, V), col);
                if (t + 1 == accepted[b])
                    std::copy(working.begin(), working.end(), boundary.begin());
                exact(std::span(in.x).subspan(col * C, C), std::span(rc).subspan(col * C, C),
                      "raw conv record");
                exact(std::span(ref.k).subspan(col * Q, Q), std::span(rk).subspan(col * Q, Q),
                      "raw K record");
                exact(std::span(ref.v).subspan(col * V, V), std::span(rv).subspan(col * V, V),
                      "raw V record");
                for (int h = 0; h < Hv; ++h) {
                    exact(std::array{ref.g[col * Hv + h], ref.beta[col * Hv + h]},
                          std::span(gate + 2 * h, 2), "gate pair record");
                }
            } else {
                const auto untouched = [](const auto& vals, int first, int n) {
                    const auto bytes = std::as_bytes(std::span(vals).subspan(first, n));
                    return std::ranges::all_of(bytes,
                                               [](std::byte v) { return v == std::byte{0x55}; });
                };
                if (!untouched(rc, col * C, C) || !untouched(rk, col * Q, Q) ||
                    !untouched(rv, col * V, V) || !untouched(rg, col * 2 * Hv, 2 * Hv)) {
                    throw std::runtime_error("record suffix overwritten");
                }
                exact(std::vector<Bf>(V, Bf(0.0F)), std::span(core).subspan(col * V, V),
                      "verify zero tail");
            }
        }
    }
    near(expected_out, core, 0.002, 0.0002, "verify output");

    const op::GdnLayerFold fold{
        &bank, state, conv, layer, static_cast<const op::GdnDeferredFoldRows*>(meta.data),
        batch, status};
    if (all_layers) {
        for (int i = 0; i < layer; ++i) {
            copy(pool.recurrent[i], state, st);
            copy(pool.conv[i], conv, st);
            const auto dst  = bank.layer(i, batch);
            auto conv_words = rc, value_words = rv;
            for (int col = 0; col < width * batch; ++col) {
                conv_words[col * C]  = Bf(float(i + 1) / 32.0F);
                value_words[col * V] = Bf(float(i + 1 + col % width) / 32.0F);
            }
            upload(dst.conv, conv_words, st);
            upload(dst.value, value_words, st);
            copy(dst.key, rec.key, st);
            copy(dst.gate, rec.gate, st);
        }
        op::gdn_replay_fold(bank, pool.all_layers_view(), rows, st);
        for (int i = 0; i < layer; ++i) {
            const auto states  = read<float>(pool.recurrent[i], st);
            const auto windows = read<Bf>(pool.conv[i], st);
            for (int b = 0; b < batch; ++b) {
                auto want_conv = logical.window(b, width, accepted[b]);
                for (int t = std::max(0, 3 - accepted[b]); t < 3; ++t)
                    want_conv[t * C] = Bf(float(i + 1) / 32.0F);
                exact(want_conv, std::span(windows).subspan(slots[b] * 3 * C, 3 * C),
                      "all-layer history addressing");
                // Predict V row (head 0, feature 0) independently for each layer and batch row.
                const auto seed = in.initial.begin() + slots[b] * S;
                std::vector<double> want_state(seed, seed + D);
                for (int t = 0; t < accepted[b]; ++t) {
                    const int col = b * width + t;
                    std::array<double, D> key{};
                    double square = 1e-6;
                    for (int d = 0; d < D; ++d) {
                        key[d] = float(ref.k[col * Q + d]);
                        square += key[d] * key[d];
                    }
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        key[d] /= std::sqrt(square);
                        want_state[d] *= std::exp(double(ref.g[col * Hv]));
                        dot += want_state[d] * key[d];
                    }
                    const double delta =
                        ref.beta[col * Hv] * (float(Bf(float(i + 1 + t) / 32.0F)) - dot);
                    for (int d = 0; d < D; ++d) want_state[d] += delta * key[d];
                }
                near(want_state, std::span(states).subspan(slots[b] * S, D), 2e-6, 2e-7,
                     "all-layer FP32 state addressing");
            }
        }
    } else {
        op::gdn_replay_fold_layer(fold, st);
        exact(std::vector<int>(batch), read<int>(status, st), "standalone fold status");
    }
    const auto folded    = read<float>(state, st);
    const auto histories = read<Bf>(conv, st);
    near(committed, folded, 2e-6, 2e-7, "accepted FP32 state");
    for (int b = 0; b < batch; ++b) {
        exact(logical.window(b, width, accepted[b]),
              std::span(histories).subspan(slots[b] * 3 * C, 3 * C), "accepted conv history");
        if (accepted[b] == 0)
            exact(std::span(in.initial).subspan(slots[b] * S, S),
                  std::span(folded).subspan(slots[b] * S, S), "zero prefix no-op");
    }

    if (snapshots) {
        // Save distinct per-column state snapshots; keep source slots immutable.
        const int size = batch * (1 + width);
        auto conv_snap = arena.alloc(DType::BF16, {C, 3, size});
        auto ssm_snap  = arena.alloc(DType::FP32, {D, D, Hv, size});
        auto bases     = arena.alloc(DType::I32, {batch});
        std::vector<int> dst(batch);
        for (int b = 0; b < batch; ++b) dst[b] = batch + b * width;
        upload(bases, dst, st);
        const auto poison_snapshot = [&] {
            poison(conv_snap.slice(2, batch, batch * width), st);
            poison(ssm_snap.slice(3, batch, batch * width), st);
            for (auto t : {m.q, m.k, m.v, m.out}) poison(t, st);
        };
        upload(conv_snap.slice(2, 0, batch), in.history, st);
        upload(ssm_snap.slice(3, 0, batch), in.initial, st);
        poison_snapshot();
        op::causal_conv1d_silu_split_snapshot(m.x, m.taps, conv_snap, lens, sel, bases, m.q, m.k,
                                              m.v, st);
        op::gated_delta_net_snapshot(m.query(), m.key(), m.value(), m.g, m.beta, scale, true,
                                     ssm_snap, lens, sel, bases, m.out, st);
        near(expected_out, read<Bf>(m.out, st), 0.002, 0.0002, "snapshot output");
        exact(in.initial, read<float>(ssm_snap.slice(3, 0, batch), st), "snapshot source state");
        exact(in.history, read<Bf>(conv_snap.slice(2, 0, batch), st), "snapshot source history");
        std::vector<double> one_step(S * batch), y(V);
        for (int b = 0; b < batch; ++b) {
            std::copy_n(in.initial.begin() + slots[b] * S, S, working.begin());
            for (int t = 0; t < width; ++t) {
                const int snap         = dst[b] + t;
                const auto saved_state = read<float>(ssm_snap.slice(3, snap, 1), st);
                const auto saved_conv  = read<Bf>(conv_snap.slice(2, snap, 1), st);
                if (t < valid[b]) {
                    ref.advance(working, y, b * width + t);
                    near(working, saved_state, 2e-6, 2e-7, "snapshot prefix FP32 state");
                    exact(logical.window(b, width, t + 1), saved_conv, "snapshot prefix history");
                    if (t == 0)
                        std::copy(working.begin(), working.end(), one_step.begin() + slots[b] * S);
                } else {
                    require_poison(saved_state, "invalid snapshot state overwritten");
                    require_poison(saved_conv, "invalid snapshot history overwritten");
                }
            }
        }
        if (width == 1) {
            poison_snapshot();
            op::causal_conv1d_silu_split_snapshot(m.x, m.taps, conv_snap, {}, sel, sel, m.q, m.k,
                                                  m.v, st);
            op::gated_delta_net_snapshot(m.query(), m.key(), m.value(), m.g, m.beta, scale, true,
                                         ssm_snap, {}, sel, sel, m.out, st);
            near(expected_out, read<Bf>(m.out, st), 0.002, 0.0002, "in-place step output");
            near(one_step, read<float>(ssm_snap.slice(3, 0, batch), st), 2e-6, 2e-7,
                 "in-place step FP32 state");
            const auto step_history = read<Bf>(conv_snap.slice(2, 0, batch), st);
            for (int b = 0; b < batch; ++b)
                exact(logical.window(b, width, 1),
                      std::span(step_history).subspan(slots[b] * 3 * C, 3 * C), "in-place history");
            require_poison(read<float>(ssm_snap.slice(3, batch, batch), st),
                           "in-place step wrote elsewhere in state pool");
            require_poison(read<Bf>(conv_snap.slice(2, batch, batch), st),
                           "in-place step wrote elsewhere in history pool");
        }
        if (width == 8) {
            upload(bases, std::vector<int>(batch, std::numeric_limits<int>::max()), st);
            poison_snapshot();
            // Distinguish an explicitly published invalid-row NaN from untouched output.
            for (auto t : {m.q, m.k, m.v, m.out})
                HIP_CHECK(hipMemsetAsync(t.data, 0x55, t.bytes(), st));
            op::causal_conv1d_silu_split_snapshot(m.x, m.taps, conv_snap, lens, sel, bases, m.q,
                                                  m.k, m.v, st);
            op::gated_delta_net_snapshot(m.query(), m.key(), m.value(), m.g, m.beta, scale, true,
                                         ssm_snap, lens, sel, bases, m.out, st);
            const auto nan = [](Bf v) { return std::isnan(float(v)); };
            for (auto t : {m.q, m.k, m.v, m.out}) {
                if (!std::ranges::all_of(read<Bf>(t, st), nan))
                    throw std::runtime_error("bad snapshot base did not poison output");
            }
            exact(in.initial, read<float>(ssm_snap.slice(3, 0, batch), st), "bad base state");
            exact(in.history, read<Bf>(conv_snap.slice(2, 0, batch), st), "bad base history");
            require_poison(read<float>(ssm_snap.slice(3, batch, batch * width), st),
                           "bad base state slots");
            require_poison(read<Bf>(conv_snap.slice(2, batch, batch * width), st),
                           "bad base conv slots");
        }
    }

    std::cout << "verify/replay B" << batch << " W" << width << " OK\n";
}

void deferred_graph(int current_width, hipStream_t st) {
    constexpr int batch = 3, ceiling = 8, layer = Layers - 1;
    LayoutBuilder layout;
    const auto plan = plan_gdn_replay_records(layout, {Layers, batch, ceiling, C, Hq, Hv, D, D});
    DeviceArena arena(layout.finish() + (32U << 20));
    const GdnReplayRecords bank(arena.alloc_bytes(layout.finish()), plan);
    const auto packed_layer = [&](int width) {
        auto packed       = bank;
        packed.spec.width = width;
        packed.conv       = Tensor(bank.conv.data, DType::BF16, {C, width, Layers * batch});
        packed.key        = Tensor(bank.key.data, DType::BF16, {D, Hq, width, Layers * batch});
        packed.value      = Tensor(bank.value.data, DType::BF16, {D, Hv, width, Layers * batch});
        packed.gate       = Tensor(bank.gate.data, DType::FP32, {2, Hv, width, Layers * batch});
        return packed.layer(layer, batch);
    };
    auto state          = arena.alloc(DType::FP32, {D, D, Hv, batch});
    auto conv           = arena.alloc(DType::BF16, {C, 3, batch});
    auto previous_slots = arena.alloc(DType::I32, {batch});
    auto slots          = arena.alloc(DType::I32, {batch});
    auto meta           = arena.alloc(DType::I32, {4, static_cast<int>(kMaximumConcurrency)});
    auto status         = arena.alloc(DType::I32, {batch});
    constexpr std::array slot_by_source{2, 0, 1};
    constexpr std::array source_by_row{2, 0, 1};
    constexpr std::array current_slots{1, 2, 0};
    constexpr int invalid = std::numeric_limits<int>::max();
    upload(previous_slots, slot_by_source, st);
    upload(slots, current_slots, st);
    const op::GdnLayerFold fold{
        &bank, state, conv, layer, static_cast<const op::GdnDeferredFoldRows*>(meta.data),
        batch, status};
    op::GdnRecordFold stage{.key   = arena.alloc(DType::BF16, {D, Hq, ceiling, batch}),
                            .value = arena.alloc(DType::BF16, {D, Hv, ceiling, batch}),
                            .gate  = arena.alloc(DType::FP32, {2, Hv, ceiling, batch}),
                            .initial_state_slots = slots};
    Inputs next(current_width, batch);
    Mixer m(arena, next, current_width, batch, st);
    auto current = packed_layer(current_width);
    Graph graph;
    HIP_CHECK(hipStreamBeginCapture(st, hipStreamCaptureModeGlobal));
    op::gdn_replay_prepare_layer(fold, stage, st);
    op::causal_conv1d_silu_split_record(m.x, m.taps, conv, {}, slots, current.conv, m.q, m.k, m.v,
                                        st);
    op::gated_delta_net_replay_record(m.query(), m.key(), m.value(), m.g, m.beta, scale, state, {},
                                      slots, current.key, current.value, current.gate, m.out, st,
                                      nullptr, nullptr, {}, &stage);
    HIP_CHECK(hipStreamEndCapture(st, &graph.graph));
    HIP_CHECK(hipGraphInstantiate(&graph.exec, graph.graph, nullptr, nullptr, 0));

    const auto launch = [&](const op::GdnDeferredFoldRows& desc) {
        upload(meta, desc.row, st);
        HIP_CHECK(hipMemsetAsync(status.data, 0, status.bytes(), st));
        for (auto t : {stage.key, stage.value, stage.gate, m.q, m.k, m.v, m.out}) poison(t, st);
        HIP_CHECK(hipGraphLaunch(graph.exec, st));
    };
    // Reuse this graph with both previous widths. Both writer and reader use the same plane
    // addresses, but the physical column of the old layer/row changes with writer width.
    for (int writer_width : {current_width, 9 - current_width}) {
        Inputs old(writer_width, batch);
        Mixer writer(arena, old, writer_width, batch, st);
        auto previous = packed_layer(writer_width);
        for (auto t : {bank.conv, bank.key, bank.value, bank.gate}) poison(t, st);
        upload(state, old.initial, st);
        upload(conv, old.history, st);
        op::causal_conv1d_silu_split_record(writer.x, writer.taps, conv, {}, previous_slots,
                                            previous.conv, writer.q, writer.k, writer.v, st);
        op::gated_delta_net_replay_record(
            writer.query(), writer.key(), writer.value(), writer.g, writer.beta, scale, state, {},
            previous_slots, previous.key, previous.value, previous.gate, writer.out, st);
        Inputs logical = old;
        for (int r = 0; r < batch; ++r) {
            std::copy_n(old.history.begin() + slot_by_source[r] * 3 * C, 3 * C,
                        logical.history.begin() + r * 3 * C);
        }
        const Oracle ref(logical, writer, std::array{writer_width, writer_width, writer_width}, st);
        std::vector<double> committed(old.initial.begin(), old.initial.end()), y(V);
        auto history = old.history;
        op::GdnDeferredFoldRows desc{};
        const std::array counts{writer_width, 0, std::min(3, writer_width)};
        for (int b = 0; b < batch; ++b) {
            const int r = source_by_row[b], slot = current_slots[b];
            desc.row[b] = counts[b] == 0 ? op::GdnDeferredFoldRow{invalid, 0, invalid, invalid}
                                         : op::GdnDeferredFoldRow{slot, counts[b], r, writer_width};
            for (int t = 0; t < counts[b]; ++t)
                ref.advance(std::span(committed).subspan(slot * S, S), y, r * writer_width + t);
            const auto window = logical.window(r, writer_width, counts[b]);
            std::copy(window.begin(), window.end(), history.begin() + slot * 3 * C);
            std::copy(window.begin(), window.end(), next.history.begin() + b * 3 * C);
        }
        launch(desc);
        exact(std::array{0, 0, 0}, read<int>(status, st), "captured deferred status");
        const auto completed = read<float>(state, st);
        near(committed, completed, 2e-6, 2e-7, "captured deferred FP32 state");
        exact(std::span(old.initial).subspan(current_slots[1] * S, S),
              std::span(completed).subspan(current_slots[1] * S, S),
              "deferred zero accept is exact");
        exact(history, read<Bf>(conv, st), "captured deferred history");
        const Oracle after(next, m, std::array{current_width, current_width, current_width}, st);
        std::vector<double> expected(V * current_width * batch);
        for (int b = 0; b < batch; ++b) {
            for (int t = 0; t < current_width; ++t) {
                const int col = b * current_width + t;
                after.advance(std::span(committed).subspan(current_slots[b] * S, S),
                              std::span(expected).subspan(col * V, V), col);
            }
        }
        near(expected, read<Bf>(m.out, st), 0.002, 0.0002, "captured deferred output");
        require_poison(read<Bf>(stage.key.slice(3, 1, 1), st), "zero row staged key");
        require_poison(read<Bf>(stage.value.slice(3, 1, 1), st), "zero row staged value");
        require_poison(read<float>(stage.gate.slice(3, 1, 1), st), "zero row staged gate");
        std::cout << "captured deferred replay W" << writer_width << "->W" << current_width
                  << " reordered rows and zero accept OK\n";
    }
    const std::array bad{
        op::GdnDeferredFoldRow{current_slots[0], 8, 2, 1},     // accept exceeds writer width
        op::GdnDeferredFoldRow{current_slots[0], 1, batch, 1}, // out-of-range record row
        op::GdnDeferredFoldRow{invalid, 1, 2, 1},              // out-of-range destination
        op::GdnDeferredFoldRow{current_slots[1], 1, 2, 1},     // wrong in-range destination
        op::GdnDeferredFoldRow{current_slots[0], 1, 2, 9},     // width exceeds backing capacity
        op::GdnDeferredFoldRow{current_slots[0], -1, 2, 1},    // negative accept is not zero
    };
    const Inputs seed(current_width, batch);
    for (const auto& row : bad) {
        op::GdnDeferredFoldRows desc{};
        desc.row[0] = row;
        upload(state, seed.initial, st);
        upload(conv, seed.history, st);
        launch(desc);
        exact(std::array{1, 0, 0}, read<int>(status, st), "bad deferred descriptor not reported");
        exact(seed.initial, read<float>(state, st), "bad deferred descriptor wrote FP32 state");
        exact(seed.history, read<Bf>(conv, st), "bad deferred descriptor wrote history");
        require_poison(read<Bf>(stage.key, st), "bad descriptor staged key");
        require_poison(read<Bf>(stage.value, st), "bad descriptor staged value");
        require_poison(read<float>(stage.gate, st), "bad descriptor staged gate");
        require_poison(read<Bf>(m.out.slice(3, 0, 1), st), "bad deferred row ran record consumer");
    }
    std::cout << "captured W" << current_width
              << " invalid descriptors reported before writes OK\n";
}
} // namespace

int main() {
    try {
        int ordinal = 0;
        HIP_CHECK(hipGetDevice(&ordinal));
        hipDeviceProp_t props{};
        HIP_CHECK(hipGetDeviceProperties(&props, ordinal));
        if (!std::string_view(props.gcnArchName).starts_with("gfx1201") || props.warpSize != 32) {
            throw std::runtime_error("requires a wave32 gfx1201 device");
        }
        Stream stream;
        prefill(stream.s);
        std::cout << "prefill, split history, step and sigmoid gated RMSNorm OK\n";
        query_overflow(stream.s);
        deferred_graph(1, stream.s);
        deferred_graph(8, stream.s);
        for (int width = 1; width <= 8; ++width) {
            verify(1, width, width == 1, stream.s);
            verify(12, width, width == 8, stream.s);
        }
        for (int batch = 2; batch < 12; ++batch) verify(batch, 8, false, stream.s);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "qwen4_gdn_qual: " << e.what() << '\n';
        return 1;
    }
}
