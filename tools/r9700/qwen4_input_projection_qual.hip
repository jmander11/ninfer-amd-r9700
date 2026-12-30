#include "qualification_device_guard.h"

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "ninfer/ops/attn_input_proj.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/causal_conv1d_silu.h"
#include "ninfer/ops/gated_delta_net.h"
#include "ninfer/ops/gdn_gating.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ninfer/ops/gdn_replay.h"
#include "ninfer/ops/linear.h"
#include "ops/fp8_int4_kv_oracle.h"
#include "ops/r9700/linear/a16_projection.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace ninfer;
namespace op    = ninfer::ops;
using Word      = std::uint16_t;
constexpr int K = 2048, A = 9216, G = 12288, C = 8192;
constexpr double kPeakBytesPerUs = 640000.0;

float bf16(Word w) { return std::bit_cast<float>(static_cast<std::uint32_t>(w) << 16U); }

Word round_bf16(double x) {
    // Round directly from the oracle's binary64 to BF16, ties to even.
    if (x == 0.0) return std::signbit(x) ? 0x8000 : 0;
    int exp;
    const auto significand = std::nearbyint(std::frexp(std::abs(x), &exp) * 256.0);
    return static_cast<Word>((std::signbit(x) ? 0x8000 : 0) + (exp + 125) * 128 +
                             static_cast<int>(significand));
}

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

void near(double got, double ref, double atol, double rtol, const char* what) {
    if (!(std::abs(got - ref) <= atol + rtol * std::abs(ref))) {
        throw std::runtime_error(std::string(what) + ": got " + std::to_string(got) + " expected " +
                                 std::to_string(ref));
    }
}

template <typename T>
std::vector<T> read(const DeviceBuffer& b) {
    std::vector<T> result(b.size() / sizeof(T));
    b.copy_to_host(result.data(), b.size());
    return result;
}

template <typename T>
std::vector<T> payload(const artifact::Reader& reader, std::string_view name, std::size_t count) {
    const auto p = reader.payload(name).data;
    require(p.size() == count * sizeof(T), "unexpected artifact payload size");
    std::vector<T> result(count);
    std::memcpy(result.data(), p.data(), p.size());
    return result;
}

struct Parent {
    DeviceBuffer storage;
    Weight weight;
    std::span<const std::byte> bytes;
    std::vector<float> scales;
    std::array<double, 256> table{};

    Parent(const artifact::Reader& reader, std::string_view name, int rows)
        : storage(static_cast<std::size_t>(rows) * (K + sizeof(float))),
          bytes(reader.payload(name).data), scales(rows) {
        const auto offset = static_cast<std::size_t>(rows) * K;
        require(bytes.size() == storage.size(), "FP8 parent size");
        storage.copy_from_host(bytes.data(), bytes.size());
        std::memcpy(scales.data(), bytes.data() + offset, scales.size() * sizeof(float));
        weight.payload = weight.qdata = storage.data();
        weight.scales                 = static_cast<const std::byte*>(storage.data()) + offset;
        weight.payload_bytes          = storage.size();
        weight.qdata_bytes            = offset;
        weight.scale_bytes            = scales.size() * sizeof(float);
        weight.qtype                  = QType::F8E4M3_ROW_F32S;
        weight.layout                 = QuantLayout::RowScaled;
        weight.ndim                   = 2;
        weight.n = weight.shape[0] = weight.padded_shape[0] = weight.scale_ne[0] = rows;
        weight.k = weight.shape[1] = weight.padded_shape[1] = K;
        weight.scale_nb[0]                                  = sizeof(float);
        for (unsigned i = 0; i < table.size(); ++i) {
            table[i] = (i & 127U) == 127U
                           ? NAN
                           : test::fp8_int4_kv_oracle::decode_e4m3fn(static_cast<std::uint8_t>(i));
        }
    }

    double coefficient(int row, int k) const {
        // A one-term dot still sums from +0; a stored negative-zero coefficient produces +0.
        return 0.0 + table[std::to_integer<unsigned>(bytes[row * K + k])] * scales[row];
    }

    double dot(int row, int t, const std::vector<Word>& x) const {
        const auto* codes = bytes.data() + row * K;
        const auto* input = x.data() + t * K;
        double sum        = 0;
        for (int i = 0; i < K; ++i) {
            sum += (table[std::to_integer<unsigned>(codes[i])] * scales[row]) * bf16(input[i]);
        }
        return sum;
    }
};

struct Controls {
    std::vector<Word> weights;
    std::vector<float> a_log, bias;
    DeviceBuffer w, a, b;

    explicit Controls(const artifact::Reader& r)
        : weights(payload<Word>(r, "text/layers/0/gdn/a_b_projection", 64 * K)),
          a_log(payload<float>(r, "text/layers/0/gdn/a_log", 32)),
          bias(payload<float>(r, "text/layers/0/gdn/dt_bias", 32)),
          w(weights.size() * sizeof(Word)), a(32 * sizeof(float)), b(a.size()) {
        w.copy_from_host(weights.data(), w.size());
        a.copy_from_host(a_log.data(), a.size());
        b.copy_from_host(bias.data(), b.size());
    }

    double dot(int row, int t, const std::vector<Word>& x) const {
        double sum = 0;
        for (int i = 0; i < K; ++i) sum += double(bf16(x[t * K + i])) * bf16(weights[row * K + i]);
        return sum;
    }
};

struct B16 {
    DeviceBuffer dev;
    Tensor tensor;

    B16(int rows, int w, int b = 1)
        : dev(static_cast<std::size_t>(rows) * w * b * sizeof(Word)),
          tensor(dev.data(), DType::BF16, {rows, w, b}) {}

    void upload(const std::vector<Word>& words) { dev.copy_from_host(words.data(), dev.size()); }

    auto download() const { return read<Word>(dev); }
};

int basis_column(int t) { return (29 * t + 43) % K; }

std::vector<Word> activation(int tokens, bool basis = false) {
    std::vector<Word> x(K * tokens);
    std::uint32_t state = 0x35b2048;
    for (auto& v : x) {
        state = state * 1664525U + 1013904223U;
        if (!basis) v = round_bf16(double(static_cast<int>(state >> 20U) - 2048) / 4096.0);
    }
    if (basis)
        for (int t = 0; t < tokens; ++t) x[t * K + basis_column(t)] = 0x3f80;
    return x;
}

std::vector<int> columns(int tokens) {
    if (tokens <= 96) {
        std::vector<int> all;
        for (int i = 0; i < tokens; ++i) all.push_back(i);
        return all;
    }
    return {0, 1, 2, 15, 16, 31, 32, 63, 64, 95, 96, tokens / 2, tokens - 1};
}

std::vector<int> rows(int extent, bool all) {
    std::vector<int> result;
    const int step = all ? 1 : extent / 64 + 1;
    for (int i = 0; i < extent - 1; i += step) result.push_back(i);
    result.push_back(extent - 1);
    return result;
}

void check_controls(const Controls& ctl, const Tensor& x, const std::vector<Word>& host_x,
                    hipStream_t s) {
    const int t = x.ne[1];
    DeviceBuffer ab(64 * t * sizeof(float)), g(ab.size() / 2), beta(g.size());
    const Tensor w(ctl.w.data(), DType::BF16, {K, 64});
    const Tensor log(ctl.a.data(), DType::FP32, {32}), bias(ctl.b.data(), DType::FP32, {32});
    Tensor packed(ab.data(), DType::FP32, {64, t});
    Tensor decay(g.data(), DType::FP32, {32, t}), update(beta.data(), DType::FP32, {32, t});
    op::bf16_projection(x, w, packed, s);
    op::gdn_gating_packed(packed, log, bias, decay, update, s);
    HIP_CHECK(hipStreamSynchronize(s));
    const auto av = read<float>(ab), gv = read<float>(g), bv = read<float>(beta);
    for (int col : columns(t))
        for (int h = 0; h < 32; ++h) {
            const auto a_ref = ctl.dot(h, col, host_x), b_ref = ctl.dot(h + 32, col, host_x);
            near(av[64 * col + h], a_ref, 2e-5, 3e-5, "control a FP32");
            near(av[64 * col + h + 32], b_ref, 2e-5, 3e-5, "control b FP32");
            near(gv[32 * col + h],
                 -std::exp(double(ctl.a_log[h])) * std::log1p(std::exp(a_ref + ctl.bias[h])), 2e-5,
                 3e-5, "gdn decay");
            near(bv[32 * col + h], sigmoid(b_ref), 2e-5, 3e-5, "gdn update");
        }
}

// Baseline materializes the unsplit S3a linear output, then repacks in one coalesced
// pass. Used only for timing, not as the numerical oracle.
struct Split {
    Word* ptr[4];
    int rows[4];
};

__global__ void repack(const Word* packed, int stride, Split split) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    Word value    = packed[col * stride + row];
    int offset    = row;
    for (int i = 0; i < 4; ++i) {
        if (offset < split.rows[i]) {
            split.ptr[i][col * split.rows[i] + offset] = value;
            return;
        }
        offset -= split.rows[i];
    }
}

void split_parent(const Tensor& y, std::span<const Tensor> outputs, hipStream_t s) {
    Split args{};
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        args.ptr[i]  = static_cast<Word*>(outputs[i].data);
        args.rows[i] = outputs[i].ne[0];
    }
    hipLaunchKernelGGL(repack, dim3(y.ne[0] / 256, y.ne[1]), dim3(256), 0, s,
                       static_cast<const Word*>(y.data), y.ne[0], args);
    HIP_CHECK(hipGetLastError());
}

template <class Call>
double median_us(Call call, int tokens, hipStream_t s) {
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    const int repeats = tokens <= 96 ? 25 : (tokens <= 1000 ? 10 : 5);
    for (int r = 0; r < repeats; ++r) call(r % 5);
    std::array<float, 7> measures{};
    for (auto& elapsed : measures) {
        HIP_CHECK(hipEventRecord(start, s));
        for (int r = 0; r < repeats; ++r) call(r % 5);
        HIP_CHECK(hipEventRecord(stop, s));
        HIP_CHECK(hipEventSynchronize(stop));
        HIP_CHECK(hipEventElapsedTime(&elapsed, start, stop));
    }
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipEventDestroy(start));
    std::sort(measures.begin(), measures.end());
    return measures[3] * 1000.0 / repeats;
}

void timing(const char* name, int n, int t, double base, double fused, double staged = 0) {
    // Effective minimum traffic: one weight/activation/output pass and, for GDN, taps.
    // This is not a measured DRAM byte count and excludes state and transient traffic.
    const double bytes = n * (K + sizeof(float)) + double(t) * (K + n) * sizeof(Word) +
                         (n == G ? C * 4 * sizeof(Word) : 0);
    std::cout << "timing " << name << " T=" << t << " baseline_us=" << base << " fused_us=" << fused
              << " speedup=" << base / fused
              << " baseline_min_BW_pct=" << 100 * bytes / base / kPeakBytesPerUs
              << " fused_min_BW_pct=" << 100 * bytes / fused / kPeakBytesPerUs;
    if (staged > 0) std::cout << " staged_us=" << staged;
    std::cout << '\n';
}

void attention(std::span<const Parent> weights, int t, bool measure, hipStream_t s) {
    const auto& parent = weights.front();
    auto host          = activation(t);
    B16 x(K, t), q(4096, t), k(512, t), gate(4096, t), v(512, t);
    x.upload(host);
    const auto run = [&](int layer) {
        op::attn_input_proj(x.tensor, weights[layer].weight, q.tensor, gate.tensor, k.tensor,
                            v.tensor, s);
    };
    run(0);
    HIP_CHECK(hipStreamSynchronize(s));
    int offset = 0;
    for (const auto* plane : {&q, &k, &gate, &v}) {
        const auto got = plane->download();
        const int n    = plane->tensor.ne[0];
        for (int col : columns(t))
            for (int row : rows(n, t == 1))
                near(bf16(got[col * n + row]), parent.dot(offset + row, col, host), 3e-5, 0.004,
                     "attention Q/K/gate/V physical split");
        offset += n;
    }
    std::cout << "attention FP64 pass T=" << t << '\n';
    if (!measure) return;
    B16 packed(A, t);
    const Tensor out[]{q.tensor, k.tensor, gate.tensor, v.tensor};
    r9700_qualification::device_guard().check("before attention timing");
    double base = median_us(
        [&](int layer) {
            op::linear(x.tensor, weights[layer].weight, packed.tensor, s);
            split_parent(packed.tensor, out, s);
        },
        t, s);
    timing("attention", A, t, base, median_us(run, t, s));
}

struct Gdn {
    std::vector<Parent> weights;
    B16 taps{C, 4};
    std::vector<Word> host_taps;

    Gdn(const artifact::Reader& r, bool measure)
        : host_taps(payload<Word>(r, "text/layers/0/gdn/convolution", C * 4)) {
        for (int layer : {0, 1, 2, 4, 5}) {
            weights.emplace_back(
                r, "text/layers/" + std::to_string(layer) + "/gdn/query_key_value_z", G);
            if (!measure) break;
        }
        taps.upload(host_taps);
    }
};

std::vector<Word> history(int slots) {
    std::vector<Word> init(C * 3 * slots);
    for (unsigned i = 0; i < init.size(); ++i)
        init[i] = round_bf16(double(static_cast<int>((i * 541U + i / C * 37U) % 491U) - 245) / 512);
    return init;
}

void prefill(const Gdn& g, const Controls& ctl, int t, bool measure, hipStream_t s) {
    const auto host = activation(t);
    const auto init = history(1);
    B16 x(K, t), h(C, 3), q(2048, t), k(2048, t), v(4096, t), z(4096, t);
    x.upload(host);
    h.upload(init);
    WorkspaceArena scratch(
        std::max<std::size_t>(256, op::gdn_input_proj_conv_workspace_capacity_bytes(t)));
    const auto& parent = g.weights.front();
    const auto run     = [&](int layer) {
        op::gdn_input_proj_conv(x.tensor, g.weights[layer].weight, g.taps.tensor, h.tensor,
                                q.tensor, k.tensor, v.tensor, z.tensor, scratch, s);
    };
    run(0);
    HIP_CHECK(hipStreamSynchronize(s));
    const auto w = h.download();
    int range    = 0;
    for (const auto* plane : {&q, &k, &v, &z}) {
        const auto got = plane->download();
        const int n    = plane->tensor.ne[0];
        for (int row : rows(n, t <= 2)) {
            const auto c = row + range;
            for (int col : columns(t)) {
                double ref = parent.dot(c, col, host);
                if (c < C) {
                    // Predecessors cross a represented BF16 history boundary. Current
                    // projected value is evaluated in FP64; its private cast is not assumed.
                    ref *= bf16(g.host_taps[3 * C + c]);
                    for (int j = 0; j < 3; ++j) {
                        const int p = col - 3 + j;
                        const Word past =
                            p < 0 ? init[(p + 3) * C + c] : round_bf16(parent.dot(c, p, host));
                        ref += bf16(g.host_taps[j * C + c]) * double(bf16(past));
                    }
                    ref *= sigmoid(ref);
                }
                near(bf16(got[col * n + row]), ref, 0.0002, 0.009, "GDN prefill Q/K/V/Z");
            }
            if (c < C)
                for (int j = 0; j < 3; ++j) {
                    const int p = t - 3 + j;
                    if (p < 0)
                        require(w[j * C + c] == init[(p + 3) * C + c], "prefill left history");
                    else
                        near(bf16(w[j * C + c]), parent.dot(c, p, host), 3e-5, 0.004,
                             "prefill new history");
                }
        }
        range += n;
    }
    check_controls(ctl, x.tensor, host, s);
    std::cout << "GDN prefill and controls FP64 pass T=" << t << '\n';
    if (!measure) return;
    B16 packed(G, t);
    DeviceBuffer decode_stage(t == 1 ? C * sizeof(Word) : 0);
    // Use the same intermediate address as the composed route when it stages Q|K|V.
    const Tensor qkv(t == 1 ? decode_stage.data() : scratch.base(), DType::BF16, {C, t});
    const Tensor outs[]{qkv, z.tensor};
    const auto separate_conv = [&] {
        op::causal_conv1d_silu_split(qkv, g.taps.tensor, h.tensor, q.tensor, k.tensor, v.tensor, s);
    };
    r9700_qualification::device_guard().check("before GDN prefill timing");
    const double base = median_us(
        [&](int layer) {
            op::linear(x.tensor, g.weights[layer].weight, packed.tensor, s);
            split_parent(packed.tensor, outs, s);
            separate_conv();
        },
        t, s);
    const double staged = median_us(
        [&](int layer) {
            op::r9700::linear::fp8_a16_projection(x.tensor, g.weights[layer].weight, outs, s);
            separate_conv();
        },
        t, s);
    timing("GDN-prefill", G, t, base, median_us(run, t, s), staged);
}

// Independent BF16 history oracle: take the last three words of history || accepted projection.
void history_tail(std::span<Word> out, std::span<const Word> initial, int source, int destination,
                  int first_col, int accepted, const auto& project) {
    for (int tap = 0; tap < 3; ++tap) {
        const int j = accepted - 3 + tap;
        for (int c = 0; c < C; ++c) {
            out[(destination * 3 + tap) * C + c] = j < 0 ? initial[(source * 3 + j + 3) * C + c]
                                                         : round_bf16(project(c, first_col + j));
        }
    }
}

void check_packed_outputs(const Gdn& g, const std::array<const B16*, 4>& planes,
                          std::span<const Word> initial, std::span<const int> slots,
                          std::span<const int> valid, const auto& project, bool basis) {
    const int w = planes.front()->tensor.ne[1];
    int offset  = 0;
    for (const auto* plane : planes) {
        const int n    = plane->tensor.ne[0];
        const auto got = plane->download();
        for (int row : rows(n, basis || w == 1))
            for (std::size_t lane = 0; lane < slots.size(); ++lane) {
                const int c     = offset + row;
                const int first = static_cast<int>(lane) * w;
                for (int j = 0; j < w; ++j) {
                    const Word word = got[(first + j) * n + row];
                    if (c < C && j >= valid[lane]) {
                        require(word == 0, "invalid Q/K/V tail is not zero");
                        continue;
                    }
                    const double current = project(c, first + j);
                    if (c >= C && basis) {
                        require(word == round_bf16(current),
                                "Z bypass, including invalid tails, not exact");
                        continue;
                    }
                    double ref = current;
                    if (c < C) {
                        ref *= bf16(g.host_taps[3 * C + c]);
                        for (int tap = 0; tap < 3; ++tap) {
                            const int p         = j - 3 + tap;
                            const Word previous = p < 0 ? initial[(slots[lane] * 3 + p + 3) * C + c]
                                                        : round_bf16(project(c, first + p));
                            ref += double(bf16(g.host_taps[tap * C + c])) * bf16(previous);
                        }
                        ref *= sigmoid(ref);
                    }
                    near(bf16(word), ref, basis ? 2e-5 : 2e-4, 0.009, "GDN Q/K/V/Z FP64 oracle");
                }
            }
        offset += n;
    }
}

void chunk_handoff(const Gdn& g, hipStream_t s) {
    constexpr int first = 13, tokens = first + 1; // second convolution tile is partial
    B16 x(K, tokens), h(C, 3), q(2048, tokens), k(2048, tokens), v(4096, tokens), z(4096, tokens);
    const auto init    = history(1);
    const auto& parent = g.weights.front();
    WorkspaceArena ws(op::gdn_input_proj_conv_workspace_capacity_bytes(first));
    for (bool basis : {true, false}) {
        const auto host = activation(tokens, basis);
        x.upload(host);
        h.upload(init);
        const auto chunk = [&](int begin, int width) {
            auto qs = q.tensor.slice(1, begin, width), ks = k.tensor.slice(1, begin, width);
            auto vs = v.tensor.slice(1, begin, width), zs = z.tensor.slice(1, begin, width);
            op::gdn_input_proj_conv(x.tensor.slice(1, begin, width), parent.weight, g.taps.tensor,
                                    h.tensor, qs, ks, vs, zs, ws, s);
        };
        chunk(0, first);
        chunk(first, 1); // consume the tiled chunk's published history on the same stream
        HIP_CHECK(hipStreamSynchronize(s));
        const auto project = [&](int row, int col) {
            return basis ? parent.coefficient(row, basis_column(col)) : parent.dot(row, col, host);
        };
        check_packed_outputs(g, {&q, &k, &v, &z}, init, std::array{0}, std::array{tokens}, project,
                             basis);
        if (basis) {
            auto expected = init;
            history_tail(expected, init, 0, 0, 0, tokens, project);
            require(expected == h.download(), "tiled to fused T1 BF16 history handoff");
        }
    }
    std::cout << "GDN tiled T13 -> fused T1 handoff FP64 and exact history pass\n";
}

// Inspect the captured stream, not just the output: invalid calls must enqueue no nodes.
void rejected_without_work(const auto& call, hipStream_t s, const char* label) {
    HIP_CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    bool rejected = false;
    try {
        call();
    } catch (const std::invalid_argument&) { rejected = true; }
    hipGraph_t graph{};
    HIP_CHECK(hipStreamEndCapture(s, &graph));
    std::size_t nodes = 0;
    HIP_CHECK(hipGraphGetNodes(graph, nullptr, &nodes));
    HIP_CHECK(hipGraphDestroy(graph));
    require(rejected && nodes == 0, label);
}

void prefixes(const Gdn& g, int w, int b, bool measure, hipStream_t s) {
    const int tokens = w * b, pool_slots = b + 2 * tokens + 1;
    const auto host = activation(tokens, true); // single-term dots give exact BF16 oracle words
    const auto init = history(pool_slots);
    B16 x(K, w, b), h(C, 3, pool_slots), q(2048, w, b), k(2048, w, b), v(4096, w, b), z(4096, w, b),
        record(C, w, b);
    x.upload(host);
    h.upload(init);
    std::vector<int> slots(b), bases(b), valid(b);
    DeviceBuffer ids(slots.size() * sizeof(int)), dst(ids.size()), counts(ids.size());
    const auto set_selectors = [&](bool replay) {
        for (int lane = 0; lane < b; ++lane) {
            slots[lane]    = replay ? (w == 1 ? b + 1 + lane : lane) : b - lane;
            const int base = replay ? b + 1 + tokens + (b - 1 - lane) * w : b + 1 + lane * w;
            bases[lane]    = w == 1 ? slots[lane] : base;
            valid[lane]    = replay ? 1 + lane % w : w - lane % w;
        }
        ids.copy_from_host(slots.data(), ids.size());
        dst.copy_from_host(bases.data(), dst.size());
        counts.copy_from_host(valid.data(), counts.size());
    };
    set_selectors(false);
    Tensor si(ids.data(), DType::I32, {b}), ds(dst.data(), DType::I32, {b}),
        vc(counts.data(), DType::I32, {b});
    WorkspaceArena ws(
        std::max<std::size_t>(256, op::gdn_input_proj_conv_workspace_capacity_bytes(tokens)));
    const auto& parent = g.weights.front();
    const auto run     = [&](int layer) {
        op::gdn_input_proj_conv_record(x.tensor, g.weights[layer].weight, g.taps.tensor, h.tensor,
                                       vc, si, record.tensor, q.tensor, k.tensor, v.tensor,
                                       z.tensor, s);
    };
    run(0);
    HIP_CHECK(hipStreamSynchronize(s));
    require(init == h.download(), "record changed source history");
    const auto raw     = record.download();
    const auto project = [&](int row, int col) {
        return parent.coefficient(row, basis_column(col));
    };
    check_packed_outputs(g, {&q, &k, &v, &z}, init, slots, valid, project, true);
    for (int lane = 0; lane < b; ++lane)
        for (int j = 0; j < valid[lane]; ++j) {
            const int col = lane * w + j;
            for (int c = 0; c < C; ++c) {
                require(raw[col * C + c] == round_bf16(project(c, col)),
                        "record BF16 word mismatch");
            }
        }
    if (b == 1 && (w == 1 || w == 8)) {
        const auto try_record = [&](Tensor& r, Tensor& query) {
            op::gdn_input_proj_conv_record(x.tensor, parent.weight, g.taps.tensor, h.tensor, vc, si,
                                           r, query, k.tensor, v.tensor, z.tensor, s);
        };
        auto overlap = q.tensor;
        overlap.data = record.tensor.data;
        rejected_without_work([&] { try_record(record.tensor, overlap); }, s,
                              "overlap enqueued work");
        DeviceBuffer unaligned(record.dev.size() + sizeof(Word));
        auto bad_record = record.tensor, bad_query = q.tensor;
        bad_record.data = bad_query.data = static_cast<std::byte*>(unaligned.data()) + sizeof(Word);
        rejected_without_work([&] { try_record(bad_record, q.tensor); }, s,
                              "unaligned record accepted");
        rejected_without_work([&] { try_record(record.tensor, bad_query); }, s,
                              "unaligned Q accepted");
    }
    DecodeGraphDefinition definition;
    definition.capture(s, [&] {
        op::gdn_input_proj_conv_snapshot(x.tensor, parent.weight, g.taps.tensor, h.tensor, vc, si,
                                         w == 1 ? si : ds, q.tensor, k.tensor, v.tensor, z.tensor,
                                         ws, s);
    });
    DecodeGraphExecutable graph;
    graph.instantiate(definition);
    auto before = init;
    for (int replay = 0; replay < 2; ++replay) {
        if (replay == 1) set_selectors(true); // W=1 can only change slots, not valid counts.
        graph.launch(s);
        HIP_CHECK(hipStreamSynchronize(s));
        check_packed_outputs(g, {&q, &k, &v, &z}, before, slots, valid, project, true);
        auto expected = before;
        for (int lane = 0; lane < b; ++lane)
            for (int j = 0; j < valid[lane]; ++j) {
                history_tail(expected, before, slots[lane], bases[lane] + j, lane * w, j + 1,
                             project);
            }
        require(h.download() == expected, "snapshot slots or BF16 history order not exact");
        before = std::move(expected);
    }
    std::cout << "GDN prefix oracle, exact histories and snapshot graph relaunch pass W=" << w
              << " B=" << b << '\n';
    if (!measure || tokens == 12) return;
    set_selectors(false);
    x.upload(activation(tokens));
    h.upload(init);
    B16 packed(G, tokens), qkv(C, w, b);
    auto qkv_flat     = qkv.tensor.view({C, tokens});
    auto z_flat       = z.tensor.view({4096, tokens});
    const auto flat_x = x.tensor.view({K, tokens});
    const Tensor planes[]{qkv_flat, z_flat};
    const auto separate_conv = [&] {
        op::causal_conv1d_silu_split_record(qkv.tensor, g.taps.tensor, h.tensor, vc, si,
                                            record.tensor, q.tensor, k.tensor, v.tensor, s);
    };
    r9700_qualification::device_guard().check("before GDN record timing");
    const double base = median_us(
        [&](int layer) {
            op::linear(flat_x, g.weights[layer].weight, packed.tensor, s);
            split_parent(packed.tensor, planes, s);
            separate_conv();
        },
        tokens, s);
    const double staged = median_us(
        [&](int layer) {
            op::r9700::linear::fp8_a16_projection(flat_x, g.weights[layer].weight, planes, s);
            separate_conv();
        },
        tokens, s);
    timing("GDN-record", G, tokens, base, median_us(run, tokens, s), staged);
}

void fold_projected_history(const Gdn& g, hipStream_t s) {
    constexpr int layers = 30, layer = layers - 1, w = 8, b = 5, slots = b + 1;
    constexpr int d = 128, qk_heads = 16, value_heads = 32;
    constexpr std::array ids{3, 5, 1, 4, 2}, valid{8, 6, 5, 4, 8}, accepted{0, 1, 2, 4, 8};
    LayoutBuilder layout;
    const auto records =
        plan_gdn_replay_records(layout, {layers, b, w, C, qk_heads, value_heads, d, d});
    const auto states =
        plan_linear_attention_state_pool(layout, {layers, C, 3, value_heads, d, d, slots});
    DeviceArena arena(layout.finish());
    const auto storage = arena.alloc_bytes(layout.finish());
    const GdnReplayRecords bank(storage, records);
    LinearAttentionStatePool pool(storage, states);
    auto rec        = bank.layer(layer, b);
    const auto init = history(slots);
    // Only the tested layer has nonzero inputs. The other layers are inert but fully backed
    // because the committed fold always has a real all-layer bank and state pool.
    for (const auto& t : {bank.conv, bank.key, bank.value, bank.gate})
        HIP_CHECK(hipMemsetAsync(t.data, 0, t.bytes(), s));
    for (int i = 0; i < layers; ++i) {
        HIP_CHECK(hipMemsetAsync(pool.recurrent[i].data, 0, pool.recurrent[i].bytes(), s));
        if (i != layer) HIP_CHECK(hipMemsetAsync(pool.conv[i].data, 0, pool.conv[i].bytes(), s));
    }
    HIP_CHECK(hipMemsetAsync(rec.conv.data, 0x55, rec.conv.bytes(), s));
    HIP_CHECK(hipMemcpyAsync(pool.conv[layer].data, init.data(), pool.conv[layer].bytes(),
                             hipMemcpyHostToDevice, s));
    B16 x(K, w, b), q(2048, w, b), k(2048, w, b), v(4096, w, b), z(4096, w, b), out(4096, w, b);
    x.upload(activation(w * b, true));
    DeviceBuffer selectors(sizeof(ids)), counts(sizeof(valid));
    DeviceBuffer decay(value_heads * w * b * sizeof(float)), beta(decay.size());
    selectors.copy_from_host(ids.data(), selectors.size());
    counts.copy_from_host(valid.data(), counts.size());
    const Tensor si(selectors.data(), DType::I32, {b}), vc(counts.data(), DType::I32, {b});
    const Tensor gt(decay.data(), DType::FP32, {value_heads, w, b});
    const Tensor bt(beta.data(), DType::FP32, {value_heads, w, b});
    HIP_CHECK(hipMemsetAsync(decay.data(), 0, decay.size(), s));
    HIP_CHECK(hipMemsetAsync(beta.data(), 0, beta.size(), s));
    const auto& parent = g.weights.front();
    op::gdn_input_proj_conv_record(x.tensor, parent.weight, g.taps.tensor, pool.conv[layer], vc, si,
                                   rec.conv, q.tensor, k.tensor, v.tensor, z.tensor, s);
    auto y = out.tensor.view({d, value_heads, w, b});
    op::gated_delta_net_replay_record(
        q.tensor.view({d, qk_heads, w, b}), k.tensor.view({d, qk_heads, w, b}),
        v.tensor.view({d, value_heads, w, b}), gt, bt, 1.0F / std::sqrt(float(d)),
        pool.recurrent[layer], vc, si, rec.key, rec.value, rec.gate, y, s);
    const auto read_history = [&] {
        std::vector<Word> words(init.size());
        HIP_CHECK(hipMemcpyAsync(words.data(), pool.conv[layer].data, pool.conv[layer].bytes(),
                                 hipMemcpyDeviceToHost, s));
        HIP_CHECK(hipStreamSynchronize(s));
        return words;
    };
    require(read_history() == init, "projected verify modified checkpoint before commit");
    auto expected = init;
    std::array<op::GdnReplayFoldRow, b> rows{};
    const auto project = [&](int row, int col) {
        return parent.coefficient(row, basis_column(col));
    };
    for (int lane = 0; lane < b; ++lane) {
        rows[lane] = {.linear_state_slot = ids[lane], .commit_columns = accepted[lane]};
        history_tail(expected, init, ids[lane], ids[lane], lane * w, accepted[lane], project);
    }
    op::gdn_replay_fold(bank, pool.all_layers_view(), rows, s);
    require(read_history() == expected, "committed projected replay BF16 history mismatch");
    std::cout << "GDN projected record -> committed replay fold exact history pass (W8/B5 accepts "
                 "0,1,2,4,8)\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        constexpr auto usage = "ninfer_r9700_qwen4_input_projection_qual ARTIFACT [--timing]";
        if (argc == 2 && std::string_view(argv[1]) == "--help") {
            std::cout << usage << '\n';
            return 0;
        }
        require(argc == 2 || (argc == 3 && std::string_view(argv[2]) == "--timing"), usage);
        const artifact::Reader reader(argv[1]);
        require(reader.identity().model_id == "qwen4-35b-a3b" &&
                    reader.identity().weights_id == "nvfp4-fp8",
                "expected Qwen4 AMD artifact");
        require(::setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 1) == 0 &&
                    ::setenv("HSA_USE_SVM", "1", 1) == 0,
                "configure host memory policy");
        auto& guard = r9700_qualification::device_guard();
        const DeviceContext device(guard.select());
        // Five-layer timing rings exceed the R9700's combined L2/Infinity cache.
        const bool timing = argc == 3;
        std::vector<Parent> attn;
        for (int layer : {3, 7, 11, 15, 19}) {
            attn.emplace_back(
                reader, "text/layers/" + std::to_string(layer) + "/attention/query_key_gate_value",
                A);
            if (!timing) break;
        }
        Gdn gdn(reader, timing);
        Controls ctl(reader);
        for (int t : {1, 2, 4, 8, 96, 1000, 4096, 16384}) {
            const bool measure = timing && t != 2 && t != 16384;
            attention(attn, t, measure, device.stream);
            prefill(gdn, ctl, t, measure, device.stream);
            guard.check("after input projection point");
        }
        chunk_handoff(gdn, device.stream);
        for (auto wb : {std::array{1, 1}, std::array{1, 12}, std::array{4, 1}, std::array{8, 1},
                        std::array{8, 12}})
            prefixes(gdn, wb[0], wb[1], timing, device.stream);
        std::cout << "GDN fused/staged overlapping and unaligned operands rejected without work\n";
        fold_projected_history(gdn, device.stream);
        guard.check("after projected prefix oracle");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
