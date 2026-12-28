#include "targets/qwen4_35b_a3b/ple_fixture.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/ple.h"
#include "targets/qwen4/impl/runtime/ple_feeder_upload.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <random>
#include <thread>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::targets::qwen4;
using qwen4_ple_test::check;

namespace {
// Check the fence at event destruction, before a blocking hipHostFree could hide its absence.
bool check_upload_destruction = false;
bool destroyed_pending_event  = false;
std::atomic<bool>* wait_probe = nullptr;
} // namespace

extern "C" hipError_t __real_hipEventSynchronize(hipEvent_t);

extern "C" hipError_t __wrap_hipEventSynchronize(hipEvent_t event) {
    if (wait_probe && hipEventQuery(event) == hipErrorNotReady) { wait_probe->store(true); }
    return __real_hipEventSynchronize(event);
}

extern "C" hipError_t __real_hipEventDestroy(hipEvent_t);

extern "C" hipError_t __wrap_hipEventDestroy(hipEvent_t event) {
    if (check_upload_destruction && hipEventQuery(event) != hipSuccess) {
        destroyed_pending_event = true;
    }
    return __real_hipEventDestroy(event);
}

namespace {

using Word      = std::uint16_t;
constexpr int H = 2048, C = 8192, L = 9;

float widen(Word x) { return std::bit_cast<float>(std::uint32_t{x} << 16); }

Word rounded(double x) {
    const auto u     = std::bit_cast<std::uint32_t>(static_cast<float>(x));
    const auto upper = u >> 16;
    const auto tail  = u & 0xffff;
    return static_cast<Word>(upper + (tail > 0x8000 || (tail == 0x8000 && (upper & 1))));
}

template <class T>
DeviceBuffer put(const std::vector<T>& src) {
    DeviceBuffer out(src.size() * sizeof(T));
    out.copy_from_host(src.data(), out.size());
    return out;
}

template <class T>
std::vector<T> get(const DeviceBuffer& source) {
    std::vector<T> out(source.size() / sizeof(T));
    source.copy_to_host(out.data(), source.size());
    return out;
}

struct Projection {
    int n;
    std::vector<Word> weights;

    explicit Projection(int size) : n(size), weights(static_cast<std::size_t>(size) * H) {
        for (int row = 0; row < n; ++row) {
            for (int term = 0; term < 12; ++term) {
                weights[row * H + index(row, term)] =
                    rounded(((row + term * 59) % 73 - 36) / 128.0);
            }
        }
    }

    static int index(int row, int term) { return (row * 193 + term * 313) % H; }

    double dot(int row, const Word* x) const {
        double result = 0;
        for (int term = 0; term < 12; ++term) {
            const int d = index(row, term);
            result += double(widen(weights[row * H + d])) * widen(x[d]);
        }
        return result;
    }
};

struct Model {
    Projection key{C}, value{H};
    std::vector<Word> kg, qg, cg, taps;
    DeviceBuffer d_key, d_value, d_kg, d_qg, d_cg, d_taps;
    PleWeights weights;

    Model() : kg(C), qg(C), cg(C), taps(C * 4) {
        std::mt19937 rng(84);
        const auto fill = [&](auto& v, double unit) {
            for (auto& x : v) { x = rounded((static_cast<int>(rng() % 241) - 120) * unit); }
        };
        fill(kg, 1.0 / 512);
        fill(qg, 1.0 / 512);
        fill(cg, 1.0 / 512);
        fill(taps, 1.0 / 1024);
        d_key   = put(key.weights);
        d_value = put(value.weights);
        d_kg    = put(kg);
        d_qg    = put(qg);
        d_cg    = put(cg);
        d_taps  = put(taps);
        weights = {Tensor(d_kg.data(), DType::BF16, {C}), Tensor(d_qg.data(), DType::BF16, {C}),
                   Tensor(d_cg.data(), DType::BF16, {C}),
                   Tensor(d_taps.data(), DType::BF16, {4, C})};
    }
};

void fill_rows(std::vector<std::uint8_t>& rows) {
    constexpr std::array<Word, 6> scales{0, 0x0001, 0x1c00, 0x2003, 0x240d, 0x282f};
    std::mt19937 rng(675);
    for (std::size_t r = 0; r < rows.size() / 130; ++r) {
        const auto s      = scales[r % scales.size()];
        rows[r * 130]     = static_cast<std::uint8_t>(s);
        rows[r * 130 + 1] = static_cast<std::uint8_t>(s >> 8);
        for (int j = 0; j < 128; ++j) {
            rows[r * 130 + 2 + j] = static_cast<std::uint8_t>(static_cast<int>(rng() % 255) - 127);
        }
    }
}

std::vector<Word> decode_reference(std::span<const std::uint8_t> rows) {
    std::vector<Word> output(rows.size() / 130 * 128);
    for (std::size_t r = 0; r < rows.size() / 130; ++r) {
        const int s   = rows[r * 130] + 256 * rows[r * 130 + 1];
        const int exp = (s >> 10) & 31;
        check(exp != 31, "expected finite table scale");
        const double magnitude = std::ldexp((s & 1023) + (exp ? 1024 : 0), (exp ? exp : 1) - 25);
        const double scale     = s & 0x8000 ? -magnitude : magnitude;
        for (int j = 0; j < 128; ++j) {
            const int byte      = rows[r * 130 + 2 + j];
            output[r * 128 + j] = rounded(scale * (byte < 128 ? byte : byte - 256));
        }
    }
    return output;
}

// Compare the represented projection outputs to independent FP64 dots. Injection's reference
// inputs are those same dots cast to FP32, not read back from the GPU.
void check_projection(const Projection& matrix, const std::vector<Word>& embedding,
                      const DeviceBuffer& device) {
    const auto output = get<float>(device);
    for (std::size_t i = 0; i < output.size(); ++i) {
        const auto dot =
            matrix.dot(static_cast<int>(i % matrix.n), embedding.data() + i / matrix.n * H);
        check(std::abs(output[i] - dot) <= 1e-6 + 2e-6 * std::abs(dot),
              "FP32 projection vs FP64 dot");
    }
}

// The convolution reads a complete logical timeline, not the GPU's chunk/workspace shape.
void oracle(const Model& model, const Word* embedding, const Word* input, int count,
            const Word* initial, Word* out, Word* published, bool snapshots) {
    std::vector<Word> timeline(static_cast<std::size_t>(L + count) * C);
    for (int j = 0; j < L; ++j) {
        for (int c = 0; c < C; ++c) { timeline[j * C + c] = initial[c * L + j]; }
    }
    for (int j = 0; j < count; ++j) {
        const Word* emb = embedding + j * H;
        std::array<double, H> value{};
        for (int d = 0; d < H; ++d) { value[d] = static_cast<float>(model.value.dot(d, emb)); }
        for (int s = 0; s < 4; ++s) {
            const int base = s * H;
            std::array<double, H> key{}, query{}, gated{};
            double sum_k = 0, sum_q = 0;
            for (int d = 0; d < H; ++d) {
                key[d]   = static_cast<float>(model.key.dot(base + d, emb));
                query[d] = widen(input[j * C + base + d]);
                sum_k += key[d] * key[d];
                sum_q += query[d] * query[d];
            }
            const double rms_k = std::sqrt(sum_k / H + 1e-6), rms_q = std::sqrt(sum_q / H + 1e-6);
            double dot = 0;
            for (int d = 0; d < H; ++d) {
                dot += (key[d] / rms_k * (1 + widen(model.kg[base + d]))) *
                       (query[d] / rms_q * (1 + widen(model.qg[base + d])));
            }
            dot /= std::sqrt(double(H));
            const double signed_sqrt =
                dot == 0 ? 0 : std::copysign(std::sqrt(std::max(std::abs(dot), 1e-6)), dot);
            double sum_g = 0;
            for (int d = 0; d < H; ++d) {
                gated[d] = value[d] / (1 + std::exp(-signed_sqrt));
                sum_g += gated[d] * gated[d];
            }
            const double rms_g = std::sqrt(sum_g / H + 1e-6);
            for (int d = 0; d < H; ++d) {
                const int c               = base + d;
                timeline[(L + j) * C + c] = rounded(gated[d] / rms_g * (1 + widen(model.cg[c])));
                double conv               = 0;
                for (int tap = 0; tap < 4; ++tap) {
                    conv += double(widen(model.taps[c * 4 + tap])) *
                            widen(timeline[(j + tap * 3) * C + c]);
                }
                out[j * C + c] = rounded(query[d] + gated[d] + conv / (1 + std::exp(-conv)));
            }
        }
        if (snapshots || j == count - 1) {
            auto* dst = published + (snapshots ? j * C * L : 0);
            for (int c = 0; c < C; ++c) {
                for (int q = 0; q < L; ++q) { dst[c * L + q] = timeline[(j + 1 + q) * C + c]; }
            }
        }
    }
}

struct Error {
    double max_abs = 0;

    void compare(Word got, Word want, bool unchanged, bool history) {
        if (unchanged) {
            check(got == want, "modified padding or unpublished state");
            return;
        }
        const double ref = widen(want), diff = std::abs(widen(got) - ref);
        max_abs = std::max(max_abs, diff);
        check(diff <= std::abs(ref) * 0.008 + (history ? 1e-6 : 1.4e-3),
              history ? "FP64 snapshot oracle" : "FP64 residual oracle");
    }
};

void panel(const Model& model, int width, int batch, bool snapshots, hipStream_t stream,
           NgramTable* table = nullptr) {
    const int t = width * batch, bank = snapshots ? 1 + width : 1, slots = batch * bank;
    const auto columns = static_cast<std::size_t>(t);
    std::vector<std::uint8_t> rows(columns * 2080);
    std::vector<Word> residual(columns * C), states(static_cast<std::size_t>(slots) * L * C);
    std::mt19937 rng(891);
    for (auto& x : residual) { x = rounded((static_cast<int>(rng() % 401) - 200) / 256.0); }
    for (auto& x : states) { x = rounded((static_cast<int>(rng() % 123) - 61) / 256.0); }
    auto expected = residual, expected_states = states;
    std::vector<int> initial(batch), valid(batch, width), accepted(batch, width);
    std::vector<bool> written(slots);
    std::vector<Word> staged(static_cast<std::size_t>(snapshots ? width : 1) * C * L);
    // Walk the bank as a ring, independently of the device modulo expression.
    const auto slot_after = [bank](int slot, int advance) {
        const int first = slot / bank * bank;
        for (int i = 0; i < advance; ++i) {
            if (++slot == first + bank) { slot = first; }
        }
        return slot;
    };
    for (int b = 0; b < batch; ++b) {
        initial[b] = (batch - 1 - b) * bank + (snapshots && !table ? width - b % 3 : 0);
        if (snapshots) {
            valid[b]    = b == batch - 1 ? 0 : width - b % 3;
            accepted[b] = std::min(b % 4, valid[b]);
        }
    }
    std::optional<PleRowFeeder> feeder;
    PleRowFeeder::ProposalBatch proposal;
    if (snapshots && table) {
        feeder.emplace(*table, 1, batch, width);
        std::vector<int> lanes(batch), tokens(t);
        for (int b = 0; b < batch; ++b) { lanes[b] = batch - 1 - b; }
        for (auto& token : tokens) { token = static_cast<int>(rng() % kTokenDomain); }
        proposal = feeder->gather_proposals(lanes, tokens, width, rows, valid);
        check(std::ranges::equal(initial, proposal.initial_slots()) &&
                  std::ranges::equal(valid, proposal.valid_columns()),
              "proposal ingress mismatch");
        std::ranges::copy(proposal.initial_slots(), initial.begin());
        std::ranges::copy(proposal.valid_columns(), valid.begin());
    } else {
        fill_rows(rows);
    }
    const auto embedding = decode_reference(rows);
    for (int b = 0; b < batch; ++b) {
        if (valid[b]) {
            oracle(model, embedding.data() + b * width * H, residual.data() + b * width * C,
                   valid[b], states.data() + initial[b] * C * L, expected.data() + b * width * C,
                   staged.data(), snapshots);
            for (int s = 0; s < (snapshots ? valid[b] : 1); ++s) {
                const auto slot = snapshots ? slot_after(initial[b], s + 1) : initial[b];
                std::copy_n(staged.data() + s * C * L, C * L,
                            expected_states.data() + slot * C * L);
                written[slot] = true;
            }
        }
    }
    auto d_rows = put(rows), d_r = put(residual), d_state = put(states);
    auto d_init = put(initial), d_valid = put(valid);
    DeviceBuffer d_emb(columns * H * 2), d_k(columns * C * 4), d_v(columns * H * 4);
    Tensor row_view(d_rows.data(), DType::U8, {130, 16, t}), emb(d_emb.data(), DType::BF16, {H, t});
    Tensor k_matrix(model.d_key.data(), DType::BF16, {H, C}),
        v_matrix(model.d_value.data(), DType::BF16, {H, H});
    Tensor k(d_k.data(), DType::FP32, {C, t}), v(d_v.data(), DType::FP32, {H, t});
    Tensor r(d_r.data(), DType::BF16, {H, 4, width, batch}),
        st(d_state.data(), DType::BF16, {L, C, slots});
    const Tensor in(d_init.data(), DType::I32, {batch});
    const Tensor counts(d_valid.data(), DType::I32, {batch});
    WorkspaceArena arena(ple_inject_workspace_bytes(t));
    auto kv = k.reshape({C, width, batch}), vv = v.reshape({H, width, batch});
    const auto forward = [&] {
        ple_decode_rows(row_view, emb, stream);
        bf16_projection(emb, k_matrix, k, stream);
        bf16_projection(emb, v_matrix, v, stream);
        if (snapshots) {
            ple_inject_snapshot(r, kv, vv, model.weights, st, counts, in, bank, arena, stream);
        } else if (width == 1000) {
            // The second call needs both the preceding chunk and older input history.
            constexpr int split = 5;
            auto first = r.slice(2, 0, split), second = r.slice(2, split, width - split);
            ple_inject(first, kv.slice(1, 0, split), vv.slice(1, 0, split), model.weights, st,
                       Tensor{}, in, arena, stream);
            ple_inject(second, kv.slice(1, split, width - split), vv.slice(1, split, width - split),
                       model.weights, st, Tensor{}, in, arena, stream);
        } else {
            ple_inject(r, kv, vv, model.weights, st, Tensor{}, in, arena, stream);
        }
    };
    if (snapshots) {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable graph;
        definition.capture(stream, forward);
        graph.instantiate(definition);
        graph.launch(stream);
        HIP_CHECK(hipStreamSynchronize(stream));
    } else {
        forward();
        HIP_CHECK(hipStreamSynchronize(stream));
    }
    check(get<Word>(d_emb) == embedding, "BF16 row decode is not bit-exact");
    check_projection(model.key, embedding, d_k);
    check_projection(model.value, embedding, d_v);
    const auto got = get<Word>(d_r), state = get<Word>(d_state);
    Error er, es;
    for (std::size_t i = 0; i < got.size(); ++i) {
        er.compare(got[i], expected[i],
                   (i / C) % width >= static_cast<std::size_t>(valid[i / C / width]), false);
    }
    for (std::size_t i = 0; i < state.size(); ++i) {
        es.compare(state[i], expected_states[i], !written[i / (C * L)], true);
    }
    if (snapshots) {
        // Continue from the selected state slot (zero and partial accepts) without folding
        // rejected proposal state. Each next token uses the first proposal's represented inputs.
        std::vector<int> selected(batch);
        if (feeder) {
            std::vector<PleRowFeeder::ProposalResolution> resolved(batch);
            for (int b = 0; b < batch; ++b) { resolved[b].accepted = accepted[b]; }
            feeder->resolve_proposals(proposal, resolved);
        }
        std::vector<Word> next(batch * C), want(batch * C), history(batch * C * L);
        std::vector<float> next_key(batch * C), next_value(batch * H);
        for (int b = 0; b < batch; ++b) {
            const auto expected_slot = slot_after(initial[b], accepted[b]);
            selected[b] = feeder ? feeder->committed_conv_slot(batch - 1 - b) : expected_slot;
            check(selected[b] == expected_slot, "resolution selected an incorrect history");
            const auto* e = embedding.data() + b * width * H;
            std::copy_n(residual.data() + b * width * C, C, next.data() + b * C);
            for (int c = 0; c < C; ++c) {
                next_key[b * C + c] = static_cast<float>(model.key.dot(c, e));
            }
            for (int h = 0; h < H; ++h) {
                next_value[b * H + h] = static_cast<float>(model.value.dot(h, e));
            }
            oracle(model, e, next.data() + b * C, 1, expected_states.data() + selected[b] * C * L,
                   want.data() + b * C, history.data() + b * C * L, false);
        }
        auto a = put(next), b = put(next_key), c = put(next_value), s = put(selected);
        Tensor ar(a.data(), DType::BF16, {H, 4, 1, batch});
        ple_inject(ar, Tensor(b.data(), DType::FP32, {C, 1, batch}),
                   Tensor(c.data(), DType::FP32, {H, 1, batch}), model.weights, st, Tensor{},
                   Tensor(s.data(), DType::I32, {batch}), arena, stream);
        HIP_CHECK(hipStreamSynchronize(stream));
        const auto continued = get<Word>(a), histories = get<Word>(d_state);
        for (std::size_t i = 0; i < want.size(); ++i) {
            er.compare(continued[i], want[i], false, false);
        }
        for (int bidx = 0; bidx < batch; ++bidx) {
            for (int i = 0; i < C * L; ++i) {
                es.compare(histories[selected[bidx] * C * L + i], history[bidx * C * L + i], false,
                           true);
            }
        }
    }
    std::cout << "T=" << t << " (W=" << width << ", B=" << batch
              << ") max_abs residual=" << er.max_abs << " history=" << es.max_abs
              << (snapshots ? " graph/prefix" : "") << (table ? " real-row feeder" : "") << '\n';
}

// Block stream progress before a pinned H2D. Release as soon as the explicit fence observes
// an incomplete event, with a deadline so a missing fence fails rather than hanging the test.
struct HeldStream {
    explicit HeldStream(hipStream_t s) : stream(s) {
        HIP_CHECK(hipLaunchHostFunc(
            s, [](void* data) { static_cast<std::atomic<bool>*>(data)->wait(false); }, &released));
    }

    ~HeldStream() {
        release();
        (void)hipStreamSynchronize(stream);
    }

    void release() {
        released.store(true);
        released.notify_all();
    }

    bool expect_wait(auto&& action) {
        std::atomic<bool> saw_pending{false};
        std::jthread unblock([&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (!saw_pending.load() && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            release();
        });
        wait_probe = &saw_pending;
        try {
            action();
        } catch (...) {
            wait_probe = nullptr;
            throw;
        }
        wait_probe = nullptr;
        return saw_pending.load();
    }

    hipStream_t stream;
    std::atomic<bool> released{false};
};

void uploads(NgramTable& table, hipStream_t stream) {
    constexpr std::array<std::int32_t, 5> tokens{760, 4, 248044, 13, 4131};
    PleRowFeeder feeder(table, 5, 1, 1);
    DeviceBuffer d(tokens.size() * kNgramTokenBytes);
    std::vector<std::uint8_t> expected(d.size());
    feeder.begin(0, tokens, 1);
    auto buffers      = std::make_unique<PleRowUploads>(1);
    const auto submit = [&](int i) {
        auto* dst = static_cast<std::uint8_t*>(d.data()) + i * kNgramTokenBytes;
        Tensor rows(dst, DType::U8, {130, 16, 1});
        std::ranges::copy(feeder.part_rows(i), expected.data() + i * kNgramTokenBytes);
        buffers->upload(feeder, i, rows, stream);
    };
    {
        HeldStream hold(stream);
        submit(0);
        submit(1);
        check(hold.expect_wait([&] { submit(2); }), "ring wrap did not fence an in-flight copy");
    }
    {
        HeldStream hold(stream);
        submit(3);
        submit(4);
        check_upload_destruction = true;
        const bool waited        = hold.expect_wait([&] { buffers.reset(); });
        check_upload_destruction = false;
        check(waited && !destroyed_pending_event, "teardown did not fence an in-flight copy");
        // Read back before the gate's destructor can supply another stream fence.
        check(get<std::uint8_t>(d) == expected, "pinned ring upload bytes");
    }
    check(feeder.pending_lane() == 0, "upload published prefill before forward");
    feeder.cancel();
    std::cout << "real-row pinned upload fence/reuse passed\n";
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && argc != 3) { return 2; }
    std::optional<NgramTable> table;
    if (argc == 3) {
        table.emplace(NgramTable::Options{.path = argv[1], .cache_rows = 32, .io_threads = 2},
                      qwen4_ple_test::artifact_constants(argv[2]));
    }
    DeviceContext device;
    const Model model;
    panel(model, 1, 1, false, device.stream);
    panel(model, 1, 12, false, device.stream);
    panel(model, 8, 12, true, device.stream);
    if (table) { panel(model, 8, 12, true, device.stream, &*table); }
    panel(model, 1000, 1, false, device.stream);
    panel(model, 4096, 1, false, device.stream);
    if (table) { uploads(*table, device.stream); }
    return 0;
} catch (const std::exception& e) {

    std::cerr << e.what() << '\n';
    return 1;
}
