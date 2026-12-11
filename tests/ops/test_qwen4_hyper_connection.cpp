#include "ops/qwen4_hyper_connection_oracle.h"

#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/hyper_connection.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ninfer::test {
namespace {

using namespace ops;
constexpr int H = 2048;
constexpr int Streams = 4;
constexpr int F = H * Streams;
constexpr int Rank = 256;
using Word = std::uint16_t;

float widen(Word word) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16U);
}

Word bf16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<Word>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

double e4m3fn(std::uint8_t bits) {
    const int exponent = (bits >> 3U) & 15;
    const int fraction = bits & 7;
    if (exponent == 15 && fraction == 7) throw std::logic_error("nonfinite FP8 fixture");
    const double magnitude = exponent == 0 ? std::ldexp(fraction, -9)
                                           : std::ldexp(8 + fraction, exponent - 10);
    return (bits & 128U) != 0 ? -magnitude : magnitude;
}

struct Rng {
    std::uint64_t state;
    std::uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 32U);
    }
    float centered() { return static_cast<float>(static_cast<int>(next() % 4097U) - 2048) / 2048; }
};

struct Matrix {
    DeviceBuffer device;
    Weight weight;
    std::vector<double> logical;

    Matrix(int n, int k, float base_scale, Rng& rng)
        : device(std::size_t(n) * (k + sizeof(float))), logical(std::size_t(n) * k) {
        std::vector<std::uint8_t> codes(logical.size());
        std::vector<float> scales(n);
        for (int row = 0; row < n; ++row) {
            const auto scale = widen(bf16(base_scale * (1.0F + 0.75F * rng.centered())));
            scales[row] = scale;
            for (int col = 0; col < k; ++col) {
                const auto idx = std::size_t(row) * k + col;
                const unsigned value = rng.next() % 254U;
                const auto code = static_cast<std::uint8_t>(value + (value >= 127U ? 1U : 0U));
                codes[idx] = code;
                logical[idx] = e4m3fn(code) * static_cast<double>(scale);
            }
        }
        device.copy_from_host(codes.data(), codes.size());
        device.copy_from_host(scales.data(), scales.size() * sizeof(float), codes.size());
        weight.payload = weight.qdata = device.data();
        weight.payload_bytes = device.size();
        weight.qdata_bytes = codes.size();
        weight.scales = static_cast<const std::byte*>(device.data()) + codes.size();
        weight.scale_bytes = scales.size() * sizeof(float);
        weight.qtype = QType::F8E4M3_ROW_F32S;
        weight.layout = QuantLayout::RowScaled;
        weight.ndim = 2;
        weight.n = weight.shape[0] = weight.padded_shape[0] = weight.scale_ne[0] = n;
        weight.k = weight.shape[1] = weight.padded_shape[1] = k;
        weight.scale_nb[0] = sizeof(float);
    }
};

struct Fixture {
    Rng rng{0xA3B251B7U};
    Matrix down{Rank, F, 0.0009F, rng};
    Matrix up{F, Rank, 0.0045F, rng};
    std::array<Word, F> norm{};
    std::array<Word, F * Streams> write{};
    DeviceBuffer norm_dev{sizeof(norm)};
    DeviceBuffer write_dev{sizeof(write)};
    HyperConnectionWeights weights;

    Fixture() {
        for (auto& b : norm) b = bf16(0.75F * rng.centered());
        for (auto& b : write) b = bf16(0.17F * rng.centered());
        norm_dev.copy_from_host(norm.data(), sizeof(norm));
        write_dev.copy_from_host(write.data(), sizeof(write));
        weights = {Tensor(norm_dev.data(), DType::BF16, {F}), down.weight, up.weight,
                   Tensor(write_dev.data(), DType::BF16, {F, Streams})};
    }
};

struct ReadReference {
    std::array<double, H> mixed{};
    std::array<double, Streams> gain{};
};

double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// HF GatedResidual evaluated in FP64, from exactly the represented operands. No
// device reduction structure or BF16 intermediates are used by this oracle.
ReadReference read_reference(const Fixture& f, const Word* residual, bool has_write) {
    ReadReference ref;
    std::array<double, F> normalized{};
    for (int s = 0; s < Streams; ++s) {
        double sum_square = 0.0;
        for (int d = 0; d < H; ++d) {
            const double value = widen(residual[s * H + d]);
            sum_square += value * value;
        }
        const double rms = std::sqrt(sum_square / H + 1e-6);
        for (int d = 0; d < H; ++d) {
            const auto i = s * H + d;
            normalized[i] = (static_cast<double>(widen(residual[i])) / rms) * (1.0 + widen(f.norm[i]));
        }
    }
    std::array<double, Rank> latent{};
    for (int r = 0; r < Rank; ++r) {
        double dot = 0.0;
        for (int i = 0; i < F; ++i) dot += f.down.logical[r * F + i] * normalized[i];
        const double v = dot / Streams;
        latent[r] = v * sigmoid(v);
    }
    for (int i = 0; i < F; ++i) {
        double dot = 0.0;
        for (int r = 0; r < Rank; ++r) dot += f.up.logical[i * Rank + r] * latent[r];
        ref.mixed[i % H] += sigmoid(dot) * normalized[i] / Streams;
    }
    if (has_write) {
        for (int s = 0; s < Streams; ++s) {
            double dot = 0.0;
            for (int i = 0; i < F; ++i) dot += widen(f.write[s * F + i]) * normalized[i];
            ref.gain[s] = 2.0 * sigmoid(dot / Streams);
        }
    }
    return ref;
}

// All references in this fixture are finite. Normwise limits include BF16 output rounding;
// the per-value bound is half a BF16 ULP plus FP32 slack (or FP32 slack alone for the gain).
// The pointwise bound catches changes to projection/input precision even near cancellation.
struct Criterion {
    double bound;
    double error_sq = 0.0;
    double ref_sq = 0.0;

    void add(double got, double ref, double fp32_slack, bool stored_bf16, const std::string& label) {
        double ulp = 0.0;
        if (stored_bf16)
            ulp = std::ldexp(1.0, std::max(ref == 0.0 ? -126 : std::ilogb(std::abs(ref)), -126) - 7);
        const double error = std::abs(got - ref);
        if (!std::isfinite(got) || !std::isfinite(ref) || error > fp32_slack + 0.5 * ulp) {
            throw std::runtime_error(label + ": pointwise error " + std::to_string(error) +
                                     " vs reference " + std::to_string(ref));
        }
        error_sq += error * error;
        ref_sq += ref * ref;
    }

    void finish(const std::string& label) const {
        if (error_sq > bound * bound * ref_sq)
            throw std::runtime_error(label + ": normwise limit exceeded");
    }
};

std::vector<int> check_tokens(int tokens) {
    std::vector<int> indices;
    if (tokens <= 96) {
        for (int t = 0; t < tokens; ++t) indices.push_back(t);
    } else {
        for (int t : {0, 1, 15, 16, 95, 255, 256, 257, tokens / 2, tokens - 2, tokens - 1})
            if (t < tokens) indices.push_back(t);
        std::sort(indices.begin(), indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    }
    return indices;
}

template <class T>
void upload(DeviceBuffer& buffer, const std::vector<T>& host) {
    buffer.copy_from_host(host.data(), host.size() * sizeof(T));
}

template <class T>
void download(const DeviceBuffer& buffer, std::span<T> host, std::size_t offset = 0) {
    buffer.copy_to_host(host.data(), host.size_bytes(), offset * sizeof(T));
}

template <class T>
void check_published(std::span<const T> values, std::size_t token_offset, int width,
                     const std::string& label) {
    const auto bad = std::find_if(values.begin(), values.end(), [](T value) {
        if constexpr (std::is_same_v<T, Word>) return (value & 0x7f80U) == 0x7f80U;
        else return !std::isfinite(value);
    });
    if (bad != values.end())
        throw std::runtime_error(label + ": nonfinite/unpublished output at token " +
                                 std::to_string(token_offset + (bad - values.begin()) / width));
}

template <class Body>
float time_ms(const DeviceContext& device, const Body& body) {
    body();
    device.synchronize();
    DeviceEventTimer timer(device);
    std::array<float, 7> ms{};
    for (auto& sample : ms) {
        timer.start();
        for (int i = 0; i < 5; ++i) body();
        sample = timer.stop_ms() / 5.0F;
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

void run_case(const DeviceContext& device, const Fixture& f, int tokens, bool timing) {
    const std::string label = "HC T=" + std::to_string(tokens);
    const bool in_place = tokens != 1;
    const bool graph_case = tokens == 4 || tokens == 96;
    const bool check_sentinel = tokens == 1 || tokens == 5; // One width per read route.
    const auto cells = std::size_t(tokens) * H;
    const auto scale_bytes = std::size_t(tokens) * Streams * sizeof(float);
    DeviceBuffer block_dev(cells * sizeof(Word)), x_dev(cells * sizeof(Word)),
        final_dev(cells * sizeof(Word)), residual_dev(cells * Streams * sizeof(Word)),
        other_dev(cells * Streams * sizeof(Word)), scale_dev(scale_bytes),
        unused_dev(check_sentinel ? scale_bytes : 0);
    std::vector<Word> block(cells), residual(cells * Streams);
    const Tensor y(block_dev.data(), DType::BF16, {H, tokens});
    const Tensor state(residual_dev.data(), DType::BF16, {H, Streams, tokens});
    Tensor other(other_dev.data(), DType::BF16, {H, Streams, tokens});
    Tensor updated = in_place ? state : other;
    Tensor x(x_dev.data(), DType::BF16, {H, tokens});
    Tensor final(final_dev.data(), DType::BF16, {H, tokens});
    Tensor scale(scale_dev.data(), DType::FP32, {Streams, tokens});
    Tensor no_write_scale{};
    Tensor unused_scale(unused_dev.data(), DType::FP32, {Streams, tokens});
    auto final_weights = f.weights;
    final_weights.write = {};
    const auto bytes = hyper_connection_read_workspace_bytes(kQwen4HyperConnection, tokens);
    WorkspaceArena workspace(bytes);
    const auto stream = device.stream;
    const auto read = [&] { hyper_connection_read(state, f.weights, x, scale, workspace, stream); };
    const auto inject_out_of_place = [&] { hyper_connection_inject(state, y, scale, other, stream); };
    const auto last = [&](const Tensor& input, Tensor& write_scale) {
        hyper_connection_read(input, final_weights, final, write_scale, workspace, stream);
    };
    const auto body = [&](Tensor& final_scale) {
        read();
        inject_out_of_place();
        if (in_place) hyper_connection_inject(state, y, scale, updated, stream);
        last(updated, final_scale);
    };
    DecodeGraphDefinition def;
    DecodeGraphExecutable graph;
    const auto selected = check_tokens(tokens);

    for (int replay = 0; replay < (graph_case ? 3 : check_sentinel ? 2 : 1); ++replay) {
        if (graph_case && replay == 1) {
            def.capture(stream, [&] { body(no_write_scale); });
            graph.instantiate(def);
        }
        Rng rng{0x35B4F16BABULL + std::uint64_t(tokens) + std::uint64_t(replay) * 42};
        for (auto& w : block) w = bf16(rng.centered());
        block[0] = 0x8000U; // Broadcast is an exact assignment, including signed zero.
        upload(block_dev, block);
        if (replay == 0) {
            hyper_connection_broadcast(y, other, stream);
            device.synchronize();
            // Read the exact-copy result in bounded panels, including all prefill tokens.
            constexpr int panel = 128;
            std::vector<Word> got(std::min(tokens, panel) * F);
            for (int t0 = 0; t0 < tokens; t0 += panel) {
                const int count = std::min(panel, tokens - t0);
                download(other_dev, std::span<Word>(got).first(count * F), std::size_t(t0) * F);
                for (int t = 0; t < count; ++t) {
                    for (int s = 0; s < Streams; ++s) {
                        auto row = got.begin() + t * F + s * H;
                        if (!std::equal(row, row + H, block.begin() + std::size_t(t0 + t) * H))
                            throw std::runtime_error(label + ": broadcast mismatch");
                    }
                }
            }
        }
        for (int t = 0; t < tokens; ++t) {
            for (int s = 0; s < Streams; ++s) {
                const float amplitude = t % 3 == 0 && s == 0 ? 0.0F :
                                        t % 3 == 0 && s == 2 ? 0.0002F : (0.25F + s * 0.5F);
                for (int d = 0; d < H; ++d)
                    residual[std::size_t(t) * F + s * H + d] = bf16(amplitude * rng.centered());
            }
        }
        upload(residual_dev, residual);
        // FF byte fill is NaN in BF16/FP32. The out-of-place destination can be
        // poisoned independently of the input, unlike the in-place destination.
        workspace.reset();
        HIP_CHECK(hipMemsetAsync(workspace.base(), 0xff, bytes, stream));
        x_dev.fill_async(0xff, stream);
        final_dev.fill_async(0xff, stream);
        scale_dev.fill_async(0xff, stream);
        other_dev.fill_async(0xff, stream);
        const bool sentinel_run = check_sentinel && replay == 1;
        constexpr std::uint32_t sentinel = 0xa5a5a5a5U;
        if (sentinel_run) unused_dev.fill_async(sentinel & 0xffU, stream);
        if (graph_case && replay != 0) graph.launch(stream);
        else body(sentinel_run ? unused_scale : no_write_scale);
        device.synchronize();
        if (sentinel_run) {
            std::vector<std::uint32_t> untouched(std::size_t(tokens) * Streams);
            download(unused_dev, std::span<std::uint32_t>(untouched));
            if (!std::all_of(untouched.begin(), untouched.end(), [](auto word) { return word == sentinel; }))
                throw std::runtime_error(label + ": final read touched the unused write-scale tensor");
        }

        // Publication is checked at every token, independently of FP64 sampling.
        constexpr int panel = 128;
        const int panel_tokens = std::min(tokens, panel);
        std::vector<Word> mix_words(panel_tokens * H), inject_words(panel_tokens * F),
            alias_words(in_place ? panel_tokens * F : 0);
        std::vector<float> gains(panel_tokens * Streams);
        for (int begin = 0; begin < tokens; begin += panel) {
            const auto first = static_cast<std::size_t>(begin);
            const int count = std::min(panel, tokens - begin);
            auto mixed = std::span<Word>(mix_words).first(count * H);
            auto injected = std::span<Word>(inject_words).first(count * F);
            auto gain = std::span<float>(gains).first(count * Streams);
            download(x_dev, mixed, first * H);
            check_published<Word>(mixed, first, H, label + " read");
            download(scale_dev, gain, first * Streams);
            check_published<float>(gain, first, Streams, label + " write_scale");
            download(other_dev, injected, first * F);
            check_published<Word>(injected, first, F, label + " out-of-place inject");
            if (in_place) {
                auto aliased = std::span<Word>(alias_words).first(count * F);
                download(residual_dev, aliased, first * F);
                const auto diff = std::mismatch(aliased.begin(), aliased.end(), injected.begin());
                if (diff.first != aliased.end())
                    throw std::runtime_error(label + ": inject alias mismatch at token " +
                                             std::to_string(first + (diff.first - aliased.begin()) / F));
            }
            download(final_dev, mixed, first * H);
            check_published<Word>(mixed, first, H, label + " final read");
        }

        Criterion read_check{0.0025}, write_check{1.0e-5}, inject_check{0.0025}, final_check{0.0025};
        for (int t : selected) {
            const auto token = std::size_t(t);
            const auto* initial = residual.data() + token * F;
            const auto ref = read_reference(f, initial, true);
            std::array<Word, H> mix{}, final_mix{};
            std::array<Word, F> after{};
            std::array<float, Streams> gain{};
            download(x_dev, std::span<Word>(mix), token * H);
            download(final_dev, std::span<Word>(final_mix), token * H);
            download(in_place ? residual_dev : other_dev, std::span<Word>(after), token * F);
            download(scale_dev, std::span<float>(gain), token * Streams);
            for (int s = 0; s < Streams; ++s) {
                write_check.add(gain[s], ref.gain[s], 1.0e-5, false, label + " write_scale");
                for (int d = 0; d < H; ++d) {
                    const int i = s * H + d;
                    const float effect = widen(block[token * H + d]);
                    const float old = widen(initial[i]);
                    // Isolate inject's public FP32 FMA + BF16 store from the read's roundoff;
                    // also check the composed transition against the independent FP64 gain.
                    if (after[i] != bf16(std::fma(gain[s], effect, old)))
                        throw std::runtime_error(label + ": inject BF16 word mismatch");
                    inject_check.add(widen(after[i]), old + ref.gain[s] * effect, 1.1e-5, true,
                                     label + " injected residual");
                }
            }
            if (!in_place) {
                std::array<Word, F> original{};
                download(residual_dev, std::span<Word>(original), token * F);
                if (!std::equal(original.begin(), original.end(), initial))
                    throw std::runtime_error(label + ": out-of-place inject modified input");
            }
            const auto last_ref = read_reference(f, after.data(), false);
            for (int d = 0; d < H; ++d) {
                read_check.add(widen(mix[d]), ref.mixed[d], 2.0e-5, true, label + " read");
                final_check.add(widen(final_mix[d]), last_ref.mixed[d], 2.0e-5, true, label + " final read");
            }
        }
        read_check.finish(label + " read");
        write_check.finish(label + " write_scale");
        inject_check.finish(label + " injected residual");
        final_check.finish(label + " final read");
    }
    // Timing keeps the exact same input addresses/content between launches and is warm-cache.
    if (timing) {
        upload(residual_dev, residual);
        const float read_ms = time_ms(device, read);
        const float inject_ms = time_ms(device, inject_out_of_place);
        const float final_ms = time_ms(device, [&] { last(other, no_write_scale); });
        const auto inject_bytes = residual_dev.size() + block_dev.size() + scale_dev.size() + other_dev.size();
        std::cout << label << " warm read+write_scale_ms=" << read_ms
                  << " inject_out_of_place_ms=" << inject_ms
                  << " inject_effective_GBps=" << static_cast<double>(inject_bytes) / (1.0e6 * inject_ms)
                  << " final_read_ms=" << final_ms << " workspace_bytes=" << bytes << '\n';
    } else {
        std::cout << label << " passed" << (graph_case ? " (eager and graph)" : "") << '\n';
    }
}

} // namespace

void qwen4_hyper_connection_panel(const DeviceContext& device, bool full_chunk, bool timing) {
    const Fixture fixture;
    for (int tokens : {1, 3, 4, 5, 12, 96, 257, 1000, 4096}) run_case(device, fixture, tokens, timing);
    if (full_chunk) run_case(device, fixture, 16384, timing);
}

} // namespace ninfer::test
