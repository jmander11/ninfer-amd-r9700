#include "targets/qwen4/impl/runtime/program.h"

#include "core/device.h"
#include "targets/qwen4/impl/runtime/resident_experts.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

namespace q    = ninfer::targets::qwen4;
namespace leaf = ninfer::targets::qwen4_35b_a3b;
namespace fs   = std::filesystem;
using ninfer::Tensor;
using ninfer::ops::MoeActivationProfile;
constexpr auto kLayers      = std::to_array({0, 1, 2, 3, 7, 19, 39});
constexpr int kTaps         = static_cast<int>(kLayers.size()) + 1;
constexpr auto kShortSplits = std::to_array({1, 64});
constexpr auto kDeepSplits  = std::to_array({1, 64, 4096, 4097});
constexpr auto kBenchWidths = std::to_array({16384, 4096, 512});
constexpr int kProductChunk = 2048;

std::vector<std::int32_t> read_ids(const fs::path& file) {
    const auto bytes = fs::file_size(file);
    if (bytes == 0 || bytes % sizeof(std::int32_t) != 0 ||
        bytes / sizeof(std::int32_t) > q::kMaxContext) {
        throw std::invalid_argument("expected 1..1048576 little-endian I32 tokens: " +
                                    file.string());
    }
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    std::vector<std::int32_t> ids(bytes / sizeof(std::int32_t));
    in.read(reinterpret_cast<char*>(ids.data()), static_cast<std::streamsize>(bytes));
    return ids;
}

std::ofstream writer(const fs::path& path) {
    std::ofstream file;
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.open(path, std::ios::binary);
    return file;
}

void write(std::ofstream& file, const void* data, std::size_t bytes) {
    file.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
}

template <class T>
void write(const fs::path& path, std::span<const T> values) {
    auto file = writer(path);
    write(file, values.data(), values.size_bytes());
    file.close();
}

class HeadFile {
public:
    explicit HeadFile(const fs::path& out)
        : staging_(std::size_t(q::kVocabRows) * q::kScoreLogitColumns * sizeof(std::uint16_t)),
          logits_(writer(out / "logits.bf16")) {}

    void capture(const Tensor& x, hipStream_t stream) {
        // One reusable head group, never T x vocab in pinned memory. This
        // diagnostic readback/sync is not part of the prefill benchmark.
        HIP_CHECK(
            hipMemcpyAsync(staging_.data(), x.data, x.bytes(), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        write(logits_, staging_.data(), x.bytes());
    }

    void close() { logits_.close(); }

private:
    ninfer::PinnedHostBuffer staging_;
    std::ofstream logits_;
};

class TraceFiles {
public:
    TraceFiles(const fs::path& out, int width)
        : stride_(std::size_t(width) * q::kPleChannels * sizeof(std::uint16_t)),
          residual_(kTaps * stride_), head_(out) {
        for (std::size_t i = 0; i < kLayers.size(); ++i) {
            taps_[i] = writer(out / ("residual_l" + std::to_string(kLayers[i]) + ".bf16"));
        }
        taps_.back() = writer(out / "hc_after_ple_l1.bf16");
    }

    q::PrefillTrace observer() {
        return {.after_layer =
                    [this](int layer, const Tensor& x, int, hipStream_t stream) {
                        const auto it = std::ranges::find(kLayers, layer);
                        if (it != kLayers.end()) capture(it - kLayers.begin(), x, stream);
                    },
                .after_ple = [this](const Tensor& x, int,
                                    hipStream_t stream) { capture(kTaps - 1, x, stream); },
                .logits    = [this](const Tensor& x, int,
                                    hipStream_t stream) { head_.capture(x, stream); }};
    }

    void flush_chunk(int width) {
        const auto bytes = std::size_t(width) * q::kPleChannels * sizeof(std::uint16_t);
        for (std::size_t i = 0; i < taps_.size(); ++i) write(taps_[i], data(i), bytes);
    }

    void close() {
        for (auto& file : taps_) file.close();
        head_.close();
    }

private:
    std::byte* data(std::size_t tap) {
        return static_cast<std::byte*>(residual_.data()) + tap * stride_;
    }

    void capture(std::size_t tap, const Tensor& x, hipStream_t stream) {
        if (x.bytes() > stride_) throw std::logic_error("residual exceeds readback staging");
        HIP_CHECK(hipMemcpyAsync(data(tap), x.data, x.bytes(), hipMemcpyDeviceToHost, stream));
    }

    std::size_t stride_;
    ninfer::PinnedHostBuffer residual_;
    HeadFile head_;
    std::array<std::ofstream, kTaps> taps_;
};

void dump(q::Program& program, const fs::path& out, std::span<const std::int32_t> tokens,
          std::span<const int> splits) {
    fs::create_directories(out);
    program.open(0, static_cast<int>(tokens.size()));
    write(out / "tokens.i32", tokens);
    int max_width = 0, previous = 0;
    for (const int end : splits) {
        max_width = std::max(max_width, end - previous);
        previous  = end;
    }
    TraceFiles files(out, std::max(max_width, static_cast<int>(tokens.size()) - previous));
    const auto trace = files.observer();
    std::vector<std::int32_t> ends;
    std::vector<float> nll;
    // Add a dummy target so the last input has a residual and head row, but do not
    // score it in the evidence. Interior boundaries use the real following token.
    std::vector<std::int32_t> scoring_ids(tokens.begin(), tokens.end());
    scoring_ids.push_back(0);
    const auto run_to = [&](int end) {
        const int start  = program.position(0);
        const auto width = end - start;
        const auto probs =
            program.score(0, std::span(scoring_ids).subspan(start, width + 1), &trace);
        if (program.position(0) != end) throw std::logic_error("scorer did not commit its inputs");
        files.flush_chunk(width);
        for (const float lp : probs) nll.push_back(-lp);
        ends.push_back(end);
    };
    for (const int end : splits) run_to(end);
    run_to(static_cast<int>(tokens.size()));
    nll.pop_back();
    files.close();
    write(out / "nll.f32", std::span<const float>(nll));
    write(out / "chunks.i32", std::span<const std::int32_t>(ends));
    program.close(0);
}

void needle(q::Program& program, const fs::path& out, std::span<const std::int32_t> tokens) {
    program.open(0, static_cast<int>(tokens.size()));
    Tensor logits;
    while (!tokens.empty()) {
        const auto width = std::min(tokens.size(), std::size_t{kProductChunk});
        logits           = program.prefill_chunk(0, tokens.first(width), width == tokens.size());
        tokens           = tokens.subspan(width);
    }
    if (logits.numel() != q::kTokenDomain) throw std::logic_error("wrong needle head shape");
    std::vector<std::uint16_t> words(q::kTokenDomain);
    HIP_CHECK(hipMemcpy(words.data(), logits.data, logits.bytes(), hipMemcpyDeviceToHost));
    std::vector<float> values(words.size());
    std::ranges::transform(words, values.begin(), [](std::uint16_t word) {
        if ((word & 0x7f80U) == 0x7f80U) throw std::runtime_error("nonfinite needle logits");
        return std::bit_cast<float>(std::uint32_t(word) << 16);
    });
    const auto id = static_cast<std::int32_t>(std::ranges::max_element(values) - values.begin());
    write(out / "greedy_answer.i32", std::span<const std::int32_t>(&id, 1));
    program.close(0);
}

} // namespace

int main(int argc, char** argv) {
    static_assert(std::endian::native == std::endian::little);
    try {
        const std::string_view mode = argc > 1 ? argv[1] : "";
        int first                   = 2;
        const bool a8               = argc > first && std::string_view(argv[first]) == "--a8";
        if (a8) ++first;
        const bool tq = argc > first && std::string_view(argv[first]) == "--tq";
        if (tq) ++first;
        const bool dump_mode      = mode == "dump";
        const bool panel_mode     = mode == "panel";
        const bool needle_mode    = mode == "needle";
        const bool bench          = mode == "bench";
        const bool multi          = dump_mode || panel_mode || needle_mode;
        const bool bench_at_width = bench && argc == first + 4;
        if ((!multi && !bench && mode != "score") || argc < first + (bench ? 3 : 4) ||
            (multi ? (argc - first) % 2 != 0
                   : argc != first + (bench_at_width || !bench ? 4 : 3))) {
            std::cerr
                << "Usage: ninfer_qwen4_prefill_dump MODE [--a8] [--tq] ARTIFACT NGRAM_TABLE\n"
                   "  dump:   TOKENS.i32 OUT_DIR [TOKENS.i32 OUT_DIR ...] (one-shot and split)\n"
                   "  panel:  TOKENS.i32 OUT_DIR [TOKENS.i32 OUT_DIR ...] (2048-token chunks)\n"
                   "  needle: TOKENS.i32 OUT_DIR [TOKENS.i32 OUT_DIR ...] (greedy tail only)\n"
                   "  score: TOKENS.i32 OUT_DIR     (4096-token chunks, head and NLL)\n"
                   "  bench: TOKENS.i32 [CHUNK]     (one warmup and one timed pass if CHUNK is "
                   "set)\n";
            return 2;
        }
        std::vector<std::vector<std::int32_t>> panels;
        int max_tokens = 0;
        for (int i = first + 2; i < argc; i += 2) {
            const auto& ids = panels.emplace_back(read_ids(argv[i]));
            max_tokens      = std::max(max_tokens, static_cast<int>(ids.size()));
            if (ids.size() < 2 ||
                (dump_mode && (ids.size() <= 64 || (ids.size() >= 4096 && ids.size() <= 4097) ||
                               ids.size() > q::kMaxPrefillChunk))) {
                throw std::invalid_argument("dump requires 65..4095 or 4098..16384 tokens");
            }
        }
        std::array<int, 2> paired_widths{};
        std::span<const int> bench_widths = kBenchWidths;
        if (bench_at_width) {
            const std::string width_text = argv[first + 3];
            std::size_t end              = 0;
            const int width              = std::stoi(width_text, &end);
            if (end != width_text.size() || width < 1 ||
                width > std::min(max_tokens, q::kMaxPrefillChunk)) {
                throw std::invalid_argument(
                    "bench chunk must be within 1..min(input tokens, maximum chunk)");
            }
            paired_widths.fill(width);
            bench_widths = paired_widths;
        } else if (bench && max_tokens != kBenchWidths.front()) {
            throw std::invalid_argument("bench without CHUNK expects exactly 16384 tokens");
        }
        ninfer::DeviceContext device;
        const ninfer::artifact::Reader reader(argv[first]);
        const leaf::LoadedModel model(reader, device);
        const auto activation  = a8 ? MoeActivationProfile::A8 : MoeActivationProfile::A16;
        const auto program_for = [&](int width) {
            return q::Program(
                device, model.view(), q::ExpertRecordSource(model.expert_records()),
                model.ngram_constants(), argv[first + 1],
                {.context_tokens = max_tokens,
                 .prefill_chunk  = width,
                 .codec = tq ? ninfer::KvCacheFormat::TqK4V3 : ninfer::KvCacheFormat::Nvfp4,
                 .prefill_activation = activation});
        };
        if (bench) {
            auto program = program_for(bench_widths.front());
            for (const int width : bench_widths) {
                program.open(0, max_tokens);
                HIP_CHECK(hipStreamSynchronize(device.stream));
                const auto start = std::chrono::steady_clock::now();
                auto tokens      = std::span<const std::int32_t>(panels.front());
                Tensor tail;
                while (!tokens.empty()) {
                    const auto n = std::min(tokens.size(), static_cast<std::size_t>(width));
                    tail         = program.prefill_chunk(0, tokens.first(n), n == tokens.size());
                    tokens       = tokens.subspan(n);
                }
                const double seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                if (program.position(0) != max_tokens || tail.numel() != q::kTokenDomain) {
                    throw std::logic_error(
                        "prefill did not commit inputs and produce a domain tail");
                }
                std::vector<std::uint16_t> logits(q::kTokenDomain);
                HIP_CHECK(hipMemcpy(logits.data(), tail.data, tail.bytes(), hipMemcpyDeviceToHost));
                if (std::ranges::any_of(logits, [](auto x) { return (x & 0x7f80U) == 0x7f80U; })) {
                    throw std::runtime_error("nonfinite prefill tail logits");
                }
                std::cout << "chunk=" << width << " tokens=" << max_tokens << " wall_s=" << seconds
                          << " tokens/s=" << max_tokens / seconds << std::endl;
                program.close(0);
            }
            return 0;
        }
        const int width = dump_mode ? max_tokens
                          : multi   ? kProductChunk
                                    : std::min(max_tokens, 4096);
        auto program    = program_for(width);
        for (std::size_t i = 0; i < panels.size(); ++i) {
            const fs::path out = argv[static_cast<std::size_t>(first + 3) + 2 * i];
            const std::span<const std::int32_t> tokens(panels[i]);
            fs::create_directories(out);
            auto profile = writer(out / "profile.txt");
            profile << (a8 ? "a8" : "a16") << ' ' << (tq ? "tq-k4-v3" : "nvfp4") << '\n';
            profile.close();
            const auto start = std::chrono::steady_clock::now();
            if (panel_mode) {
                std::vector<int> splits;
                for (int end = width; end < static_cast<int>(tokens.size()); end += width)
                    splits.push_back(end);
                dump(program, out, tokens, splits);
            } else if (needle_mode) {
                write(out / "tokens.i32", tokens);
                needle(program, out, tokens);
            } else if (dump_mode) {
                dump(program, out / "one", tokens, {});
                const auto splits = tokens.size() > 4097 ? std::span<const int>(kDeepSplits)
                                                         : std::span<const int>(kShortSplits);
                dump(program, out / "split", tokens, splits);
            } else {
                HeadFile head(out);
                const q::PrefillTrace trace{
                    .after_layer = {},
                    .after_ple   = {},
                    .logits      = [&](const Tensor& x, int, hipStream_t stream) {
                        head.capture(x, stream);
                    }};
                std::vector<std::int32_t> scoring_ids(tokens.begin(), tokens.end());
                scoring_ids.push_back(0); // capture the last head row; omit its dummy target
                program.open(0, static_cast<int>(tokens.size()));
                auto nll = program.score(0, scoring_ids, &trace);
                if (program.position(0) != static_cast<int>(tokens.size())) {
                    throw std::logic_error("scorer did not commit its inputs");
                }
                program.close(0);
                head.close();
                nll.pop_back();
                for (float& lp : nll) lp = -lp;
                write(out / "tokens.i32", tokens);
                write(out / "nll.f32", std::span<const float>(nll));
            }
            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            std::cout << out << ": " << tokens.size() << " input tokens, wall_s=" << seconds << '\n'
                      << std::flush;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Qwen4 prefill dump: " << e.what() << '\n';
        return 1;
    }
}
