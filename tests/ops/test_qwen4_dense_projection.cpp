#include "ops/qwen4_dense_projection_oracle.h"

#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/a8_projection.h"
#include "ninfer/ops/bf16_projection.h"
#include "ninfer/ops/linear.h"
#include "ops/fp8_int4_kv_oracle.h"
#include "ops/r9700/linear/a16_projection.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::test {
namespace {

struct Rng {
    std::uint64_t state;

    std::uint32_t next() {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(state >> 32U);
    }

    std::uint16_t bf16() {
        const auto bits = next();
        return static_cast<std::uint16_t>(bits & 0x807fU) |
               static_cast<std::uint16_t>((119U + ((bits >> 16U) % 9U)) << 7U);
    }
};

double decode_bf16(std::uint16_t word) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16U);
}

constexpr std::size_t kGuard      = 64;
constexpr std::uint8_t kGuardByte = 0xdd;

struct Shape {
    const char* role;
    int n;
    int k;
    bool fp8;
    bool fp32;
    std::array<int, 4> planes;
    // Zero terminates the token list.
    std::array<int, 9> widths;
    std::array<int, 5> timed;
};

constexpr Shape kHead{
    "head", 248320, 2048, true, false, {248320}, {1, 2, 12, 48, 64, 96, 129}, {1, 12, 64, 96, 129}};
constexpr int kWideHeadTokens   = 8650;
constexpr auto kFourGiB         = std::size_t{1} << 32U;
constexpr auto kHeadColumnBytes = kHead.n * sizeof(std::uint16_t);
constexpr int kBoundaryColumn   = static_cast<int>(kFourGiB / kHeadColumnBytes);
constexpr int kBoundaryRow =
    static_cast<int>((kFourGiB % kHeadColumnBytes) / sizeof(std::uint16_t));
static_assert(kBoundaryColumn < kWideHeadTokens - 1 && kBoundaryRow > 1 &&
              kBoundaryRow + 1 < kHead.n);

constexpr Shape kShapes[] = {
    {"gdn-qkv-z",
     12288,
     2048,
     true,
     false,
     {8192, 4096},
     {1, 2, 4, 8, 12, 48, 64, 96, 1000},
     {1, 64, 96, 1000}},
    {"attention-q-k-gate-v",
     9216,
     2048,
     true,
     false,
     {4096, 512, 4096, 512},
     {1, 2, 12, 17, 48, 64, 96, 4096, 16384},
     {1, 64, 96, 4096}},
    {"mixer-out", 2048, 4096, true, false, {2048}, {1, 8, 16, 64, 96, 16384}, {1, 64, 96, 16384}},
    {"hc-down-isolated-bf16-input-linear",
     256,
     8192,
     true,
     true,
     {256},
     {1, 2, 12, 48, 64, 97, 4096},
     {1, 64, 97}},
    {"hc-up-isolated-bf16-input-linear",
     8192,
     256,
     true,
     true,
     {8192},
     {1, 4, 48, 64, 1000},
     {1, 64, 1000}},
    {"shared-gate-or-up", 512, 2048, true, true, {512}, {1, 4, 96, 1000}, {}},
    {"shared-down", 2048, 512, true, true, {2048}, {2, 12, 96, 1000}, {}},
    kHead,
    {"gdn-ab", 64, 2048, false, true, {64}, {1, 2, 4, 8, 12, 64, 96, 1000}, {1, 64, 96}},
    {"router",
     288,
     2048,
     false,
     true,
     {288},
     {1, 12, 48, 64, 96, 1000, 4096, 16384},
     {1, 64, 16384}},
    {"index-q", 512, 2048, false, false, {512}, {1, 8, 48, 64, 1000}, {1, 64, 1000}},
    {"index-k", 128, 2048, false, false, {128}, {2, 12, 96, 16384}, {}},
    {"ple-k", 8192, 2048, false, true, {8192}, {1, 8, 48, 64, 96, 4096, 16384}, {1, 64, 4096}},
    {"ple-v", 2048, 2048, false, true, {2048}, {1, 8, 64, 96, 1000}, {1, 64, 1000}},
};

constexpr Shape kFp32Edge{"fp8-unscaled-fp32-edge", 2048, 512, true, true, {2048},
                          {1, 2, 12, 64, 129},      {}};
constexpr int kEdgeTerms = 22;
constexpr Shape kFp8Basis{"fp8-byte-basis", 2048, 512, true, true, {2048}, {1, 2, 12, 64, 129}, {}};
constexpr int kFiniteFp8Codes = 254;

enum class Panel { Oracle, Fp32Edge, Fp8Basis, Timing };

std::vector<int> token_samples(int tokens) {
    std::vector<int> indices;
    if (tokens <= 16) {
        for (int t = 0; t < tokens; ++t) indices.push_back(t);
    } else {
        for (int t : {0, 1, 15, 16, 31, 32, 47, 63, 64, 95, 96, tokens / 2, tokens - 1}) {
            if (t < tokens) indices.push_back(t);
        }
        std::sort(indices.begin(), indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    }
    return indices;
}

std::vector<int> row_samples(int rows) {
    std::vector<int> indices;
    // Include fragment, tile and plane boundaries plus a panel across the entire matrix.
    for (int r : {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, rows - 2, rows - 1}) {
        if (r < rows) indices.push_back(r);
    }
    const int step = (rows / 129) | 1; // Odd stride visits all four lane residues across the head.
    for (int r = 0; r < rows; r += step) indices.push_back(r);
    std::sort(indices.begin(), indices.end());
    indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
    return indices;
}

void check_guard(const DeviceBuffer& buffer) {
    std::array<std::uint8_t, kGuard> guard{};
    for (const auto offset : {std::size_t{0}, buffer.size() - kGuard}) {
        buffer.copy_to_host(guard.data(), guard.size(), offset);
        if (!std::all_of(guard.begin(), guard.end(), [](auto b) { return b == kGuardByte; }))
            throw std::runtime_error("output plane guard overwritten");
    }
}

void run_shape(const DeviceContext& device, const Shape& shape, int tokens, Panel panel) {
    const bool timing       = panel == Panel::Timing;
    const bool edge         = panel == Panel::Fp32Edge;
    const bool basis        = panel == Panel::Fp8Basis;
    const bool exact        = edge || basis;
    const bool wide_head    = shape.n == kHead.n && tokens == kWideHeadTokens;
    const std::string label = std::string(shape.role) + " N=" + std::to_string(shape.n) +
                              " K=" + std::to_string(shape.k) + " T=" + std::to_string(tokens);
    const auto elements     = static_cast<std::size_t>(shape.n) * shape.k;
    const auto dtype        = shape.fp32 ? DType::FP32 : DType::BF16;
    const auto elem_bytes   = shape.fp32 ? sizeof(float) : sizeof(std::uint16_t);
    Rng rng{0x250035bU + static_cast<std::uint64_t>(shape.n) + static_cast<std::uint64_t>(tokens)};
    std::vector<std::uint16_t> x_words(static_cast<std::size_t>(tokens) * shape.k);
    if (edge) {
        // 448*2^119 + sum(2^e, e=104..124) = FLT_MAX. Spread the exact terms over K so
        // the GEMV and split-K reductions both have to merge partials to reach the edge.
        for (int t = 0; t < tokens; ++t) {
            for (int i = 0; i < kEdgeTerms; ++i) {
                const int exponent = i == 0 ? 119 : 125 - i;
                const auto k       = i * (shape.k / kEdgeTerms);
                x_words[static_cast<std::size_t>(t) * shape.k + k] =
                    static_cast<std::uint16_t>((exponent + 127) << 7U);
            }
        }
    } else if (basis) {
        // A single unit coefficient isolates one byte. Visit both bytes of a decoded pair,
        // both words of the 8-byte fragment, and all four K=128 blocks.
        for (int t = 0; t < tokens; ++t) {
            const int k                                        = (t % 4) * 128 + ((t + 1) % 8);
            x_words[static_cast<std::size_t>(t) * shape.k + k] = 0x3f80U;
        }
    } else {
        for (auto& word : x_words) word = rng.bf16();
    }
    DeviceBuffer x_buf(x_words.size() * sizeof(x_words[0]));
    x_buf.copy_from_host(x_words.data(), x_buf.size());
    const Tensor x(x_buf.data(), DType::BF16, {shape.k, tokens});

    std::vector<std::uint16_t> w_words;
    std::vector<std::uint8_t> codes;
    std::vector<float> scales;
    DeviceBuffer w_buf;
    Weight w{};
    if (shape.fp8) {
        codes.resize(elements);
        scales.resize(static_cast<std::size_t>(shape.n));
        if (edge) {
            // The first two rows reach +/-FLT_MAX unscaled; their scaled FP32 stores are exact.
            for (int i = 0; i < kEdgeTerms; ++i) {
                const auto k            = static_cast<std::size_t>(i * (shape.k / kEdgeTerms));
                const std::uint8_t code = i == 0 ? 0x7eU : 0x38U; // +448 or +1
                codes[k]                = code;
                codes[shape.k + k]      = static_cast<std::uint8_t>(code | 0x80U);
            }
            std::fill(scales.begin(), scales.end(), 0x1p-9F);
        } else if (basis) {
            for (std::size_t r = 0; r < scales.size(); ++r) {
                scales[r] = std::ldexp(1.0F, -static_cast<int>(r % 4U));
                for (std::size_t k = 0; k < static_cast<std::size_t>(shape.k); ++k) {
                    const auto code        = (r + k) % kFiniteFp8Codes;
                    codes[r * shape.k + k] = static_cast<std::uint8_t>(code + (code >= 127U));
                }
            }
        } else {
            for (auto& code : codes) {
                code = static_cast<std::uint8_t>(rng.next());
                if ((code & 127U) == 127U) --code;
            }
            for (std::size_t r = 0; r < scales.size(); ++r) {
                // Mix widened BF16 scale words with non-BF16 FP32 scales to check the stored ABI.
                const float mantissa =
                    (r & 1U) == 0U ? 1.0F + static_cast<float>(rng.next() & 127U) * 0x1p-7F
                                   : 1.0F + static_cast<float>(rng.next() & 0x7fffffU) * 0x1p-23F;
                scales[r] = std::ldexp(mantissa, -12 - static_cast<int>(r % 5U));
            }
        }
        const auto scale_bytes = scales.size() * sizeof(scales[0]);
        w_buf                  = DeviceBuffer(elements + scale_bytes);
        w_buf.copy_from_host(codes.data(), elements);
        w_buf.copy_from_host(scales.data(), scale_bytes, elements);
        w.payload = w.qdata = w_buf.data();
        w.scales            = static_cast<std::byte*>(w_buf.data()) + elements;
        w.payload_bytes     = w_buf.size();
        w.qdata_bytes       = elements;
        w.scale_bytes       = scale_bytes;
        w.qtype             = QType::F8E4M3_ROW_F32S;
        w.layout            = QuantLayout::RowScaled;
        w.n = w.shape[0] = w.padded_shape[0] = w.scale_ne[0] = shape.n;
        w.k = w.shape[1] = w.padded_shape[1] = shape.k;
        w.scale_nb[0]                        = sizeof(float);
        w.ndim                               = 2;
    } else {
        w_words.resize(elements);
        for (auto& word : w_words) word = rng.bf16();
        w_buf = DeviceBuffer(elements * sizeof(w_words[0]));
        w_buf.copy_from_host(w_words.data(), w_buf.size());
    }
    const Tensor bf16_w(w_buf.data(), DType::BF16, {shape.k, shape.n});

    std::vector<DeviceBuffer> buffers;
    std::vector<Tensor> out;
    for (const auto rows : shape.planes) {
        if (rows == 0) break;
        auto& buf = buffers.emplace_back(static_cast<std::size_t>(rows) * tokens * elem_bytes +
                                         2U * kGuard);
        out.emplace_back(static_cast<std::byte*>(buf.data()) + kGuard, dtype,
                         std::initializer_list<int>{rows, tokens});
    }
    const auto run = [&](bool tile64) {
        if (tile64) {
            if (shape.fp8)
                ops::r9700::linear::fp8_a16_projection_tile64(x, w, out, device.stream);
            else
                ops::r9700::linear::bf16_projection_tile64(x, bf16_w, out.front(), device.stream);
        } else if (!shape.fp8)
            ops::bf16_projection(x, bf16_w, out.front(), device.stream);
        else if (out.size() == 1U)
            ops::linear(x, w, out.front(), device.stream);
        else
            ops::linear(x, w, std::span<const Tensor>{out}, device.stream);
    };

    static const auto decode_fp8 = [] {
        std::array<double, 256> values{};
        for (std::size_t i = 0; i < values.size(); ++i) {
            if ((i & 127U) != 127U)
                values[i] = fp8_int4_kv_oracle::decode_e4m3fn(static_cast<std::uint8_t>(i));
        }
        return values;
    }();
    const auto check = [&](const std::string& route_label) {
        double worst        = 0.0;
        int row_base        = 0;
        std::size_t checked = 0;
        auto columns        = token_samples(tokens);
        if (basis) {
            columns.resize(std::min(tokens, 8));
            std::iota(columns.begin(), columns.end(), 0);
        }
        if (wide_head) columns.push_back(kBoundaryColumn);
        for (std::size_t p = 0; p < out.size(); ++p) {
            check_guard(buffers[p]);
            const int rows = shape.planes[p];
            auto samples   = row_samples(rows);
            if (basis) {
                samples.resize(kFiniteFp8Codes);
                std::iota(samples.begin(), samples.end(), 0);
            }
            std::vector<std::uint16_t> column16(static_cast<std::size_t>(rows));
            std::vector<float> column32(static_cast<std::size_t>(rows));
            for (const int t : columns) {
                const auto x_offset = static_cast<std::size_t>(t) * shape.k;
                const auto stride   = static_cast<std::size_t>(rows) * elem_bytes;
                void* column = shape.fp32 ? static_cast<void*>(column32.data()) : column16.data();
                buffers[p].copy_to_host(column, stride,
                                        kGuard + static_cast<std::size_t>(t) * stride);
                const auto check_row = [&](int r) {
                    const auto row      = static_cast<std::size_t>(row_base + r);
                    const auto w_offset = row * shape.k;
                    const double scale  = shape.fp8 ? static_cast<double>(scales[row]) : 1.0;
                    double expected     = 0.0;
                    double magnitude    = 0.0;
                    for (std::size_t k = 0; k < static_cast<std::size_t>(shape.k); ++k) {
                        const double w_value = shape.fp8 ? decode_fp8[codes[w_offset + k]] * scale
                                                         : decode_bf16(w_words[w_offset + k]);
                        const double term    = w_value * decode_bf16(x_words[x_offset + k]);
                        expected += term;
                        magnitude += std::abs(term);
                    }
                    const auto index = static_cast<std::size_t>(r);
                    const double actual =
                        shape.fp32 ? column32[index] : decode_bf16(column16[index]);
                    // Bound FP32 roundoff by sum |w*x| times the reduction depth (conservative for
                    // WMMA and final scale), with half a BF16 ulp for the observable BF16 store.
                    const double depth = tokens <= 2 ? shape.k / 32.0 + 8.0 : shape.k / 16.0 + 16.0;
                    const double roundoff = depth * 0x1p-23 * magnitude;
                    int exponent          = 0;
                    std::frexp(std::abs(expected) + roundoff, &exponent);
                    const double store_error = shape.fp32 ? 0.0 : std::ldexp(1.0, exponent - 9);
                    // The basis product and every subset sum in the edge fixture are exact
                    // in FP32, including the power-of-two row rescale.
                    const double limit = exact ? 0.0 : roundoff + store_error + 1e-30;
                    const double error = std::abs(expected - actual);
                    if (!std::isfinite(error) || error > limit) {
                        std::cerr << route_label << " row=" << row << " token=" << t
                                  << " expected=" << expected << " actual=" << actual
                                  << " limit=" << limit << '\n';
                        throw std::runtime_error("dense projection differs from FP64 oracle");
                    }
                    if (!exact) worst = std::max(worst, error / limit);
                    ++checked;
                };
                for (const int r : samples) check_row(r);
                if (wide_head && t == kBoundaryColumn) {
                    // Adjacent BF16 words straddle byte offset 2^32 in this column.
                    for (int r = kBoundaryRow - 2; r <= kBoundaryRow + 1; ++r) check_row(r);
                }
            }
            row_base += rows;
        }
        std::cout << route_label << " compared=" << checked;
        if (exact)
            std::cout << " exact";
        else
            std::cout << " worst_error/limit=" << worst;
        std::cout << '\n';
    };

    for (const bool tile64 : {false, true}) {
        if (tile64 && tokens != 64) break;
        auto route_label = label;
        if (tokens == 64) route_label += tile64 ? " tile_t=64" : " tile_t=32";
        if (!timing) {
            for (auto& buffer : buffers) buffer.fill_async(kGuardByte, device.stream);
        }
        run(tile64);
        device.synchronize();
        if (!timing) {
            check(route_label);
            continue;
        }
        DeviceEventTimer timer{device};
        std::array<float, 7> samples{};
        constexpr unsigned kRepeats = 5;
        for (auto& sample : samples) {
            timer.start();
            for (unsigned i = 0; i < kRepeats; ++i) run(tile64);
            sample = timer.stop_ms() * (1000.0F / kRepeats);
        }
        std::sort(samples.begin(), samples.end());
        std::cout << route_label << " median_us=" << samples[samples.size() / 2U] << '\n';
    }
}

} // namespace

void qwen4_dense_projection_panel(const DeviceContext& device, bool timing) {
    if (!timing) {
        for (const auto width : kFp8Basis.widths) {
            if (width == 0) break;
            run_shape(device, kFp8Basis, width, Panel::Fp8Basis);
        }
    }
    for (const auto& shape : kShapes) {
        const std::span<const int> widths =
            timing ? std::span<const int>{shape.timed} : std::span<const int>{shape.widths};
        for (const auto width : widths) {
            if (width == 0) break;
            run_shape(device, shape, width, timing ? Panel::Timing : Panel::Oracle);
        }
    }
    if (!timing) {
        for (const auto width : kFp32Edge.widths) {
            if (width == 0) break;
            run_shape(device, kFp32Edge, width, Panel::Fp32Edge);
        }
    }
}

// Times a round's access pattern: every call reads another weight, and the ring exceeds the 64 MiB
// Infinity Cache, unlike the warm fixed-address panel.
namespace {

double decode_e4m3(unsigned code) {
    const int exponent = static_cast<int>(code >> 3U & 15U), mantissa = static_cast<int>(code & 7U);
    const double value =
        exponent == 0 ? std::ldexp(mantissa, -9) : std::ldexp(8 + mantissa, exponent - 10);
    return code & 0x80U ? -value : value;
}

// Nearest finite E4M3FN value, ties to the even code.
double round_e4m3(double v) {
    const double m = std::min(std::abs(v), 448.0);
    unsigned best  = 0;
    for (unsigned code = 1; code < 0x7fU; ++code) {
        const double gain = std::abs(decode_e4m3(best) - m) - std::abs(decode_e4m3(code) - m);
        if (gain > 0 || (gain == 0 && code % 2U == 0)) best = code;
    }
    return std::copysign(decode_e4m3(best), v);
}

// The lossy projection equals an FP64 product of the independently rounded input, to the
// precision of its BF16 output.
void check_a8(const DeviceContext& device, int n, int k, std::vector<int> planes, int tokens) {
    const auto elements = static_cast<std::size_t>(tokens) * k,
               codes    = static_cast<std::size_t>(n) * k;
    Rng rng{0xa8U + static_cast<unsigned>(n + tokens)};
    std::vector<std::uint16_t> x(elements);
    for (auto& v : x) v = rng.bf16();
    for (int i = 0; i < k; ++i) x[static_cast<std::size_t>(7) * k + i] = 0; // a zero token
    std::vector<std::byte> weight(codes + n * sizeof(float));
    for (std::size_t i = 0; i < codes; ++i) {
        const auto code = rng.next() & 0xffU;
        weight[i]       = static_cast<std::byte>((code & 0x7fU) == 0x7fU ? 0x30U : code);
    }
    std::vector<float> row_scales(n);
    for (auto& v : row_scales) v = 1e-4F * static_cast<float>(1U + rng.next() % 100U);
    std::copy_n(reinterpret_cast<const std::byte*>(row_scales.data()), n * sizeof(float),
                weight.data() + codes);
    DeviceBuffer x_buf(elements * 2U), w_buf(weight.size());
    x_buf.copy_from_host(x.data(), x_buf.size());
    w_buf.copy_from_host(weight.data(), w_buf.size());
    Weight w{};
    w.payload = w.qdata = w_buf.data();
    w.scales            = static_cast<std::byte*>(w_buf.data()) + codes;
    w.payload_bytes     = weight.size();
    w.qdata_bytes       = codes;
    w.scale_bytes       = n * sizeof(float);
    w.qtype             = QType::F8E4M3_ROW_F32S;
    w.layout            = QuantLayout::RowScaled;
    w.n = w.shape[0] = w.padded_shape[0] = w.scale_ne[0] = n;
    w.k = w.shape[1] = w.padded_shape[1] = k;
    w.scale_nb[0]                        = sizeof(float);
    w.ndim                               = 2;
    std::vector<DeviceBuffer> buffers;
    std::vector<Tensor> out;
    for (const int rows : planes) {
        auto& b = buffers.emplace_back(static_cast<std::size_t>(rows) * tokens * 2U);
        out.emplace_back(b.data(), DType::BF16, std::initializer_list<int>{rows, tokens});
    }
    const auto bytes = ops::a8_projection_workspace_bytes(tokens, k);
    DeviceBuffer scratch(bytes + kGuard);
    scratch.fill_async(kGuardByte, device.stream);
    ops::a8_projection(Tensor(x_buf.data(), DType::BF16, {k, tokens}), w, out,
                       DeviceSpan{scratch.data(), bytes}, device.stream);
    device.synchronize();
    std::vector<std::uint8_t> tail(scratch.size());
    scratch.copy_to_host(tail.data(), tail.size());
    if (std::any_of(tail.begin() + static_cast<std::ptrdiff_t>(bytes), tail.end(),
                    [](auto b) { return b != kGuardByte; }))
        throw std::runtime_error("a8_projection wrote past its workspace");
    double worst = 0.0;
    for (const int t : {0, 6, 7, 127, 128, tokens / 2, tokens - 1}) {
        std::vector<double> rounded(k);
        double largest = 0.0;
        for (int i = 0; i < k; ++i)
            largest =
                std::max(largest, std::abs(decode_bf16(x[static_cast<std::size_t>(t) * k + i])));
        const double scale = static_cast<float>(largest / 448.0);
        for (int i = 0; i < k && scale != 0.0; ++i)
            rounded[i] = round_e4m3(static_cast<float>(
                             decode_bf16(x[static_cast<std::size_t>(t) * k + i]) / scale)) *
                         scale;
        double error = 0.0, norm = 0.0;
        int first = 0;
        for (std::size_t plane = 0; plane < out.size(); first += planes[plane++]) {
            std::vector<std::uint16_t> got(planes[plane]);
            buffers[plane].copy_to_host(got.data(), got.size() * 2U,
                                        static_cast<std::size_t>(t) * planes[plane] * 2U);
            for (int r = 0; r < planes[plane]; r += r % 64 == 15 ? 33 : 1) {
                const auto row = static_cast<std::size_t>(first + r);
                double sum     = 0.0;
                for (int i = 0; i < k; ++i)
                    sum += rounded[i] * decode_e4m3(std::to_integer<unsigned>(weight[row * k + i]));
                sum *= row_scales[row];
                const double d = decode_bf16(got[r]) - sum;
                error += d * d;
                norm += sum * sum;
            }
        }
        const double relative = norm == 0.0 ? (error == 0.0 ? 0.0 : 1.0) : std::sqrt(error / norm);
        worst                 = std::max(worst, relative);
    }
    std::cout << "A8 projection N=" << n << " K=" << k << " T=" << tokens
              << " represented rel_l2=" << worst << '\n';
    if (worst > 0.004) throw std::runtime_error("a8_projection differs from its FP64 reference");
}

} // namespace

void qwen4_dense_projection_cold(const DeviceContext& device) {
    struct Row {
        const Shape* shape;
        int copies;
    };

    const auto find = [](std::string_view role) {
        return &*std::ranges::find_if(kShapes, [&](const Shape& s) { return role == s.role; });
    };
    for (const auto& [shape, copies] :
         {Row{find("gdn-qkv-z"), 8}, Row{find("mixer-out"), 24}, Row{find("head"), 1},
          Row{find("router"), 100}, Row{find("gdn-ab"), 100}}) {
        const auto code_bytes =
            static_cast<std::size_t>(shape->n) * shape->k * (shape->fp8 ? 1U : 2U);
        const auto bytes  = code_bytes + (shape->fp8 ? shape->n * sizeof(float) : 0U);
        const auto stride = (bytes + 255U) / 256U * 256U;
        DeviceBuffer ring(stride * copies);
        ring.fill_async(0x35, device.stream);
        for (const int tokens : {3, 6, 8, 16, 32, 40, 64, 80, 512, 2048, 8192}) {
            if (tokens > 96 && shape->n == kHead.n) continue;
            DeviceBuffer x_buf(static_cast<std::size_t>(tokens) * shape->k * 2U);
            x_buf.fill_async(0x35, device.stream);
            const Tensor x(x_buf.data(), DType::BF16, {shape->k, tokens});
            std::vector<DeviceBuffer> buffers;
            std::vector<Tensor> out;
            for (const auto rows : shape->planes) {
                if (rows == 0) break;
                auto& buf = buffers.emplace_back(static_cast<std::size_t>(rows) * tokens * 4U);
                out.emplace_back(buf.data(), shape->fp32 ? DType::FP32 : DType::BF16,
                                 std::initializer_list<int>{rows, tokens});
            }
            const auto weight = [&](int c) {
                auto* base = static_cast<std::byte*>(ring.data()) + stride * c;
                Weight w{};
                w.payload = w.qdata = base;
                w.scales            = base + code_bytes;
                w.payload_bytes     = bytes;
                w.qdata_bytes       = code_bytes;
                w.scale_bytes       = bytes - code_bytes;
                w.qtype             = QType::F8E4M3_ROW_F32S;
                w.layout            = QuantLayout::RowScaled;
                w.n = w.shape[0] = w.padded_shape[0] = w.scale_ne[0] = shape->n;
                w.k = w.shape[1] = w.padded_shape[1] = shape->k;
                w.scale_nb[0]                        = sizeof(float);
                w.ndim                               = 2;
                return w;
            };
            const auto body = [&] {
                for (int c = 0; c < copies; ++c) {
                    if (!shape->fp8) {
                        const Tensor w(static_cast<std::byte*>(ring.data()) + stride * c,
                                       DType::BF16, {shape->k, shape->n});
                        ops::bf16_projection(x, w, out.front(), device.stream);
                        continue;
                    }
                    if (out.size() == 1U)
                        ops::linear(x, weight(c), out.front(), device.stream);
                    else
                        ops::linear(x, weight(c), std::span<const Tensor>{out}, device.stream);
                }
            };
            body();
            DeviceEventTimer timer{device};
            std::array<float, 5> us{};
            for (auto& sample : us) {
                timer.start();
                body();
                sample = timer.stop_ms() * 1000.0F / static_cast<float>(copies);
            }
            std::sort(us.begin(), us.end());
            std::cout << "cold " << shape->role << " T=" << tokens << " us=" << us[2]
                      << " GB/s=" << static_cast<double>(code_bytes) / 1000.0 / us[2] << '\n';
            if (tokens < ops::kA8ProjectionMinTokens || !shape->fp8 || shape->n == kHead.n)
                continue;
            DeviceBuffer scratch(ops::a8_projection_workspace_bytes(tokens, shape->k));
            for (auto& sample : us) {
                timer.start();
                for (int c = 0; c < copies; ++c)
                    ops::a8_projection(x, weight(c), out,
                                       DeviceSpan{scratch.data(), scratch.size()}, device.stream);
                sample = timer.stop_ms() * 1000.0F / static_cast<float>(copies);
            }
            std::sort(us.begin(), us.end());
            std::cout << "cold a8 " << shape->role << " T=" << tokens << " us=" << us[2] << '\n';
        }
    }
}

void qwen4_dense_projection_a8(const DeviceContext& device) {
    // 2100 tokens take the 256-row blocks, with a partial last token tile.
    for (const int tokens : {1024, 1100, 2100}) {
        check_a8(device, 12288, 2048, {8192, 4096}, tokens);
        check_a8(device, 9216, 2048, {4096, 512, 4096, 512}, tokens);
        check_a8(device, 2048, 4096, {2048}, tokens);
    }
}

void qwen4_dense_projection_wide_head(const DeviceContext& device) {
    run_shape(device, kHead, kWideHeadTokens, Panel::Oracle);
}

} // namespace ninfer::test
