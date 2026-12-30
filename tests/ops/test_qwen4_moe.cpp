#include "ops/qwen4_moe_oracle.h"

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/moe_experts.h"
#include "ninfer/ops/moe_route.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ninfer::test {
namespace {

// Independent fixture dimensions and byte layout, from moe-expert-tiles-v1.
constexpr int H               = 2048;
constexpr int I               = 512;
constexpr int E               = 256;
constexpr int K               = 8;
constexpr int R               = 288;
constexpr int kChunk          = 2304;
constexpr int kGateChunks     = 512;
constexpr std::size_t kRecord = 1769472;
constexpr int kOracleThreads  = 8;
constexpr auto a16            = ops::MoeActivationProfile::A16;
constexpr auto a8             = ops::MoeActivationProfile::A8;

struct Rng {
    std::uint32_t state;

    std::uint32_t next() {
        state ^= state << 13U;
        state ^= state >> 17U;
        state ^= state << 5U;
        return state;
    }
};

double bf16(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

const std::array<double, 256> kFp8 = []() noexcept {
    std::array<double, 256> table{};
    for (unsigned c = 0; c < table.size(); ++c) {
        const int exponent  = static_cast<int>((c >> 3U) & 15U);
        const auto mantissa = c & 7U;
        const double value  = exponent == 0 ? std::ldexp(static_cast<double>(mantissa), -9)
                                            : std::ldexp(1.0 + mantissa / 8.0, exponent - 7);
        table[c]            = (c & 128U) == 0 ? value : -value;
    }
    table[127] = table[255] = std::numeric_limits<double>::quiet_NaN();
    return table;
}();

std::uint16_t bf16_rne(double x) {
    const auto u = std::bit_cast<std::uint32_t>(static_cast<float>(x));
    return static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U);
}

// Independent nearest-value search in the monotone decoded magnitude table.
std::uint8_t fp8_rne(float x) {
    const double abs = std::abs(static_cast<double>(x));
    const auto end   = kFp8.begin() + 127;
    const auto hi    = std::lower_bound(kFp8.begin(), end, abs);
    auto code        = static_cast<unsigned>(hi - kFp8.begin());
    if (hi == end)
        --code;
    else if (code > 0) {
        const auto lo_dist = abs - hi[-1], hi_dist = *hi - abs;
        if (lo_dist < hi_dist || (lo_dist == hi_dist && (code & 1U))) --code;
    }
    return static_cast<std::uint8_t>(code | (std::signbit(x) ? 128U : 0U));
}

template <std::size_t KRow>
float encode_row(std::array<double, KRow>& row, std::uint8_t* codes = nullptr) {
    float maximum = 0.0F;
    for (double v : row) maximum = std::max(maximum, static_cast<float>(std::abs(v)));
    const float scale = maximum / 448.0F;
    for (std::size_t j = 0; j < KRow; ++j) {
        const auto code =
            maximum == 0.0F ? std::uint8_t{0} : fp8_rne(static_cast<float>(row[j]) / scale);
        if (codes != nullptr) codes[j] = code;
        row[j] = kFp8[code] * scale;
    }
    return scale;
}

void check_activation_codec(const DeviceContext& device) {
    constexpr int tokens = 9;
    constexpr std::array ties{1.0625,   1.1875,   -1.0625,  0x1.8p-9, 0x1p-10,
                              -0x1p-10, 0x1.4p-8, 0x1.ep-7, -0.0,     -0x1p-12,
                              448.0,    -448.0,   240.0,    232.0,    248.0};
    Rng rng{0x123541dU};
    std::vector<std::uint16_t> input(tokens * H);
    std::vector<std::uint8_t> expected(tokens * H);
    std::vector<float> row_scales(tokens);
    for (int t = 0; t < tokens; ++t) {
        std::array<double, H> row{};
        for (int k = 0; k < H; ++k) {
            const double base = static_cast<double>(static_cast<int>(rng.next() % 4096) - 2048);
            double value      = std::ldexp(base, t - 15);
            if (t == 0) value = k % 3 == 0 ? -0.0 : 0.0;
            if (t == 1) value = ties[k % ties.size()];
            if (t == 2) value = k == 7 ? 7.0 : std::ldexp(ties[k % 8], -6);
            if (t == 3) value = k == 159 ? 30000.0 : std::ldexp(base, -11);
            if (t == 4) value = std::ldexp(base, -138); // BF16 subnormals; subnormal FP32 scale.
            input[t * H + k] = bf16_rne(value);
            row[k]           = bf16(input[t * H + k]);
        }
        row_scales[t] = encode_row(row, expected.data() + t * H);
    }
    DeviceBuffer x(input.size() * sizeof(input[0]));
    DeviceBuffer codes(expected.size());
    DeviceBuffer scales(row_scales.size() * sizeof(row_scales[0]));
    x.copy_from_host(input.data(), x.size());
    codes.fill(255);
    scales.fill(255);
    Tensor c(codes.data(), DType::FP8_E4M3FN, {H, tokens});
    Tensor s(scales.data(), DType::FP32, {tokens});
    ops::moe_activation_quantize(Tensor(x.data(), DType::BF16, {H, tokens}), c, s, device.stream);
    device.synchronize();
    std::vector<std::uint8_t> got(expected.size());
    std::vector<float> got_scales(row_scales.size());
    codes.copy_to_host(got.data(), codes.size());
    scales.copy_to_host(got_scales.data(), scales.size());
    if (std::memcmp(got_scales.data(), row_scales.data(), scales.size()) != 0)
        throw std::runtime_error("MoE A8 codec: FP32 scale bits differ");
    const auto mismatch = std::mismatch(got.begin(), got.end(), expected.begin());
    if (mismatch.first != got.end()) {
        const auto at = mismatch.first - got.begin();
        std::cerr << "A8 code at row " << at / H << " column " << at % H << ": got "
                  << unsigned{*mismatch.first} << " want " << unsigned{*mismatch.second} << '\n';
        throw std::runtime_error("MoE A8 codec: FP8 code bits differ");
    }
    std::cout << "MoE A8 codec: exact FP8 codes and FP32 scale bits\n";
}

struct Expert {
    std::vector<double> gate;
    std::vector<double> up;
    std::vector<double> down;
};

// Unpack logical rows, rather than using the kernel's word loader, lane fragments,
// LUTs or vector math. Gate and up have the same logical row at separate local rows.
std::vector<double> unpack(const std::uint8_t* bytes, int matrix, double multiplier) {
    const bool down           = matrix == 2;
    const int rows            = down ? H : I;
    const int columns         = down ? I : H;
    const int tile_rows       = down ? 32 : 16;
    const int chunks_per_tile = columns / 128;
    const int plane           = down ? kGateChunks : 0;
    constexpr std::array levels{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
    std::vector<double> w(static_cast<std::size_t>(rows) * columns);
    for (int row = 0; row < rows; ++row) {
        const int r           = row % tile_rows + (matrix == 1 ? 16 : 0);
        const auto tile_chunk = plane + static_cast<std::size_t>(row / tile_rows) * chunks_per_tile;
        const auto* tile      = bytes + tile_chunk * kChunk;
        for (int col = 0; col < columns; ++col) {
            const int c         = col % 128;
            const int i         = c % 32;
            const auto* chunk   = tile + static_cast<std::size_t>(col / 128) * kChunk;
            const int lane      = (r % 8) * 4 + c / 32;
            const auto s        = chunk[lane * 8 + 2 * (r / 8) + i / 16];
            const auto packed   = chunk[256 + 512 * (i / 8) + 16 * lane + 4 * (r / 8) + i % 8 / 2];
            const unsigned code = (packed >> (4 * (col % 2))) & 15U;
            const double v      = levels[code & 7U] * kFp8[s] * multiplier;
            w[static_cast<std::size_t>(row) * columns + col] = code < 8U ? v : -v;
        }
    }
    return w;
}

std::vector<double> evaluate(const Expert& w, const std::array<double, H>& x, bool use_a8) {
    std::array<double, I> mid{};
    for (int i = 0; i < I; ++i) {
        const auto offset = static_cast<std::size_t>(i) * H;
        const double g    = std::inner_product(x.begin(), x.end(), w.gate.begin() + offset, 0.0);
        const double u    = std::inner_product(x.begin(), x.end(), w.up.begin() + offset, 0.0);
        mid[i]            = (g / (1.0 + std::exp(-g))) * u;
    }
    // A8's down codec explicitly takes BF16 rows; A16 has no public gated cast.
    if (use_a8) {
        for (auto& v : mid) v = bf16(bf16_rne(v));
        encode_row(mid);
    }
    std::vector<double> out(H);
    for (int h = 0; h < H; ++h)
        out[h] = std::inner_product(mid.begin(), mid.end(),
                                    w.down.begin() + static_cast<std::ptrdiff_t>(h) * I, 0.0);
    return out;
}

struct Fp8Term {
    int row;
    int col;
    std::uint8_t code;
};

struct SharedWeights {
    DeviceBuffer payload;
    Weight weight;
    std::vector<double> decoded;

    SharedWeights(int rows, int cols, Rng& rng) {
        const auto elems = static_cast<std::size_t>(rows) * cols;
        std::vector<std::uint8_t> codes(elems);
        std::vector<float> scales(rows);
        decoded.resize(elems);
        for (auto& scale : scales)
            scale = (1.0F + static_cast<float>(rng.next() % 128) / 128.0F) * 0x1p-10F;
        for (std::size_t i = 0; i < elems; ++i) {
            const auto c = rng.next() & 255U;
            codes[i]     = static_cast<std::uint8_t>((c & 127U) == 127U ? c - 1 : c);
            decoded[i]   = kFp8[codes[i]] * scales[i / cols];
        }
        upload(rows, cols, codes, scales);
    }

    SharedWeights(int rows, int cols, std::initializer_list<Fp8Term> terms, float scale) {
        std::vector<std::uint8_t> codes(static_cast<std::size_t>(rows) * cols);
        std::vector<float> scales(rows, 1.0F);
        for (auto [row, col, code] : terms) {
            codes[static_cast<std::size_t>(row) * cols + col] = code;
            scales[row]                                       = scale;
        }
        upload(rows, cols, codes, scales);
    }

    SharedWeights(int rows, int cols, std::span<const std::byte> bytes) {
        const auto elems = static_cast<std::size_t>(rows) * cols;
        std::vector<std::uint8_t> codes(elems);
        std::vector<float> scales(rows);
        if (bytes.size() != elems + scales.size() * sizeof(float))
            throw std::runtime_error("MoE artifact: wrong shared payload size");
        std::memcpy(codes.data(), bytes.data(), elems);
        std::memcpy(scales.data(), bytes.data() + elems, scales.size() * sizeof(float));
        decoded.resize(elems);
        for (std::size_t i = 0; i < elems; ++i) decoded[i] = kFp8[codes[i]] * scales[i / cols];
        upload(rows, cols, codes, scales);
    }

private:
    void upload(int rows, int cols, const std::vector<std::uint8_t>& codes,
                const std::vector<float>& scales) {
        const auto elems       = codes.size();
        const auto scale_bytes = scales.size() * sizeof(float);
        payload                = DeviceBuffer(elems + scale_bytes);
        payload.copy_from_host(codes.data(), elems);
        payload.copy_from_host(scales.data(), scale_bytes, elems);
        weight.payload = weight.qdata = payload.data();
        weight.scales                 = static_cast<const std::byte*>(payload.data()) + elems;
        weight.payload_bytes          = elems + scale_bytes;
        weight.qdata_bytes            = elems;
        weight.scale_bytes            = scale_bytes;
        weight.qtype                  = QType::F8E4M3_ROW_F32S;
        weight.layout                 = QuantLayout::RowScaled;
        weight.ndim                   = 2;
        weight.n = weight.shape[0] = weight.padded_shape[0] = weight.scale_ne[0] = rows;
        weight.k = weight.shape[1] = weight.padded_shape[1] = cols;
        weight.scale_nb[0]                                  = sizeof(float);
    }
};

using InputRow = std::array<std::uint16_t, H>;

std::vector<InputRow> make_activations(int tokens) {
    // Synthetic post-HC-like inputs: roughly normalized channels attenuated by
    // the HC read gates (RMS ~0.5), with occasional larger channels. Generate
    // an independent signature for every token, including tokens 32 apart in
    // the same expert's spread bin. All profiles/placements use the same bits.
    std::mt19937 rng(0x924a1dU);
    std::normal_distribution<double> normal(0.0, 0.5);
    std::vector<InputRow> rows(tokens);
    for (int t = 0; t < tokens; ++t) {
        for (auto& x : rows[t]) x = bf16_rne(normal(rng));
        if (t % 8 == 0) rows[t][(113 * t + 31) % H] = bf16_rne(t % 16 == 0 ? 4.0 : -4.0);
    }
    return rows;
}

struct Bank {
    std::vector<std::uint8_t> records;
    std::array<float, E * 3> scales{};
    DeviceBuffer resident;
    DeviceBuffer scale_storage{sizeof(scales)};
    std::unique_ptr<PinnedHostBuffer> tail;
    std::uint64_t mapped = 0;
    Rng rng{0x681dfa0dU};
    SharedWeights gate{I, H, rng};
    SharedWeights up{I, H, rng};
    SharedWeights down{H, I, rng};
    Expert shared;
    const bool real_records;

    explicit Bank(const artifact::Reader* reader = nullptr)
        : records((reader == nullptr ? E : 2 * K) * kRecord), resident(records.size()),
          real_records(reader != nullptr) {
        if (reader != nullptr) {
            const auto payload         = reader->payload("text/routed_experts/records").data;
            const auto multipliers     = reader->payload("text/routed_experts/matrix_scales").data;
            constexpr auto scale_bytes = 2 * K * 3 * sizeof(float);
            if (payload.size() < records.size() || multipliers.size() < scale_bytes)
                throw std::runtime_error("MoE artifact: truncated routed payload");
            std::memcpy(records.data(), payload.data(), records.size());
            std::memcpy(scales.data(), multipliers.data(), scale_bytes);
            gate = SharedWeights(I, H, reader->payload("text/layers/0/moe/shared_gate").data);
            up   = SharedWeights(I, H, reader->payload("text/layers/0/moe/shared_up").data);
            down = SharedWeights(H, I, reader->payload("text/layers/0/moe/shared_down").data);
        } else {
            for (auto& s : scales)
                s = (1.0F + static_cast<float>(rng.next() & 1023U) / 1024.0F) * 0x1p-12F;
            // Index-varying finite bytes inhabit every scale group, nibble, tile and plane.
            for (std::size_t p = 0; p < records.size(); p += kChunk) {
                for (int i = 0; i < 256; ++i)
                    records[p + i] = static_cast<std::uint8_t>(rng.next() % 127U);
                for (int i = 256; i < kChunk; ++i)
                    records[p + i] = static_cast<std::uint8_t>(rng.next());
            }
        }
        resident.copy_from_host(records.data(), records.size());
        scale_storage.copy_from_host(scales.data(), sizeof(scales));
        shared = {std::move(gate.decoded), std::move(up.decoded), std::move(down.decoded)};
    }

    std::uint64_t address(int record, bool host_tail) {
        if (static_cast<std::size_t>(record) >= records.size() / kRecord) return 0;
        const int mapped_records = real_records ? 2 * K : K;
        if (host_tail && record < mapped_records) {
            if (tail == nullptr) {
                const auto bytes = mapped_records * kRecord;
                tail             = std::make_unique<PinnedHostBuffer>(bytes);
                std::memcpy(tail->data(), records.data(), bytes);
                void* ptr = nullptr;
                HIP_CHECK(hipHostGetDevicePointer(&ptr, tail->data(), 0));
                mapped = reinterpret_cast<std::uint64_t>(ptr);
                if (mapped % 256 != 0U) throw std::runtime_error("unaligned mapped record");
            }
            return mapped + static_cast<std::size_t>(record) * kRecord;
        }
        return reinterpret_cast<std::uint64_t>(resident.data()) +
               static_cast<std::size_t>(record) * kRecord;
    }

    Expert decode(int expert, int record) const {
        const auto* bytes = records.data() + static_cast<std::size_t>(record) * kRecord;
        const auto m      = 3 * static_cast<std::size_t>(expert);
        return {unpack(bytes, 0, scales[m]), unpack(bytes, 1, scales[m + 1]),
                unpack(bytes, 2, scales[m + 2])};
    }
};

struct Route {
    std::array<int, K> ids;
    std::array<double, K> weights;
    double shared;
};

Route oracle_route(const float* logits) {
    std::array<int, E> ids{};
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    // Check the checkpoint's full softmax, then renormalization of the selected eight.
    std::array<double, E> probabilities{};
    double sum = 0.0;
    for (int e = 0; e < E; ++e)
        sum += probabilities[e] = std::exp(double{logits[e]} - logits[ids[0]]);
    for (auto& p : probabilities) p /= sum;
    Route route{};
    double selected = 0.0;
    for (int j = 0; j < K; ++j) {
        route.ids[j] = ids[j];
        selected += probabilities[ids[j]];
    }
    for (int j = 0; j < K; ++j) route.weights[j] = probabilities[ids[j]] / selected;
    route.shared = 1.0 / (1.0 + std::exp(-double{logits[E]}));
    return route;
}

enum class Routes { Repeated, Spread, Disjoint, SameLane, OneHotExpert };

std::string_view route_name(Routes routes) {
    switch (routes) {
    case Routes::Repeated:
        return "repeated";
    case Routes::Spread:
        return "spread";
    case Routes::Disjoint:
        return "disjoint";
    case Routes::SameLane:
        return "same-lane";
    case Routes::OneHotExpert:
        return "one-hot";
    }
    throw std::logic_error("MoE: unknown route fixture");
}

constexpr std::array<int, K> kSameLaneIds{0, 32, 64, 96, 128, 160, 192, 224};

struct Case {
    int tokens;
    int width;
    Routes routes;
    bool tail;
    bool graph                        = false;
    int capacity_end                  = 0;
    ops::MoeActivationProfile profile = a16;
    bool compare_placements           = false;
};

int source_column(int t, int width, const std::vector<int>& valid) {
    if (valid.empty()) return t;
    const int row = t / width;
    return row * width + std::min(valid[row] - 1, t % width);
}

std::vector<float> control(const Case& c, Routes routes, const std::vector<int>& valid, int shift) {
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> logits(static_cast<std::size_t>(c.tokens) * R, kNaN);
    for (int t = 0; t < c.tokens; ++t) {
        if (t != source_column(t, c.width, valid)) continue;
        auto* row = logits.data() + static_cast<std::size_t>(t) * R;
        for (int e = 0; e < E; ++e) row[e] = -9.0F - static_cast<float>((17 * e + t) % E) / 128.0F;
        if (routes == Routes::SameLane) {
            for (int j = 0; j < K; ++j) row[kSameLaneIds[j]] = static_cast<float>(K - j);
            row[255] = row[224]; // Boundary tie: 224 wins, 255 is excluded.
        } else {
            const int group = routes == Routes::Repeated
                                  ? 0
                                  : (t + shift) % (routes == Routes::Disjoint ? 2 : E / K);
            const int first = K * group;
            for (int j = 0; j < K; ++j)
                row[first + j] = j < 6 ? 1.5F - static_cast<float>((j + t) % 6) / 4.0F : -0.25F;
            // Tie crossing the selected/unselected boundary; also test signed-zero ties.
            if (first + K < E) row[first + K] = -0.25F;
            if (t % 13 == 0) {
                row[first + 6] = -0.0F;
                row[first + 7] = +0.0F;
                if (first + K < E) row[first + K] = +0.0F;
            }
        }
        row[E] = t % 5 == 1 ? -80.0F : static_cast<float>((t % 11) - 5) / 3.0F;
        if (routes == Routes::OneHotExpert) {
            // Every token contributes only expert 0. The other seven valid/distinct
            // slots still exercise many small bins and the slot-order merge.
            for (int e = 0; e <= E; ++e) row[e] -= 160.0F;
            row[0] = 3.0F;
        }
        row[E + 1] = 1000.0F;
    }
    return logits;
}

template <typename T>
std::vector<T> readback(const DeviceBuffer& device) {
    std::vector<T> v(device.size() / sizeof(T));
    device.copy_to_host(v.data(), device.size());
    return v;
}

template <typename T>
bool same_bits(const DeviceBuffer& buffer, const std::vector<T>& expected) {
    const auto got = readback<T>(buffer);
    return std::memcmp(got.data(), expected.data(), buffer.size()) == 0;
}

void check_reject_before_enqueue(const DeviceContext& device, const Tensor& x, const Tensor& ids,
                                 const Tensor& weights, const Tensor& shared,
                                 const ops::MoeExpertBank& bank, Tensor& y, WorkspaceArena& work) {
    const auto check = [&](const Tensor& input, const ops::MoeExpertBank& bad) {
        DecodeGraphDefinition graph;
        bool rejected = false;
        graph.capture(device.stream, [&] {
            try {
                ops::moe_experts(input, ids, weights, shared, bad, a16, y, work, device.stream);
            } catch (const std::invalid_argument&) { rejected = true; }
        });
        graph.rewrite([](hipGraph_t captured) {
            std::size_t nodes = 0;
            HIP_CHECK(hipGraphGetNodes(captured, nullptr, &nodes));
            if (nodes != 0) throw std::runtime_error("moe_experts: rejected after enqueuing work");
            return std::vector<std::shared_ptr<DeviceArena>>{};
        });
        if (!rejected) throw std::runtime_error("moe_experts: accepted invalid shared operand");
    };
    for (auto field : {&ops::MoeExpertBank::shared_gate, &ops::MoeExpertBank::shared_up,
                       &ops::MoeExpertBank::shared_down}) {
        auto bad            = bank;
        (bad.*field).scales = (bad.*field).qdata;
        check(x, bad);
    }
    auto aliased = x;
    aliased.data = const_cast<void*>(bank.shared_gate.payload);
    check(aliased, bank);
    std::cout << "shared descriptor and alias errors rejected with zero graph nodes\n";
}

enum class SparseProbe { Cancellation, Subnormal, SplitK };

void run_sparse_case(const DeviceContext& device, int tokens, SparseProbe probe) {
    const bool cancellation                 = probe == SparseProbe::Cancellation;
    const bool split_k                      = probe == SparseProbe::SplitK;
    constexpr int mid                       = 315;
    constexpr int other_mid                 = 187;
    constexpr int other_k                   = 139;
    constexpr int row                       = 1045;
    constexpr int shared_row                = 1054;
    constexpr float one_plus_ulp            = 1.0F + 0x1p-23F;
    constexpr float three_quarters_plus_ulp = 0.75F + 0x1p-23F;
    using Terms                             = std::initializer_list<Fp8Term>;
    const SharedWeights gate(I, H,
                             split_k ? Terms{{other_mid, 0, 0x58},
                                             {other_mid, other_k, 0x58},
                                             {mid, 0, 0x58},
                                             {mid, other_k, 0x58}}
                                     : Terms{{mid, 0, 0x60}},
                             1.0F);
    const SharedWeights up(I, H,
                           split_k ? Terms{{other_mid, 0, 0x40},
                                           {other_mid, other_k, 0x05},
                                           {mid, 0, 0x40},
                                           {mid, other_k, 0x05}}
                                   : Terms{{mid, 0, 0x10}},
                           split_k ? 0x1p-6F : 1.0F);
    const SharedWeights down(H, I,
                             split_k ? Terms{{shared_row, other_mid, 0x38}, {shared_row, mid, 0x34}}
                                     : Terms{{row, mid, 0x38}},
                             split_k ? 1.0F : one_plus_ulp);

    // Only expert 0 has nonzero terms; all other selected experts address a zero record.
    std::vector<std::uint8_t> bytes(2 * kRecord);
    if (split_k) {
        // Literal chunks for G/U rows 187 and 315, each with columns 0 and 139.
        // All nonzero E2M1 codes are 1; the E4M3 codes match the shared terms above.
        for (const int chunk : {176, 304}) {
            const int first     = chunk * kChunk;
            const int second    = first + kChunk;
            bytes[first + 98]   = 0x58;
            bytes[first + 452]  = 0x02;
            bytes[first + 102]  = 0x40;
            bytes[first + 460]  = 0x02;
            bytes[second + 98]  = 0x58;
            bytes[second + 965] = 0x20;
            bytes[second + 102] = 0x05;
            bytes[second + 973] = 0x20;
        }
        // D row 1045, columns 187 and 315 (same odd local column in adjacent chunks).
        bytes[641 * kChunk + 173]  = 0x38;
        bytes[641 * kChunk + 2137] = 0x20;
        bytes[642 * kChunk + 173]  = 0x34;
        bytes[642 * kChunk + 2137] = 0x20;
    } else {
        // G/U row 315, column 0, and D row 1045, column 315.
        bytes[304 * kChunk + 98]   = 0x58; // E4M3 16 * E2M1 2 -> gate 32
        bytes[304 * kChunk + 452]  = 0x04;
        bytes[304 * kChunk + 102]  = 0x10; // E4M3 1/32 * E2M1 1
        bytes[304 * kChunk + 460]  = 0x02;
        bytes[642 * kChunk + 173]  = cancellation ? 0x38 : 0x03; // 1 or subnormal 3*2^-9
        bytes[642 * kChunk + 2137] = cancellation ? 0xa0 : 0xd0; // high nibble: -1 or -3
    }
    DeviceBuffer records(bytes.size());
    records.copy_from_host(bytes.data(), bytes.size());
    const auto first = reinterpret_cast<std::uint64_t>(records.data());
    std::array<std::uint64_t, E> addresses{};
    addresses.fill(first + kRecord);
    addresses[0] = first;
    DeviceBuffer table(sizeof(addresses));
    table.copy_from_host(addresses.data(), sizeof(addresses));
    std::array<float, E * 3> scales;
    scales.fill(1.0F);
    if (cancellation) scales[2] = three_quarters_plus_ulp;
    if (split_k) scales[1] = 0x1p-6F;
    DeviceBuffer matrix_scales(sizeof(scales));
    matrix_scales.copy_from_host(scales.data(), sizeof(scales));
    const ops::MoeExpertBank bank{Tensor(table.data(), DType::I64, {E}),
                                  Tensor(matrix_scales.data(), DType::FP32, {3, E}), gate.weight,
                                  up.weight, down.weight};

    const auto t = static_cast<std::size_t>(tokens);
    std::vector<std::uint16_t> x_words(t * H);
    std::vector<int> id_words(t * K);
    for (std::size_t j = 0; j < t; ++j) {
        x_words[j * H] = 0x3f80; // x[0] = 1
        if (split_k) x_words[j * H + other_k] = 0x3f80;
        std::iota(id_words.data() + j * K, id_words.data() + (j + 1) * K, 0);
    }
    const std::vector<float> weights(t * K, 1.0F);
    const std::vector<float> shared(t, split_k ? 1.0F : (cancellation ? 0.75F : 0.0F));
    DeviceBuffer x_buf(x_words.size() * sizeof(x_words[0]));
    DeviceBuffer ids_buf(id_words.size() * sizeof(id_words[0]));
    DeviceBuffer weights_buf(weights.size() * sizeof(weights[0]));
    DeviceBuffer shared_buf(shared.size() * sizeof(shared[0]));
    DeviceBuffer out(x_buf.size());
    x_buf.copy_from_host(x_words.data(), x_buf.size());
    ids_buf.copy_from_host(id_words.data(), ids_buf.size());
    weights_buf.copy_from_host(weights.data(), weights_buf.size());
    shared_buf.copy_from_host(shared.data(), shared_buf.size());
    out.fill(255);
    const Tensor x(x_buf.data(), DType::BF16, {H, tokens});
    const Tensor ids(ids_buf.data(), DType::I32, {K, tokens});
    const Tensor w(weights_buf.data(), DType::FP32, {K, tokens});
    const Tensor s(shared_buf.data(), DType::FP32, {tokens});
    Tensor y(out.data(), DType::BF16, {H, tokens});
    WorkspaceArena work(
        ops::moe_experts_workspace_capacity_bytes(ops::kQwen4Moe, tokens, tokens, a16));
    if (cancellation) check_reject_before_enqueue(device, x, ids, w, s, bank, y, work);
    ops::moe_experts(x, ids, w, s, bank, a16, y, work, device.stream);
    device.synchronize();

    // SiLU(32)/32 is 1 to BF16 precision. In the cancellation probe, the separately
    // rounded shared product is 0.75 + 2^-23, exactly cancelling the routed slot; an FMA
    // instead leaves -2^-25. For the sparse codec probe, D[1045,315] = -9*2^-9 is the
    // sole output and the exact BF16 rounding of the unrounded FP64 result at that row.
    // Split-K profile probe (separate routed/shared rows): gate = 16 + 16 and up =
    // (2 + 5*2^-9)/64 give SiLU(gate)*up ~= 1 + 5*2^-10. The BF16 down operand is
    // 1 + 2^-7. With D = [1, 3/4], final BF16 is 1.765625 (0x3fe2), versus
    // 1.7578125 (0x3fe1) with no gated rounding, or 1.75 if the up subnormal is lost.
    const char* name = split_k ? "split-K gated rounding and shared FP8 subnormal"
                               : (cancellation ? "shared FP32 cancellation" : "subnormal scale");
    const auto got   = readback<std::uint16_t>(out);
    for (std::size_t i = 0; i < got.size(); ++i) {
        double expected = 0.0;
        if (split_k && (i % H == row || i % H == shared_row))
            expected = 1.765625;
        else if (probe == SparseProbe::Subnormal && i % H == row)
            expected = -0x1.2p-6;
        if (bf16(got[i]) != expected) {
            std::cerr << name << ": T=" << tokens << " row=" << i % H << " expected=" << expected
                      << " got=" << bf16(got[i]) << '\n';
            throw std::runtime_error("moe_experts: exact sparse probe failed");
        }
    }
    std::cout << "T=" << tokens << ' ' << name << " exact BF16 result\n";
}

void check_probability(float value, double expected) {
    if (!std::isfinite(value) || std::abs(value - expected) > 2.0e-7 + expected * 1.0e-6)
        throw std::runtime_error("moe_route: selected softmax or shared sigmoid mismatch");
}

std::vector<int> oracle_tokens(int tokens) {
    std::vector<int> sampled;
    if (tokens <= 128) {
        sampled.resize(tokens);
        std::iota(sampled.begin(), sampled.end(), 0);
        return sampled;
    }
    // Include every lane in the first 64-assignment repeated job and the
    // whole 25-assignment tail at T=2073. Stratify the interior to also check
    // later jobs and panels (especially the strided expert bins under spread).
    constexpr int head = 64;
    constexpr int tail = 32;
    for (int t = 0; t < head; ++t) sampled.push_back(t);
    Rng rng{0x8367e579U};
    const int interior     = tokens - head - tail;
    const int strata_count = std::min(64, interior);
    for (int s = 0; s < strata_count; ++s) {
        const int lo = s * interior / strata_count;
        const int hi = (s + 1) * interior / strata_count;
        sampled.push_back(head + lo + static_cast<int>(rng.next() % (hi - lo)));
    }
    for (int t = tokens - tail; t < tokens; ++t) sampled.push_back(t);
    return sampled;
}

struct MixtureError {
    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0, max_err = 0.0;

    void add(double got, double want) {
        if (!std::isfinite(want)) throw std::runtime_error("MoE: nonfinite oracle");
        const double error = std::abs(got - want);
        err2 += error * error;
        ref2 += want * want;
        max_abs = std::max(max_abs, std::abs(want));
        max_err = std::max(max_err, error);
    }
};

void check_mixture(const Case& c, Routes pattern, int replay, const Bank& bank,
                   const std::array<int, E>& record_of, const std::vector<InputRow>& words,
                   const std::vector<Route>& routes, const std::vector<float>& weights,
                   const std::vector<float>& shared, const std::vector<std::uint16_t>& y) {
    // Even rows not selected for the dense FP64 oracle must be written.
    for (auto v : y)
        if (!std::isfinite(bf16(v))) throw std::runtime_error("MoE: nonfinite output");
    const bool use_a8  = c.profile == a8;
    const auto sampled = oracle_tokens(c.tokens);
    using Row          = std::array<double, H>;
    std::vector<Row> x(sampled.size()), x_a8(use_a8 ? sampled.size() : 0);
    constexpr int slots = K + 1;
    std::array<std::vector<std::size_t>, E + 1> assignments;
    for (std::size_t r = 0; r < sampled.size(); ++r) {
        const int t = sampled[r];
        std::ranges::transform(words[t], x[r].begin(), bf16);
        if (use_a8) {
            x_a8[r] = x[r];
            encode_row(x_a8[r]);
        }
        for (int j = 0; j < K; ++j) assignments[routes[t].ids[j]].push_back(r * slots + j);
        assignments[E].push_back(r * slots + K);
    }

    // Decode each used record only once per check, then evaluate its sampled
    // assignments from the public BF16 inputs and, for the A8 control, from
    // the separately encoded inputs. Keep partials by slot, not by worker order.
    std::vector<std::vector<double>> math(sampled.size() * slots), represented;
    if (use_a8) represented.resize(math.size());
    std::array<std::future<void>, kOracleThreads - 1> workers;
    const auto project = [&](int worker) {
        for (int e = worker; e <= E; e += kOracleThreads) {
            if (assignments[e].empty()) continue;
            const Expert decoded = e == E ? Expert{} : bank.decode(e, record_of[e]);
            const Expert& w      = e == E ? bank.shared : decoded;
            for (auto a : assignments[e]) {
                math[a] = evaluate(w, x[a / slots], false);
                if (use_a8) represented[a] = evaluate(w, x_a8[a / slots], true);
            }
        }
    };
    for (int w = 1; w < kOracleThreads; ++w)
        workers[w - 1] = std::async(std::launch::async, project, w);
    project(0);
    for (auto& worker : workers) worker.get();

    const auto compare = [&](const auto& outputs, std::string_view oracle, double l2_limit,
                             double gross_limit) {
        MixtureError error;
        for (std::size_t r = 0; r < sampled.size(); ++r) {
            const int t = sampled[r];
            for (int h = 0; h < H; ++h) {
                double want = 0.0;
                for (int j = 0; j < K; ++j) want += weights[t * K + j] * outputs[r * slots + j][h];
                want += shared[t] * outputs[r * slots + K][h];
                error.add(bf16(y[t * H + h]), want);
            }
        }
        const double l2    = std::sqrt(error.err2 / error.ref2);
        const double gross = error.max_err / error.max_abs;
        std::cout << "T=" << c.tokens << " packed_width=" << c.width
                  << " routes=" << route_name(pattern)
                  << " records=" << (bank.real_records ? "artifact" : "synthetic")
                  << " mapped_tail=" << c.tail << " profile=" << (use_a8 ? "a8" : "a16")
                  << " graph=" << c.graph << " replay=" << replay << " sampled=" << sampled.size()
                  << " oracle=" << oracle << " rel_l2=" << l2 << " gross=" << gross << '\n';
        if (!(l2 <= l2_limit && gross <= gross_limit))
            throw std::runtime_error("moe_experts: FP64 oracle bound exceeded");
    };
    // Upstream's A8 bound allows E4M3 RNE at the input and gated product (each
    // ~2.6% RMS, with input error propagating through both G and U). The A16
    // and represented-A8 checks primarily allow BF16 rounding, not A8 codec loss.
    compare(math, "unquantized-fp64", use_a8 ? 7.0e-2 : 5.0e-3, use_a8 ? 1.1e-1 : 8.0e-3);
    if (use_a8) compare(represented, "represented-a8", 5.0e-3, 8.0e-3);
}

template <class F>
float time_op(const DeviceContext& device, int tokens, const F& op) {
    DeviceEventTimer timer(device);
    std::array<float, 5> samples{};
    const int repeats = tokens > 96 ? 3 : 30;
    for (int i = 0; i < repeats; ++i) op();
    device.synchronize();
    for (auto& sample : samples) {
        timer.start();
        for (int i = 0; i < repeats; ++i) op();
        sample = timer.stop_ms() * (1000.0F / static_cast<float>(repeats));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

void run_case(const DeviceContext& device, Bank& bank, const Case& c,
              void (*timing_guard)(std::string_view), WorkspaceArena* interval_work = nullptr) {
    const auto tokens = static_cast<std::size_t>(c.tokens);
    DeviceBuffer table(E * sizeof(std::uint64_t));
    DeviceBuffer input(tokens * H * sizeof(std::uint16_t));
    DeviceBuffer logits(tokens * R * sizeof(float));
    DeviceBuffer ids(tokens * K * sizeof(int));
    DeviceBuffer weights(tokens * K * sizeof(float));
    DeviceBuffer shared(tokens * sizeof(float));
    DeviceBuffer out(input.size());
    DeviceBuffer counts(2 * E * sizeof(std::uint64_t));
    DeviceBuffer valid(c.width > 1 ? tokens / c.width * sizeof(int) : 0);
    const Tensor x(input.data(), DType::BF16, {H, c.tokens});
    const Tensor logit_view(logits.data(), DType::FP32, {R, c.tokens});
    Tensor i(ids.data(), DType::I32, {K, c.tokens});
    Tensor w(weights.data(), DType::FP32, {K, c.tokens});
    Tensor s(shared.data(), DType::FP32, {c.tokens});
    Tensor y(out.data(), DType::BF16, {H, c.tokens});
    Tensor histogram(counts.data(), DType::I64, {E, 2});
    const Tensor packed =
        c.width == 1 ? Tensor{} : Tensor(valid.data(), DType::I32, {c.tokens / c.width});
    const ops::MoeExpertBank operands{Tensor(table.data(), DType::I64, {E}),
                                      Tensor(bank.scale_storage.data(), DType::FP32, {3, E}),
                                      bank.gate.weight, bank.up.weight, bank.down.weight};
    std::optional<WorkspaceArena> owned_work;
    auto& work =
        interval_work != nullptr
            ? *interval_work
            : owned_work.emplace(ops::moe_experts_workspace_capacity_bytes(
                  ops::kQwen4Moe, c.tokens, std::max(c.tokens, c.capacity_end), c.profile));

    const auto x_words = make_activations(c.tokens);
    input.copy_from_host(x_words.data(), input.size());

    const auto route = [&] { ops::moe_route(logit_view, i, w, s, packed, c.width, device.stream); };
    const auto experts = [&] {
        ops::moe_experts(x, i, w, s, operands, c.profile, y, work, device.stream);
    };
    const auto call = [&] {
        route();
        experts();
        ops::moe_route_count(i, histogram, 1, device.stream);
    };
    const auto poison = [&] {
        out.fill_async(255, device.stream);    // Missing output writes surface as NaNs.
        counts.fill_async(255, device.stream); // Selected counters must wrap.
        if (c.graph) {
            HIP_CHECK(hipMemsetAsync(work.base(), 255, work.capacity(), device.stream));
            ids.fill_async(255, device.stream);
            weights.fill_async(255, device.stream);
            shared.fill_async(255, device.stream);
        }
    };
    DecodeGraphDefinition graph;
    DecodeGraphExecutable executable;
    std::size_t distinct_records = 0;
    Routes pattern               = c.routes;
    std::array<int, E> initial_bins{};
    const bool regroup = c.graph && c.routes == Routes::Repeated;
    for (int replay = 0; replay < (c.graph ? 2 : 1); ++replay) {
        if (regroup && replay != 0) pattern = Routes::Spread;
        std::vector<int> widths(c.width > 1 ? tokens / c.width : 0);
        for (std::size_t b = 0; b < widths.size(); ++b)
            widths[b] = 1 + (static_cast<int>(b) + replay) % c.width;
        if (!widths.empty()) valid.copy_from_host(widths.data(), valid.size());
        const auto control_logits = control(c, pattern, widths, replay);
        logits.copy_from_host(control_logits.data(), logits.size());
        std::array<int, E> record_of{};
        std::array<std::uint64_t, E> addresses{};
        for (int e = 0; e < E; ++e) {
            // Remap records independently of the route ID shift.
            record_of[e] = replay != 0 ? (e + 73) % E : e;
            addresses[e] = bank.address(record_of[e], c.tail);
        }
        table.copy_from_host(addresses.data(), table.size());

        if (c.graph && replay == 0) {
            graph.capture(device.stream, call);
            executable.instantiate(graph);
        }
        poison();
        if (c.graph)
            executable.launch(device.stream);
        else
            call();
        device.synchronize();
        const auto got_ids     = readback<int>(ids);
        const auto got_weights = readback<float>(weights);
        const auto got_shared  = readback<float>(shared);
        const auto got_y       = readback<std::uint16_t>(out);
        const auto got_counts  = readback<std::uint64_t>(counts);
        if (c.routes == Routes::SameLane && !std::ranges::equal(got_ids, kSameLaneIds))
            throw std::runtime_error("moe_route: same-lane top eight or boundary tie mismatch");
        std::vector<Route> want(tokens);
        std::array<int, E> bins{};
        std::array<bool, E> seen_records{};
        for (int t = 0; t < c.tokens; ++t) {
            const int src = source_column(t, c.width, widths);
            want[t]       = oracle_route(control_logits.data() + static_cast<std::size_t>(src) * R);
            check_probability(got_shared[t], want[t].shared);
            if (got_shared[t] != got_shared[src]) throw std::runtime_error("padding shared scale");
            for (int j = 0; j < K; ++j) {
                const int at = t * K + j;
                if (got_ids[at] != want[t].ids[j])
                    throw std::runtime_error("moe_route: bad id/tie");
                check_probability(got_weights[at], want[t].weights[j]);
                if (c.routes == Routes::OneHotExpert && got_weights[at] != (j == 0 ? 1.0F : 0.0F))
                    throw std::runtime_error("MoE single-expert fixture: route is not one-hot");
                if (got_weights[at] != got_weights[src * K + j])
                    throw std::runtime_error("padding weight");
                ++bins[got_ids[at]];
                seen_records[record_of[got_ids[at]]] = true;
            }
        }
        constexpr auto max = std::numeric_limits<std::uint64_t>::max();
        for (int e = 0; e < E; ++e)
            if (got_counts[e] != max || got_counts[E + e] != (bins[e] != 0 ? 0U : max))
                throw std::runtime_error("moe_route_count: distinct-set or layer mismatch");
        distinct_records = std::ranges::count(seen_records, true);
        if (regroup) {
            if (replay == 0) {
                initial_bins = bins;
            } else {
                // This prefill replay uses the short, 16-assignment job size.
                const auto jobs = [](const auto& bin_sizes) {
                    return std::accumulate(bin_sizes.begin(), bin_sizes.end(), 0,
                                           [](int n, int count) { return n + (count + 15) / 16; });
                };
                int newly_active = 0;
                for (int e = 0; e < E; ++e) newly_active += initial_bins[e] == 0 && bins[e] != 0;
                if (newly_active == 0 || jobs(initial_bins) == jobs(bins))
                    throw std::runtime_error("MoE: graph fixture did not change grouping schedule");
                std::cout << "prefill graph routed jobs " << jobs(initial_bins) << " -> "
                          << jobs(bins) << ", newly active experts=" << newly_active << '\n';
            }
        }
        check_mixture(c, pattern, replay, bank, record_of, x_words, want, got_weights, got_shared,
                      got_y);
        const auto same_result = [&] {
            return same_bits(out, got_y) && same_bits(ids, got_ids) &&
                   same_bits(weights, got_weights) && same_bits(shared, got_shared) &&
                   same_bits(counts, got_counts);
        };
        if (c.graph && replay != 0) {
            poison();
            executable.launch(device.stream);
            device.synchronize();
            if (!same_result())
                throw std::runtime_error(
                    "MoE: identical graph replay did not reproduce output bits");
        }
        if (c.compare_placements) {
            for (int e = 0; e < E; ++e) {
                const auto mapped = bank.address(record_of[e], true);
                if (bins[e] != 0 && (mapped == 0 || mapped == addresses[e]))
                    throw std::runtime_error(
                        "MoE: placement fixture did not remap a selected record");
                addresses[e] = mapped;
            }
            table.copy_from_host(addresses.data(), table.size());
            poison();
            call();
            device.synchronize();
            if (!same_result())
                throw std::runtime_error("MoE: VRAM and mapped record output bits differ");
            std::cout << "artifact T=" << c.tokens << " routes=" << route_name(pattern)
                      << " profile=" << (c.profile == a8 ? "a8" : "a16")
                      << " VRAM/mapped bitwise identical across " << distinct_records
                      << " records\n";
        }
    }
    if (timing_guard != nullptr) {
        timing_guard("after-moe-case-oracle");
        const auto route_us  = time_op(device, c.tokens, route);
        const auto expert_us = time_op(device, c.tokens, experts);
        timing_guard("after-moe-case-timing");
        std::cout << "timing cache=warm-fixed-address T=" << c.tokens << " packed_width=" << c.width
                  << " routes=" << route_name(pattern)
                  << " profile=" << (c.profile == a8 ? "a8" : "a16") << " mapped_tail=" << c.tail
                  << " route_median_us=" << route_us << " experts_median_us=" << expert_us
                  << " distinct_record_bytes=" << distinct_records * kRecord
                  << " minimum_weight_bytes=" << distinct_records * kRecord + 3 * H * I
                  << " effective_TFLOPs="
                  << (2.0 * (K + 1) * 3 * H * I * c.tokens) / (1.0e6 * expert_us)
                  << " effective_weight_GBps="
                  << static_cast<double>(distinct_records * kRecord + 3 * H * I) /
                         (1000.0 * expert_us)
                  << '\n';
    }
}

} // namespace

void qwen4_moe_panel(const DeviceContext& device, bool full_chunk, const char* artifact_path,
                     void (*timing_guard)(std::string_view)) {
    check_activation_codec(device);
    run_sparse_case(device, 1, SparseProbe::Cancellation);
    run_sparse_case(device, 1, SparseProbe::Subnormal);
    run_sparse_case(device, 49, SparseProbe::Subnormal);
    run_sparse_case(device, 4, SparseProbe::SplitK);
    run_sparse_case(device, 5, SparseProbe::SplitK);
    Bank bank;
    run_case(device, bank, {1, 1, Routes::SameLane, false}, nullptr);
    run_case(device, bank, {4, 4, Routes::Spread, true, true}, nullptr);
    constexpr Case cases[] = {
        {1, 1, Routes::Spread, false},    {2, 1, Routes::Spread, false},
        {2, 1, Routes::Repeated, true},   {3, 1, Routes::Spread, false},
        {4, 1, Routes::Spread, false},    {5, 1, Routes::Spread, false},
        {8, 1, Routes::Spread, false},    {12, 1, Routes::Spread, false},
        {24, 1, Routes::Spread, false},   {47, 1, Routes::Repeated, false},
        {48, 1, Routes::Spread, false},   {49, 1, Routes::Repeated, false},
        {96, 8, Routes::Spread, false},   {96, 1, Routes::Spread, false, false, 97},
        {512, 1, Routes::Spread, false},  {1000, 1, Routes::Spread, false},
        {4096, 1, Routes::Spread, false}, {4096, 1, Routes::Repeated, false}};
    for (const auto& c : cases) run_case(device, bank, c, timing_guard);
    // Twelve packed lanes exercise all three 256-route stripes in the verify planner.
    run_case(device, bank, {96, 8, Routes::Spread, true, true}, nullptr);
    for (auto profile : {a16, a8}) {
        run_case(device, bank, {97, 1, Routes::Repeated, true, true, 128, profile}, nullptr);
        run_case(device, bank, {128, 1, Routes::OneHotExpert, false, false, 128, profile}, nullptr);
        // 64-assignment jobs with a final 25-assignment job per routed expert.
        run_case(device, bank, {2073, 1, Routes::Repeated, false, false, 2073, profile}, nullptr);
        if (profile == a8) {
            WorkspaceArena interval_work(
                ops::moe_experts_workspace_capacity_bytes(ops::kQwen4Moe, 48, 49, a8));
            for (int t : {48, 49})
                run_case(device, bank, {t, 1, Routes::Spread, false, false, 0, a8}, nullptr,
                         &interval_work);
            for (int t : {512, 1000, 4096})
                run_case(device, bank, {t, 1, Routes::Spread, false, false, t, profile},
                         timing_guard);
        }
        if (full_chunk)
            run_case(device, bank, {16384, 1, Routes::Spread, false, false, 16384, profile},
                     timing_guard);
    }
    if (artifact_path != nullptr) {
        const artifact::Reader reader(artifact_path);
        Bank real(&reader);
        std::cout
            << "MoE artifact layer 0: two disjoint top-eight record sets plus shared weights\n";
        for (auto routes : {Routes::Repeated, Routes::Disjoint})
            for (auto profile : {a16, a8})
                run_case(device, real, {128, 1, routes, false, false, 128, profile, true}, nullptr);
    }
}

} // namespace ninfer::test
