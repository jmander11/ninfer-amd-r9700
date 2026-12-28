#include "targets/qwen4/impl/runtime/qsa_state.h"

#include "core/capacity_exhausted.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ops/nvfp4_kv_oracle.h"
#include "ops/r9700/kv/fp8_int4_kv_append.h"
#include "ops/tq_kv_oracle.h"
#include "tools/r9700/qualification_device_guard.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
namespace qsa   = ninfer::ops;
namespace state = ninfer::targets::qwen4;
namespace nv    = ninfer::test::nvfp4_kv_oracle;
namespace tq    = ninfer::test::tq_kv_oracle;

constexpr int kPage = 64, kCore = 256, kIndex = 128, kContext = 128;
constexpr int kBatch = 12, kLayers = 10;
constexpr int kHigh = 7;

struct Probe {
    int slot;
    std::uint16_t raw;
    std::uint64_t mapping;
};

// The pending raw key of a row's last column, from its open-block ring entry.
__global__ void read_pending(const qsa::QsaAppendLane* lane, const qsa::QsaAppendResult* result,
                             qsa::QsaOpenBlocks ring, Probe* out) {
    if (result->status != 0 || result->count <= 0) return;
    const int last = static_cast<int>(lane->first_position) + result->count - 1;
    if (static_cast<unsigned>(last / kPage) >= lane->mapped_pages) return;
    const auto* raw =
        reinterpret_cast<const std::uint16_t*>(ring.data + lane->table_row * ring.row_stride +
                                               (last % qsa::kQsaOpenSlots) * ring.slot_stride);
    *out = {last, raw[0], lane->mapping_generation};
}

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class Exception, class F>
void rejects(F&& action, const char* message) {
    try {
        action();
    } catch (const Exception&) { return; }
    throw std::runtime_error(message);
}

float bf16(std::uint16_t word) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16U);
}

std::uint16_t word(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

// Nearest BF16, ties to even, taken from the FP64 value itself (not through an FP32 rounding).
std::uint16_t word(double value) {
    const auto low =
        static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(static_cast<float>(value)) >> 16U);
    const auto high =
        static_cast<std::uint16_t>(low + 1U); // sign-magnitude: the next larger magnitude
    const double below = std::abs(value - bf16(low)), above = std::abs(value - bf16(high));
    return below < above || (below == above && low % 2 == 0) ? low : high;
}

using Position = std::array<std::int32_t, 3>;
using Core     = std::array<std::uint16_t, 2 * kCore>;
using Index    = std::array<std::uint16_t, kIndex>;

struct Token {
    Core k{}, v{};
    Index index{};
    Position pos{};
};

struct OracleLane {
    std::array<Token, kContext> tokens{};
    std::array<Core, kContext> represented{};
    std::array<std::array<double, kIndex>, kContext / 4> sealed{};
};

Token token(int row, int layer, int slot, int variation) {
    Token t;
    t.pos = {80 + slot, 124 + 3 * slot, 210 + 5 * slot};
    if (variation == kHigh) t.pos.fill(qsa::kQsaMaximumContext - 4 + slot);
    for (int h = 0; h < 2; ++h) {
        auto* k                               = t.k.data() + h * kCore;
        auto* v                               = t.v.data() + h * kCore;
        k[0]                                  = word(h == 0 ? 0.375F : 0.75F);
        k[1]                                  = word(-0.125F);
        k[2]                                  = word(variation == kHigh ? 0.03125F : 0.25F);
        k[33]                                 = word(0.5F);
        k[99]                                 = word(1.25F);
        k[243]                                = word(-0.75F);
        k[100 + layer + row]                  = word(0.25F);
        v[(17 + slot + row + layer) % kCore]  = word(1.25F);
        v[(251 + slot + row + layer) % kCore] = word(-0.1875F);
        v[(231 + slot + row + layer) % kCore] = word(h == 0 ? 0.375F : -0.375F);
    }
    for (int f = 0; f < kIndex; ++f) {
        t.index[f] = word(
            static_cast<float>((f * 7 + slot * 11 + row + layer * 3 + variation * 13) % 71 - 35) /
            32.0F);
    }
    // A slot-order-only mean in channel 11: reassociating gives a different pooled word.
    if (variation != kHigh)
        t.index[11] = word(std::array{67108864.F, 1.F, -67108864.F, 3.F}[slot % 4]);
    return t;
}

template <std::size_t N>
std::array<double, N> norm_rope(std::span<const std::uint16_t, N> x,
                                const std::array<std::uint16_t, N>& weight, const Position& pos,
                                bool represented_core, bool fp32_angle = false) {
    std::array<double, N> y{};
    double squares = 0.0;
    for (auto v : x) squares += static_cast<double>(bf16(v)) * bf16(v);
    for (std::size_t f = 0; f < N; ++f) {
        y[f] = bf16(x[f]) / std::sqrt(squares / N + 1.0e-6) * (1.0 + bf16(weight[f]));
        if (represented_core) y[f] = bf16(word(static_cast<float>(y[f])));
    }
    for (int p = 0; p < 32; ++p) {
        const double angle = fp32_angle ? static_cast<float>(pos[p % 3]) *
                                              static_cast<float>(std::pow(1.0e7, -p / 32.0))
                                        : pos[p % 3] * std::pow(1.0e7, -p / 32.0);
        const double x0 = y[p], x1 = y[p + 32];
        y[p]      = x0 * std::cos(angle) - x1 * std::sin(angle);
        y[p + 32] = x1 * std::cos(angle) + x0 * std::sin(angle);
        if (represented_core) {
            y[p]      = bf16(word(static_cast<float>(y[p])));
            y[p + 32] = bf16(word(static_cast<float>(y[p + 32])));
        }
    }
    return y;
}

std::array<double, kIndex> seal(const Token* x, const Index& weight) {
    Index pooled{};
    for (int f = 0; f < kIndex; ++f) {
        const float sum01  = bf16(x[0].index[f]) + bf16(x[1].index[f]);
        const float sum012 = sum01 + bf16(x[2].index[f]);
        pooled[f]          = word((sum012 + bf16(x[3].index[f])) * 0.25F);
    }
    return norm_rope(std::span<const std::uint16_t, kIndex>(pooled), weight, x->pos, false);
}

// CPU transformers 5.27.1, Qwen4MoeTextRotaryEmbedding (checkpoint default rope_parameters),
// Qwen4MoeTextRMSNorm and apply_rotary_pos_emb with BF16 input. Fixture: row 0 / layer 0,
// token(0, 0, j, kHigh) for j=0..3. K is at position 1,048,575. The sealed key uses the
// FP32 mean over those four index projections, cast to BF16 before norm and first-slot RoPE.
constexpr std::array kHfKFeatures{0, 1, 2, 32, 33, 34, 99, 100, 243};
constexpr std::uint16_t kHfK[2][kHfKFeatures.size()] = {
    {0x4025, 0x4019, 0xbe7e, 0xc001, 0xc09b, 0x3e1c, 0x412e, 0x4010, 0xc0d1},
    {0x4098, 0x400e, 0xbe6b, 0xc06e, 0xc090, 0x3e10, 0x4121, 0x4006, 0xc0c1},
};
constexpr Index kHfSealed{
    0xbf4d, 0xbe52, 0xbf68, 0x3ede, 0xbf8b, 0x3f17, 0xc014, 0xbece, 0x3ec0, 0x3e3e, 0x3f90, 0x3ffa,
    0x3f4d, 0x3eee, 0xbf73, 0x3f31, 0xc00f, 0xbf90, 0x3f27, 0x3f5e, 0xbe8d, 0xbfd2, 0xbf98, 0xbee6,
    0x3fa2, 0xbe62, 0x4012, 0x3f92, 0xbf2e, 0xbf64, 0xbef8, 0x3e5e, 0xbf90, 0x3f4a, 0x3fc8, 0x3e9e,
    0xbf55, 0x3ee5, 0x3f2e, 0xbf50, 0x3fc7, 0xbf60, 0xbe81, 0x3f5e, 0xbff5, 0x3d96, 0xbf0f, 0x3ec4,
    0x3f3e, 0xbf43, 0xbfbc, 0x3ebf, 0x3f67, 0x3f3c, 0xbfa4, 0x3e88, 0xbe3a, 0x3f50, 0x3e70, 0xbf46,
    0xbfb7, 0xbdf4, 0x3f8b, 0x400a, 0x3f41, 0xbee5, 0x3e3e, 0xbf58, 0xbe33, 0xbfa5, 0xbf16, 0x3e29,
    0x3f77, 0x3fe8, 0x3f12, 0x3fba, 0x3e02, 0xbfa3, 0xbe7c, 0xbfa1, 0xbf20, 0x3d4c, 0x3f46, 0x3fc6,
    0x3ed3, 0x3f9c, 0x0000, 0xbfa6, 0xbeee, 0xbfec, 0xbf7b, 0xbd37, 0x3f1b, 0x3fa7, 0x3e8d, 0x3f81,
    0xbddb, 0xbfa6, 0xbf0a, 0xbfe8, 0xbf83, 0xbe3e, 0x3f33, 0x3fd1, 0x3e20, 0x3f50, 0xbe45, 0x3f00,
    0xbf18, 0xbfe1, 0xbf86, 0xbe91, 0x3f07, 0x3fb1, 0x4013, 0x3f7d, 0xbec9, 0x3eb7, 0xbf21, 0xbfd8,
    0xbf86, 0xbeb9, 0x3ebf, 0x3f94, 0x3ffe, 0x3f4a, 0xbef7, 0x3ebe,
};

struct Encoded {
    std::array<unsigned char, 128> codes{};
    std::array<unsigned char, 16> scales{};
};

Encoded encode(KvCacheFormat format, const std::array<float, kCore>& x, bool key) {
    Encoded out;
    if (format == KvCacheFormat::Nvfp4) {
        const auto ref = nv::encode(x, 1, kCore);
        std::ranges::copy(ref.packed_codes, out.codes.begin());
        std::ranges::copy(ref.scales, out.scales.begin());
        return out;
    }
    const auto ref = tq::encode(x, key ? 4U : 3U);
    require(ref.scale < 0x7c00, "TQ oracle returned invalid scale");
    out.scales[0] = static_cast<unsigned char>(ref.scale);
    out.scales[1] = static_cast<unsigned char>(ref.scale >> 8);
    for (int f = 0; f < kCore; ++f) {
        if (key) {
            out.codes[f / 2] |= (ref.index[f] | (ref.negative[f] ? 8U : 0U)) << (4 * (f % 2));
        } else {
            const int chunk = (f / 32) * 12, i = f % 32;
            out.codes[chunk + (i / 16) * 4 + i % 4] |= ref.index[f] << (2 * ((i % 16) / 4));
            out.codes[chunk + 8 + i % 4] |= (ref.negative[f] ? 1U : 0U) << (i / 4);
        }
    }
    return out;
}

enum class RoundCheck { Normal, DiscardCapture, BusyAfterCopy, CrossLayerOverlap };

// Hold later stream work pending until finish returns, including on test failure.
class LaterStreamWork {
public:
    explicit LaterStreamWork(hipStream_t stream) : stream_(stream) {
        HIP_CHECK(hipLaunchHostFunc(
            stream_, [](void* data) { static_cast<std::atomic<bool>*>(data)->wait(false); },
            &release_));
    }

    ~LaterStreamWork() {
        release_.store(true);
        release_.notify_one();
        (void)hipStreamSynchronize(stream_);
    }

private:
    hipStream_t stream_;
    std::atomic<bool> release_ = false;
};

class Fixture {
public:
    Fixture(KvCacheFormat format, hipStream_t stream)
        : codec_(format), stream_(stream), work_(8U << 20U),
          host_lanes_(kBatch * sizeof(qsa::QsaAppendLane)),
          host_results_(kBatch * sizeof(qsa::QsaAppendResult)) {
        LayoutBuilder builder;
        const auto layout = state::plan_qsa_cache(builder, codec_, kContext, 2 * kBatch, kBatch);
        require(layout.storage.payload_bytes() == page_bytes() * 2U * kBatch, "QSA payload size");
        backing_ = DeviceBuffer(builder.finish());
        // Materialization can leave unpublished storage uninitialized. Use known sentinels
        // so the oracle can detect any write into padding or an incomplete block.
        backing_.fill(0);
        const DeviceSpan storage{backing_.data(), backing_.size()};
        cache_ = std::make_unique<state::QsaCache>(storage, layout, stream_);
        // Malformed-view fixtures can name cache storage without exposing it from QsaCache.
        tables_       = layout.storage.block_tables.bind(storage);
        layer0_index_ = layout.storage.planes[4 * kLayers].storage.bind(storage);
        later_index_  = layout.storage.planes[4 * kLayers + 1].storage.bind(storage);
        ring_         = layout.open_blocks.bind(storage);
        require(ring_.bytes == kBatch * 16U * kLayers * 268U, "QSA open-block ring size");
        for (int row = 0; row < kBatch; ++row) {
            lanes_[row] = std::make_unique<state::QsaLane>(*cache_, 2);
            lanes_[row]->bind_row(table_rows_[row] = kBatch - 1 - row);
            lanes_[row]->materialize_pages(1);
        }
        for (auto& lane : lanes_) lane->materialize_pages(2);
        require(std::abs(lanes_[0]->page_ids()[1] - lanes_[0]->page_ids()[0]) > 1,
                "fixture must fragment pages");
        // No mapping fence here: first use is ordered after the uploads by the cache stream.
        for (int f = 0; f < kCore; ++f) k_weight_[f] = word(static_cast<float>(f % 9 - 4) / 32.0F);
        for (int f = 0; f < kIndex; ++f)
            i_weight_[f] = word(static_cast<float>(f % 13 - 6) / 32.0F);
    }

    state::QsaLane& lane(int row) { return *lanes_[row]; }

    state::QsaLayerRead read(int row) { return cache_->published_read(lane(row), 0); }

    void append(int b, int w, std::span<const int> active, std::span<const std::uint32_t> accepted,
                int variant = 0, int invalid_row = -1, bool record = false, bool graph = false,
                int codec_failure = -1, RoundCheck check = RoundCheck::Normal) {
        work_.reset();
        const auto k         = work_.alloc(DType::BF16, {kCore, 2, w, b * kLayers});
        const auto v         = work_.alloc(DType::BF16, {kCore, 2, w, b * kLayers});
        const auto raw       = work_.alloc(DType::BF16, {kIndex, w, b * kLayers});
        const auto positions = work_.alloc(DType::I32, {w, 3, b});
        const auto slots     = work_.alloc(DType::I32, {w, b});
        const auto kw        = work_.alloc(DType::BF16, {kCore});
        const auto iw        = work_.alloc(DType::BF16, {kIndex});
        const auto rep       = work_.alloc(DType::BF16, {kCore, 2, w, b});
        const qsa::QsaAppendPanel panel{
            slots, positions,
            static_cast<qsa::QsaAppendLane*>(
                work_.alloc_bytes(sizeof(qsa::QsaAppendLane) * b).data),
            static_cast<qsa::QsaAppendResult*>(
                work_.alloc_bytes(sizeof(qsa::QsaAppendResult) * b).data)};
        std::vector<Core> keys(w * b * kLayers), values(w * b * kLayers);
        std::vector<Index> index(w * b * kLayers);
        std::vector<std::int32_t> pos(w * b * 3, -12345678), slot(w * b, -1);
        std::array<state::QsaAppendRequest, kBatch> requests{};
        std::array<std::uint32_t, kBatch> first{};
        for (int row = 0; row < b; ++row) {
            first[row] = lane(row).frontier();
            // Masked columns are deliberately unlicensed, not just outside acceptance.
            requests[row] = {lanes_[row].get(), static_cast<std::uint32_t>(active[row])};
            for (int j = 0; j < w; ++j) {
                const int t = row * w + j;
                if (j < active[row]) slot[t] = static_cast<int>(first[row]) + j;
                for (int l = 0; l < kLayers; ++l) {
                    const auto offset = l * w * b + t;
                    if (slot[t] < 0) {
                        keys[offset].fill(0x7fc0U);
                        values[offset].fill(0x7fc0U);
                        index[offset].fill(0x7fc0U);
                        continue;
                    }
                    const auto input = token(row, l, slot[t], variant);
                    keys[offset]     = input.k;
                    values[offset]   = input.v;
                    index[offset]    = input.index;
                    if (l == 0)
                        for (int axis = 0; axis < 3; ++axis)
                            pos[(row * 3 + axis) * w + j] = input.pos[axis];
                    if (row == codec_failure && l == 4 && j == 0) values[offset][17] = 0x7fc0U;
                    if (record && row != invalid_row && row != codec_failure) {
                        auto& ref           = oracles_[row][l];
                        ref.tokens[slot[t]] = input;
                        if (slot[t] % 4 == 3)
                            ref.sealed[slot[t] / 4] = seal(&ref.tokens[slot[t] - 3], i_weight_);
                    }
                }
            }
        }
        if (invalid_row >= 0) slot[invalid_row * w] = static_cast<int>(first[invalid_row]) + 1;
        const auto copy = [&](const Tensor& t, const void* data) {
            HIP_CHECK(hipMemcpyAsync(t.data, data, t.bytes(), hipMemcpyHostToDevice, stream_));
        };
        const auto stage = [&] {
            copy(k, keys.data());
            copy(v, values.data());
            copy(raw, index.data());
            copy(positions, pos.data());
            copy(slots, slot.data());
            copy(kw, k_weight_.data());
            copy(iw, i_weight_.data());
        };
        auto* in  = static_cast<qsa::QsaAppendLane*>(host_lanes_.data());
        auto* out = static_cast<qsa::QsaAppendResult*>(host_results_.data());
        const state::QsaAppendWorkspace ws{{in, kBatch}, {out, kBatch}, panel, rep};
        const auto members = std::span(requests).first(b);
        const auto represented =
            record ? work_.alloc(DType::BF16, {kCore, 2, w, b * kLayers}) : Tensor{};
        auto* probes =
            graph ? static_cast<Probe*>(work_.alloc_bytes(b * sizeof(Probe)).data) : nullptr;
        const bool select = graph || invalid_row >= 0 || codec_failure >= 0;
        constexpr int selected_capacity =
            qsa::qsa_selected_capacity(state::kQsaDefaultSelectBudget);
        const auto query  = select ? work_.alloc(DType::BF16, {kIndex, 4, w, b}) : Tensor{};
        const auto ids    = select ? work_.alloc(DType::I32, {selected_capacity, w, b}) : Tensor{};
        const auto counts = select ? work_.alloc(DType::I32, {w, b}) : Tensor{};
        const auto core_query =
            select ? work_.alloc(DType::BF16, {kCore, qsa::kQsaQueryHeads, w, b}) : Tensor{};
        const auto attention =
            select ? work_.alloc(DType::BF16, {kCore, qsa::kQsaQueryHeads, w, b}) : Tensor{};
        const auto attention_work =
            select ? work_.alloc_bytes(qsa::qsa_selected_attention_workspace_bytes(
                         w, b, kContext, state::kQsaDefaultSelectBudget))
                   : DeviceSpan{};
        if (select) {
            HIP_CHECK(hipMemsetAsync(query.data, 0, query.bytes(), stream_));
            HIP_CHECK(hipMemsetAsync(core_query.data, 0, core_query.bytes(), stream_));
        }
        const auto append_layers = [&](state::QsaAppendBatch& tx) {
            for (int l = 0; l < kLayers; ++l) {
                tx.append_layer(l, k.slice(3, l * b, b), v.slice(3, l * b, b),
                                raw.slice(2, l * b, b), kw, iw);
                if (record) {
                    HIP_CHECK(hipMemcpyAsync(represented.slice(3, l * b, b).data, rep.data,
                                             rep.bytes(), hipMemcpyDeviceToDevice, stream_));
                }
                // On a late layer for eager failures (codec failure is injected at L4),
                // and inside the graph for graph rounds with permuted live membership.
                if (select && l == (graph ? 0 : kLayers - 1)) {
                    tx.select_layer(l, query, iw, kContext, ids, counts, {});
                    const auto read = tx.pending_read(l, 0);
                    require(read.valid_for(stream_),
                            "selected attention lost pending-read authority");
                    qsa::qsa_selected_attention(core_query, kw, panel, read.layer(),
                                                state::kQsaDefaultSelectBudget, kContext, ids,
                                                counts, attention, attention_work, stream_);
                }
                if (graph && l == 0) {
                    for (int r = 0; r < b; ++r) {
                        const auto pending = tx.pending_read(l, r);
                        require(pending.valid_for(stream_), "capture lost pending-read authority");
                        hipLaunchKernelGGL(read_pending, dim3(1), dim3(1), 0, stream_,
                                           pending.device_lane(), pending.device_result(),
                                           pending.layer().open_blocks(), probes + r);
                        HIP_CHECK(hipGetLastError());
                    }
                }
            }
        };
        std::unique_ptr<state::QsaAppendGraph> executable;
        if (graph) {
            auto capture_requests = requests;
            if (b == 2) std::swap(capture_requests[0], capture_requests[1]);
            executable = std::make_unique<state::QsaAppendGraph>(
                *cache_, std::span(capture_requests).first(b), ws, append_layers);
            require(lane(0).frontier() == first[0], "capture advanced the frontier");
            if (b == 2) {
                auto wrong          = ws;
                wrong.represented_k = work_.alloc(DType::BF16, {kCore, 2, w, b});
                state::QsaAppendBatch mismatched(*cache_, members, wrong);
                rejects<std::logic_error>([&] { mismatched.submit(*executable); },
                                          "graph accepted wrong workspace");
            }
        }
        state::QsaAppendBatch transaction(*cache_, members, ws);
        stage();
        if (check == RoundCheck::CrossLayerOverlap) {
            transaction.append_layer(0, k.slice(3, 0, b), v.slice(3, 0, b), raw.slice(2, 0, b), kw,
                                     iw);
            const Tensor aliases_earlier(layer0_index_.data, DType::BF16, {kCore, 2, w, b});
            rejects<std::invalid_argument>(
                [&] {
                    transaction.append_layer(1, k.slice(3, b, b), aliases_earlier,
                                             raw.slice(2, b, b), kw, iw);
                },
                "later V accepted overlap with an earlier layer's sidecar");
            rejects<std::logic_error>([&] { transaction.enqueue_results(); },
                                      "rejected layer completed append");
            require(lane(0).frontier() == first[0], "rejected layer advanced the frontier");
            return;
        }
        if (check == RoundCheck::DiscardCapture) {
            transaction.append_layer(0, k.slice(3, 0, b), v.slice(3, 0, b), raw.slice(2, 0, b), kw,
                                     iw);
            DecodeGraphDefinition discarded;
            discarded.capture(stream_, [&] {
                for (int l = 1; l < kLayers; ++l) {
                    rejects<std::logic_error>(
                        [&] {
                            transaction.append_layer(l, k.slice(3, l * b, b), v.slice(3, l * b, b),
                                                     raw.slice(2, l * b, b), kw, iw);
                        },
                        "eager round accepted a layer in an external capture");
                }
            });
            discarded.reset();
            rejects<std::logic_error>([&] { transaction.enqueue_results(); },
                                      "discarded graph completed eager append");
            rejects<std::logic_error>([&] { transaction.finish(accepted); },
                                      "discarded graph published a prefix");
            require(lane(0).frontier() == first[0], "discarded capture advanced the frontier");
            return;
        }
        if (graph)
            transaction.submit(*executable);
        else
            append_layers(transaction);
        const auto pending = transaction.pending_read(0, 0);
        require(pending.valid_for(stream_) && !pending.valid_for(nullptr),
                "pending read lost stream ownership");
        require(lane(0).frontier() == first[0], "pending append published early");
        transaction.enqueue_results();
        std::vector<Core> encoded_input(record ? w * b * kLayers : 0);
        if (record)
            HIP_CHECK(hipMemcpyAsync(encoded_input.data(), represented.data, represented.bytes(),
                                     hipMemcpyDeviceToHost, stream_));
        std::array<Probe, kBatch> actual{};
        if (graph)
            HIP_CHECK(hipMemcpyAsync(actual.data(), probes, b * sizeof(Probe),
                                     hipMemcpyDeviceToHost, stream_));
        std::vector<int> selected_counts(select ? w * b : 0);
        std::vector<int> selected_ids(select ? w * b * selected_capacity : 0);
        constexpr int attention_features = kCore * qsa::kQsaQueryHeads;
        std::vector<std::uint16_t> attention_output(select ? w * b * attention_features : 0);
        if (select) {
            HIP_CHECK(hipMemcpyAsync(selected_counts.data(), counts.data, counts.bytes(),
                                     hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipMemcpyAsync(selected_ids.data(), ids.data, ids.bytes(),
                                     hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipMemcpyAsync(attention_output.data(), attention.data, attention.bytes(),
                                     hipMemcpyDeviceToHost, stream_));
        }
        if (check == RoundCheck::BusyAfterCopy) {
            transaction.wait_results();
            LaterStreamWork later(stream_);
            require(hipStreamQuery(stream_) == hipErrorNotReady,
                    "later stream work was not pending");
            transaction.finish(accepted);
        } else {
            HIP_CHECK(hipStreamSynchronize(stream_));
            transaction.finish(accepted);
        }
        require(!pending.valid_for(stream_), "resolved pending read remains valid");
        if (graph) {
            // Prior device results still hold successful counts. A new round without submit
            // must not be able to copy them and publish another suffix.
            state::QsaAppendBatch skipped(*cache_, members, ws);
            rejects<std::logic_error>([&] { skipped.enqueue_results(); },
                                      "missing graph submission accepted stale results");
            rejects<std::logic_error>([&] { skipped.finish(accepted); },
                                      "unsubmitted replay advanced the frontier");
        }
        for (int row = 0; row < b; ++row) {
            if (select)
                for (int j = 0; j < w; ++j) {
                    const int col = row * w + j;
                    const int n   = row != invalid_row && row != codec_failure && j < active[row]
                                        ? slot[col] + 1
                                        : 0;
                    require(selected_counts[col] == n,
                            "pending selector saw wrong row, slot or status");
                    const auto features =
                        std::span(attention_output)
                            .subspan(col * attention_features, attention_features);
                    require(std::all_of(features.begin(), features.end(),
                                        [](auto x) { return std::isfinite(bf16(x)); }),
                            "pending attention emitted a nonfinite value");
                    require((n == 0) == std::all_of(features.begin(), features.end(),
                                                    [](auto x) { return x == 0; }),
                            "pending attention activity did not match the valid selector prefix");
                    for (int i = 0; i < selected_capacity; ++i)
                        require(selected_ids[col * selected_capacity + i] == (i < n ? i : -1),
                                "pending selector listed an incorrect prefix or tail");
                }
            if (row == invalid_row) {
                require(out[row].status == ops::r9700::kv::Fp8Int4KvAppendInvalidPosition &&
                            out[row].count == 0 && !lane(row).healthy() &&
                            lane(row).frontier() == first[row],
                        "malformed row must not publish");
            } else if (row == codec_failure) {
                require((out[row].status & ops::r9700::kv::Fp8Int4KvAppendNonfiniteInput) != 0 &&
                            out[row].count == active[row] && !lane(row).healthy() &&
                            lane(row).frontier() == first[row],
                        "active codec failure must not publish");
            } else {
                require(out[row].status == 0 && out[row].count == active[row] &&
                            lane(row).healthy() &&
                            lane(row).frontier() == first[row] + accepted[row],
                        "bad lane resolution");
                if (graph && active[row] != 0) {
                    const int last = static_cast<int>(first[row]) + active[row] - 1;
                    require(actual[row].slot == last &&
                                actual[row].raw == token(row, 0, last, variant).index[0] &&
                                actual[row].mapping == lane(row).mapping_generation(),
                            "captured consumer read the wrong lane or frontier");
                }
                if (record)
                    for (int l = 0; l < kLayers; ++l)
                        for (int j = 0; j < active[row]; ++j) {
                            const int logical        = static_cast<int>(first[row]) + j;
                            auto& ref                = oracles_[row][l];
                            ref.represented[logical] = encoded_input[(l * b + row) * w + j];
                            check_core(ref.tokens[logical], ref.represented[logical],
                                       variant == kHigh);
                            if (variant == kHigh && row == 0 && l == 0 && logical == 3) {
                                for (int head = 0; head < 2; ++head)
                                    for (std::size_t i = 0; i < kHfKFeatures.size(); ++i) {
                                        const float expected = bf16(kHfK[head][i]);
                                        const float actual_k =
                                            bf16(ref.represented[logical]
                                                                [head * kCore + kHfKFeatures[i]]);
                                        require(std::abs(actual_k - expected) <=
                                                    0.018 + std::abs(expected) * 0.007,
                                                "represented core K differs from HF BF16 at "
                                                "position 1,048,575");
                                    }
                            }
                        }
            }
        }
    }

    std::vector<unsigned char> image(int row, int page) {
        PinnedHostBuffer packed(page_bytes());
        lane(row).pack_mapped_page_to_host(page,
                                           {static_cast<std::byte*>(packed.data()), packed.size()});
        HIP_CHECK(hipStreamSynchronize(stream_));
        const auto* p = static_cast<const unsigned char*>(packed.data());
        return {p, p + packed.size()};
    }

    void compare_page(int row, int page, int written) {
        const auto bytes          = image(row, page);
        const std::size_t vc      = codec_ == KvCacheFormat::Nvfp4 ? 128 : 96;
        const std::size_t sc      = codec_ == KvCacheFormat::Nvfp4 ? 16 : 2;
        const std::size_t k_bytes = 2 * kPage * 128, v_bytes = 2 * kPage * vc;
        const std::size_t scale_bytes = 2 * kPage * sc;
        constexpr auto sealed_bytes   = (kPage / 4) * kIndex * sizeof(std::uint16_t);
        for (int layer = 0; layer < kLayers; ++layer) {
            const auto& ref = oracles_[row][layer];
            std::vector<unsigned char> core(k_bytes + v_bytes + 2 * scale_bytes);
            for (int slot = 0; slot < written; ++slot) {
                const int logical = page * kPage + slot;
                const Token& t    = ref.tokens[logical];
                for (int head = 0; head < 2; ++head) {
                    std::array<float, kCore> k{}, v{};
                    for (int f = 0; f < kCore; ++f) {
                        k[f] = bf16(ref.represented[logical][head * kCore + f]);
                        v[f] = bf16(t.v[head * kCore + f]);
                    }
                    const auto ek = encode(codec_, k, true), ev = encode(codec_, v, false);
                    for (std::size_t i = 0; i < 128; ++i)
                        core[(head * 128 + i) * kPage + slot] = ek.codes[i];
                    for (std::size_t i = 0; i < sc; ++i) {
                        const auto key_at = codec_ == KvCacheFormat::Nvfp4
                                                ? (head * sc + i) * kPage + slot
                                                : (head * kPage + slot) * sc + i;
                        core[k_bytes + v_bytes + scale_bytes + key_at]           = ek.scales[i];
                        core[k_bytes + v_bytes + (head * kPage + slot) * sc + i] = ev.scales[i];
                    }
                    std::memcpy(core.data() + k_bytes + (head * kPage + slot) * vc, ev.codes.data(),
                                vc);
                }
            }
            const auto [want, got] =
                std::mismatch(core.begin(), core.end(), bytes.data() + layer * core.size());
            if (want != core.end()) {
                std::cerr << "codec " << static_cast<int>(codec_) << " lane " << row << " page "
                          << page << " layer " << layer << " byte " << (want - core.begin())
                          << " got " << +*got << " expected " << +*want << '\n';
                throw std::runtime_error("packed K/V or scale byte mismatch");
            }
            const auto* side = bytes.data() + kLayers * core.size() + layer * sealed_bytes;
            for (int block = 0; block < kPage / 4; ++block) {
                const bool hf = row == 0 && layer == 0 && page == 0 && block == 0 && written >= 4 &&
                                ref.tokens[0].pos[0] == qsa::kQsaMaximumContext - 4;
                for (int f = 0; f < kIndex; ++f) {
                    std::uint16_t stored;
                    std::memcpy(&stored, side + (block * kIndex + f) * sizeof(stored),
                                sizeof(stored));
                    const float actual    = bf16(stored);
                    const double expected = ref.sealed[page * (kPage / 4) + block][f];
                    // The page holds BF16_rne of an FP32 key within the FP32 tolerance of the
                    // oracle, so it lies between the roundings of that interval's two ends.
                    const double slack = 3.e-6 + std::abs(expected) * 2.e-6;
                    if (block >= written / 4)
                        require(stored == 0, "incomplete block was sealed");
                    else
                        require(bf16(word(expected - slack)) <= actual &&
                                    actual <= bf16(word(expected + slack)),
                                "sealed key differs from the BF16-rounded FP64 norm/RoPE oracle");
                    if (hf)
                        require(std::abs(actual - bf16(kHfSealed[f])) <= (f < 64 ? 0.085F : 0.009F),
                                "sealed key differs from HF BF16 at position 1,048,572");
                }
            }
        }
    }

    // The ring keeps the exact raw key and positions of slots [first, end) on every layer.
    void compare_ring(int row, int first, int end) {
        constexpr std::size_t entry = sizeof(Index) + sizeof(Position);
        require(end - first <= qsa::kQsaOpenSlots, "ring window exceeds its slots");
        const int table_row = table_rows_[row];
        std::vector<unsigned char> ring(16 * kLayers * entry);
        HIP_CHECK(hipMemcpyAsync(
            ring.data(), static_cast<const std::byte*>(ring_.data) + table_row * ring.size(),
            ring.size(), hipMemcpyDeviceToHost, stream_));
        HIP_CHECK(hipStreamSynchronize(stream_));
        for (int slot = first; slot < end; ++slot)
            for (int layer = 0; layer < kLayers; ++layer) {
                const Token& t = oracles_[row][layer].tokens[slot];
                const auto* at = ring.data() + ((slot % 16) * kLayers + layer) * entry;
                require(std::memcmp(at, t.index.data(), sizeof(Index)) == 0 &&
                            std::memcmp(at + sizeof(Index), t.pos.data(), sizeof(Position)) == 0,
                        "ring raw index or position byte mismatch");
            }
        // The lane's transport view is the unsealed block at its frontier.
        const auto frontier = lane(row).frontier();
        const auto open     = lane(row).open_block(frontier);
        const auto* base    = static_cast<const std::byte*>(ring_.data) + table_row * ring.size();
        require(open.bytes == (frontier % 4) * kLayers * entry &&
                    open.data == base + ((frontier - frontier % 4) % 16) * kLayers * entry,
                "open block does not name the frontier's ring entries");
    }

    void check_overlap() {
        work_.reset();
        const auto k         = work_.alloc(DType::BF16, {kCore, 2, 1, 1});
        const auto v         = work_.alloc(DType::BF16, {kCore, 2, 2, 1});
        const auto raw       = work_.alloc(DType::BF16, {kIndex, 1, 1});
        const auto positions = work_.alloc(DType::I32, {1, 3, 1});
        const auto slots     = work_.alloc(DType::I32, {1, 1});
        const auto kw        = work_.alloc(DType::BF16, {kCore});
        const auto iw        = work_.alloc(DType::BF16, {kIndex});
        auto* ingress =
            static_cast<qsa::QsaAppendLane*>(work_.alloc_bytes(sizeof(qsa::QsaAppendLane)).data);
        auto* results = static_cast<qsa::QsaAppendResult*>(
            work_.alloc_bytes(sizeof(qsa::QsaAppendResult)).data);
        const std::array members{state::QsaAppendRequest{&lane(0), 1}};
        state::QsaAppendWorkspace ws{{static_cast<qsa::QsaAppendLane*>(host_lanes_.data()), 1},
                                     {static_cast<qsa::QsaAppendResult*>(host_results_.data()), 1},
                                     {slots, positions, ingress, results},
                                     v.slice(2, 0, 1)};
        const auto image_before = image(0, 0);
        {
            state::QsaAppendBatch tx(*cache_, members, ws);
            const Tensor overlapping(static_cast<std::uint16_t*>(v.data) + 1, DType::BF16,
                                     {kCore, 2, 1, 1});
            rejects<std::invalid_argument>([&] { tx.append_layer(0, k, overlapping, raw, kw, iw); },
                                           "represented K accepted partial overlap with V");
        }
        {
            state::QsaAppendBatch tx(*cache_, members, ws);
            const Tensor aliases_later(later_index_.data, DType::BF16, {kCore, 2, 1, 1});
            rejects<std::invalid_argument>(
                [&] { tx.append_layer(0, k, aliases_later, raw, kw, iw); },
                "first layer accepted V overlapping another layer's sidecar");
        }
        {
            state::QsaAppendBatch tx(*cache_, members, ws);
            const Tensor aliases_ring(ring_.data, DType::BF16, {kCore, 2, 1, 1});
            rejects<std::invalid_argument>(
                [&] { tx.append_layer(0, k, aliases_ring, raw, kw, iw); },
                "first layer accepted V overlapping the open-block ring");
        }
        auto bad          = ws;
        bad.panel.results = static_cast<qsa::QsaAppendResult*>(static_cast<void*>(
            static_cast<std::byte*>(ring_.data) + ring_.bytes - sizeof(qsa::QsaAppendResult)));
        rejects<std::invalid_argument>([&] { state::QsaAppendBatch tx(*cache_, members, bad); },
                                       "results accepted overlap with the open-block ring");
        bad.panel.results = static_cast<qsa::QsaAppendResult*>(later_index_.data);
        rejects<std::invalid_argument>([&] { state::QsaAppendBatch tx(*cache_, members, bad); },
                                       "results accepted overlap with a persistent plane");

        // Row 1 owns a nonzero physical page. Staging slot 0 into this endpoint would replace
        // the in-range page ID with peer 0's page, escaping ordinary device range validation.
        const std::array demands{state::QsaAppendRequest{&lane(1), 1}};
        auto* entry           = tables_.slice(1, kBatch - 2, 1).data;
        const auto read_entry = [&] {
            std::int32_t value = -1;
            HIP_CHECK(hipMemcpyAsync(&value, entry, sizeof(value), hipMemcpyDeviceToHost, stream_));
            HIP_CHECK(hipStreamSynchronize(stream_));
            return value;
        };
        const auto before = read_entry();
        require(before == lane(1).page_ids()[0] && before != 0,
                "alias fixture did not target a nonzero page");
        bad             = ws;
        bad.panel.slots = Tensor(entry, DType::I32, {1, 1});
        rejects<std::invalid_argument>([&] { state::QsaAppendBatch tx(*cache_, demands, bad); },
                                       "slot staging accepted overlap with its block-table entry");
        bad                 = ws;
        bad.panel.positions = Tensor(entry, DType::I32, {1, 3, 1});
        rejects<std::invalid_argument>([&] { state::QsaAppendBatch tx(*cache_, demands, bad); },
                                       "position staging accepted overlap with the block table");
        require(read_entry() == before && lane(0).healthy() && lane(1).healthy() &&
                    lane(0).frontier() == 0 && lane(1).frontier() == 0 &&
                    image(0, 0) == image_before,
                "alias rejection changed lane, table or peer bytes");
    }

    void recycle_row() {
        // Rebind each row to the other lane; subsequent GPU append/readback must follow
        // the new ownership, not an upload from the previous owner.
        lane(0).unbind_row();
        lane(1).unbind_row();
        lane(0).bind_row(table_rows_[0] = kBatch - 2);
        lane(1).bind_row(table_rows_[1] = kBatch - 1);
    }

    void recycle_entitlement() {
        const auto returned = lane(0).page_ids()[1];
        lane(0).resize_entitlement(1);
        rejects<std::invalid_argument>([&] { lane(0).materialize_pages(2); },
                                       "trimmed lane kept its claim");
        {
            state::QsaLane waiting(*cache_, 1); // all other pool pages are already entitled
            waiting.materialize_pages(1);
            require(waiting.page_ids()[0] == returned,
                    "new request could not reuse the returned page");
            rejects<CapacityExhausted>([&] { lane(0).resize_entitlement(2); },
                                       "grow stole a peer's claim");
        }
        lane(0).resize_entitlement(2);
        lane(0).materialize_pages(2);
    }

private:
    void check_core(const Token& t, const Core& actual, bool high) const {
        for (int head = 0; head < 2; ++head) {
            const auto x = std::span<const std::uint16_t, kCore>(t.k.data() + head * kCore, kCore);
            // Also check the upstream FP32 phase at native-context positions. The separate HF
            // golden above allows for HF's BF16 coefficient/product casts and reciprocal rounding.
            const auto ref = norm_rope(x, k_weight_, t.pos, true, high);
            for (int f = 0; f < kCore; ++f) {
                const float represented = bf16(actual[head * kCore + f]);
                if (!(std::abs(represented - ref[f]) <= 0.001 + std::abs(ref[f]) * 0.008)) {
                    std::cerr << "position " << t.pos[f % 3] << " head " << head << " feature " << f
                              << " got " << represented << " expected " << ref[f] << '\n';
                    throw std::runtime_error("represented core K differs from norm/RoPE oracle");
                }
            }
        }
    }

    std::size_t page_bytes() const {
        return (codec_ == KvCacheFormat::Nvfp4 ? 6400U : 5200U) * kPage;
    }

    KvCacheFormat codec_;
    hipStream_t stream_;
    DeviceBuffer backing_;
    DeviceArena work_;
    PinnedHostBuffer host_lanes_, host_results_;
    std::unique_ptr<state::QsaCache> cache_;
    Tensor tables_, layer0_index_, later_index_;
    DeviceSpan ring_;
    std::array<std::unique_ptr<state::QsaLane>, kBatch> lanes_;
    std::array<int, kBatch> table_rows_{};
    std::array<std::uint16_t, kCore> k_weight_{};
    Index i_weight_{};
    std::vector<std::array<OracleLane, kLayers>> oracles_{kBatch};
};

void qualify(KvCacheFormat codec, hipStream_t stream) {
    Fixture f(codec, stream);
    f.check_overlap();
    f.recycle_row();
    const auto append = [&](int w, int active, std::uint32_t accept, int variant = 0) {
        f.append(1, w, std::array{active}, std::array{accept}, variant, -1, true);
    };
    append(62, 62, 62); // a wide panel keeps its newest twelve columns
    f.compare_page(0, 0, 62);
    f.compare_ring(0, 50, 62);
    append(8, 6, 3); // writes 62..67, accepts through slot 64
    f.compare_page(0, 0, 64);
    f.compare_page(0, 1, 4);
    f.compare_ring(0, 52, 68);
    const auto prior = f.read(0);
    require(prior.valid_for(stream), "committed layer unavailable after resolve");
    hipStream_t other;
    HIP_CHECK(hipStreamCreateWithFlags(&other, hipStreamNonBlocking));
    const bool cross_stream = prior.valid_for(other);
    HIP_CHECK(hipStreamDestroy(other));
    require(!cross_stream, "committed read accepted an unordered stream");
    rejects<std::logic_error>([&] { f.lane(0).trim_pages(1); }, "trim removed a committed page");
    rejects<std::logic_error>([&] { f.lane(0).resize_entitlement(1); },
                              "resize removed a committed page");
    rejects<std::logic_error>([&] { f.lane(0).unbind_row(); },
                              "unbind discarded a committed prefix");
    require(f.read(0).frontier_limit() == 65 && prior.valid_for(stream),
            "rejected trim changed publication");
    rejects<std::logic_error>([&] { f.lane(0).truncate(49); },
                              "truncate kept an open block that left the ring");
    require(f.read(0).frontier_limit() == 65 && prior.valid_for(stream),
            "rejected truncate changed publication");
    f.lane(0).truncate(61); // discard across the page and inside the last block of page 0
    require(!prior.valid_for(stream), "pre-truncate layer read is still authorized");
    f.recycle_entitlement();
    append(8, 3, 3, 1); // rewrite 61..63 and re-seal with slot 60 from the ring
    f.compare_page(0, 0, 64);
    f.compare_ring(0, 60, 64);
    const auto before = f.image(0, 1);
    append(8, 0, 0);
    require(f.image(0, 1) == before && f.lane(0).frontier() == 64, "padding wrote or published");
    append(3, 3, 2, 2); // incomplete page 1 block, one rejected raw key
    // Compact replay swaps the capture membership: frontiers 66 and 0, on different
    // physical pages. It overwrites the rejected key and re-seals across the accepted prefix.
    f.append(2, 4, std::array{2, 4}, std::array{2U, 4U}, 3, -1, true, true);
    f.compare_page(0, 1, 4);
    f.compare_page(1, 0, 4);
    f.compare_ring(0, 64, 68);
    f.compare_ring(1, 0, 4);
    // Selection runs over pending bytes, but even a successfully replayed selector
    // must publish nothing when the round accepts no speculative columns.
    f.append(2, 4, std::array{1, 4}, std::array{0U, 0U}, 4, -1, false, true);

    for (int b = 1; b <= kBatch; ++b) {
        for (int w = 1; w <= 8; ++w) {
            std::array<int, kBatch> active{};
            std::array<std::uint32_t, kBatch> accepted{};
            for (int row = 0; row < b; ++row) {
                f.lane(row).truncate(row == 0 ? 61U : 0U);
                active[row]   = (w + row) % (w + 1);
                accepted[row] = static_cast<std::uint32_t>(std::max(0, active[row] - (row % 2)));
            }
            f.append(b, w, std::span(active).first(b), std::span(accepted).first(b));
        }
    }
    const auto invalid_before = f.image(1, 0);
    f.append(2, 2, std::array{2, 2}, std::array{2U, 0U}, 0, 1);
    require(f.image(1, 0) == invalid_before, "malformed row wrote to its page");
    f.append(1, 1, std::array{1}, std::array{1U}, 0, -1, false, false, -1,
             RoundCheck::CrossLayerOverlap);

    Fixture isolation(codec, stream);
    isolation.append(2, 4, std::array{4, 4}, std::array{4U, 4U}, kHigh, -1, true);
    isolation.compare_page(0, 0, 4);
    isolation.compare_page(1, 0, 4);
    const auto untouched = isolation.image(0, 1);
    isolation.append(2, 4, std::array{4, 4}, std::array{0U, 4U}, 2, -1, true, false, 0);
    isolation.compare_page(1, 0, 8);
    require(isolation.image(0, 1) == untouched, "codec failure wrote an untouched page");

    Fixture completion(codec, stream);
    completion.append(1, 1, std::array{1}, std::array{1U}, 0, -1, false, false, -1,
                      RoundCheck::BusyAfterCopy);
    completion.append(1, 1, std::array{1}, std::array{1U}, 0, -1, false, false, -1,
                      RoundCheck::DiscardCapture);
    require(completion.lane(0).frontier() == 1 && !completion.lane(0).healthy(),
            "abandoning the incomplete round should poison, not publish");
}

void timing(KvCacheFormat codec, hipStream_t stream) {
    using enum Fp8KInt4VPlaneLayout;
    const Fp8KInt4VPagedKVSpec spec{
        .format                = codec,
        .page_group_count      = 1,
        .logical_page_capacity = 1,
        .table_rows            = 1,
        .layer_count           = 1,
        .head_dim              = kCore,
        .num_kv_heads          = 2,
        .value_group           = 16,
        .plane_layouts = {TokenFastestHeadMajor, FeatureFastestPageMajor, FeatureFastestPageMajor}};
    LayoutBuilder builder;
    const auto layout = plan_paged_kv_pool(builder, {.page_group_count      = 1,
                                                     .logical_page_capacity = 1,
                                                     .table_rows            = 1,
                                                     .planes = qsa::qsa_paged_plane_specs(spec)});
    const auto ring   = builder.add(qsa::qsa_open_block_bytes(1, 1), 256, "open-block ring");
    DeviceBuffer storage(builder.finish());
    PagedKVPool pool({storage.data(), storage.size()}, layout);
    const auto layer =
        qsa::bind_qsa_paged_layer(pool, spec, 0, ring.bind({storage.data(), storage.size()}));
    HIP_CHECK(hipMemsetAsync(layer.block_tables().data, 0, layer.block_tables().bytes(), stream));
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    for (const int w : {1, 8, 64}) {
        WorkspaceArena arena(5 * kPage * kCore * sizeof(Core::value_type) + 4096);
        const auto kv    = arena.alloc(DType::BF16, {kCore, 2, w, 1});
        const auto index = arena.alloc(DType::BF16, {kIndex, w, 1});
        const auto kw    = arena.alloc(DType::BF16, {kCore});
        const auto iw    = arena.alloc(DType::BF16, {kIndex});
        const auto rep   = arena.alloc(DType::BF16, {kCore, 2, w, 1});
        const qsa::QsaAppendPanel panel{
            arena.alloc(DType::I32, {w, 1}), arena.alloc(DType::I32, {w, 3, 1}),
            static_cast<qsa::QsaAppendLane*>(arena.alloc_bytes(sizeof(qsa::QsaAppendLane)).data),
            static_cast<qsa::QsaAppendResult*>(
                arena.alloc_bytes(sizeof(qsa::QsaAppendResult)).data)};
        std::vector<Core> keys(w);
        std::vector<Index> index_keys(w);
        std::vector<int> slots(w), positions(w * 3);
        for (int j = 0; j < w; ++j) {
            const auto input = token(0, 0, j, 0);
            keys[j]          = input.k;
            index_keys[j]    = input.index;
            slots[j]         = j;
            for (int a = 0; a < 3; ++a) positions[a * w + j] = input.pos[a];
        }
        const qsa::QsaAppendLane lane{0, 0, static_cast<unsigned>(w), 1, 1, 1};
        const auto upload = [&](void* dst, const void* src, std::size_t bytes) {
            HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream));
        };
        upload(panel.lanes, &lane, sizeof(lane));
        upload(panel.slots.data, slots.data(), panel.slots.bytes());
        upload(panel.positions.data, positions.data(), panel.positions.bytes());
        upload(kv.data, keys.data(), kv.bytes());
        upload(index.data, index_keys.data(), index.bytes());
        for (const auto& norm : {kw, iw})
            HIP_CHECK(hipMemsetAsync(norm.data, 0, norm.bytes(), stream));
        qsa::qsa_prepare_append(panel, pool, stream);
        const auto append = [&] {
            qsa::qsa_state_append(kv, kv, index, kw, iw, panel, layer, rep, stream);
        };
        for (int i = 0; i < 3; ++i) append();
        std::array<float, 5> samples{};
        constexpr int repeats = 50;
        for (auto& ms : samples) {
            HIP_CHECK(hipEventRecord(start, stream));
            for (int i = 0; i < repeats; ++i) append();
            HIP_CHECK(hipEventRecord(stop, stream));
            HIP_CHECK(hipEventSynchronize(stop));
            HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
        }
        qsa::QsaAppendResult result{};
        HIP_CHECK(hipMemcpy(&result, panel.results, sizeof(result), hipMemcpyDeviceToHost));
        require(result.status == 0 && result.count == w, "append timing panel failed");
        std::sort(samples.begin(), samples.end());
        std::cout << "codec=" << (codec == KvCacheFormat::Nvfp4 ? "NVFP4" : "TQ-K4-V3")
                  << " width=" << w << " append_us=" << samples[2] * (1000.F / repeats) << '\n';
    }
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipEventDestroy(start));
}

void qualify_native_plan() {
    for (const auto [codec, expected] : {std::pair{KvCacheFormat::Nvfp4, 6'710'886'400ULL},
                                         std::pair{KvCacheFormat::TqK4V3, 5'452'595'200ULL}}) {
        LayoutBuilder builder;
        const auto plan = state::plan_qsa_cache(builder, codec, 1'048'576, 16'384, kBatch);
        require(plan.storage.payload_bytes() == expected && builder.finish() > expected &&
                    plan.open_blocks.bytes == kBatch * 16U * kLayers * 268U,
                "native QSA context payload (excluding table/alignment) mismatch");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        qualify_native_plan();
        if (argc == 2 && std::string_view(argv[1]) == "--host-only") {
            std::cout << "QSA native 1,048,576-token payload plans passed\n";
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--timing") {
            auto& guard = r9700_qualification::device_guard();
            guard.select();
            hipStream_t stream;
            HIP_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
            timing(KvCacheFormat::Nvfp4, stream);
            timing(KvCacheFormat::TqK4V3, stream);
            HIP_CHECK(hipStreamDestroy(stream));
            guard.check("after-QSA-append-timing");
            return 0;
        }
        require(argc == 1, "usage: ninfer_r9700_qwen4_qsa_append_qual [--host-only|--timing]");
        ninfer::DeviceContext device(0);
        qualify(ninfer::KvCacheFormat::Nvfp4, device.stream);
        qualify(ninfer::KvCacheFormat::TqK4V3, device.stream);
        std::cout << "QSA NVFP4 and TQ append/publication qualifiers passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
