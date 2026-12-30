#include "core/decode_graph.h"
#include "core/device.h"
#include "ninfer/ops/qsa.h"
#include "ops/r9700/kv/fp8_int4_kv_append.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::ops;
using enum QsaSelectBudget;
constexpr int kDim = 128, kHeads = 4, kPage = 64;
constexpr int kNative = 1'048'576;
using Key             = std::array<float, kDim>;
using StoredKey       = std::array<std::uint16_t, kDim>; // a sealed key as the page holds it
using Query           = std::array<std::uint16_t, kDim * kHeads>;
using Weight          = std::array<std::uint16_t, kDim>;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid QSA argument rejection");
}

float bf16(std::uint16_t x) { return std::bit_cast<float>(static_cast<unsigned>(x) << 16); }

std::uint16_t word(float x) {
    const auto bits = std::bit_cast<unsigned>(x);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

unsigned random_step(unsigned& x) {
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    return x;
}

std::uint16_t sample_bf16(unsigned& rng) {
    return word((static_cast<int>(random_step(rng) >> 21) - 1024) / 1024.F);
}

constexpr double gamma(int n) {
    constexpr double u = 0x1p-24; // FP32 round-to-nearest unit roundoff
    return n * u / (1.0 - n * u);
}

struct OracleQuery {
    std::array<double, kDim * kHeads> value;
    std::array<double, kDim * kHeads> error;
};

struct Selection {
    double cutoff_margin = 0;
    std::vector<int> excluded;
};

Fp8KInt4VPagedKVSpec spec(int context, int rows) {
    using enum Fp8KInt4VPlaneLayout;
    const auto pages = pages_for_tokens(context);
    return {
        .format                = KvCacheFormat::Nvfp4,
        .page_group_count      = pages * rows,
        .logical_page_capacity = pages,
        .table_rows            = rows,
        .layer_count           = 1,
        .head_dim              = 256,
        .num_kv_heads          = 2,
        .value_group           = 16,
        .plane_layouts = {TokenFastestHeadMajor, FeatureFastestPageMajor, FeatureFastestPageMajor}};
}

struct Storage {
    PagedKVPoolLayout layout;
    LayoutRegion ring;
    DeviceBuffer data;

    [[nodiscard]] DeviceSpan open_blocks() const { return ring.bind({data.data(), data.size()}); }

    explicit Storage(const Fp8KInt4VPagedKVSpec& shape) {
        LayoutBuilder b;
        layout = plan_paged_kv_pool(b, {.page_group_count      = shape.page_group_count,
                                        .logical_page_capacity = shape.logical_page_capacity,
                                        .table_rows            = shape.table_rows,
                                        .planes                = qsa_paged_plane_specs(shape)});
        ring   = b.add(qsa_open_block_bytes(shape.layer_count, shape.table_rows), 256,
                       "open-block ring");
        data   = DeviceBuffer(b.finish());
    }
};

// Seed the stored BF16 sealed-key boundary without running the unrelated
// core append for up to 1M slots. `logical` holds the stored values widened to FP32: an
// upload rounds a fixture key to BF16 and keeps the rounded value for the oracle. S7a
// qualifies the producer; the append qualifier
// exercises the actual append->select transaction and graph integration.
struct Cache {
    const Fp8KInt4VPagedKVSpec shape;
    Storage storage;
    PagedKVPool pool;
    QsaPagedLayer layer;
    std::vector<int> tables;
    std::vector<Key> logical;
    int pages;
    bool ties;

    Cache(int context, int rows, bool exact_ties)
        : shape(spec(context, rows)), storage(shape),
          pool({storage.data.data(), storage.data.size()}, storage.layout),
          layer(bind_qsa_paged_layer(pool, shape, 0, storage.open_blocks())),
          tables(shape.page_group_count),
          logical(static_cast<std::size_t>(shape.page_group_count) * 16),
          pages(static_cast<int>(shape.logical_page_capacity)), ties(exact_ties) {
        unsigned rng = 0xc3815890;
        for (int r = 0; r < rows; ++r) {
            for (int p = 0; p < pages; ++p) {
                const int page        = rows * pages - 1 - (p * rows + r);
                tables[r * pages + p] = page;
                for (int j = 0; j < 16; ++j) {
                    const int b = 16 * p + j;
                    Key& key    = logical[r * pages * 16 + b];
                    if (ties)
                        key[91] = b % 9 == 0 ? 2.F : b % 9 == 1 ? -2.F : 1.F;
                    else
                        for (float& f : key)
                            f = (static_cast<int>(random_step(rng) >> 18) - 8192) / 4096.F;
                }
            }
        }
        upload_keys();
        upload_tables();
    }

    static StoredKey store(Key& key) {
        StoredKey stored;
        for (int f = 0; f < kDim; ++f) key[f] = bf16(stored[f] = word(key[f]));
        return stored;
    }

    void upload_keys() {
        std::vector<StoredKey> physical(logical.size());
        for (std::size_t p = 0; p < tables.size(); ++p)
            for (int j = 0; j < 16; ++j) physical[tables[p] * 16 + j] = store(logical[p * 16 + j]);
        require(layer.block_keys().bytes() == physical.size() * sizeof(StoredKey),
                "sealed plane is not BF16 [128,16]");
        HIP_CHECK(hipMemcpy(layer.block_keys().data, physical.data(), layer.block_keys().bytes(),
                            hipMemcpyHostToDevice));
    }

    void overwrite_key(int r, int block, const Key& key) {
        auto& kept = logical[r * pages * 16 + block] = key;
        const auto stored                            = store(kept);
        const int page                               = tables[r * pages + block / 16];
        auto* dst = static_cast<StoredKey*>(layer.block_keys().data) + page * 16 + block % 16;
        HIP_CHECK(hipMemcpy(dst, stored.data(), sizeof(StoredKey), hipMemcpyHostToDevice));
    }

    void upload_tables() const {
        HIP_CHECK(hipMemcpy(layer.block_tables().data, tables.data(), layer.block_tables().bytes(),
                            hipMemcpyHostToDevice));
    }
};

struct Panel {
    hipStream_t stream;
    Cache& cache;
    int w, b, limit, capacity;
    QsaSelectBudget budget;
    WorkspaceArena arena;
    QsaAppendPanel panel;
    Tensor query, weight, ids, counts;
    DeviceSpan scratch;
    std::vector<Query> host_query;
    Weight host_weight{};
    std::vector<int> slots, pos;
    std::vector<QsaAppendLane> lanes;
    std::vector<QsaAppendResult> result;
    QsaBlockScore precision = QsaBlockScore::Fp32;

    Panel(hipStream_t s, Cache& c, int width, int rows, int envelope, QsaSelectBudget k)
        : stream(s), cache(c), w(width), b(rows), limit(envelope),
          capacity(qsa_selected_capacity(k)), budget(k),
          arena(qsa_index_select_workspace_bytes(w, b, limit, k) +
                static_cast<std::size_t>(w * b) * (sizeof(Query) + (5 + capacity) * sizeof(int)) +
                4096),
          host_query(w * b), slots(w * b, -1), pos(w * b * 3, -1), lanes(b), result(b) {
        query  = arena.alloc(DType::BF16, {kDim, kHeads, w, b});
        weight = arena.alloc(DType::BF16, {kDim});
        panel  = {
            arena.alloc(DType::I32, {w, b}), arena.alloc(DType::I32, {w, 3, b}),
            static_cast<QsaAppendLane*>(arena.alloc_bytes(b * sizeof(QsaAppendLane)).data),
            static_cast<QsaAppendResult*>(arena.alloc_bytes(b * sizeof(QsaAppendResult)).data)};
        ids              = arena.alloc(DType::I32, {capacity, w, b});
        counts           = arena.alloc(DType::I32, {w, b});
        const auto bytes = qsa_index_select_workspace_bytes(w, b, limit, budget);
        scratch          = bytes > 0 ? arena.alloc_bytes(bytes) : DeviceSpan{};
        unsigned rng     = 0x94fc980;
        for (auto& q : host_query) {
            for (auto& x : q) x = sample_bf16(rng);
            if (c.ties)
                for (int h = 0; h < kHeads; ++h) q[h * kDim + 91] = word(0.75F);
        }
        for (int f = 0; f < kDim; ++f) host_weight[f] = word((f % 19 - 9) / 64.F);
    }

    void row(int r, int mapped_row, int first, int count, int mapped = -1) {
        lanes[r] = {mapped_row,
                    static_cast<unsigned>(first),
                    static_cast<unsigned>(count),
                    static_cast<unsigned>(mapped < 0 ? cache.pages : mapped),
                    1,
                    1};
        for (int j = 0; j < count; ++j) {
            slots[r * w + j] = first + j;
            for (int a = 0; a < 3; ++a)
                pos[(3 * r + a) * w + j] = (kNative - 1 - 773 * a - 51 * r - w + j);
        }
        for (int j = count; j < w; ++j) {
            slots[r * w + j] = -1;
            host_query[r * w + j].fill(0x7fc0);
        }
    }

    void stage() const {
        const auto upload = [&](void* d, const void* h, std::size_t bytes) {
            HIP_CHECK(hipMemcpyAsync(d, h, bytes, hipMemcpyHostToDevice, stream));
        };
        upload(query.data, host_query.data(), query.bytes());
        upload(weight.data, host_weight.data(), weight.bytes());
        upload(panel.slots.data, slots.data(), panel.slots.bytes());
        upload(panel.positions.data, pos.data(), panel.positions.bytes());
        upload(panel.lanes, lanes.data(), b * sizeof(QsaAppendLane));
        HIP_CHECK(hipMemsetAsync(ids.data, 0x55, ids.bytes(), stream));
        HIP_CHECK(hipMemsetAsync(counts.data, 0x55, counts.bytes(), stream));
        qsa_prepare_append(panel, cache.pool, stream);
    }

    void select() const {
        qsa_index_select(query, weight, panel, cache.layer, budget, limit, ids, counts, scratch,
                         stream, precision);
    }

    void status(std::span<const unsigned> expected) {
        HIP_CHECK(hipMemcpyAsync(result.data(), panel.results, b * sizeof(QsaAppendResult),
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        for (int r = 0; r < b; ++r)
            require(expected[r] == result[r].status, "wrong row-local index status");
    }

    OracleQuery oracle_q(int r, int j) const {
        const auto& input = host_query[r * w + j];
        OracleQuery q;
        for (int h = 0; h < kHeads; ++h) {
            auto* v        = q.value.data() + h * kDim;
            auto* error    = q.error.data() + h * kDim;
            double squares = 0;
            for (int f = 0; f < kDim; ++f) {
                v[f] = bf16(input[h * kDim + f]);
                squares += v[f] * v[f];
            }
            const double denom = std::sqrt(squares / kDim + 1e-6);
            for (int f = 0; f < kDim; ++f) {
                v[f] = v[f] / denom * (1.0 + bf16(host_weight[f]));
                // For these finite, normal-range fixtures, allow the positive
                // RMS reduction (four FMAs + five adds), epsilon addition,
                // approximate rsqrt and gamma/multiplications.
                error[f] = gamma(16) * std::abs(v[f]);
            }
            for (int p = 0; p < 32; ++p) {
                const double angle = pos[(3 * r + p % 3) * w + j] * std::pow(1.0e7, -p / 32.0);
                const double x = v[p], y = v[p + 32];
                // Also allow absolute coefficient error from casting the reduced
                // angle, FP32 sin/cos and rotate arithmetic. Near a rotary zero,
                // use the original pair's magnitudes, not the rotated result.
                error[p] = error[p + 32] = gamma(24) * (std::abs(x) + std::abs(y));
                v[p]                     = x * std::cos(angle) - y * std::sin(angle);
                v[p + 32]                = x * std::sin(angle) + y * std::cos(angle);
            }
        }
        return q;
    }

    Selection check(int r, int j, bool suppressed = false) const {
        const int t = r * w + j;
        int n       = -1;
        std::vector<int> actual(capacity);
        HIP_CHECK(hipMemcpy(&n, static_cast<const int*>(counts.data) + t, sizeof(int),
                            hipMemcpyDeviceToHost));
        HIP_CHECK(
            hipMemcpy(actual.data(),
                      static_cast<const int*>(ids.data) + static_cast<std::size_t>(t) * capacity,
                      actual.size() * sizeof(int), hipMemcpyDeviceToHost));
        const int visible  = suppressed ? 0 : slots[t] + 1;
        const int complete = visible / 4;
        const int keep     = std::min(complete, static_cast<int>(budget));
        require(n == 4 * keep + visible % 4, "wrong selected count");
        require(std::all_of(actual.begin() + n, actual.end(), [](int i) { return i == -1; }),
                "invalid output padding");
        for (int i = 4 * keep; i < n; ++i)
            require(actual[i] == 4 * complete + i - 4 * keep, "lost causal tail");
        if (complete == keep) {
            for (int i = 0; i < n; ++i) require(actual[i] == i, "short prefix not listed exactly");
            return {};
        }
        const auto q     = oracle_q(r, j);
        const auto* keys = cache.logical.data() + lanes[r].table_row * cache.pages * 16;

        struct Score {
            double value = 0, lo = 0, hi = 0;
        };

        std::vector<Score> scores(complete);
        // Maximum number of rounded operations along a product's path: four FMAs
        // plus five wave-tree adds on decode, or 128 serial FMAs on prefill.
        const double dot_gamma = gamma(w <= kQsaMaximumVerifyWidth ? 4 + 5 : kDim);
        const double scale     = 1.0 / std::sqrt(kDim);
        for (int i = 0; i < complete; ++i) {
            auto& score = scores[i];
            for (int h = 0; h < kHeads; ++h) {
                double dot = 0, magnitude = 0, input_error = 0;
                for (int f = 0; f < kDim; ++f) {
                    const double product = q.value[h * kDim + f] * keys[i][f];
                    dot += product;
                    magnitude += std::abs(product);
                    input_error += q.error[h * kDim + f] * std::abs(keys[i][f]);
                }
                // Bound the dot using sum(abs(products)), not abs(dot). Propagate
                // uncertainty through each ReLU before bounding the head sum.
                // BF16 operands: the query is rounded to 8 significant bits (relative error
                // at most 2^-9) and the stored key is exact, so a product is off by at most
                // 2^-9 of itself. The bound keeps the former two-rounding margin.
                if (precision == QsaBlockScore::Bf16 && w > kQsaMaximumVerifyWidth)
                    input_error += 0x1p-7 * magnitude;
                const double error = input_error + dot_gamma * (magnitude + input_error);
                score.value += std::max(0.0, dot);
                score.lo += std::max(0.0, dot - error);
                score.hi += std::max(0.0, dot + error);
            }
            score.value *= scale;
            score.lo *= scale * (1.0 - gamma(kHeads - 1));
            score.hi *= scale * (1.0 + gamma(kHeads - 1));
        }
        std::vector<int> order(complete);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + keep + 1, order.end(), [&](int x, int y) {
            return scores[x].value == scores[y].value ? x < y : scores[x].value > scores[y].value;
        });
        std::vector<bool> got(complete);
        int last = -1;
        for (int i = 0; i < 4 * keep; i += 4) {
            const int a = actual[i];
            require(a > last && a % 4 == 0 && a / 4 < complete,
                    "selected invalid or unordered block");
            for (int k = 1; k < 4; ++k)
                require(actual[i + k] == a + k, "malformed block expansion");
            got[a / 4] = true;
            last       = a;
        }
        if (cache.ties) {
            for (int i = 0; i < keep; ++i) require(got[order[i]], "exact-tie membership mismatch");
        }
        Selection selected{scores[order[keep - 1]].value - scores[order[keep]].value, {}};
        double worst_winner_hi  = std::numeric_limits<double>::infinity();
        double best_excluded_lo = 0.0;
        for (int i = 0; i < complete; ++i) {
            if (got[i])
                worst_winner_hi = std::min(worst_winner_hi, scores[i].hi);
            else {
                best_excluded_lo = std::max(best_excluded_lo, scores[i].lo);
                selected.excluded.push_back(i);
            }
        }
        // No excluded block may surely outrank any winner. This enforces exact
        // membership for separated scores and permits only plausible cutoff swaps.
        require(worst_winner_hi >= best_excluded_lo,
                "FP64 selection outside score-error intervals");
        return selected;
    }
};

void cancellation_case(hipStream_t stream) {
    constexpr int cutoff = static_cast<int>(Blocks512), visible = 4 * (cutoff + 1);
    Cache cache(visible, 1, false);
    // The first 511 blocks are well-separated. For the final seat the mathematical
    // winner (block 511) has 62 small products between large opposing terms. In
    // feature order a serial FP32 dot can lose them all. Both inputs are exact BF16.
    std::ranges::fill(cache.logical, Key{});
    for (int i = 0; i < cutoff - 1; ++i) cache.logical[i][64] = 1.F;
    auto& cancel = cache.logical[cutoff - 1];
    std::fill(cancel.begin() + 65, cancel.end() - 1, 0x1p-22F);
    cancel[64]                = 8.F;
    cancel[127]               = -8.F;
    cache.logical[cutoff][64] = 0x1p-17F;
    cache.upload_keys();

    for (int w : {1, 9}) {
        Panel p(stream, cache, w, 1, visible, Blocks512);
        p.row(0, 0, visible - 1, 1);
        p.host_query[0].fill(word(1.F));
        p.host_weight.fill(0);
        p.stage();
        p.select();
        p.status(std::array{0U});
        const auto selected = p.check(0, 0);
        require(selected.cutoff_margin > 2e-6 && selected.cutoff_margin < 3e-6,
                "cancellation fixture must straddle the former tolerance");
        p.select();
        p.status(std::array{0U});
        require(p.check(0, 0).excluded == selected.excluded,
                "cancellation selection is not deterministic");
        std::cout << "QSA cancellation W=" << w << " FP64 cutoff gap=" << selected.cutoff_margin
                  << " selected contender=" << 2 * cutoff - 1 - selected.excluded.front() << '\n';
    }
}

// CPU transformers 5.27.1, Qwen4MoeTextQSAIndexer with the checkpoint text config.
// Inject the represented BF16 outputs of the bias-free Q/K projection; synthetic
// dyadic values and weights avoid any upstream projection or artifact differences.
// HF used its original rotary, norm, grouping, scoring and default topk path.
// Store the complement of the HF block set (sorted by ID) and the scaled K/K+1
// score gap. Neither case has an HF cutoff tie; these are diagnostics, not the
// independent FP64 selection gate above.
struct HfCase {
    int position;
    unsigned query_seed;
    double cutoff_margin;
    std::array<int, 64> excluded;
};

constexpr HfCase kHfCases[]{
    {262143, 1, 0.00817856193, {24,  27,  28,  32,  39,  40,  41,  42,  53,  59,  72,  88,  93,
                                96,  109, 116, 125, 127, 131, 132, 144, 150, 154, 191, 202, 212,
                                216, 239, 255, 258, 264, 266, 286, 288, 290, 297, 312, 313, 315,
                                320, 348, 361, 364, 367, 370, 383, 388, 396, 398, 402, 411, 415,
                                439, 443, 445, 458, 497, 526, 533, 536, 554, 569, 570, 571}},
    {1048575, 0x94fc980, 0.00426682085, {3,   22,  37,  51,  58,  73,  77,  93,  96,  113, 115,
                                         118, 127, 132, 154, 156, 160, 179, 198, 205, 207, 216,
                                         225, 230, 240, 256, 257, 278, 285, 293, 300, 311, 317,
                                         322, 330, 337, 345, 349, 355, 361, 371, 378, 399, 401,
                                         409, 421, 429, 434, 441, 442, 457, 482, 491, 497, 499,
                                         505, 515, 516, 528, 534, 535, 542, 544, 570}},
};

void hf_comparison(hipStream_t stream) {
    constexpr int keep = static_cast<int>(Blocks512), blocks = keep + 64, n = 4 * blocks + 3;
    Cache cache(n, 1, false);
    WorkspaceArena arena(8U << 20);
    const auto core        = arena.alloc(DType::BF16, {kQsaHeadDim, kQsaKvHeads, n, 1});
    const auto represented = arena.alloc(DType::BF16, {kQsaHeadDim, kQsaKvHeads, n, 1});
    const auto raw_key     = arena.alloc(DType::BF16, {kDim, n, 1});
    const auto core_weight = arena.alloc(DType::BF16, {kQsaHeadDim});
    const auto key_weight  = arena.alloc(DType::BF16, {kDim});
    const QsaAppendPanel panel{
        arena.alloc(DType::I32, {n, 1}), arena.alloc(DType::I32, {n, 3, 1}),
        static_cast<QsaAppendLane*>(arena.alloc_bytes(sizeof(QsaAppendLane)).data),
        static_cast<QsaAppendResult*>(arena.alloc_bytes(sizeof(QsaAppendResult)).data)};
    const auto upload = [&](void* dst, const void* src, std::size_t bytes) {
        HIP_CHECK(hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream));
    };
    std::vector<std::uint16_t> raw(n * kDim);
    unsigned rng = 0xc3815890;
    for (auto& x : raw) x = sample_bf16(rng);
    Weight weight;
    for (int f = 0; f < kDim; ++f) weight[f] = word((f % 13 - 6) / 32.F);
    const QsaAppendLane lane{0, 0, n, static_cast<unsigned>(cache.pages), 1, 1};
    std::vector<int> slots(n), positions(n * 3);
    std::iota(slots.begin(), slots.end(), 0);
    upload(panel.slots.data, slots.data(), panel.slots.bytes());
    upload(panel.lanes, &lane, sizeof(lane));
    upload(raw_key.data, raw.data(), raw_key.bytes());
    upload(key_weight.data, weight.data(), key_weight.bytes());
    HIP_CHECK(hipMemsetAsync(core.data, 0, core.bytes(), stream));
    HIP_CHECK(hipMemsetAsync(core_weight.data, 0, core_weight.bytes(), stream));

    std::vector<StoredKey> physical(cache.logical.size());
    for (const auto& fixture : kHfCases) {
        for (int a = 0; a < 3; ++a)
            std::iota(positions.data() + a * n, positions.data() + (a + 1) * n,
                      fixture.position - n + 1);
        upload(panel.positions.data, positions.data(), panel.positions.bytes());
        qsa_prepare_append(panel, cache.pool, stream);
        qsa_state_append(core, core, raw_key, core_weight, key_weight, panel, cache.layer,
                         represented, stream);
        QsaAppendResult result;
        HIP_CHECK(
            hipMemcpyAsync(&result, panel.results, sizeof(result), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(physical.data(), cache.layer.block_keys().data,
                                 cache.layer.block_keys().bytes(), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        require(result.status == 0 && result.count == n, "HF fixture append failed");
        // The Op oracle consumes the stored BF16 sealed boundary as usual.
        // The separate HF comparison starts instead from the identical BF16 raw inputs.
        for (int p = 0; p < cache.pages; ++p)
            for (int j = 0; j < 16; ++j)
                std::ranges::transform(physical[cache.tables[p] * 16 + j],
                                       cache.logical[p * 16 + j].begin(), bf16);
        for (int w : {1, 9}) {
            Panel p(stream, cache, w, 1, n, Blocks512);
            p.row(0, 0, n - 1, 1);
            for (int a = 0; a < 3; ++a) p.pos[a * w] = fixture.position;
            rng = fixture.query_seed;
            for (auto& x : p.host_query[0]) x = sample_bf16(rng);
            p.stage();
            p.select();
            p.status(std::array{0U});
            const auto selected = p.check(0, 0);
            // With equal-sized sets, the difference in their complements counts
            // the number of replacements needed to turn the HF set into the HIP set.
            const auto replacements = std::ranges::count_if(selected.excluded, [&](int id) {
                return !std::ranges::binary_search(fixture.excluded, id);
            });
            std::cout << "QSA HF position=" << fixture.position << " W=" << w
                      << " block overlap=" << keep - replacements << '/' << keep
                      << " HF cutoff gap=" << fixture.cutoff_margin
                      << " FP64 cutoff gap=" << selected.cutoff_margin << '\n';
        }
    }
}

void host_checks() {
    for (auto k : {Blocks512, Blocks1024, Blocks2048}) {
        const int count = static_cast<int>(k);
        require(qsa_selected_capacity(k) == 4 * count + 3, "selected capacity");
        require(qsa_index_select_workspace_bytes(16384, 1, 4 * count + 3, k) == 0,
                "short prefix needs no scratch");
        const auto native = qsa_index_select_workspace_bytes(16384, 1, kNative, k);
        require(native <= (101U << 20), "native prefill scratch cap");
        require(qsa_index_select_workspace_bytes(8, 12, kNative, k) <= (69U << 20),
                "native verify scratch cap");
        // Check the high-water mark over distinct score-row sizes, not just native
        // context: extra per-query histogram tiles can make shorter envelopes peak.
        std::size_t peak = 0;
        for (int tokens = 4; tokens <= kNative; tokens += 4)
            peak = std::max(peak, qsa_index_select_workspace_bytes(16384, 1, tokens, k));
        require(peak <= (105U << 20), "prefill scratch high-water cap");
    }
    rejects([] { (void)qsa_index_select_workspace_bytes(16385, 1, kNative, Blocks512); });
    rejects([] { (void)qsa_index_select_workspace_bytes(9, 2, kNative, Blocks512); });
    rejects([] { (void)qsa_index_select_workspace_bytes(1, 1, kNative + 1, Blocks512); });
    rejects([] {
        (void)qsa_index_select_workspace_bytes(1, 1, kNative, static_cast<QsaSelectBudget>(511));
    });
}

void qualify(hipStream_t stream) {
    constexpr int context = 20'480;
    {
        Cache cache(context, 12, false);
        // 96 decode/verify route shapes. Check representative ranked corners in each;
        // all active columns in the widest pack are scored and checked below.
        for (int b = 1; b <= 12; ++b)
            for (int w = 1; w <= 8; ++w) {
                Panel p(stream, cache, w, b, context, Blocks512);
                for (int r = 0; r < b; ++r)
                    p.row(r, 11 - r, 2049 + 613 * r, (r == 0 ? w : (r + w) % (w + 1)));
                p.stage();
                p.select();
                p.status(std::vector<unsigned>(b, 0));
                p.check(0, 0);
                p.check(b - 1, w - 1);
                if (b == 12 && w == 8)
                    for (int r = 0; r < b; ++r)
                        for (int j = 0; j < w; ++j) p.check(r, j);
            }
        for (auto k : {Blocks512, Blocks1024, Blocks2048}) {
            // Uneven final tile, distinct MRoPE axes near 1M, and causal growth across
            // the short/ranked boundary (with already-written future complete blocks).
            Panel p(stream, cache, 35, 1, context, k);
            p.row(0, 7, 4 * static_cast<int>(k) - 3, 32);
            p.stage();
            p.select();
            p.status(std::array{0U});
            for (int j = 0; j < p.w; ++j) p.check(0, j);
        }
        for (auto k : {Blocks512, Blocks2048}) {
            // BF16 block scores on a prefill panel with uneven query and key tiles: the
            // selection must stay within the wider score intervals of rounded operands.
            Panel p(stream, cache, 157, 1, context, k);
            p.precision = QsaBlockScore::Bf16;
            p.row(0, 7, 4 * static_cast<int>(k) + 9, 150);
            p.stage();
            p.select();
            p.status(std::array{0U});
            for (int j = 0; j < p.w; ++j) p.check(0, j);
        }
        {
            // Narrow panels ignore the BF16 request and keep exact FP32 scoring.
            Panel p(stream, cache, 8, 1, context, Blocks512);
            p.precision = QsaBlockScore::Bf16;
            p.row(0, 7, 16'381, 8);
            p.stage();
            p.select();
            p.status(std::array{0U});
            for (int j = 0; j < p.w; ++j) p.check(0, j);
        }
        {
            Panel replay(stream, cache, 8, 2, context, Blocks512);
            DecodeGraphDefinition def;
            def.capture(stream, [&] { replay.select(); });
            DecodeGraphExecutable exec;
            exec.instantiate(def);
            for (int pass = 0; pass < 2; ++pass) {
                replay.row(0, pass, 16'381, pass == 0 ? 8 : 2);
                replay.row(1, pass == 0 ? 2 : 0, 12'304, pass == 0 ? 8 : 5);
                if (pass != 0) {
                    // Slot 16382 leaves block 4095 incomplete. Its stale seal would
                    // overwhelm all real scores if a rejected slot became visible.
                    const auto q = replay.oracle_q(0, 1);
                    Key stale{};
                    for (int f = 0; f < kDim; ++f)
                        stale[f] = 1000.F * static_cast<float>(q.value[f]);
                    cache.overwrite_key(1, 4095, stale);
                }
                replay.stage();
                exec.launch(stream);
                replay.status(std::array{0U, 0U});
                for (int r = 0; r < 2; ++r)
                    for (int j = 0; j < 8; ++j) replay.check(r, j);
            }
        }
        using namespace ninfer::ops::r9700::kv;
        Panel invalid(stream, cache, 8, 5, context - 64, Blocks512);
        invalid.row(0, 0, 17'279, 7, 271);
        invalid.row(1, 1, 3000, 3);
        invalid.row(2, 2, 3000, 3);
        invalid.row(3, 3, context - 65, 2);
        invalid.row(4, 4, 3000, 3);
        // Cold table tail is irrelevant; the historical hole for row 4 is not.
        cache.tables[271]                 = -1;
        cache.tables[4 * cache.pages + 2] = -1;
        cache.upload_tables();
        invalid.pos[(1 * 3 + 1) * 8]     = kNative;
        invalid.host_query[2 * 8 + 1][0] = 0x7fc0;
        invalid.stage();
        for (void* persistent :
             {cache.layer.block_keys().data, cache.layer.open_block_storage().data}) {
            rejects([&] {
                const Tensor alias(persistent, DType::I32, {8, 5});
                qsa_index_select(invalid.query, invalid.weight, invalid.panel, cache.layer,
                                 invalid.budget, invalid.limit, invalid.ids, alias, invalid.scratch,
                                 stream);
            });
        }
        invalid.select();
        invalid.status(std::array<unsigned, 5>{
            0, Fp8Int4KvAppendInvalidPosition, Fp8Int4KvAppendNonfiniteInput,
            Fp8Int4KvAppendInvalidPosition, Fp8Int4KvAppendInvalidAddress});
        for (int r = 0; r < 5; ++r)
            for (int j = 0; j < 8; ++j) invalid.check(r, j, r != 0);
    }
    {
        Cache exact(context, 1, true);
        for (auto k : {Blocks512, Blocks1024, Blocks2048})
            for (int w : {8, 17}) {
                Panel p(stream, exact, w, 1, context, k);
                p.row(0, 0, context - w, w);
                if (k == Blocks512) p.host_query.back().fill(0); // all scores tie at zero
                p.stage();
                p.select();
                p.status(std::array{0U});
                for (int j = 0; j < w; ++j) p.check(0, j);
            }
        Panel max_width(stream, exact, 16384, 1, 16384, Blocks512);
        max_width.row(0, 0, 0, 16383);
        max_width.stage();
        max_width.select();
        max_width.status(std::array{0U});
        for (int j : {0, 2048, 2049, 2051, 8192, 16382, 16383}) max_width.check(0, j);
    }
    {
        Cache native(kNative, 1, false);
        Panel p(stream, native, 65, 1, kNative, Blocks2048);
        p.row(0, 0, kNative - 65, 65);
        p.stage();
        p.select();
        p.status(std::array{0U});
        for (int j : {0, 63, 64}) p.check(0, j);
    }
}

void timing(hipStream_t s) {
    hipEvent_t start, stop;
    HIP_CHECK(hipEventCreate(&start));
    HIP_CHECK(hipEventCreate(&stop));
    std::cout << "context,width,samples,mean_ms\n";
    for (int context : {8192, 65536, 262144, kNative}) {
        Cache c(context, 1, false);
        for (int w : {1, 8, 4096}) {
            Panel p(s, c, w, 1, context, Blocks512);
            p.row(0, 0, context - w, w);
            p.stage();
            p.select(); // warm the graph-independent Op
            HIP_CHECK(hipStreamSynchronize(s));
            HIP_CHECK(hipEventRecord(start, s));
            const int repeats = w == 4096 ? 2 : 20;
            for (int i = 0; i < repeats; ++i) p.select();
            HIP_CHECK(hipEventRecord(stop, s));
            HIP_CHECK(hipEventSynchronize(stop));
            float ms;
            HIP_CHECK(hipEventElapsedTime(&ms, start, stop));
            std::cout << context << ',' << w << ',' << repeats << ',' << ms / repeats << '\n'
                      << std::flush;
            p.status(std::array{0U});
            p.check(0, w - 1);
        }
    }
    HIP_CHECK(hipEventDestroy(stop));
    HIP_CHECK(hipEventDestroy(start));
}

} // namespace

int main(int argc, char** argv) {
    try {
        host_checks();
        const std::string_view mode = argc == 2 ? argv[1] : "";
        if (mode == "--host-only") {
            std::cout << "QSA index native workspace caps passed\n";
            return 0;
        }
        require(argc == 1 || mode == "--timing",
                "usage: ninfer_r9700_qwen4_qsa_index_qual [--host-only|--timing]");
        DeviceContext device(0);
        if (mode == "--timing")
            timing(device.stream);
        else {
            qualify(device.stream);
            cancellation_case(device.stream);
            std::cout << "QSA index FP64 selection, exact ties, masks and native panels passed\n";
            hf_comparison(device.stream);
        }
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
