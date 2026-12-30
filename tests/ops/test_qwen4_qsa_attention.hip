#include "core/decode_graph.h"
#include "core/device.h"
#include "targets/qwen4/impl/runtime/layouts.h"
#include "ninfer/ops/qsa.h"
#include "ops/r9700/kv/fp8_int4_kv_append.h"
#include "tools/r9700/qualification_device_guard.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <string_view>

namespace {
using namespace ninfer;
using namespace ninfer::ops;
using enum QsaSelectBudget;
constexpr int D = 256, H = 16, Page = 64, Native = kQsaMaximumContext;
using Word  = std::uint16_t;
using Bytes = std::uint8_t;
using Head  = std::array<double, D>;
using Query = std::array<Word, D * H>;

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid QSA attention argument rejection");
}

float from_bf16(Word x) { return std::bit_cast<float>(static_cast<unsigned>(x) << 16U); }

Word bf16(float x) {
    const auto bits = std::bit_cast<unsigned>(x);
    return static_cast<Word>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

double rounded(double x) { return from_bf16(bf16(static_cast<float>(x))); }

__host__ __device__ unsigned hash(unsigned x) {
    x ^= x >> 16U;
    x *= 0x21f0aaadU;
    x ^= x >> 15U;
    x *= 0x735a2d97U;
    return x ^ (x >> 15U);
}

__host__ __device__ Word bits(unsigned i, unsigned mode) {
    const auto h = hash(i + mode * 0x9368e53cU);
    if (mode < 2) return static_cast<Bytes>(h);
    if (mode < 4) return h % 17 == 0 ? 0 : static_cast<Word>(0x20 + (h % 32));
    return h % 17 == 0 ? 0 : static_cast<Word>(0x3400 + (h % 0x900));
}

__host__ __device__ float index_key(int logical_block) {
    return logical_block % 2048 == 2047 ? -1.F : static_cast<float>(hash(logical_block) % 53 + 1U);
}

// Generate represented planes directly, independently of codec append. Use full unique tables
// even at 1M, without a host mirror. The copy-free fixture is also used by the timing command.
template <class T>
__global__ void fill(T* p, unsigned size, unsigned mode) {
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < size; i += gridDim.x * blockDim.x)
        p[i] = static_cast<T>(bits(i, mode));
}

__global__ void fill_index(hip_bfloat16* p, int pages, int rows) {
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < pages * 16 * 128;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        const int block = ((pages - 1 - i / (128 * 16)) / rows * 16 + i / 128 % 16);
        p[i]            = hip_bfloat16(i % 128 == 110 ? index_key(block) : 0.F); // exact
    }
}

Fp8KInt4VPagedKVSpec spec(KvCacheFormat format, int limit, int rows) {
    using enum Fp8KInt4VPlaneLayout;
    const auto pages = pages_for_tokens(limit);
    return {
        .format                = format,
        .page_group_count      = pages * rows,
        .logical_page_capacity = pages,
        .table_rows            = rows,
        .layer_count           = 1,
        .head_dim              = D,
        .num_kv_heads          = 2,
        .value_group           = 16,
        .plane_layouts = {TokenFastestHeadMajor, FeatureFastestPageMajor, FeatureFastestPageMajor}};
}

struct Storage {
    PagedKVPoolLayout layout;
    LayoutRegion ring;
    DeviceBuffer bytes;

    [[nodiscard]] DeviceSpan open_blocks() const { return ring.bind({bytes.data(), bytes.size()}); }

    explicit Storage(const Fp8KInt4VPagedKVSpec& s) {
        LayoutBuilder b;
        layout = plan_paged_kv_pool(b, {.page_group_count      = s.page_group_count,
                                        .logical_page_capacity = s.logical_page_capacity,
                                        .table_rows            = s.table_rows,
                                        .planes                = qsa_paged_plane_specs(s)});
        ring   = b.add(qsa_open_block_bytes(s.layer_count, s.table_rows), 256, "open-block ring");
        bytes  = DeviceBuffer(b.finish());
    }
};

struct Cache {
    const Fp8KInt4VPagedKVSpec shape;
    Storage storage;
    PagedKVPool pool;
    QsaPagedLayer layer;
    std::vector<int> mapping;

    Cache(hipStream_t stream, KvCacheFormat format, int limit, int rows)
        : shape(spec(format, limit, rows)), storage(shape),
          pool({storage.bytes.data(), storage.bytes.size()}, storage.layout),
          layer(bind_qsa_paged_layer(pool, shape, 0, storage.open_blocks())),
          mapping(shape.page_group_count) {
        const int logical = static_cast<int>(shape.logical_page_capacity);
        for (int r = 0; r < rows; ++r)
            for (int p = 0; p < logical; ++p)
                mapping[r * logical + p] = (logical - 1 - p) * rows + r;
        HIP_CHECK(hipMemcpyAsync(layer.block_tables().data, mapping.data(),
                                 layer.block_tables().bytes(), hipMemcpyHostToDevice, stream));
        const auto& core = layer.core();
        const auto put   = [&]<class T>(T*, Tensor plane, unsigned mode) {
            hipLaunchKernelGGL((fill<T>), dim3(256), dim3(256), 0, stream,
                               static_cast<T*>(plane.data),
                               static_cast<unsigned>(plane.bytes() / sizeof(T)), mode);
            HIP_CHECK(hipGetLastError());
        };
        put(static_cast<Bytes*>(nullptr), core.key_pages, 0);
        put(static_cast<Bytes*>(nullptr), core.value_pages, 1);
        if (format == KvCacheFormat::TqK4V3) {
            put(static_cast<Word*>(nullptr), core.key_scale_pages, 4);
            put(static_cast<Word*>(nullptr), core.value_scale_pages, 5);
        } else {
            put(static_cast<Bytes*>(nullptr), core.key_scale_pages, 2);
            put(static_cast<Bytes*>(nullptr), core.value_scale_pages, 3);
        }
        hipLaunchKernelGGL(fill_index, dim3(256), dim3(256), 0, stream,
                           static_cast<hip_bfloat16*>(layer.block_keys().data),
                           static_cast<int>(shape.page_group_count), rows);
        HIP_CHECK(hipGetLastError());
        HIP_CHECK(hipStreamSynchronize(stream));
    }
};

// Decode each represented coordinate from the registered layouts/formats, not a production
// conversion helper. For TQ the FP64 attention is evaluated in the orthonormal rotated basis.
double e4m3(unsigned x) {
    const int exp = static_cast<int>((x >> 3U) & 15U), m = x & 7U;
    return std::ldexp(exp ? m + 8 : m, exp ? exp - 10 : -9);
}

double f16(unsigned x) {
    const int exp = static_cast<int>((x >> 10U) & 31U), m = x & 1023U;
    return std::ldexp(exp ? m + 1024 : m, exp ? exp - 25 : -24);
}

Head decode(const Cache& c, int physical_row, int id, int kv, bool value) {
    const int page      = c.mapping[physical_row * c.shape.logical_page_capacity + id / Page];
    const int token     = id % Page;
    const int head_page = kv * c.shape.page_group_count + page;
    const int k_row     = head_page * Page * 128 + token;
    const int v_row     = (page * 2 + kv) * Page + token;
    Head y;
    for (int f = 0; f < D; ++f) {
        if (c.shape.format == KvCacheFormat::Nvfp4) {
            const auto raw = value ? bits(v_row * 128 + f / 2, 1) : bits(k_row + Page * (f / 2), 0);
            const unsigned code          = raw >> (f % 2 * 4) & 15U;
            constexpr double magnitude[] = {0., .5, 1., 1.5, 2., 3., 4., 6.};
            const Word scale = value ? bits(v_row * 16 + f / 16, 3)
                                     : bits(Page * (head_page * 16 + f / 16) + token, 2);
            y[f]             = (code & 8U ? -1.0 : 1.0) * magnitude[code & 7U] * e4m3(scale);
        } else if (!value) {
            constexpr double magnitude[] = {.09375, .3125, .5, .75, 1., 1.25, 1.5, 2.};
            const unsigned code          = bits(k_row + Page * (f / 2), 0) >> (f % 2 * 4) & 15U;
            y[f]                         = (code & 8U ? -1.0 : 1.0) * magnitude[code & 7U] *
                                           f16(bits(Page * head_page + token, 4));
        } else {
            constexpr double magnitude[] = {.25, .75, 1.25, 2.};
            const int base = v_row * 96 + f / 32 * 12, j = f % 32;
            const auto m = (bits(base + j / 16 * 4 + j % 4, 1) >> (2 * (j % 16 / 4))) & 3U;
            const auto s = (bits(base + 8 + j % 4, 1) >> (j / 4)) & 1U;
            y[f]         = (s ? -1.0 : 1.0) * magnitude[m] * f16(bits(v_row, 5));
        }
    }
    return y;
}

double sign(int f) {
    // Codec diagonal from splitmix64(i), independent of the stored sign-mask table.
    std::uint64_t h = static_cast<unsigned>(f) + 0x9e3779b97f4a7c15ULL;
    h               = (h ^ (h >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    h               = (h ^ (h >> 27U)) * 0x94d049bb133111ebULL;
    return (h ^ (h >> 31U)) & 1U ? 1.0 : -1.0;
}

Head transform(const Head& x, bool inverse) {
    Head y{};
    for (int h = 0; h < D; ++h) {
        for (int f = 0; f < D; ++f) {
            const double Hhf = std::popcount(static_cast<unsigned>(h & f)) % 2 ? -1.0 : 1.0;
            y[h] += Hhf * sign(inverse ? h : f) * x[f];
        }
        y[h] /= 16.0;
    }
    return y;
}

std::vector<int> oracle_selection(int visible, int budget) {
    const int complete = visible / 4;
    std::array<std::vector<int>, 54> bins; // exact score classes for the fixture
    for (int b = 0; b < complete; ++b)
        bins[static_cast<int>(std::max(0.F, index_key(b)))].push_back(b);
    std::vector<int> blocks;
    for (int i = 53; i >= 0 && static_cast<int>(blocks.size()) < budget; --i) {
        const auto& bin  = bins[i];
        const int needed = budget - static_cast<int>(blocks.size());
        blocks.insert(blocks.end(), bin.begin(),
                      bin.begin() + std::min<std::size_t>(bin.size(), needed));
    }
    std::sort(blocks.begin(), blocks.end());
    std::vector<int> ids;
    for (int b : blocks)
        for (int f = 0; f < 4; ++f) ids.push_back(b * 4 + f);
    for (int i = complete * 4; i < visible; ++i) ids.push_back(i);
    return ids;
}

struct Panel {
    hipStream_t s;
    const Cache& c;
    int w, b, limit, capacity;
    QsaSelectBudget budget;
    WorkspaceArena arena;
    QsaAppendPanel panel;
    Tensor q, norm, index_q, index_norm, ids, counts, out;
    DeviceSpan work;
    std::vector<Query> raw;
    std::array<Word, D> weight{};
    std::vector<int> slots, positions;
    std::vector<QsaAppendLane> lanes;

    Panel(hipStream_t stream, const Cache& cache, int width, int rows, int context,
          QsaSelectBudget k)
        : s(stream), c(cache), w(width), b(rows), limit(context),
          capacity(qsa_selected_capacity(k)), budget(k),
          arena(std::size_t(w * b) * (2 * sizeof(Query) + 1024 + (capacity + 5) * sizeof(int)) +
                4096 +
                std::max(qsa_index_select_workspace_bytes(w, b, limit, k),
                         qsa_selected_attention_workspace_bytes(w, b, limit, k))),
          raw(w * b), slots(w * b, -1), positions(3 * w * b), lanes(b) {
        q          = arena.alloc(DType::BF16, {D, H, w, b});
        out        = arena.alloc(DType::BF16, {D, H, w, b});
        norm       = arena.alloc(DType::BF16, {D});
        index_q    = arena.alloc(DType::BF16, {128, 4, w, b});
        index_norm = arena.alloc(DType::BF16, {128});
        panel      = {
            arena.alloc(DType::I32, {w, b}), arena.alloc(DType::I32, {w, 3, b}),
            static_cast<QsaAppendLane*>(arena.alloc_bytes(b * sizeof(QsaAppendLane)).data),
            static_cast<QsaAppendResult*>(arena.alloc_bytes(b * sizeof(QsaAppendResult)).data)};
        ids    = arena.alloc(DType::I32, {capacity, w, b});
        counts = arena.alloc(DType::I32, {w, b});
        work = arena.alloc_bytes(std::max(qsa_index_select_workspace_bytes(w, b, limit, k),
                                          qsa_selected_attention_workspace_bytes(w, b, limit, k)));
        std::vector<Word> iq(w * b * 512);
        for (int i = 0; i < w * b * 4; ++i) iq[i * 128 + 110] = bf16(1.F);
        std::array<Word, 128> iw{};
        upload(index_q.data, iq.data(), index_q.bytes());
        upload(index_norm.data, iw.data(), index_norm.bytes());
        for (int f = 0; f < D; ++f) weight[f] = bf16((f % 17 - 3) / 32.F);
        upload(norm.data, weight.data(), norm.bytes());
        HIP_CHECK(hipStreamSynchronize(s));
    }

    void upload(void* d, const void* h, std::size_t bytes) const {
        HIP_CHECK(hipMemcpyAsync(d, h, bytes, hipMemcpyHostToDevice, s));
    }

    void row(int r, int table, int begin, int valid, int salt = 0) {
        lanes[r] = {table,
                    static_cast<unsigned>(begin),
                    static_cast<unsigned>(valid),
                    c.shape.logical_page_capacity,
                    static_cast<unsigned>(salt + 1),
                    static_cast<unsigned>(salt + 1)};
        for (int j = 0; j < w; ++j) {
            const int token = r * w + j;
            slots[token]    = j < valid ? begin + j : -1;
            for (int a = 0; a < 3; ++a)
                positions[(r * 3 + a) * w + j] = Native - 1 - (893 * a + 3 * j + 31 * r + salt);
            for (int f = 0; f < D * H; ++f) {
                const unsigned h = hash(static_cast<unsigned>(token * D * H + f + 509 * salt));
                raw[token][f] =
                    j < valid ? bf16((static_cast<int>(h % 512) - 256) / 128.F) : 0x7fc0;
            }
        }
    }

    void stage() const {
        upload(q.data, raw.data(), q.bytes());
        upload(panel.slots.data, slots.data(), panel.slots.bytes());
        upload(panel.positions.data, positions.data(), panel.positions.bytes());
        upload(panel.lanes, lanes.data(), b * sizeof(QsaAppendLane));
        qsa_prepare_append(panel, c.pool, s);
    }

    void select() const {
        qsa_index_select(index_q, index_norm, panel, c.layer, budget, limit, ids, counts, work, s);
    }

    void attend() const {
        qsa_selected_attention(q, norm, panel, c.layer, budget, limit, ids, counts, out, work, s);
    }

    void supply(int token, const std::vector<int>& chosen) const {
        const int n = static_cast<int>(chosen.size());
        upload(static_cast<int*>(counts.data) + token, &n, sizeof(n));
        if (n)
            upload(static_cast<int*>(ids.data) + std::size_t(token) * capacity, chosen.data(),
                   n * sizeof(int));
        HIP_CHECK(hipStreamSynchronize(s));
    }

    template <class T>
    T read(const T* src) const {
        T val;
        HIP_CHECK(hipMemcpyAsync(&val, src, sizeof(T), hipMemcpyDeviceToHost, s));
        HIP_CHECK(hipStreamSynchronize(s));
        return val;
    }

    std::vector<int> listed(int token) const {
        const int n = read(static_cast<const int*>(counts.data) + token);
        require(n >= 0 && n <= capacity, "invalid selector count");
        std::vector<int> list(n);
        if (n)
            HIP_CHECK(hipMemcpy(list.data(),
                                static_cast<int*>(ids.data) + std::size_t(token) * capacity,
                                n * sizeof(int), hipMemcpyDeviceToHost));
        return list;
    }

    void check_empty(int token) const {
        const auto y = read(static_cast<const Query*>(out.data) + token);
        require(std::all_of(y.begin(), y.end(), [](Word x) { return x == 0; }),
                "masked output is not +0");
    }

    void check_oracle(int token, const std::vector<int>& chosen) const {
        const int r = token / w, col = token % w;
        require(read(panel.results + r).status == 0, "valid attention row poisoned");
        const auto y         = read(static_cast<const Query*>(out.data) + token);
        const bool tq        = c.shape.format == KvCacheFormat::TqK4V3;
        double squared_error = 0, squared_ref = 0, max_error = 0, max_ref = 0;
        for (int kv = 0; kv < 2; ++kv) {
            std::vector<Head> keys, values;
            for (int id : chosen) {
                keys.push_back(decode(c, lanes[r].table_row, id, kv, false));
                values.push_back(decode(c, lanes[r].table_row, id, kv, true));
            }
            for (int h = kv * 8; h < kv * 8 + 8; ++h) {
                Head query;
                for (int f = 0; f < D; ++f) query[f] = from_bf16(raw[token][h * D + f]);
                const double inv =
                    1 / std::sqrt(
                            std::inner_product(query.begin(), query.end(), query.begin(), 0.) / D +
                            1e-6);
                for (int f = 0; f < D; ++f)
                    query[f] = rounded(query[f] * inv * (1. + from_bf16(weight[f])));
                for (int f = 0; f < 32; ++f) {
                    const float inv_freq = static_cast<float>(std::pow(1e7, -f / 32.));
                    const float angle =
                        static_cast<float>(positions[(3 * r + f % 3) * w + col]) * inv_freq;
                    const double cs = std::cos(static_cast<double>(angle)),
                                 sn = std::sin(static_cast<double>(angle));
                    const double a = query[f], b0 = query[f + 32];
                    query[f]      = rounded(a * cs - b0 * sn);
                    query[f + 32] = rounded(b0 * cs + a * sn);
                }
                if (tq) query = transform(query, false);
                std::vector<double> dots(chosen.size());
                for (std::size_t i = 0; i < dots.size(); ++i)
                    dots[i] =
                        std::inner_product(query.begin(), query.end(), keys[i].begin(), 0.) / 16.0;
                const double maximum = *std::max_element(dots.begin(), dots.end());
                Head y64{};
                double denominator = 0;
                for (std::size_t i = 0; i < dots.size(); ++i) {
                    const double p = std::exp(dots[i] - maximum);
                    denominator += p;
                    for (int f = 0; f < D; ++f) y64[f] += p * values[i][f];
                }
                if (tq) y64 = transform(y64, true);
                for (int f = 0; f < D; ++f) {
                    const double ref = y64[f] / denominator;
                    const double err = std::abs(ref - from_bf16(y[h * D + f]));
                    require(std::isfinite(err), "nonfinite attention output on finite fixture");
                    squared_error += err * err;
                    squared_ref += ref * ref;
                    max_error = std::max(max_error, err);
                    max_ref   = std::max(max_ref, std::abs(ref));
                }
            }
        }
        const double rms = std::sqrt(squared_error / std::max(squared_ref, 1e-20));
        if (rms > (tq ? 0.009 : 0.007) || max_error > (tq ? 0.015 : 0.012) * max_ref + 0.0003) {
            std::cerr << "token=" << token << " keys=" << chosen.size() << " scaled-rms=" << rms
                      << " max-error=" << max_error << " max-ref=" << max_ref << '\n';
            throw std::runtime_error("QSA attention diverged from represented-KV FP64 oracle");
        }
    }

    void check(int token) const {
        const auto actual = listed(token);
        require(actual == oracle_selection(slots[token] + 1, static_cast<int>(budget)),
                "selected blocks differ");
        check_oracle(token, actual);
    }
};

void host_plan() {
    for (const auto k : {Blocks512, Blocks1024, Blocks2048}) {
        // The normal budget also keeps the merged block lists of 4096 queries, sixteen a list.
        const std::size_t lists = k == Blocks512 ? 256U * (16U * 513U * 8U + 4U) : 0U;
        require(qsa_selected_attention_workspace_bytes(16384, 1, Native, k) == (128U << 20) + lists,
                "max panel cap");
        for (int b = 1; b <= 12; ++b)
            for (int w = 1; w <= 8; ++w)
                require(qsa_selected_attention_workspace_bytes(w, b, Native, k) <= (2U << 20),
                        "compact cap");
    }
    rejects([] { (void)qsa_selected_attention_workspace_bytes(16385, 1, Native, Blocks512); });
    rejects([] { (void)qsa_selected_attention_workspace_bytes(9, 2, Native, Blocks512); });
    rejects([] { (void)qsa_selected_attention_workspace_bytes(1, 1, Native + 1, Blocks512); });
    rejects([] {
        (void)qsa_selected_attention_workspace_bytes(1, 1, Native, static_cast<QsaSelectBudget>(1));
    });
    // At C1/context 4096, W7 can require more scratch than W8. A one-token
    // chunk makes the graph reservation observable instead of hiding it under prefill.
    namespace target      = ninfer::targets::qwen4;
    constexpr int context = 4096, max_width = 8;
    for (const int lanes : {1, 4}) {
        const auto layout = target::plan_forward(1, MoeActivationProfile::A16, context, Blocks512,
                                                 lanes, max_width);
        for (int rows = 1; rows <= lanes; ++rows)
            for (int width = 1; width <= max_width; ++width) {
                WorkspaceLayoutBuilder work;
                static_cast<void>(target::allocate_qsa(work, width * rows, Blocks512));
                static_cast<void>(work.alloc_bytes(std::max(
                    qsa_index_select_workspace_bytes(width, rows, context, Blocks512),
                    qsa_selected_attention_workspace_bytes(width, rows, context, Blocks512))));
                require(work.peak_bytes() <= layout.scratch.bytes,
                        "forward arena undersizes a captured QSA arm");
            }
    }
    std::cout << "QSA attention workspace plan passed\n";
}

void compact(hipStream_t s, KvCacheFormat codec) {
    Cache c(s, codec, 8192, 12);
    {
        Panel p(s, c, 2, 1, 64, Blocks512);
        p.row(0, 8, 0, 2);
        p.stage();
        p.select();
        p.attend();
        p.check(0);
        p.check(1);
    }
    // Every compact B/W grid (short causal prefixes); B12/W8 also exercises competing
    // lanes with different tails, all three budgets qualify separately at saturation.
    for (int b = 1; b <= 12; ++b)
        for (int w = 1; w <= 8; ++w) {
            Panel p(s, c, w, b, 128, Blocks512);
            for (int r = 0; r < b; ++r) p.row(r, 11 - r, 61 + r, std::max(0, w - r % (w + 1)));
            p.stage();
            p.select();
            p.attend();
            p.check(w - 1);
            if (b > 1) p.check_empty(w + w - 1);
            if (b == 12 && w == 8) p.check(11 * w + 1);
        }
    {
        Panel p(s, c, 8, 12, 8192, Blocks512);
        for (int r = 0; r < 12; ++r) p.row(r, 11 - r, 8184 - r, 8 - r % 3);
        p.stage();
        p.select();
        p.attend();
        for (const int token : {0, 7, 12, 48, 88, 93}) p.check(token);
        p.check_empty(15);
    }
    for (const auto k : {Blocks512, Blocks1024, Blocks2048}) {
        Panel p(s, c, 4, 1, 8192, k);
        p.row(0, 9, 8188, 4);
        p.stage();
        p.select();
        p.attend();
        // At 8189..8191 the query attends to itself in the incomplete tail. At 8192
        // the closing group is dropped for the smaller budgets because its score is zero.
        p.check(0);
        p.check(2);
        p.check(3);
        if (k != Blocks2048) require(p.listed(3).back() < 8188, "unselected self was forced in");
    }
}

void graph_and_errors(hipStream_t s, KvCacheFormat codec) {
    Cache c(s, codec, 2304, 3);
    Panel p(s, c, 3, 2, 2304, Blocks512);
    p.row(0, 2, 2208, 3);
    p.row(1, 1, 64, 2);
    p.stage();
    p.select();
    p.attend();
    p.check(0);
    p.check(2);
    p.check(4);
    p.check_empty(5);
    DecodeGraphDefinition graph;
    graph.capture(s, [&] {
        p.select();
        p.attend();
        qsa_complete_append(p.panel, s);
    });
    DecodeGraphExecutable exec;
    exec.instantiate(graph);
    p.row(0, 0, 62, 2, 7);
    p.row(1, 2, 2199, 3, 7);
    p.stage();
    exec.launch(s);
    p.check(0);
    p.check(1);
    p.check(3);
    p.check(5);
    p.check_empty(2);
    const auto before = p.read(static_cast<const Query*>(p.out.data) + 3);
    p.stage();
    exec.launch(s);
    require(before == p.read(static_cast<const Query*>(p.out.data) + 3),
            "graph replay not bitwise stable");

    // Direct oracle selection independent of the index Op. A set with the whole opening
    // 512 blocks and exactly the mandatory tail is valid, though not the selector's winners.
    p.stage();
    for (int i = 0; i < 6; ++i) {
        std::vector<int> chosen;
        const int prefix = p.slots[i] + 1;
        for (int id = 0; id < std::min(2048, prefix / 4 * 4); ++id) chosen.push_back(id);
        for (int id = prefix / 4 * 4; id < prefix; ++id) chosen.push_back(id);
        p.supply(i, chosen);
    }
    p.attend();
    p.check_oracle(5, p.listed(5));
    p.check_empty(2);
    // A nonzero wave detects this future block while other waves still validate, including
    // on replay. The neighboring row must still attend normally.
    constexpr int bad_rank = 160;
    const int future       = 2204;
    p.upload(static_cast<int*>(p.ids.data) + std::size_t(5) * p.capacity + bad_rank, &future,
             sizeof(future));
    DecodeGraphDefinition bad_graph;
    bad_graph.capture(s, [&] { p.attend(); });
    DecodeGraphExecutable bad_exec;
    bad_exec.instantiate(bad_graph);
    for (int replay = 0; replay < 2; ++replay) {
        p.stage();
        bad_exec.launch(s);
        require(p.read(p.panel.results + 1).status == r9700::kv::Fp8Int4KvAppendInvalidPosition,
                "illegal future block accepted");
        p.check_empty(3);
        p.check_empty(4);
        p.check_empty(5);
        p.check(0);
    }

    p.stage();
    p.select();
    const int bad_page = -1;
    auto* table        = static_cast<int*>(c.layer.block_tables().data);
    const int page     = 2 * static_cast<int>(c.shape.logical_page_capacity) + p.slots[5] / Page;
    p.upload(table + page, &bad_page, sizeof(bad_page));
    p.attend();
    require((p.read(p.panel.results + 1).status & r9700::kv::Fp8Int4KvAppendInvalidAddress) != 0,
            "unmapped selected page accepted");
    p.check_empty(3);
    p.check_empty(5);
    p.check(0);
    p.upload(table + page, &c.mapping[page], sizeof(int));

    p.raw[4][35] = 0x7fc0;
    p.stage();
    exec.launch(s);
    require((p.read(p.panel.results + 1).status & r9700::kv::Fp8Int4KvAppendNonfiniteInput) != 0,
            "nonfinite Q accepted");
    p.check_empty(3);
    p.check_empty(5);
    p.check(0);
    rejects([&] {
        qsa_selected_attention(p.q, p.norm, p.panel, c.layer, p.budget, p.limit, p.ids, p.counts,
                               p.q, p.work, s);
    });
}

void nvfp4_probability_range(hipStream_t s) {
    constexpr int n = 2048;
    Cache c(s, KvCacheFormat::Nvfp4, n, 1);
    const auto& core = c.layer.core();
    std::vector<Bytes> k(core.key_pages.bytes()), ks(core.key_scale_pages.bytes());
    std::vector<Bytes> v(core.value_pages.bytes()), vs(core.value_scale_pages.bytes());
    for (int kv = 0; kv < 2; ++kv) {
        const int first_page = c.mapping[0];
        const int first_key  = kv * static_cast<int>(c.shape.page_group_count) + first_page;
        k[first_key * Page * (D / 2)]   = 7;
        ks[first_key * Page * (D / 16)] = 0x64; // E2M1 6 * E4M3 48 = 288 at feature 0
        for (int id = 1; id < n; ++id) {
            const int value_row      = (c.mapping[id / Page] * 2 + kv) * Page + id % Page;
            v[value_row * (D / 2)]   = 7;
            vs[value_row * (D / 16)] = 0x58; // E2M1 6 * E4M3 16 = 96 at feature 0
        }
    }
    const auto upload = [&](Tensor plane, const std::vector<Bytes>& bytes) {
        HIP_CHECK(hipMemcpyAsync(plane.data, bytes.data(), bytes.size(), hipMemcpyHostToDevice, s));
    };
    upload(core.key_pages, k);
    upload(core.key_scale_pages, ks);
    upload(core.value_pages, v);
    upload(core.value_scale_pages, vs);

    // With represented Q=1 after norm and identity RoPE, the logits are 18 and 0.
    // The maximum's V is zero; every lower logit contributes exp(-18) * 96 at feature 0.
    const double mass     = (n - 1) * std::exp(-18.0);
    const double expected = 96.0 * mass / (1.0 + mass);
    for (const int w : {1, 64}) { // W1 splits the selected ranks; W64 uses one split.
        Panel p(s, c, w, 1, n, Blocks512);
        p.row(0, 0, n - 1, 1);
        p.raw[0].fill(bf16(1.F));
        std::fill(p.positions.begin(), p.positions.end(), 0);
        p.weight.fill(0);
        p.upload(p.norm.data, p.weight.data(), p.norm.bytes());
        p.stage();
        p.select();
        p.attend();
        require(p.read(p.panel.results).status == 0, "probability-range fixture rejected");
        require(p.read(static_cast<const int*>(p.counts.data)) == n,
                "probability-range keys missing");
        const auto y = p.read(static_cast<const Query*>(p.out.data));
        for (int h = 0; h < H; ++h) {
            require(std::abs(from_bf16(y[h * D]) - expected) <= expected * 0.005,
                    "NVFP4 lost low-probability value contributions");
            for (int f = 1; f < D; ++f)
                require(y[h * D + f] == 0, "unexpected nonzero probability-range feature");
        }
        if (w > 1) p.check_empty(1);
        std::cout << "NVFP4 probability range (" << (w == 1 ? "split" : "unsplit")
                  << "): " << from_bf16(y[0]) << " vs FP64 " << expected << '\n';
    }
}

void prefill(hipStream_t s, KvCacheFormat codec) {
    Cache c(s, codec, 16384, 1);
    for (const auto k : {Blocks512, Blocks1024, Blocks2048}) {
        Panel p(s, c, 16384, 1, 16384, k);
        p.row(0, 0, 0, 16383);
        p.stage();
        p.select();
        p.attend();
        for (const int token : {0, 63, 2048, 4095, 16382}) p.check(token);
        p.check_empty(16383);
    }
}

// Neighbouring queries of a prefill panel share unpacked blocks. Give every query its own
// selection, with different sizes, overlaps and incomplete tails, plus an unpublished suffix.
void shared_blocks(hipStream_t s, KvCacheFormat codec) {
    Cache c(s, codec, 8192, 1);
    for (const int first : {3, 5000}) {
        Panel p(s, c, 1024, 1, 8192, Blocks512); // the narrowest shared panel, partly active
        p.row(0, 0, first, 70);
        p.stage();
        for (int j = 0; j < 70; ++j) {
            const int prefix = first + j + 1, complete = prefix / 4;
            const int budget = std::min(512, complete);
            std::vector<int> blocks(complete);
            std::iota(blocks.begin(), blocks.end(), 0);
            // Every third query draws from its own permutation, the others from a common one.
            const unsigned salt = j % 3 == 0 ? 7919U * (j + 1U) : 1U;
            std::ranges::sort(blocks, {},
                              [&](int b) { return hash(static_cast<unsigned>(b) + salt); });
            blocks.resize(budget);
            std::ranges::sort(blocks);
            std::vector<int> chosen;
            for (int b : blocks)
                for (int f = 0; f < 4; ++f) chosen.push_back(4 * b + f);
            for (int id = complete * 4; id < prefix; ++id) chosen.push_back(id);
            p.supply(j, chosen);
        }
        p.attend();
        for (int j = 0; j < 70; ++j) p.check_oracle(j, p.listed(j));
        for (int j : {70, 75, 1023}) p.check_empty(j);
    }
}

float elapsed(hipStream_t s, int times, const auto& op) {
    hipEvent_t begin, end;
    HIP_CHECK(hipEventCreate(&begin));
    HIP_CHECK(hipEventCreate(&end));
    for (int i = 0; i < 3; ++i) op();
    std::array<float, 5> duration{};
    for (auto& value : duration) {
        HIP_CHECK(hipEventRecord(begin, s));
        for (int i = 0; i < times; ++i) op();
        HIP_CHECK(hipEventRecord(end, s));
        HIP_CHECK(hipEventSynchronize(end));
        HIP_CHECK(hipEventElapsedTime(&value, begin, end));
        value *= 1000.F / times;
    }
    HIP_CHECK(hipEventDestroy(begin));
    HIP_CHECK(hipEventDestroy(end));
    std::sort(duration.begin(), duration.end());
    return duration[2];
}

void native_and_timing(hipStream_t s, KvCacheFormat codec, bool timing) {
    Cache c(s, codec, Native, 1);
    for (const int n : {8192, 65536, 262144, Native}) {
        if (!timing && n != Native) continue;
        Panel p(s, c, 1, 1, n, Blocks512);
        p.row(0, 0, n - 1, 1);
        p.stage();
        p.select();
        p.attend();
        p.check(0);
        if (timing) {
            const float attention = elapsed(s, 50, [&] { p.attend(); });
            const float select    = elapsed(s, 10, [&] { p.select(); });
            std::cout << "decode context=" << n << " selected=2048 attention_us=" << attention
                      << " select_us=" << select << '\n';
        }
    }
    if (!timing) return;
    for (const auto k : {Blocks512, Blocks2048}) {
        Panel p(s, c, 1, 1, 8192, k);
        p.row(0, 0, 8191, 1);
        p.stage();
        p.select();
        p.attend();
        p.check(0);
        std::cout << "8K decode " << (k == Blocks2048 ? "full" : "selected")
                  << " attention_us=" << elapsed(s, 50, [&] { p.attend(); }) << '\n';
    }
    for (const auto k : {Blocks512, Blocks2048}) {
        Panel p(s, c, 4096, 1, 8192, k);
        p.row(0, 0, 4096, 4096);
        p.stage();
        p.select();
        p.attend();
        p.check(0);
        p.check(4095);
        std::cout << "prefill W4096 context=4097..8192 " << (k == Blocks2048 ? "full" : "selected")
                  << " attention_us=" << elapsed(s, 1, [&] { p.attend(); }) << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view arg = argc == 2 ? argv[1] : "";
        if (argc > 2 || (!arg.empty() && arg != "--host-only" && arg != "--nvfp4" &&
                         arg != "--tq" && arg != "--timing")) {
            throw std::invalid_argument("usage: ninfer_r9700_qwen4_qsa_attention_qual "
                                        "[--host-only|--nvfp4|--tq|--timing]");
        }
        host_plan();
        if (arg == "--host-only") return 0;
        auto& device = r9700_qualification::device_guard();
        device.select();
        hipStream_t s;
        HIP_CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
        for (auto codec : {KvCacheFormat::Nvfp4, KvCacheFormat::TqK4V3}) {
            const bool tq = codec == KvCacheFormat::TqK4V3;
            if ((arg == "--nvfp4" && tq) || (arg == "--tq" && !tq)) continue;
            std::cout << "codec=" << (tq ? "TQ-K4-V3" : "NVFP4") << std::endl;
            if (arg != "--timing") {
                if (!tq) nvfp4_probability_range(s);
                compact(s, codec);
                graph_and_errors(s, codec);
                prefill(s, codec);
                shared_blocks(s, codec);
                std::cout
                    << "compact B1..12 W1..8, graph and W16384 prefill at all budgets passed\n";
            }
            native_and_timing(s, codec, arg == "--timing");
            std::cout << "represented-KV FP64 oracle and 1M context passed\n";
        }
        HIP_CHECK(hipStreamDestroy(s));
        device.check("after-QSA-attention");
    } catch (const std::exception& e) {
        std::cerr << "QSA attention qualification: " << e.what() << '\n';
        return 1;
    }
}
