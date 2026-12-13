#include "ple_fixture.h"

#include "core/host_memory.h"
#include "targets/qwen4/impl/runtime/ple_feeder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <ranges>
#include <set>
#include <thread>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace ninfer;
using namespace ninfer::targets::qwen4;
using qwen4_ple_test::check;
using Clock = std::chrono::steady_clock;

// Gate every in-flight read, and inject a persistent fault on one selected page.
namespace {
std::mutex read_mutex;
std::condition_variable read_changed;
std::set<off_t> blocked_pages;
bool gate_reads = false;
std::atomic<off_t> bad_offset{-1};
std::atomic<int> failed_reads{0}, fail_reads_left{0};
} // namespace

extern "C" ssize_t __real_pread(int, void*, std::size_t, off_t);

extern "C" ssize_t __wrap_pread(int fd, void* bytes, std::size_t size, off_t offset) {
    if (offset >= kRowStorePageBytes) {
        {
            std::unique_lock lock(read_mutex);
            if (gate_reads) {
                blocked_pages.insert(offset);
                read_changed.notify_all();
                read_changed.wait(lock, [] { return !gate_reads; });
            }
        }
        if (offset == bad_offset.load()) {
            const int left = fail_reads_left.load();
            if (left < 0 || (left > 0 && fail_reads_left.fetch_sub(1) > 0)) {
                ++failed_reads;
                errno = EIO;
                return -1;
            }
        }
    }
    return __real_pread(fd, bytes, size, offset);
}

namespace {

void rejects(auto&& work, const char* why) {
    try {
        work();
    } catch (const std::exception&) { return; }
    throw std::runtime_error(why);
}

struct FixtureFile {
    std::filesystem::path path;

    FixtureFile() {
        char name[]  = "ple-rows-XXXXXX";
        const int fd = ::mkstemp(name);
        check(fd >= 0, "mkstemp");
        ::close(fd);
        path = name;
    }

    ~FixtureFile() { std::filesystem::remove(path); }
};

void host_contract() {
    const auto cgroup = cgroup_memory_headroom("100", "95", "anon 80\ninactive_file 15\n", "/test");
    check(cgroup == 20 && !cgroup_memory_headroom("max\n", "", "", "/test"), "cgroup budget");
    require_host_memory({100, cgroup}, 15, 5, "test");
    rejects([&] { require_host_memory({100, cgroup}, 16, 5, "test"); }, "cgroup rejection");
    rejects([&] { require_host_memory({18, cgroup}, 15, 5, "test"); }, "MemAvailable rejection");

    const FixtureFile file;
    constexpr PagedRowLayout layout{94, 130, 31, 4096};
    std::vector<std::uint8_t> data(5 * 4096, 0xee);
    const auto offset = [](auto row) { return 4096 + row / 31 * 4096 + (row % 31) * 130; };
    for (int id = 0; id < 94; ++id) {
        for (int j = 0; j < 130; ++j) {
            data[offset(id) + j] = static_cast<std::uint8_t>(17 * id + j);
        }
    }
    std::ofstream(file.path, std::ios::binary)
        .write(reinterpret_cast<const char*>(data.data()),
               static_cast<std::streamsize>(data.size()));
    // This row count overflows the record product even after rounding down to whole sets.
    rejects(
        [&] {
            PagedRowStore oversized(
                PagedRowFile(file.path),
                {.layout     = layout,
                 .cache_rows = std::numeric_limits<std::size_t>::max() / 130 + 16});
        },
        "cache record product overflow accepted");
    PagedRowStore store(PagedRowFile(file.path),
                        {.layout = layout, .cache_rows = 16, .io_threads = 2});
    const std::array<std::int64_t, 6> ids{31, 30, 31, 32, 0, 92};
    std::array<std::uint8_t, 130 * ids.size()> out{};
    const auto compare = [&] {
        for (std::size_t i = 0; i < ids.size(); ++i) {
            check(std::equal(out.data() + i * 130, out.data() + (i + 1) * 130,
                             data.data() + offset(ids[i])),
                  "page stride/duplicates/row order");
        }
    };
    // A transient page failure is retried before copying records into the gather result.
    bad_offset      = 2 * kRowStorePageBytes;
    fail_reads_left = 1;
    failed_reads    = 0;
    store.gather(ids, out, RowReplay::Deferred);
    check(failed_reads == 1 && store.pages_read() == 3, "transient EIO or page dedup failed");
    compare();
    store.gather(ids, out, RowReplay::Immediate);
    check(store.pages_read() == 3 && store.cached_row_accesses() == ids.size(), "row cache replay");
    compare();
    // Row 93 was not gathered; its page must still fail after exactly three attempts.
    bad_offset      = 4 * kRowStorePageBytes;
    fail_reads_left = -1;
    failed_reads    = 0;
    std::array<std::uint8_t, 130> failed{};
    rejects([&] { store.gather(std::array<std::int64_t, 1>{93}, failed, RowReplay::Immediate); },
            "persistent page EIO did not fail");
    check(failed_reads == 3 && std::ranges::all_of(failed, [](auto byte) { return byte == 0; }),
          "persistent EIO did not stop at the read boundary");
    bad_offset = -1;
    std::atomic<int> samples{0};
    store.sample_pages(2, {}, [&](std::size_t, const RowPages& page) {
        check(page.first_row() == 0 || page.first_row() == 62, "wrong stride sample");
        check(page.record(0)[0] == data[offset(page.first_row())], "sample bytes");
        ++samples;
    });
    check(samples == 2, "wrong sample count");
    const std::array<std::int64_t, 1> quota{2};
    const ResidentScan scan{quota, [](const RowPages& page, std::span<std::uint8_t> classes) {
                                for (std::size_t i = 0; i < classes.size(); ++i) {
                                    classes[i] =
                                        (page.first_row() + static_cast<std::int64_t>(i)) % 31 == 0
                                            ? 0
                                            : kRowNotAdmitted;
                                }
                            }};
    std::stop_source stopped;
    stopped.request_stop();
    check(!store.load_resident(scan, stopped.get_token()) && !store.resident_tier_loaded(),
          "stopped scan publishes");
    check(store.load_resident(scan)->front() == 2 && store.resident(0) && store.resident(31) &&
              !store.resident(62),
          "resident quota/order");
    store.gather(ids, out, RowReplay::Immediate);
    check(store.resident_row_accesses() == 3, "resident gets duplicate accesses");
    compare();
    // A verify panel mixes reused anchors/padding with resident, cached and cold records.
    const std::array<std::int64_t, 8> packed{-1, 62, 31, -1, 63, 32, 62, -1};
    std::array<std::uint8_t, 130 * packed.size()> panel;
    panel.fill(0xfa);
    const auto pages_before = store.pages_read();
    store.gather_sparse(packed, panel, RowReplay::Deferred);
    check(store.pages_read() == pages_before + 1, "sparse gather did not dedup the cold page");
    for (std::size_t i = 0; i < packed.size(); ++i) {
        const auto record = std::span(panel).subspan(i * 130, 130);
        if (packed[i] == -1) {
            check(std::ranges::all_of(record, [](auto b) { return b == 0xfa; }),
                  "sparse gather overwrote a staged record");
        } else {
            check(std::equal(record.begin(), record.end(), data.data() + offset(packed[i])),
                  "sparse gather put a record at the wrong offset");
        }
    }
    store.settle();
    // Fill one eight-way set, then interleave touches and inserts. In particular, touching
    // row 2 before inserting 32 keeps it alive; replaying the misses first would evict it.
    PagedRowStore lru(PagedRowFile(file.path), {.layout = layout, .cache_rows = 8});
    constexpr std::array<std::int64_t, 8> initial{0, 1, 2, 3, 4, 5, 6, 7};
    lru.gather(initial, panel, RowReplay::Immediate);
    constexpr std::array<std::int64_t, 8> replay{-1, 0, 31, 2, -1, 32, 0, 33};
    lru.gather_sparse(replay, panel, RowReplay::Deferred);
    panel.fill(0xfa); // Deferred recency must own the bytes it will insert.
    lru.settle();
    constexpr std::array<std::int64_t, 8> survivors{0, 2, 5, 6, 7, 31, 32, 33};
    const auto reads = lru.pages_read();
    lru.gather(survivors, panel, RowReplay::Immediate);
    check(lru.pages_read() == reads, "sparse replay did not retain the logical-order survivors");
    for (std::size_t i = 0; i < survivors.size(); ++i) {
        check(std::equal(panel.data() + i * 130, panel.data() + (i + 1) * 130,
                         data.data() + offset(survivors[i])),
              "sparse replay cached wrong bytes");
    }
    std::filesystem::resize_file(file.path, data.size() - 4096 + 1);
    rejects(
        [&] {
            store.gather(std::array<std::int64_t, 1>{93}, std::span(out).first(130),
                         RowReplay::Immediate);
        },
        "short read accepted");
    store.gather(ids, out, RowReplay::Immediate);
    compare();
}

// Reference finds the trailing segment in a token ledger and computes negative remainder via
// unsigned magnitude, independent of the production two-token state and signed division.
std::array<std::int64_t, 16> reference(std::span<const std::int32_t> prefix, std::int32_t token,
                                       const NgramHashConstants& c) {
    auto tail = prefix | std::views::reverse;
    auto it   = tail.begin();
    std::array<std::uint64_t, 3> input{static_cast<std::uint64_t>(token), 248044, 248044};
    for (std::size_t p = 1; p < 3 && it != tail.end() && *it != 248044; ++p, ++it) {
        input[p] = *it;
    }
    std::array<std::int64_t, 16> ids{};
    for (std::size_t h = 0; h < ids.size(); ++h) {
        std::uint64_t bits = 0;
        for (std::size_t p = 0; p < (h < 8 ? 2U : 3U); ++p) { bits ^= input[p] * c.multipliers[p]; }
        const auto n   = static_cast<std::uint64_t>(c.head_sizes[h]);
        const auto rem = bits >> 63 ? (n - (std::uint64_t{0} - bits) % n) % n : bits % n;
        ids[h]         = c.head_offsets[h] + static_cast<std::int64_t>(rem);
    }
    return ids;
}

NgramHashConstants make_sparse_table(const std::filesystem::path& path) {
    NgramHashConstants c;
    c.multipliers = {0x70000000000000c5, 0x4000000000000067, 0x2000000000000031};
    auto offset   = std::int64_t{0};
    for (std::size_t h = 0; h < c.head_sizes.size(); ++h) {
        c.head_offsets[h] = offset;
        c.head_sizes[h]   = (Geometry::ngram_addressed_rows + static_cast<std::int64_t>(h)) / 16;
        offset += c.head_sizes[h];
    }
    const std::array<std::int32_t, 2> prefix{11, 3};
    constexpr std::int32_t token = 5;
    const auto bigram            = token * c.multipliers[0] ^ (prefix[1] * c.multipliers[1]);
    const auto trigram           = bigram ^ (prefix[0] * c.multipliers[2]);
    check(c.multipliers[0] > UINT64_MAX / token && c.multipliers[2] > UINT64_MAX / prefix[0] &&
              bigram >> 63 && trigram >> 63,
          "fixture must wrap and mix to negative hashes");
    NgramHistory h{prefix};
    const auto exact = reference(prefix, token, c);
    check(exact[0] != static_cast<std::int64_t>(bigram % c.head_sizes[0]) &&
              ngram_row_ids(token, h, c) == exact,
          "signed wrapping hash fixture");

    const auto json = nlohmann::json{
        {"format", "int8_row"},
        {"source_dtype", "BF16"},
        {"dim", 128},
        {"row_bytes", 130},
        {"rows_per_page", 31},
        {"page_bytes", 4096},
        {"body_offset", 4096},
        {"rows", Geometry::ngram_table_rows},
        {"layer_multipliers", c.multipliers},
        {"ngram_heads_vocab_sizes", c.head_sizes},
        {"ngram_heads_offsets",
         c.head_offsets}}.dump();
    std::array<char, 4096> header{};
    check(json.size() < header.size(), "sparse table header length");
    std::ranges::copy(json, header.begin());
    std::ofstream file(path, std::ios::binary);
    file.write(header.data(), header.size());
    const auto write_chain = [&](std::vector<std::int32_t> context,
                                 std::initializer_list<std::int32_t> chain) {
        for (auto t : chain) {
            for (auto id : reference(context, t, c)) {
                std::array<std::uint8_t, 130> record{};
                for (std::size_t j = 0; j < record.size(); ++j) {
                    record[j] = static_cast<std::uint8_t>((id * 43 + j * 17) % 251);
                }
                file.seekp(4096 + id / 31 * 4096 + id % 31 * 130);
                file.write(reinterpret_cast<const char*>(record.data()), record.size());
            }
            context.push_back(t);
        }
    };
    write_chain({}, {1093, 248044, 5934, 77, 33, 37, 41});
    write_chain({1093, 248044, 5934, 77}, {11111});
    write_chain({}, {19, 248044});
    write_chain({19}, {19});
    file.close();
    check(bool(file), "write sparse table");
    std::filesystem::resize_file(path, (1 + (Geometry::ngram_table_rows + 30) / 31) * 4096);
    return c;
}

void table_contract(const std::filesystem::path& path, const NgramHashConstants& constants,
                    bool synthetic) {
    auto mismatch = constants;
    mismatch.multipliers[1] ^= 1;
    // Exercise the wide DFlash page pool on the real backing filesystem.
    const NgramTable::Options options{.path       = path,
                                      .cache_rows = 32,
                                      .io_threads =
                                          synthetic ? 2 : NgramTable::decode_io_workers(4, true)};
    rejects([&] { NgramTable wrong(options, mismatch); }, "wrong artifact constants accepted");
    NgramTable table(options, constants);
    std::ifstream bytes(path, std::ios::binary);
    const auto expected = [&](std::span<const std::int32_t> prefix, std::int32_t token) {
        std::array<std::uint8_t, kNgramTokenBytes> records{};
        const auto ids = reference(prefix, token, constants);
        for (std::size_t h = 0; h < ids.size(); ++h) {
            bytes.seekg(4096 + ids[h] / 31 * 4096 + (ids[h] % 31) * 130);
            bytes.read(reinterpret_cast<char*>(records.data() + h * 130), 130);
            check(bool(bytes), "real oracle record read");
        }
        return records;
    };
    std::mt19937 rng(7815);
    NgramHistory history;
    std::vector<std::int32_t> prefix;
    for (int j = 0; j < 2048; ++j) {
        const auto t = j % 17 < 2 ? 248044 : static_cast<std::int32_t>(rng() % kTokenDomain);
        check(ngram_row_ids(t, history, constants) == reference(prefix, t, constants), "hash/EOS");
        prefix.push_back(t);
    }
    constexpr std::uint64_t capacity = 256ULL << 20;
    const auto peak                  = table.resident_peak_bytes(capacity);
    check(peak >= capacity + (128ULL << 20) + (4ULL << 20) + 8 * 4096 * 31,
          "admission omits scan buffers, histograms or row classes");
    const auto reserve = kHostMemoryHeadroomBytes;
    require_host_memory({peak + reserve, peak + reserve}, peak, reserve, "scan peak");
    rejects(
        [&] {
            require_host_memory({peak + reserve, peak + reserve - 1}, peak, reserve, "scan peak");
        },
        "scan peak not charged against cgroup");

    using Resolution = PleRowFeeder::ProposalResolution;
    PleRowFeeder feeder(table, kMaxPrefillChunk, 2, 3);
    const std::array<std::int32_t, 4> tokens{1093, 248044, 5934, 77};
    // One cold maximum-size part. Block every first-wave read, not just one: cancellation
    // must leave the other hundreds of thousands of pages unclaimed.
    std::vector<std::int32_t> cancelled(kMaxPrefillChunk);
    for (auto& t : cancelled) { t = static_cast<std::int32_t>(rng() % kTokenDomain); }
    const auto reads    = table.store().pages_read();
    const auto accesses = table.store().row_accesses();
    const auto depth    = static_cast<std::size_t>(1 + options.io_threads);
    {
        std::lock_guard lock(read_mutex);
        blocked_pages.clear();
        gate_reads = true;
    }
    feeder.begin(0, cancelled, kMaxPrefillChunk);
    {
        std::unique_lock lock(read_mutex);
        read_changed.wait_for(lock, std::chrono::seconds(2),
                              [&] { return blocked_pages.size() >= depth; });
    }
    const bool pending = feeder.pending_matches(0, cancelled);
    std::jthread release([] {
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        {
            std::lock_guard lock(read_mutex);
            gate_reads = false;
        }
        read_changed.notify_all();
    });
    feeder.cancel();
    release.join();
    check(pending && feeder.pending_lane() == -1, "cancel did not join pending reads");
    check(blocked_pages.size() == depth && (synthetic || blocked_pages.size() > 8),
          "cold pages did not fill the configured bounded I/O pool");
    const auto cancelled_reads = table.store().pages_read() - reads;
    check(cancelled_reads == depth && table.store().row_accesses() == accesses,
          "cancel claimed more pages or replayed the abandoned part");

    // All inputs uploaded but none forwarded: cancel must leave the old hash usable.
    feeder.begin(0, tokens, 4);
    feeder.consume_part(0);
    rejects([&] { feeder.commit_prefill(); }, "staging consumption alone published prefill");
    feeder.cancel();
    feeder.begin(0, tokens, 2);
    check(std::ranges::equal(feeder.part_rows(0).first(kNgramTokenBytes), expected({}, tokens[0])),
          "cancel advanced hash history");
    feeder.consume_part(0);
    check(feeder.begin_part_forward(0) == 0, "wrong prefill conv slot");
    rejects([&] { feeder.commit_prefill(); }, "partial forward committed as whole chunk");
    check(std::ranges::equal(feeder.part_rows(1).first(kNgramTokenBytes),
                             expected(std::span(tokens).first(2), tokens[2])),
          "prefill part EOS history");
    feeder.consume_part(1);
    check(feeder.begin_part_forward(1) == 0, "chunk changed prefill conv slot");
    feeder.commit_prefill();

    const std::array<std::int32_t, 2> lanes{0, 1};
    std::array<std::int32_t, 6> proposals{33, 37, 41, 19, 248044, 51}; // legal padding token
    const std::array<std::int32_t, 2> valid{3, 2}, anchors{33, 19};
    std::array<std::uint8_t, kNgramTokenBytes * proposals.size()> rows;
    rows.fill(0xff);
    feeder.prefetch_anchors(lanes, anchors);
    const auto batch = feeder.gather_proposals(lanes, proposals, 3, rows, valid);
    const auto row   = [&](int i) {
        return std::span(rows).subspan(i * kNgramTokenBytes, kNgramTokenBytes);
    };
    check(std::ranges::equal(row(0), expected(tokens, 33)) &&
              std::ranges::equal(row(1), expected(std::array{5934, 77, 33}, 37)) &&
              std::ranges::equal(row(2), expected(std::array{77, 33, 37}, 41)) &&
              std::ranges::equal(row(3), expected({}, 19)) &&
              std::ranges::equal(row(4), expected(std::array<std::int32_t, 1>{19}, 248044)) &&
              std::ranges::all_of(row(5), [](auto b) { return b == 0; }),
          "proposal records/padding");
    rejects([&] { feeder.resolve_proposals(batch, std::array{Resolution{1}, Resolution{3}}); },
            "accepted a legal token in padding");
    check(feeder.committed_conv_slot(0) == 0 && feeder.committed_conv_slot(1) == 4,
          "invalid resolution changed a live slot");
    proposals[3] = 77; // The caller's later writes cannot change what was gathered.
    feeder.resolve_proposals(batch, std::array{Resolution{0}, Resolution{1}});
    const auto follow =
        feeder.gather_proposals(lanes, anchors, 1, std::span(rows).first(2 * kNgramTokenBytes));
    check(follow.initial_slots()[0] == 0 && follow.initial_slots()[1] == 5 &&
              std::ranges::equal(row(0), expected(tokens, 33)) &&
              std::ranges::equal(row(1), expected(std::array<std::int32_t, 1>{19}, 19)),
          "zero/partial resolve did not publish matching slots and hashes");
    rejects([&] { feeder.resolve_proposals(batch, std::array{Resolution{1}, Resolution{1}}); },
            "stale ticket accepted after a new gather");
    feeder.resolve_proposals(follow, std::array{Resolution{0, true}, Resolution{1}});
    rejects([&] { static_cast<void>(feeder.committed_conv_slot(0)); },
            "failed proposal lane still usable");
    check(feeder.committed_conv_slot(1) == 6, "failed row prevented independent commit");
    feeder.restore_history(0, tokens);

    if (synthetic) {
        const auto page_offset = [](auto id) { return (1 + id / 31) * 4096; };
        // Pick a page unique to the failing lane, never touched by the previous transaction.
        const std::array<std::int32_t, 2> retry{11111, 22222};
        const std::array<std::int32_t, 2> h1{19, 19};
        const auto healthy = reference(tokens, retry[0], constants);
        const auto faulty  = reference(h1, retry[1], constants);
        const auto offset  = page_offset(faulty[0]);
        check(std::ranges::none_of(healthy, [&](auto id) { return page_offset(id) == offset; }),
              "fault fixture shares a healthy page");
        bad_offset.store(offset);
        feeder.prefetch_anchors(lanes, retry);
        feeder.settle();
        const auto prefetched = table.store().pages_read();
        // Demand really faults on the bad lane; the healthy entry, although part of the same
        // failed prefetch, must fall through to a successful demand read.
        fail_reads_left = -1;
        rejects(
            [&] {
                static_cast<void>(feeder.gather_proposals(std::span(lanes).last(1),
                                                          std::span(retry).last(1), 1, row(1)));
            },
            "bad page did not fail the demand read");
        check(table.store().pages_read() > prefetched, "demand rethrew an anchor prefetch failure");
        feeder.reset(1);
        const auto good = feeder.gather_proposals(std::span(lanes).first(1),
                                                  std::span(retry).first(1), 1, row(0));
        check(std::ranges::equal(row(0), expected(tokens, retry[0])),
              "failed prefetch poisoned healthy lane");
        feeder.resolve_proposals(good, std::array{Resolution{0}});

        const std::array<std::int32_t, 2> later{9876, 12345};
        const auto first         = reference({}, later[0], constants);
        const auto second        = reference(std::span(later).first(1), later[1], constants);
        const auto second_offset = page_offset(second[0]);
        check(
            std::ranges::none_of(first, [&](auto id) { return page_offset(id) == second_offset; }),
            "prefill fault fixture shares a first-part page");
        bad_offset.store(second_offset);
        feeder.begin(1, later, 1);
        feeder.consume_part(0);
        static_cast<void>(feeder.begin_part_forward(0));
        rejects([&] { static_cast<void>(feeder.part_rows(1)); },
                "expected later prefill part I/O failure");
        rejects([&] { feeder.begin(1, later, 1); }, "partially mutated prefill lane still usable");
        check(feeder.committed_conv_slot(0) == 0, "prefill failure poisoned another lane");
        bad_offset.store(-1);
    }
    std::cout << (synthetic ? "synthetic" : "real artifact/table")
              << " hash, EOS, records, prefill and accepted-prefix checks passed; cancelled "
              << kMaxPrefillChunk << "-token part after " << cancelled_reads << " page reads\n";
}

// ZFS buffered reads normally use ARC. Fault in the trace's pages through a live mapping
// so the buffered pread trial actually measures Linux page-cache hits, not ARC misses.
struct WarmPageCache {
    WarmPageCache(const char* path, std::span<const std::int64_t> rows)
        : size(std::filesystem::file_size(path)) {
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        check(fd >= 0, "open for page-cache warmup");
        auto* mapping = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        ::close(fd);
        check(mapping != MAP_FAILED, "mmap for page-cache warmup");
        pages = {static_cast<const std::uint8_t*>(mapping), Unmap{size}};
        check(::madvise(mapping, size, MADV_RANDOM) == 0, "MADV_RANDOM");
        const volatile std::uint8_t* data = pages.get();
        for (auto row : rows) { static_cast<void>(data[(1 + row / 31) * 4096]); }
        std::vector<unsigned char> status(size / 4096);
        check(::mincore(mapping, size, status.data()) == 0, "mincore failed");
        for (auto row : rows) {
            check(status[1 + row / 31] & 1, "trace not resident in page cache");
        }
    }

    struct Unmap {
        std::size_t size;

        void operator()(const std::uint8_t* p) const {
            ::munmap(const_cast<std::uint8_t*>(p), size);
        }
    };

    std::size_t size;
    std::unique_ptr<const std::uint8_t, Unmap> pages{nullptr, Unmap{0}};
};

void benchmark(const char* path, const NgramHashConstants& constants, bool resident) {
    constexpr int steps = 512;
    for (const int lanes : {1, 4, 12}) {
        // Don't reuse the deliberately warmed trace for the resident-tier trial.
        const auto seed = resident ? 6019 : 1234;
        std::mt19937 rng(seed);
        std::vector<std::int64_t> trace;
        std::vector<NgramHistory> history(lanes);
        for (int step = 0; step < steps; ++step) {
            for (auto& h : history) {
                auto rows =
                    ngram_row_ids(static_cast<std::int32_t>(rng() % kTokenDomain), h, constants);
                trace.insert(trace.end(), rows.begin(), rows.end());
            }
        }
        const auto measure = [&](std::string_view label, auto& store, auto&& gather) {
            std::vector<double> us;
            const auto before = store.pages_read();
            const auto start  = Clock::now();
            for (int step = 0; step < steps; ++step) {
                const auto mark = Clock::now();
                gather(step);
                us.push_back(
                    std::chrono::duration<double, std::micro>(Clock::now() - mark).count());
            }
            const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
            std::ranges::sort(us);
            std::cout << label << " B=" << lanes << " p50_us=" << us[steps / 2]
                      << " p95_us=" << us[steps * 95 / 100] << " steps/s=" << steps / seconds
                      << " payload_MiB/s=" << steps * lanes * 2080.0 / seconds / 1048576.0
                      << " read_MiB/s=" << (store.pages_read() - before) / seconds / 256.0
                      << " pages=" << store.pages_read() - before
                      << " resident_accesses=" << store.resident_row_accesses() << '\n';
        };
        std::vector<std::uint8_t> data(lanes * 2080);
        if (resident) {
            NgramTable table({.path = path}, constants);
            const auto begin = Clock::now();
            const auto tier  = table.load_resident(std::uint64_t{256} << 20);
            check(tier && tier->bigram_rows > 0 && tier->trigram_rows > 0, "real subset is empty");
            std::cout << "256 MiB scan seconds="
                      << std::chrono::duration<double>(Clock::now() - begin).count()
                      << " bigram=" << tier->bigram_rows << " trigram=" << tier->trigram_rows
                      << '\n';
            rng.seed(seed);
            std::ranges::fill(history, NgramHistory{});
            std::vector<NgramHistory*> pointers;
            for (auto& h : history) { pointers.push_back(&h); }
            std::vector<std::int32_t> tokens(lanes);
            measure("direct+resident", table.store(), [&](int) {
                for (auto& t : tokens) { t = static_cast<std::int32_t>(rng() % kTokenDomain); }
                table.gather_packed(tokens, pointers, data, RowReplay::Immediate);
            });
            return; // qualify B=1 on this subset; don't re-scan the table for other widths
        }
        for (const auto access : {PagedRowFile::Access::Direct, PagedRowFile::Access::Buffered}) {
            PagedRowStore store(
                PagedRowFile(path, access),
                {.layout = {Geometry::ngram_table_rows, 130, 31, 4096}, .cache_rows = 8});
            const auto gather = [&](int step) {
                store.gather(std::span(trace).subspan(step * lanes * 16, lanes * 16), data,
                             RowReplay::Immediate);
            };
            std::optional<WarmPageCache> warm;
            if (access == PagedRowFile::Access::Buffered) { warm.emplace(path, trace); }
            measure(access == PagedRowFile::Access::Direct ? "O_DIRECT" : "warm page cache", store,
                    gather);
        }
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 1) {
        host_contract();
        std::cout << "paged row and host memory contracts passed\n";
        const FixtureFile table;
        const auto constants = make_sparse_table(table.path);
        table_contract(table.path, constants, true);
    } else if (argc == 3 || argc == 4) {
        const auto constants = qwen4_ple_test::artifact_constants(argv[2]);
        if (argc == 3) {
            table_contract(argv[1], constants, false);
        } else {
            const std::string_view mode(argv[3]);
            if (mode != "--bench" && mode != "--resident") { return 2; }
            benchmark(argv[1], constants, mode == "--resident");
        }
    } else {
        return 2;
    }
    return 0;
} catch (const std::exception& e) {

    std::cerr << e.what() << '\n';
    return 1;
}
