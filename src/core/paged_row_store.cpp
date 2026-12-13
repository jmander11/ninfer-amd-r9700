#include "core/paged_row_store.h"

#include "core/host_memory.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ninfer {
namespace {

std::runtime_error io_error(const std::string& name, const std::string& what) {
    return std::runtime_error("paged row file " + name + ": " + what + ": " + std::strerror(errno));
}

// Resident scan chunk: 4096 pages (16 MiB). Its rows are a multiple of 64 for every
// rows_per_page, so every chunk but the last covers whole 64-row words and its worker alone
// writes their residency bits and ranks.
constexpr std::int64_t kScanChunkPages = 4096;
static_assert(kScanChunkPages % 64 == 0);
constexpr std::size_t kHugePageBytes    = std::size_t{2} << 20;
constexpr std::size_t kScanChunkBytes   = kScanChunkPages * kRowStorePageBytes;
constexpr std::uint64_t kClaimsClosed   = std::uint64_t{1} << 63;
constexpr std::uint64_t kClaimIndexMask = 0xffffffffU;

// Runs body(worker) on kRowStoreScanWorkers threads, joins them all, and rethrows the first
// worker failure in worker order.
template <class Body>
void run_scan_workers(const Body& body) {
    std::array<std::exception_ptr, kRowStoreScanWorkers> failures{};
    {
        std::vector<std::jthread> threads;
        threads.reserve(kRowStoreScanWorkers);
        for (std::size_t worker = 0; worker < kRowStoreScanWorkers; ++worker) {
            threads.emplace_back([&, worker] {
                try {
                    body(worker);
                } catch (...) { failures[worker] = std::current_exception(); }
            });
        }
    }
    for (const auto& failure : failures) {
        if (failure) { std::rethrow_exception(failure); }
    }
}

} // namespace

PagedRowFile::PagedRowFile(const std::filesystem::path& path, Access access)
    : name_(path.string()),
      fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC | (access == Access::Direct ? O_DIRECT : 0))) {
    if (fd_ < 0) { throw io_error(name_, "open"); }
    struct stat status{};
    if (::fstat(fd_, &status) != 0) {
        const int error = errno;
        ::close(fd_);
        errno = error;
        throw io_error(name_, "fstat");
    }
    bytes_ = status.st_size;
}

PagedRowFile::~PagedRowFile() {
    if (fd_ >= 0) { ::close(fd_); }
}

PagedRowFile::PagedRowFile(PagedRowFile&& other) noexcept
    : name_(std::move(other.name_)), fd_(std::exchange(other.fd_, -1)),
      bytes_(std::exchange(other.bytes_, 0)) {}

PagedRowFile& PagedRowFile::operator=(PagedRowFile&& other) noexcept {
    if (this != &other) {
        if (fd_ >= 0) { ::close(fd_); }
        fd_    = std::exchange(other.fd_, -1);
        bytes_ = std::exchange(other.bytes_, 0);
        name_  = std::move(other.name_);
    }
    return *this;
}

void PagedRowFile::read(std::uint8_t* buffer, std::size_t bytes, std::int64_t offset) const {
    constexpr unsigned kMaxEioRetries = 2;
    unsigned eio_retries              = 0;
    std::size_t done                  = 0;
    while (done < bytes) {
        const std::int64_t at = offset + static_cast<std::int64_t>(done);
        const ssize_t n       = ::pread(fd_, buffer + done, bytes - done, static_cast<off_t>(at));
        if (n < 0 && errno == EINTR) { continue; }
        // Retry the same aligned range. No row is scattered until the read completes.
        if (n < 0 && errno == EIO && eio_retries < kMaxEioRetries) {
            ++eio_retries;
            continue;
        }
        if (n < 0) { throw io_error(name_, "pread at " + std::to_string(at)); }
        if (n == 0 || n % kRowStorePageBytes != 0) {
            throw std::runtime_error("paged row file " + name_ + ": short page read at " +
                                     std::to_string(at));
        }
        done += static_cast<std::size_t>(n);
        eio_retries = 0;
    }
}

std::array<std::uint8_t, kRowStorePageBytes> PagedRowFile::read_first_page() const {
    struct alignas(kRowStorePageBytes) Page {
        std::array<std::uint8_t, kRowStorePageBytes> bytes;
    };

    const auto page = std::make_unique<Page>();
    read(page->bytes.data(), kRowStorePageBytes, 0);
    return page->bytes;
}

void PagedRowStore::AlignedFree::operator()(std::uint8_t* pointer) const noexcept {
    std::free(pointer);
}

PagedRowStore::AlignedBuffer PagedRowStore::aligned_buffer(std::size_t bytes) {
    void* buffer = std::aligned_alloc(kRowStorePageBytes, bytes);
    if (buffer == nullptr) { throw std::bad_alloc(); }
    return AlignedBuffer(static_cast<std::uint8_t*>(buffer));
}

PagedRowStore::AnonymousRegion::AnonymousRegion(std::size_t bytes) {
    if (bytes == 0 || bytes > std::numeric_limits<std::size_t>::max() - kHugePageBytes) {
        throw std::invalid_argument("paged row store: invalid resident region size");
    }
    mapped_  = bytes + kHugePageBytes;
    mapping_ = ::mmap(nullptr, mapped_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping_ == MAP_FAILED) {
        mapping_ = nullptr;
        throw io_error("resident tier", "map " + std::to_string(bytes) + " bytes");
    }
    const auto address = reinterpret_cast<std::uintptr_t>(mapping_);
    // NOLINTNEXTLINE(performance-no-int-to-ptr): aligning inside the mapping just created.
    data_ = reinterpret_cast<std::uint8_t*>((address + kHugePageBytes - 1) & ~(kHugePageBytes - 1));
    // Huge pages only spare TLB misses, so a kernel without transparent huge pages (EINVAL) keeps
    // the region on base pages.
    if (::madvise(data_, bytes, MADV_HUGEPAGE) != 0 && errno != EINVAL) {
        const int error = errno;
        ::munmap(mapping_, mapped_);
        mapping_ = nullptr;
        errno    = error;
        throw io_error("resident tier", "madvise MADV_HUGEPAGE");
    }
}

PagedRowStore::AnonymousRegion::~AnonymousRegion() {
    if (mapping_ != nullptr) { ::munmap(mapping_, mapped_); }
}

PagedRowStore::AnonymousRegion::AnonymousRegion(AnonymousRegion&& other) noexcept
    : mapping_(std::exchange(other.mapping_, nullptr)), mapped_(std::exchange(other.mapped_, 0)),
      data_(std::exchange(other.data_, nullptr)) {}

PagedRowStore::AnonymousRegion&
PagedRowStore::AnonymousRegion::operator=(AnonymousRegion&& other) noexcept {
    if (this != &other) {
        if (mapping_ != nullptr) { ::munmap(mapping_, mapped_); }
        mapping_ = std::exchange(other.mapping_, nullptr);
        mapped_  = std::exchange(other.mapped_, 0);
        data_    = std::exchange(other.data_, nullptr);
    }
    return *this;
}

PagedRowStore::PagedRowStore(PagedRowFile file, const Options& options)
    : file_(std::move(file)), layout_(options.layout) {
    if (options.io_threads < 1 || options.cache_rows < kRowStoreCacheWays) {
        throw std::invalid_argument(
            "paged row store: io_threads >= 1 and cache_rows >= 8 required");
    }
    if (layout_.rows < 1 || layout_.record_bytes < 1 || layout_.rows_per_page < 1 ||
        layout_.rows_per_page > kRowStorePageBytes / layout_.record_bytes ||
        layout_.body_offset_bytes < kRowStorePageBytes ||
        layout_.body_offset_bytes % kRowStorePageBytes != 0) {
        throw std::invalid_argument("paged row store: invalid layout");
    }
    // By subtraction and division, so no bound check can overflow.
    if (file_.bytes() < layout_.body_offset_bytes ||
        (file_.bytes() - layout_.body_offset_bytes) / kRowStorePageBytes < layout_.body_pages()) {
        throw std::runtime_error("paged row file " + file_.name() + ": " +
                                 std::to_string(file_.bytes()) + " bytes hold no body of " +
                                 std::to_string(layout_.rows) + " rows");
    }
    record_bytes_        = static_cast<std::size_t>(layout_.record_bytes);
    const auto threads   = static_cast<std::size_t>(options.io_threads);
    cache_sets_          = options.cache_rows / kRowStoreCacheWays;
    const auto rows      = cache_sets_ * kRowStoreCacheWays;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (rows > cache_ways_.max_size() || rows > cache_records_.max_size() / record_bytes_ ||
        threads >= limit / kRowStorePageBytes) {
        throw std::invalid_argument("paged row store: cache or worker page size overflows");
    }
    const auto page_bytes    = (threads + 1) * kRowStorePageBytes;
    const auto records_bytes = rows * record_bytes_;
    const auto ways_bytes    = rows * sizeof(CacheWay);
    if (records_bytes > limit - ways_bytes || records_bytes + ways_bytes > limit - page_bytes) {
        throw std::invalid_argument("paged row store: total cache size overflows");
    }
    require_host_memory(host_memory_budget(), records_bytes + ways_bytes + page_bytes,
                        kHostMemoryHeadroomBytes, "paged row store cache and I/O pages");
    // One page per I/O thread and one, last, for the calling thread.
    worker_pages_ = aligned_buffer(page_bytes);
    cache_ways_.resize(rows);
    cache_records_.resize(records_bytes);

    io_threads_.reserve(threads);
    try {
        for (std::size_t i = 0; i < threads; ++i) {
            std::uint8_t* page = worker_pages_.get() + i * kRowStorePageBytes;
            io_threads_.emplace_back([this, page] { io_loop(page); });
        }
    } catch (...) {
        stop_workers();
        throw;
    }
}

PagedRowStore::~PagedRowStore() { stop_workers(); }

void PagedRowStore::stop_workers() noexcept {
    stopping_.store(true, std::memory_order_release);
    wake_.fetch_add(1, std::memory_order_release);
    wake_.notify_all();
    for (auto& thread : io_threads_) { thread.join(); }
}

std::uint64_t PagedRowStore::resident_index_bytes() const noexcept {
    const auto words = static_cast<std::uint64_t>((layout_.rows - 1) / 64 + 1);
    return words * (sizeof(std::uint64_t) + sizeof(std::uint32_t));
}

std::uint64_t PagedRowStore::resident_capacity_limit() const noexcept {
    return static_cast<std::uint64_t>(layout_.rows) * record_bytes_ + resident_index_bytes();
}

std::int64_t PagedRowStore::resident_slots(std::uint64_t capacity_bytes) const {
    const std::uint64_t index_bytes = resident_index_bytes();
    if (capacity_bytes < index_bytes + record_bytes_ ||
        capacity_bytes > resident_capacity_limit()) {
        throw std::invalid_argument(
            "paged row store: resident capacity of " + std::to_string(capacity_bytes) +
            " bytes is outside [" + std::to_string(index_bytes + record_bytes_) + ", " +
            std::to_string(resident_capacity_limit()) + "] (one record to every row resident)");
    }
    if (layout_.rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("paged row store: a resident tier needs at most 2^32 - 1 rows");
    }
    // At most rows < 2^32.
    return static_cast<std::int64_t>((capacity_bytes - index_bytes) / record_bytes_);
}

std::uint64_t PagedRowStore::resident_scan_scratch_bytes(std::size_t classes) const {
    if (classes == 0 || classes > kRowNotAdmitted) {
        throw std::invalid_argument("paged row store: a resident scan needs 1 to 255 classes");
    }
    const auto chunk_rows = kScanChunkPages * layout_.rows_per_page;
    return kRowStoreScanWorkers *
               (kScanChunkBytes + chunk_rows + 3 * classes * sizeof(std::int64_t)) +
           2 * classes * sizeof(std::int64_t); // remaining and result quotas
}

bool PagedRowStore::resident(std::int64_t row) const noexcept {
    if (resident_bits_.empty()) { return false; }
    const auto word = static_cast<std::size_t>(row) / 64;
    return (resident_bits_[word] >> (static_cast<std::uint64_t>(row) % 64) & 1U) != 0;
}

const std::uint8_t* PagedRowStore::resident_record(std::int64_t row) const noexcept {
    const auto word           = static_cast<std::size_t>(row) / 64;
    const std::uint64_t below = (std::uint64_t{1} << (static_cast<std::uint64_t>(row) % 64)) - 1;
    const auto slot = static_cast<std::size_t>(resident_ranks_[word]) +
                      static_cast<std::size_t>(std::popcount(resident_bits_[word] & below));
    return resident_records_.data() + slot * record_bytes_;
}

void PagedRowStore::sample_pages(
    std::int64_t stride_pages, const std::stop_token& stop,
    const std::function<void(std::size_t worker, const RowPages& page)>& visit) {
    if (stride_pages < 1) {
        throw std::invalid_argument("paged row store: sample stride must be at least one page");
    }
    const std::int64_t body_pages = layout_.body_pages();
    const std::int64_t samples    = (body_pages - 1) / stride_pages + 1;
    std::array<AlignedBuffer, kRowStoreScanWorkers> pages;
    for (auto& page : pages) { page = aligned_buffer(kRowStorePageBytes); }
    run_scan_workers([&](std::size_t worker) {
        std::uint8_t* page = pages[worker].get();
        for (auto k = static_cast<std::int64_t>(worker); k < samples && !stop.stop_requested();
             k += static_cast<std::int64_t>(kRowStoreScanWorkers)) {
            const std::int64_t body_page = k * stride_pages;
            file_.read(page, kRowStorePageBytes, page_offset(body_page));
            const std::int64_t first_row = body_page * layout_.rows_per_page;
            visit(worker,
                  RowPages(page, first_row,
                           std::min<std::int64_t>(layout_.rows_per_page, layout_.rows - first_row),
                           layout_));
        }
    });
}

std::optional<std::vector<std::int64_t>> PagedRowStore::load_resident(const ResidentScan& scan,
                                                                      const std::stop_token& stop) {
    if (!resident_bits_.empty()) {
        throw std::logic_error("paged row store: the resident tier is already loaded");
    }
    const std::size_t classes = scan.quotas.size();
    if (classes == 0 || classes > kRowNotAdmitted || !scan.classify) {
        throw std::invalid_argument("paged row store: a resident scan needs 1 to 255 classes");
    }
    std::int64_t slots = 0;
    for (const std::int64_t quota : scan.quotas) {
        if (quota < 0 || quota > layout_.rows - slots) {
            throw std::invalid_argument(
                "paged row store: resident quotas must be nonnegative and sum to at most the rows");
        }
        slots += quota;
    }
    if (slots == 0) {
        throw std::invalid_argument("paged row store: resident quotas admit no row");
    }
    if (layout_.rows > std::numeric_limits<std::uint32_t>::max()) {
        throw std::invalid_argument("paged row store: a resident tier needs at most 2^32 - 1 rows");
    }
    settle();

    // Each worker reads a chunk, classifies it and counts its candidates; chunks then take their
    // admissions and slot base strictly in chunk order (the turn), and copy in parallel.
    const std::int64_t body_pages = layout_.body_pages();
    const auto words              = static_cast<std::size_t>((layout_.rows - 1) / 64 + 1);
    const std::size_t chunk_rows =
        static_cast<std::size_t>(kScanChunkPages) * static_cast<std::size_t>(layout_.rows_per_page);
    std::vector<std::uint64_t> bits(words, 0);
    std::vector<std::uint32_t> ranks(words, 0);
    AnonymousRegion records(static_cast<std::size_t>(slots) * record_bytes_);
    std::array<AlignedBuffer, kRowStoreScanWorkers> buffers;
    for (auto& buffer : buffers) { buffer = aligned_buffer(kScanChunkBytes); }
    const std::int64_t chunks = (body_pages - 1) / kScanChunkPages + 1;
    std::atomic<std::int64_t> next_chunk{0};
    std::atomic<std::int64_t> turn{0};
    std::atomic<bool> failed{false};
    // Owned by the worker holding the turn.
    std::vector<std::int64_t> remaining(scan.quotas.begin(), scan.quotas.end());
    std::int64_t next_slot = 0;

    struct ScanScratch {
        std::vector<std::uint8_t> row_classes;
        std::vector<std::int64_t> candidates, admitted, taken;
    };

    std::array<ScanScratch, kRowStoreScanWorkers> scratch;
    for (auto& item : scratch) {
        item = {std::vector<std::uint8_t>(chunk_rows), std::vector<std::int64_t>(classes),
                std::vector<std::int64_t>(classes), std::vector<std::int64_t>(classes)};
    }
    run_scan_workers([&](std::size_t worker) {
        std::uint8_t* buffer                             = buffers[worker].get();
        auto& [row_classes, candidates, admitted, taken] = scratch[worker];
        std::exception_ptr error;
        for (;;) {
            const std::int64_t chunk = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (chunk >= chunks) { break; }
            const std::int64_t first_page = chunk * kScanChunkPages;
            const std::int64_t pages      = std::min(kScanChunkPages, body_pages - first_page);
            const std::int64_t first_row  = first_page * layout_.rows_per_page;
            const std::int64_t chunk_count =
                std::min(layout_.rows - first_row, pages * layout_.rows_per_page);
            const auto count = static_cast<std::size_t>(chunk_count);
            std::ranges::fill(candidates, 0);
            // A stop request reads nothing more; each chunk still takes its turn.
            bool readable = !failed.load(std::memory_order_relaxed) && !stop.stop_requested();
            if (readable) {
                try {
                    file_.read(buffer, static_cast<std::size_t>(pages) * kRowStorePageBytes,
                               page_offset(first_page));
                    scan.classify(RowPages(buffer, first_row, chunk_count, layout_),
                                  std::span<std::uint8_t>(row_classes).first(count));
                    for (std::size_t i = 0; i < count; ++i) {
                        const std::uint8_t row_class = row_classes[i];
                        if (row_class == kRowNotAdmitted) { continue; }
                        if (row_class >= classes) {
                            throw std::logic_error(
                                "paged row store: the classifier returned an unknown class");
                        }
                        ++candidates[row_class];
                    }
                } catch (...) {
                    if (!error) { error = std::current_exception(); }
                    failed.store(true, std::memory_order_relaxed);
                    readable = false;
                }
            }
            // Every chunk takes its turn, admitting nothing after a failure, so no worker waits
            // forever on a chunk whose read failed.
            for (std::int64_t current = turn.load(std::memory_order_acquire); current != chunk;
                 current              = turn.load(std::memory_order_acquire)) {
                turn.wait(current, std::memory_order_acquire);
            }
            std::int64_t chunk_admitted = 0;
            for (std::size_t c = 0; c < classes; ++c) {
                admitted[c] = readable ? std::min(candidates[c], remaining[c]) : 0;
                remaining[c] -= admitted[c];
                chunk_admitted += admitted[c];
            }
            std::int64_t slot = next_slot;
            next_slot += chunk_admitted;
            turn.store(chunk + 1, std::memory_order_release);
            turn.notify_all();
            if (!readable) { continue; }
            std::ranges::fill(taken, 0);
            const RowPages chunk_pages(buffer, first_row, chunk_count, layout_);
            for (std::size_t i = 0; i < count; ++i) {
                const std::int64_t row = first_row + static_cast<std::int64_t>(i);
                const auto word        = static_cast<std::size_t>(row) / 64;
                if (row % 64 == 0) { ranks[word] = static_cast<std::uint32_t>(slot); }
                const std::uint8_t row_class = row_classes[i];
                if (row_class == kRowNotAdmitted || taken[row_class] == admitted[row_class]) {
                    continue;
                }
                bits[word] |= std::uint64_t{1} << (static_cast<std::uint64_t>(row) % 64);
                std::memcpy(records.data() + static_cast<std::size_t>(slot) * record_bytes_,
                            chunk_pages.record(static_cast<std::int64_t>(i)), record_bytes_);
                ++taken[row_class];
                ++slot;
            }
        }
        if (error) { std::rethrow_exception(error); }
    });
    if (stop.stop_requested()) { return std::nullopt; }
    resident_bits_    = std::move(bits);
    resident_ranks_   = std::move(ranks);
    resident_records_ = std::move(records);
    std::vector<std::int64_t> result(classes);
    for (std::size_t c = 0; c < classes; ++c) { result[c] = scan.quotas[c] - remaining[c]; }
    return result;
}

const std::uint8_t* PagedRowStore::cache_lookup(std::int64_t row) const {
    const std::size_t first = static_cast<std::size_t>(row) % cache_sets_ * kRowStoreCacheWays;
    for (std::size_t way = first; way < first + kRowStoreCacheWays; ++way) {
        if (cache_ways_[way].row == row) { return cache_records_.data() + way * record_bytes_; }
    }
    return nullptr;
}

void PagedRowStore::cache_touch(std::int64_t row, const std::uint8_t* record) {
    const std::size_t first = static_cast<std::size_t>(row) % cache_sets_ * kRowStoreCacheWays;
    std::size_t victim      = first;
    for (std::size_t way = first; way < first + kRowStoreCacheWays; ++way) {
        if (cache_ways_[way].row == row) {
            cache_ways_[way].last_use = ++use_clock_;
            return;
        }
        // Empty ways have last_use 0 and are filled first.
        if (cache_ways_[way].last_use < cache_ways_[victim].last_use) { victim = way; }
    }
    cache_ways_[victim] = {row, ++use_clock_};
    std::memcpy(cache_records_.data() + victim * record_bytes_, record, record_bytes_);
}

void PagedRowStore::io_loop(std::uint8_t* page) {
    std::uint32_t seen = 0;
    for (;;) {
        wake_.wait(seen, std::memory_order_acquire);
        seen = wake_.load(std::memory_order_acquire);
        if (stopping_.load(std::memory_order_acquire)) { return; }
        drain_requests(page);
    }
}

void PagedRowStore::drain_requests(std::uint8_t* page) {
    std::uint64_t word = claim_.load(std::memory_order_acquire);
    for (;;) {
        const std::uint64_t request = word & kClaimIndexMask;
        if ((word & kClaimsClosed) || request >= word >> 32) { return; }
        // Success acquires the batch that published this word (see claim_).
        if (!claim_.compare_exchange_weak(word, word + 1, std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
            continue;
        }
        try {
            const std::size_t begin = page_starts_[request];
            file_.read(page, kRowStorePageBytes, page_offset(misses_[begin].page));
            for (std::size_t i = begin; i < page_starts_[request + 1]; ++i) {
                std::memcpy(pending_out_ + misses_[i].offset,
                            page + static_cast<std::size_t>(misses_[i].slot) * record_bytes_,
                            record_bytes_);
            }
        } catch (...) {
            const std::lock_guard lock(failure_mutex_);
            if (!failure_) { failure_ = std::current_exception(); }
        }
        // Release publishes the copied records to the calling thread's acquiring wait.
        if (remaining_requests_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            remaining_requests_.notify_one();
        }
        word = claim_.load(std::memory_order_acquire);
    }
}

bool PagedRowStore::read_pages(std::uint8_t* out, const std::stop_token& stop) {
    if (stop.stop_requested()) { return false; }
    const auto requests = static_cast<std::uint32_t>(page_starts_.size() - 1);
    pending_out_        = out;
    remaining_requests_.store(requests, std::memory_order_relaxed);
    {
        const std::lock_guard lock(failure_mutex_);
        failure_ = nullptr;
    }
    claim_.store(static_cast<std::uint64_t>(requests) << 32, std::memory_order_release);
    const std::stop_callback cancel(stop, [this, requests] {
        // Freeze claims without disturbing in-flight reads or their completion accounting.
        const auto claimed =
            claim_.fetch_or(kClaimsClosed, std::memory_order_acq_rel) & kClaimIndexMask;
        const auto abandoned = requests - static_cast<std::uint32_t>(claimed);
        if (abandoned &&
            remaining_requests_.fetch_sub(abandoned, std::memory_order_acq_rel) == abandoned) {
            remaining_requests_.notify_one();
        }
    });
    wake_.fetch_add(1, std::memory_order_release);
    // The calling thread reads too, so requests - 1 sleepers suffice.
    if (requests - 1 >= io_threads_.size()) {
        wake_.notify_all();
    } else {
        for (std::size_t i = 0; i + 1 < requests; ++i) { wake_.notify_one(); }
    }
    drain_requests(worker_pages_.get() + io_threads_.size() * kRowStorePageBytes);
    for (auto left = remaining_requests_.load(std::memory_order_acquire); left != 0;
         left      = remaining_requests_.load(std::memory_order_acquire)) {
        remaining_requests_.wait(left, std::memory_order_acquire);
    }
    pages_read_.fetch_add(claim_.load(std::memory_order_relaxed) & kClaimIndexMask,
                          std::memory_order_relaxed);
    std::exception_ptr failure;
    {
        const std::lock_guard lock(failure_mutex_);
        failure = std::exchange(failure_, nullptr);
    }
    if (stop.stop_requested()) { return false; }
    if (failure) { std::rethrow_exception(failure); }
    return true;
}

void PagedRowStore::gather(std::span<const std::int64_t> rows, std::span<std::uint8_t> out,
                           RowReplay replay) {
    static_cast<void>(gather(rows, out, replay, {}));
}

bool PagedRowStore::gather(std::span<const std::int64_t> rows, std::span<std::uint8_t> out,
                           RowReplay replay, const std::stop_token& stop) {
    return gather_impl(rows, out, replay, stop, false);
}

void PagedRowStore::gather_sparse(std::span<const std::int64_t> rows, std::span<std::uint8_t> out,
                                  RowReplay replay) {
    static_cast<void>(gather_impl(rows, out, replay, {}, true));
}

bool PagedRowStore::gather_impl(std::span<const std::int64_t> rows, std::span<std::uint8_t> out,
                                RowReplay replay, const std::stop_token& stop, bool sparse) {
    // The high bit closes claims; the other 31 bits of the high word hold the request count.
    if (rows.size() > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("paged row store: a gather holds at most 2^31 - 1 rows");
    }
    if (out.size() % record_bytes_ != 0 || out.size() / record_bytes_ != rows.size()) {
        throw std::invalid_argument("paged row store: out must hold one record per row");
    }
    accesses_.clear();
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto row = rows[i];
        if (sparse && row == -1) continue;
        if (row < 0 || row >= layout_.rows) {
            throw std::invalid_argument("paged row store: row " + std::to_string(row) +
                                        " lies outside the file");
        }
        accesses_.push_back({row, i * record_bytes_, resident(row)});
    }
    settle();

    // Every lookup address follows from the row alone, so the first pass prefetches the
    // residency words, ranks and cache sets of all accesses before any of them is resolved.
    for (const Access& access : accesses_) {
        const auto row = static_cast<std::size_t>(access.row);
        if (access.resident) {
            __builtin_prefetch(&resident_ranks_[row / 64]);
        } else {
            const std::size_t first = row % cache_sets_ * kRowStoreCacheWays;
            __builtin_prefetch(&cache_ways_[first]);
            __builtin_prefetch(&cache_ways_[first + kRowStoreCacheWays - 1]);
        }
    }
    // The second resolves each source and prefetches its record; the third copies. Hits are
    // copied without touching recency, so the replay below sees accesses in order.
    sources_.resize(accesses_.size());
    for (std::size_t i = 0; i < accesses_.size(); ++i) {
        const Access& access = accesses_[i];
        sources_[i] = access.resident ? resident_record(access.row) : cache_lookup(access.row);
        if (sources_[i] != nullptr) {
            __builtin_prefetch(sources_[i]);
            __builtin_prefetch(sources_[i] + record_bytes_ - 1);
        }
    }
    misses_.clear();
    std::uint64_t resident_hits = 0;
    std::uint64_t cache_hits    = 0;
    const auto rows_per_page    = static_cast<std::int64_t>(layout_.rows_per_page);
    for (std::size_t i = 0; i < accesses_.size(); ++i) {
        const Access& access = accesses_[i];
        const auto offset    = access.offset;
        if (sources_[i] != nullptr) {
            ++(access.resident ? resident_hits : cache_hits);
            std::memcpy(out.data() + offset, sources_[i], record_bytes_);
        } else {
            misses_.push_back({access.row / rows_per_page,
                               static_cast<std::int32_t>(access.row % rows_per_page), offset});
        }
    }
    if (!misses_.empty()) {
        std::sort(misses_.begin(), misses_.end(),
                  [](const Miss& a, const Miss& b) { return a.page < b.page; });
        page_starts_.clear();
        for (std::size_t i = 0; i < misses_.size(); ++i) {
            if (i == 0 || misses_[i].page != misses_[i - 1].page) { page_starts_.push_back(i); }
        }
        page_starts_.push_back(misses_.size());
        if (!read_pages(out.data(), stop)) { return false; }
    }
    if (stop.stop_requested()) { return false; }
    row_accesses_.fetch_add(accesses_.size(), std::memory_order_relaxed);
    resident_row_accesses_.fetch_add(resident_hits, std::memory_order_relaxed);
    cached_row_accesses_.fetch_add(cache_hits, std::memory_order_relaxed);
    if (replay == RowReplay::Immediate) {
        for (const auto& access : accesses_) {
            if (!access.resident) cache_touch(access.row, out.data() + access.offset);
        }
        return true;
    }
    // The caller's buffer may be gone by the time the replay runs, so it replays from copies.
    replay_rows_.clear();
    replay_records_.clear();
    for (const auto& access : accesses_) {
        if (access.resident) continue;
        const auto record = out.subspan(access.offset, record_bytes_);
        replay_rows_.push_back(access.row);
        replay_records_.insert(replay_records_.end(), record.begin(), record.end());
    }
    replay_pending_ = true;
    return true;
}

void PagedRowStore::settle() {
    if (!replay_pending_) { return; }
    replay_pending_ = false;
    for (std::size_t i = 0; i < replay_rows_.size(); ++i) {
        cache_touch(replay_rows_[i], replay_records_.data() + i * record_bytes_);
    }
}

} // namespace ninfer
