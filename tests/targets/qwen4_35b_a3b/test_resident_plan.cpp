#include "artifact_fixture.h"
#include "targets/qwen4/impl/runtime/resident_experts.h"

#include <array>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <unistd.h>
#include <vector>

namespace q = ninfer::targets::qwen4;
using q::ExpertTailPolicy;

namespace {
constexpr auto kAlignment = ninfer::artifact::Reader::direct_io_alignment;
off_t first_read          = 0;
std::atomic<int> short_read{0}; // 1 armed, 2 partial read, 3 aligned retry
} // namespace

extern "C" ssize_t __real_pread(int, void*, std::size_t, off_t);

extern "C" ssize_t __wrap_pread(int fd, void* data, std::size_t bytes, off_t offset) {
    if (short_read == 1 && offset == first_read && bytes > kAlignment) {
        short_read = 2;
        return __real_pread(fd, data, kAlignment, offset);
    }
    if (short_read == 2 && offset == first_read + static_cast<off_t>(kAlignment)) {
        short_read = 3;
    }
    return __real_pread(fd, data, bytes, offset);
}

namespace {

void expect(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

template <class Error, class Body>
void expect_error(Body body, const char* message) {
    try {
        body();
    } catch (const Error&) { return; }
    throw std::runtime_error(message);
}

void test_plan() {
    constexpr auto record         = q::kExpertRecordBytes;
    constexpr auto bank           = q::kExpertBankBytes;
    constexpr std::size_t reserve = 5ULL << 30;
    constexpr auto allow          = ExpertTailPolicy::AllowMappedTail;
    constexpr auto require        = ExpertTailPolicy::RequireAllResident;
    std::array<std::uint32_t, q::kExpertRecordCount> prior;
    prior.fill(100);
    prior[9] = prior[777] = 1;
    prior[17]             = 0;

    constexpr q::ResidentExpertOptions required{reserve, require};
    constexpr q::ResidentExpertOptions automatic{reserve, allow};
    const auto full = q::plan_resident_experts(bank + reserve, required, prior);
    expect(full.tail.none() && full.resident_bytes == bank && full.tail_bytes == 0,
           "exact fit must be all resident");
    const auto one = q::plan_resident_experts(bank + reserve - 1, automatic, prior);
    expect(one.tail.count() == 1 && one.tail[17] && one.resident_bytes == bank - record &&
               one.tail_bytes == record,
           "one byte short must move exactly the coldest record");
    const auto two = q::plan_resident_experts(bank + reserve - record - 1, automatic, prior);
    expect(two.tail.count() == 2 && two.tail[17] && two.tail[9] && !two.tail[777],
           "equal prior counts must break ties by layer-major index");
    constexpr auto limit = bank - 2 * record - 1;
    constexpr q::ResidentExpertOptions capped{reserve, allow, limit};
    constexpr q::ResidentExpertOptions explicit_budget{
        .reserved_vram_bytes = reserve, .policy = allow, .program_budget_bytes = limit};
    const auto three = q::plan_resident_experts(bank * 2, capped, prior);
    expect(three.tail.count() == 3 && three.tail[17] && three.tail[9] && three.tail[777] &&
               three.resident_bytes == bank - 3 * record,
           "cap must round to whole slots and keep the coldest prefix");
    expect(q::plan_resident_experts(reserve + limit, explicit_budget, prior).tail == three.tail,
           "a feasible explicit budget must produce the same placement");
    expect_error<std::runtime_error>(
        [&] { (void)q::plan_resident_experts(reserve + limit - 1, explicit_budget, prior); },
        "an infeasible explicit budget must fail even if rounding would fit");
    const auto smaller = q::plan_resident_experts(reserve + bank - 3 * record - 1, capped, prior);
    expect(smaller.tail.count() == 4 && (smaller.tail & three.tail) == three.tail,
           "a diagnostic cap must permit a longer cold prefix when free VRAM drops");
    for (const auto cap : {std::size_t{0}, record - 1}) {
        const auto zero = q::plan_resident_experts(bank, {0, allow, cap}, prior);
        expect(zero.tail.all() && zero.resident_bytes == 0 && zero.tail_bytes == bank,
               "a sub-record cap must put every record in the tail");
    }
    const auto zero = q::plan_resident_experts(reserve, automatic, prior);
    expect(zero.tail.all(), "reservation may consume all VRAM with explicit tail policy");
    expect(q::plan_resident_experts(std::numeric_limits<std::size_t>::max(), automatic, prior)
               .tail.none(),
           "large VRAM capacity must not overflow");
    expect_error<std::runtime_error>(
        [&] { (void)q::plan_resident_experts(bank + reserve - 1, required, prior); },
        "require-all mode must reject an otherwise feasible tail");

    // Packed records: a resident record takes its used bytes, a tail record keeps its whole slot.
    std::vector<std::uint32_t> used(q::kExpertRecordCount, 1U << 20);
    used[17] = used[9]       = 512U << 10;
    const std::size_t packed = (q::kExpertRecordCount - 1) * (std::size_t{1} << 20);
    const auto fits          = q::plan_resident_experts(packed + reserve, required, prior, used);
    expect(fits.tail.none() && fits.resident_bytes == packed && fits.tail_bytes == 0,
           "packed records must fit in the sum of their used bytes");
    const auto short_one = q::plan_resident_experts(packed + reserve - 1, automatic, prior, used);
    expect(short_one.tail.count() == 1 && short_one.tail[17] &&
               short_one.resident_bytes == packed - (512U << 10) && short_one.tail_bytes == record,
           "a packed tail record must free its used bytes and keep a whole mapped slot");
    const auto short_two =
        q::plan_resident_experts(packed + reserve - (512U << 10) - 1, automatic, prior, used);
    expect(short_two.tail.count() == 2 && short_two.tail[9] &&
               short_two.resident_bytes == packed - (1U << 20),
           "packed placement must keep moving the coldest records");
    expect_error<std::invalid_argument>(
        [&] {
            (void)q::plan_resident_experts(bank, automatic, prior,
                                           std::span<const std::uint32_t>(used).first(8));
        },
        "packed sizes must cover every record");
    expect_error<std::runtime_error>(
        [&] { (void)q::plan_resident_experts(reserve - 1, automatic, prior); },
        "reservation larger than measured free VRAM must fail, even with tail allowed");
}

void test_record_source() {
    namespace fixture = ninfer::test::artifact_fixture;
    using fixture::Json;
    // Include a slot reuse and a partial last chunk; the bank starts off a direct-I/O boundary.
    constexpr auto count  = q::kExpertRecordsPerRead * 4 + 1;
    constexpr auto stride = q::kExpertRecordBytes;
    const auto artifact   = fixture::write_fixture(
        {{"identity", {{"model_id", "fixture-model"}, {"weights_id", "fixture-weights"}}},
         {"objects", Json::array({{{"kind", "resource"},
                                   {"name", "prefix"},
                                   {"encoding", "raw-bytes-v1"},
                                   {"offset", 0},
                                   {"bytes", 256}}})}},
        "qwen4-resident-plan");
    const auto range = [&] {
        const ninfer::artifact::Reader reader(artifact.path);
        return q::ExpertRecordRange{reader.retain_direct_file(), reader.payload_offset() + 256,
                                    count * stride, count, stride};
    }();
    const fixture::TemporaryArtifact moved{artifact.path.string() + ".moved"};
    std::filesystem::rename(artifact.path, moved.path);
    {
        std::fstream file(moved.path, std::ios::binary | std::ios::in | std::ios::out);
        for (std::size_t i = 0; i < count; ++i) {
            const auto base = range.absolute_offset + i * stride;
            file.seekp(static_cast<std::streamoff>(base));
            file.put(static_cast<char>(i + 1));
            file.seekp(static_cast<std::streamoff>(base + stride - 1));
            file.put(static_cast<char>(254 - i));
        }
        file.flush();
        expect(static_cast<bool>(file), "could not write the synthetic record range");
    }

    const q::ExpertRecordSource source(range);
    first_read = static_cast<off_t>(range.absolute_offset - range.absolute_offset % kAlignment);
    short_read = 1;
    std::size_t seen = 0;
    source.stream([&](std::size_t first, std::span<const std::byte> bytes) {
        expect(first == seen && bytes.size() % stride == 0, "wrong chunk boundary or order");
        for (std::size_t offset = 0; offset < bytes.size(); offset += stride, ++seen) {
            expect(bytes[offset] == static_cast<std::byte>(seen + 1) &&
                       bytes[offset + 1] == std::byte{0} &&
                       bytes[offset + stride - 1] == static_cast<std::byte>(254 - seen),
                   "wrong streamed record bytes");
        }
    });
    expect(seen == count, "incomplete routed-record pass");
    expect(short_read.exchange(0) == 3, "aligned short read was not retried at the remainder");
    // Ask the retained descriptor for a record beyond EOF, after the same bounded pass.
    const ninfer::artifact::Reader reader(moved.path);
    const q::ExpertRecordRange short_range{reader.retain_direct_file(), range.absolute_offset,
                                           (count + 1) * stride, count + 1, stride};
    expect_error<ninfer::artifact::ArtifactError>(
        [&] { q::ExpertRecordSource(short_range).stream([](auto, auto) {}); },
        "truncated record range was accepted");
}

// Packed records of different sizes arrive in full slots, whatever the alignment of a chunk.
void test_packed_record_source() {
    namespace fixture    = ninfer::test::artifact_fixture;
    constexpr auto count = q::kExpertRecordsPerRead * 5 + 3;
    std::vector<std::uint32_t> used(count);
    std::uint64_t total = 0;
    for (std::size_t i = 0; i < count; ++i) {
        used[i] = static_cast<std::uint32_t>(i % 7 == 0 ? q::kExpertRecordBytes
                                                        : 256U * (1U + (i * 37U) % 900U));
        total += used[i];
    }
    const fixture::TemporaryArtifact file{std::filesystem::temp_directory_path() /
                                          ("ninfer-packed-" + std::to_string(::getpid()))};
    const auto value = [](std::size_t record, std::size_t at) {
        return static_cast<char>(record * 31U + at / 256U * 7U + 1U);
    };
    {
        std::ofstream out(file.path, std::ios::binary);
        std::vector<char> bytes;
        for (std::size_t i = 0; i < count; ++i) {
            bytes.resize(used[i]);
            for (std::size_t at = 0; at < bytes.size(); ++at) { bytes[at] = value(i, at); }
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        }
        expect(static_cast<bool>(out), "could not write the packed records");
    }
    q::ExpertRecordRange range{ninfer::artifact::Reader::open_direct_file(file.path),
                               0,
                               total,
                               count,
                               q::kExpertRecordBytes,
                               used,
                               true};
    std::size_t seen = 0;
    q::ExpertRecordSource(range).stream([&](std::size_t first, std::span<const std::byte> slots) {
        expect(first == seen && slots.size() % q::kExpertRecordBytes == 0, "wrong packed chunk");
        for (std::size_t slot = 0; slot < slots.size(); slot += q::kExpertRecordBytes, ++seen) {
            for (const std::size_t at :
                 {std::size_t{0}, std::size_t{used[seen] / 2}, std::size_t{used[seen] - 1}}) {
                expect(slots[slot + at] == static_cast<std::byte>(value(seen, at)),
                       "wrong packed record bytes");
            }
        }
    });
    expect(seen == count, "incomplete packed pass");
    range.bytes -= 256;
    expect_error<ninfer::artifact::ArtifactError>([&] { (void)q::ExpertRecordSource(range); },
                                                  "packed size mismatch was accepted");
}

} // namespace

int main() {
    try {
        test_plan();
        test_record_source();
        test_packed_record_source();
        std::cout << "Qwen4 resident planner and retained direct-I/O range passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
