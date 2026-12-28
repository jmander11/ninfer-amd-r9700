#pragma once

#include "artifact/reader.h"
#include "targets/qwen4/impl/config.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::targets::qwen4 {

inline constexpr std::size_t kExpertRecordBytes = static_cast<std::size_t>(kMoe.record_bytes());
inline constexpr std::size_t kExpertRecordCount = static_cast<std::size_t>(kLayers) * kMoeExperts;
inline constexpr std::size_t kExpertRecordsPerRead = (64U << 20) / kExpertRecordBytes;

// Layer-major records of the single routed codec. The descriptor owns the opened artifact,
// not a mapping or a copy of its records. The opened file must stay immutable.
struct ExpertRecordRange {
    artifact::Reader::DirectFile file;
    std::uint64_t absolute_offset = 0;
    std::uint64_t bytes           = 0;
    std::uint64_t record_count    = 0;
    std::uint64_t record_bytes    = 0;
    // Optional: the leading bytes of each record that are read at run time (256-byte multiples,
    // at most record_bytes). Resident copies keep only those. Empty: whole records.
    std::vector<std::uint32_t> used_bytes;
    // The file holds only the used bytes, one record after the other, instead of record_bytes
    // slots.
    bool packed = false;
};

class ExpertRecordSource {
public:
    // The bound descriptor must outlive the source and all its streaming calls.
    explicit ExpertRecordSource(const ExpertRecordRange& range);
    ExpertRecordSource(const ExpertRecordRange&&) = delete;

    // Reads whole-record chunks via parallel O_DIRECT reads into bounded, aligned ordinary RAM.
    // The sink runs in file order on the calling thread. Its span is borrowed only for the call;
    // asynchronous transfers must use separate fenced staging. Packed records arrive in full slots;
    // the bytes after the used ones are undefined. Workers are joined on failure.
    using Sink = std::function<void(std::size_t first_record, std::span<const std::byte>)>;
    void stream(const Sink& sink) const;

    [[nodiscard]] std::size_t record_count() const noexcept { return range_.record_count; }

    // Empty when every record is used whole.
    [[nodiscard]] std::span<const std::uint32_t> used_bytes() const noexcept {
        return range_.used_bytes;
    }

private:
    const ExpertRecordRange& range_;
};

} // namespace ninfer::targets::qwen4
