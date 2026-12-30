#pragma once

#include "core/arena.h"
#include "targets/qwen4/impl/load/expert_record_source.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::targets::qwen4 {

inline constexpr std::size_t kMappedExpertRecordsPerChunk = (256U << 20) / kExpertRecordBytes;

// Fixed packed slots in HIP/GTT-backed host memory. No cache, evictions or per-round transfers.
class MappedExpertTail {
public:
    // Provision slots before streaming. The last partial chunk may be replaced on growth;
    // never call this once any slot has been filled or handed out.
    void grow_to(std::size_t records);

    [[nodiscard]] std::size_t records() const noexcept { return records_; }

    struct Slot {
        std::byte* host;
        std::uint64_t device;
    };

    // Tail slots are packed in layer-major order, skipping VRAM records.
    [[nodiscard]] Slot slot(std::size_t rank) const;

private:
    struct Chunk {
        PinnedHostBuffer storage;
        std::uint64_t device;
    };

    std::vector<Chunk> chunks_;
    std::size_t records_ = 0;
};

} // namespace ninfer::targets::qwen4
