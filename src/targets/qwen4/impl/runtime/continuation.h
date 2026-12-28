#pragma once

#include "targets/qwen4/impl/config.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::qwen4 {

// Memory-only image. The binding names a single Program and its immutable inputs
// (weights, companion, n-gram table and resolved execution/layout options). This is
// deliberately not a durable fingerprint; a disk reader needs a content fingerprint.
struct alignas(8) ContinuationHeader {
    static constexpr std::uint32_t kVersion    = 1;
    static constexpr std::size_t kStorageBytes = 256;
    std::uint64_t binding                      = 0;
    std::uint32_t version                      = kVersion;
    std::uint32_t frontier                     = 0;
    std::uint32_t draft_pending                = 0;
};

static_assert(sizeof(ContinuationHeader) <= ContinuationHeader::kStorageBytes);

[[nodiscard]] std::uint64_t next_continuation_binding() noexcept;

struct ContinuationLayout {
    std::size_t recurrence = 0, ple = 0, logits = 0, ring = 0, taps = 0, bytes = 0;
    ContinuationLayout(std::size_t conv_bytes, std::size_t recurrence_bytes, bool ring_active);
};

} // namespace ninfer::targets::qwen4
