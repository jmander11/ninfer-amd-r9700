#pragma once

#include "targets/qwen4/impl/config.h"

#include <cstddef>
#include <cstdint>

namespace ninfer::targets::qwen4 {

// Memory-only image. The binding names a single Program and its immutable inputs
// (weights, companion, n-gram table and resolved execution/layout options). This is
// deliberately not a durable fingerprint; a disk reader needs a content fingerprint.
struct alignas(8) ContinuationHeader {
    static constexpr std::uint32_t kVersion    = 3;
    static constexpr std::size_t kStorageBytes = 256;
    std::uint64_t binding                      = 0;
    std::uint32_t version                      = kVersion;
    std::uint32_t frontier                     = 0;
    std::uint32_t draft_pending                = 0;
};

static_assert(sizeof(ContinuationHeader) <= ContinuationHeader::kStorageBytes);

[[nodiscard]] std::uint64_t next_continuation_binding() noexcept;

struct ContinuationLayout {
    std::size_t recurrence = 0, ple = 0, logits = 0, ring = 0, taps = 0, mtp_hidden = 0,
                open_block = 0, bytes = 0;
    bool mtp = false; // the lane's committed MTP hidden state precedes the open block
    // The image ends with the QSA ring entries of the frontier's unsealed block: room for
    // three slots of every pool layer, of which frontier % 4 are represented.
    ContinuationLayout(std::size_t conv_bytes, std::size_t recurrence_bytes, bool ring_active,
                       bool mtp_active = false);
};

} // namespace ninfer::targets::qwen4
