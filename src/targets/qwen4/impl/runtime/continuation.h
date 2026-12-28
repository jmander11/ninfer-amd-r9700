#pragma once

#include "core/arena.h"
#include "targets/qwen4/impl/config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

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

// Checkpoint images in pinned host memory. A save packs the lane into a device staging slot on
// the compute stream, with the same device copies as a device image, and a private stream
// drains the slot to the image behind the save's fence, so the bus transfer does not hold the
// compute stream. A slot is repacked only after its drain, and an image is handed out only
// after the drains into it; both wait on the host. Owner thread only, outside graph capture.
class HostCheckpoints {
public:
    static constexpr std::size_t kStagingSlots = 2;

    // `staging` holds kStagingSlots images and outlives this object.
    HostCheckpoints(std::size_t images, std::size_t image_bytes, DeviceSpan staging,
                    hipStream_t compute);
    ~HostCheckpoints();
    HostCheckpoints(const HostCheckpoints&)            = delete;
    HostCheckpoints& operator=(const HostCheckpoints&) = delete;

    [[nodiscard]] std::size_t bytes() const noexcept { return host_.size(); }

    // The image, complete in host memory and with no write to it in flight.
    [[nodiscard]] std::span<std::byte> settled(std::size_t image);
    // The device slot of the next save, free of its earlier drain.
    [[nodiscard]] std::span<std::byte> begin_save();
    // After the save's copies into that slot were enqueued on the compute stream.
    void finish_save(std::size_t image);

private:
    struct Slot {
        hipEvent_t packed = nullptr, drained = nullptr;
        std::size_t image = 0;
        bool pending      = false; // `drained` covers a drain into `image`
    };

    void wait(Slot&);

    const std::size_t images_, image_bytes_;
    const DeviceSpan staging_;
    const hipStream_t compute_;
    PinnedHostBuffer host_;
    hipStream_t drain_ = nullptr;
    std::array<Slot, kStagingSlots> slots_{};
    std::size_t next_ = 0;
};

} // namespace ninfer::targets::qwen4
