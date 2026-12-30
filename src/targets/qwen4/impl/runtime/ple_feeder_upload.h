#pragma once

#include "core/arena.h"
#include "targets/qwen4/impl/runtime/ple_feeder.h"

#include <array>

namespace ninfer::targets::qwen4 {

// GPU side of the feeder. O_DIRECT pages and worker outputs are ordinary RAM; only these
// startup-owned frames are HIP/GTT. Each frame's last H2D fences CPU reuse and destruction.
// Construct after DeviceContext. Calls are on the feeder's owner thread, outside graph capture.
class PleRowUploads {
public:
    explicit PleRowUploads(std::int32_t max_part_tokens);

    // Consumes staging only; this does not launch PLE or publish either frontier.
    void upload(PleRowFeeder& feeder, std::int32_t part, Tensor& rows, hipStream_t stream);

private:
    struct Frame {
        explicit Frame(std::size_t bytes);
        ~Frame();
        Frame(const Frame&)            = delete;
        Frame& operator=(const Frame&) = delete;
        PinnedHostBuffer bytes;
        hipEvent_t done = nullptr;
    };

    std::array<Frame, 2> frames_;
    std::size_t next_ = 0;
};

} // namespace ninfer::targets::qwen4
