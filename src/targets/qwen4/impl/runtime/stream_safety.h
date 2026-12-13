#pragma once

#include "core/runtime_hip_error.h"

#include <cstdio>
#include <cstdlib>

namespace ninfer::targets::qwen4 {

// This Program borrows the model and device. A failed drain cannot safely unwind into their
// destructors, let alone release the graph and DMA frames. Use the same process-teardown
// policy as the expert uploader; do not attempt row-local recovery on a lost stream.
inline void drain_or_abort(hipStream_t stream) noexcept {
    const auto status = hipStreamSynchronize(stream);
    if (status == hipSuccess) return;
    std::fprintf(stderr,
                 "Qwen4: cannot establish stream completion (%s); terminating before "
                 "releasing live graph operands or DMA buffers\n",
                 hipGetErrorString(status));
    std::abort();
}

} // namespace ninfer::targets::qwen4
