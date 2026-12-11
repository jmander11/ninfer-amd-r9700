#pragma once

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace ninfer::targets::qwen4 {

class RuntimeHipError : public std::runtime_error {
public:
    RuntimeHipError(hipError_t status, const char* operation)
        : std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status)), code(status) {}
    hipError_t code;
};

// Unlike HIP_CHECK (fatal), submission APIs here can fail before enqueueing work.
inline void check_hip(hipError_t status, const char* operation) {
    if (status == hipSuccess) return;
    (void)hipGetLastError();
    throw RuntimeHipError(status, operation);
}

// This Program borrows the model and device. A failed drain cannot safely unwind into their
// destructors, let alone release the graph and DMA frames. Use the same process-teardown
// policy as the expert uploader; do not attempt row-local recovery on a lost stream.
inline void drain_or_abort(hipStream_t stream) noexcept {
    const auto status = hipStreamSynchronize(stream);
    if (status == hipSuccess) return;
    std::fprintf(stderr, "Qwen4: cannot establish stream completion (%s); terminating before "
                         "releasing live graph operands or DMA buffers\n", hipGetErrorString(status));
    std::abort();
}

} // namespace ninfer::targets::qwen4
