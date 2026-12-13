#pragma once

#include <hip/hip_runtime.h>

#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer {

class RuntimeHipError : public std::runtime_error {
public:
    RuntimeHipError(hipError_t status, std::string_view operation)
        : std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status)),
          code(status) {}

    const hipError_t code;
};

// Use on paths that can fence submitted work before releasing its operands.
inline void check_hip(hipError_t status, const char* operation) {
    if (status == hipSuccess) return;
    (void)hipGetLastError();
    throw RuntimeHipError(status, operation);
}

} // namespace ninfer
