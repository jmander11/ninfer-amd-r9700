#pragma once

#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail {

struct MoeRange {
    std::uintptr_t start;
    std::uintptr_t end;
};

inline MoeRange moe_range(const void* p, std::size_t bytes, const char* error) {
    const auto start = reinterpret_cast<std::uintptr_t>(p);
    if (start == 0 || start % 16 != 0 || bytes > std::numeric_limits<std::uintptr_t>::max() - start)
        throw std::invalid_argument(error);
    return {start, start + bytes};
}

inline MoeRange moe_tensor(const Tensor& t, DType dtype, int n, int m, const char* error) {
    if (t.dtype != dtype || t.ne[0] != n || t.ne[1] != m || t.ne[2] != 1 || t.ne[3] != 1 ||
        !t.is_contiguous())
        throw std::invalid_argument(error);
    return moe_range(t.data, t.bytes(), error);
}

inline void moe_disjoint(MoeRange a, MoeRange b, const char* error) {
    if (a.start < b.end && b.start < a.end) throw std::invalid_argument(error);
}

} // namespace ninfer::ops::detail
