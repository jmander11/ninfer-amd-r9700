#pragma once

#include "ninfer/ops/qsa.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace ninfer::ops::qsa_detail {

inline void require_tensor(const Tensor& t, DType dtype, std::array<int, 4> shape,
                           std::size_t alignment) {
    if (t.data == nullptr || reinterpret_cast<std::uintptr_t>(t.data) % alignment != 0 ||
        t.dtype != dtype || !t.is_contiguous() || !std::equal(shape.begin(), shape.end(), t.ne)) {
        throw std::invalid_argument("QSA tensor geometry, dtype or alignment is invalid");
    }
}

struct ByteRange {
    std::uintptr_t begin;
    std::size_t bytes;
};

inline ByteRange range(const void* ptr, std::size_t bytes) {
    const auto begin = reinterpret_cast<std::uintptr_t>(ptr);
    if (bytes > UINTPTR_MAX - begin) throw std::invalid_argument("QSA byte range overflows");
    return {begin, bytes};
}

inline ByteRange range(const Tensor& t) { return range(t.data, t.bytes()); }

inline void disjoint(ByteRange a, ByteRange b) {
    if (a.bytes != 0 && b.bytes != 0 && a.begin < b.begin + b.bytes && b.begin < a.begin + a.bytes)
        throw std::invalid_argument("QSA writable range overlaps live storage");
}

inline std::array<ByteRange, 3> panel_inputs(const QsaAppendPanel& panel) {
    return {range(panel.slots), range(panel.positions),
            range(panel.lanes, panel.slots.ne[1] * sizeof(QsaAppendLane))};
}

inline ByteRange result_range(const QsaAppendPanel& panel) {
    return range(panel.results, panel.slots.ne[1] * sizeof(QsaAppendResult));
}

template <std::size_t N>
void check_pool_aliases(const PagedKVPool& pool, const std::array<ByteRange, N>& ranges) {
    const auto check = [&](const Tensor& storage) {
        const auto p = range(storage);
        for (auto r : ranges) disjoint(p, r);
    };
    check(pool.block_tables());
    for (std::size_t i = 0; i < pool.plane_count(); ++i) check(pool.plane(i));
}

// Pool storage and the pool's open-block ring.
template <std::size_t N>
void check_layer_aliases(const PagedKVPool& pool, DeviceSpan ring,
                         const std::array<ByteRange, N>& ranges) {
    check_pool_aliases(pool, ranges);
    const auto r = range(ring.data, ring.bytes);
    for (auto x : ranges) disjoint(r, x);
}

} // namespace ninfer::ops::qsa_detail
