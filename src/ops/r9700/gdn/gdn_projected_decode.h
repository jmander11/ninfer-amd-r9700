#pragma once

#include "core/tensor.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime_api.h>

namespace ninfer::ops::r9700::gdn {

inline constexpr int kInputRows  = 2048;
inline constexpr int kKeyRows    = 16 * 128;
inline constexpr int kValueRows  = 32 * 128;
inline constexpr int kChannels   = 2 * kKeyRows + kValueRows;
inline constexpr int kParentRows = kChannels + kValueRows;

// Prevalidated convolution operands for a single physical column. Snapshot writes to
// the pool; record writes only the projected column. Prefill uses implicit slot zero.
struct ProjectedDecode {
    const hip_bfloat16* taps;
    const hip_bfloat16* histories;
    hip_bfloat16* snapshots;
    hip_bfloat16* record;
    const int* valid;
    const int* initial;
    const int* destination;
    int slots;
};

void fp8_projected_decode(const Tensor& x, const Weight& weight, const Tensor& q, const Tensor& k,
                          const Tensor& v, const Tensor& z, ProjectedDecode conv,
                          hipStream_t stream);

} // namespace ninfer::ops::r9700::gdn
