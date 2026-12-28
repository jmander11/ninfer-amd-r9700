#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <hip/hip_runtime.h>

namespace ninfer::ops {

/**
 * A 4-bit copy of a row-scaled FP8 output head for speculative proposals.
 *
 * draft_head_q4_build rounds every row of an F8E4M3_ROW_F32S [N,2048] head to 15 uniform levels
 * of its own largest magnitude and stores N x 1024 code bytes and N FP32 scales in `storage`.
 *
 * draft_head_q4 writes BF16 logits [N,T] for 1 <= T <= 16 columns of BF16 hidden states
 * [2048,T]: first from the 4-bit codes and hidden states rounded to 8 bits, then, in every
 * column, exactly (FP32 sum of the FP8 weights times the BF16 hidden state) for up to 256 rows
 * below `eligible_rows` whose approximate logit lies within `margin` of that column's largest.
 * Rows outside that set keep the approximate value, so the result is for proposals only: a
 * consumer that needs the model's logits must use linear().
 *
 * `scratch` holds draft_head_q4_scratch_bytes() and is owned by the caller across the call's
 * queued kernels. No host readback, no allocation; graph capture safe.
 */
[[nodiscard]] std::size_t draft_head_q4_storage_bytes(const Weight& head);
[[nodiscard]] std::size_t draft_head_q4_scratch_bytes();
void draft_head_q4_build(const Weight& head, DeviceSpan storage, hipStream_t stream);
void draft_head_q4(const Tensor& hidden, const Weight& head, DeviceSpan storage, int eligible_rows,
                   float margin, Tensor& logits, DeviceSpan scratch, hipStream_t stream);

} // namespace ninfer::ops
