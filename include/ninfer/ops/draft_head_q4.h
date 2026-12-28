#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <cstddef>
#include <hip/hip_runtime.h>

namespace ninfer::ops {

inline constexpr int kDraftHeadQ4Candidates = 16;

/**
 * A 4-bit or 2-bit copy (`bits`, the same in every call on one storage) of a row-scaled FP8 output
 * head for speculative proposals.
 *
 * draft_head_q4_build rounds every row of an F8E4M3_ROW_F32S [N,2048] head to 15 uniform levels
 * of its own largest magnitude and stores N x 1024 code bytes and N FP32 scales in `storage`.
 *
 * With 2 bits a weight takes one of the four levels -3, -1, 1, 3 times a step fitted to the row, in
 * N x 512 code bytes.
 *
 * draft_head_q4 writes BF16 logits [N,T] for 1 <= T <= 16 columns of BF16 hidden states
 * [2048,T]: first from the codes and hidden states rounded to 8 bits, then, in every
 * column, exactly (FP32 sum of the FP8 weights times the BF16 hidden state) for up to 256 rows
 * below `eligible_rows` whose approximate logit lies within `margin` of that column's largest.
 * Rows outside that set keep the approximate value, so the result is for proposals only: a
 * consumer that needs the model's logits must use linear().
 *
 * draft_head_q4_argmax also writes, per column, the row with the largest re-scored logit to
 * I32 `ids` [T] (lowest row on ties). With more than 256 rows inside `margin` it is the largest
 * of the 256 that were re-scored.
 *
 * draft_head_q4_sample draws `ids` instead and records the proposal for speculative acceptance.
 * Column j belongs to request j: its temperature is configs[j].temperature, or
 * configs[j].draft_temperature for a p-less request. Above zero, the up to 16 leading re-scored
 * rows are softmax-normalized at that temperature and one is drawn by inverse CDF in rank order
 * with the uniform of dflash2_path_select (seed, positions[j] + 1, hop); otherwise the pick is
 * the argmax. selector_ids / selector_q receive, at j * selector_stride, the 16 rows and their
 * probabilities (one-hot for a greedy pick); entries beyond the rows found name distinct other
 * rows with probability zero. positions is I32 [T]; configs is device-resident.
 *
 * `scratch` holds draft_head_q4_scratch_bytes() and is owned by the caller across the call's
 * queued kernels. No host readback, no allocation; graph capture safe.
 */
[[nodiscard]] std::size_t draft_head_q4_storage_bytes(const Weight& head, int bits);
[[nodiscard]] std::size_t draft_head_q4_scratch_bytes();
void draft_head_q4_build(const Weight& head, DeviceSpan storage, int bits, hipStream_t stream);
void draft_head_q4(const Tensor& hidden, const Weight& head, DeviceSpan storage, int bits,
                   int eligible_rows, float margin, Tensor& logits, DeviceSpan scratch,
                   hipStream_t stream);
void draft_head_q4_argmax(const Tensor& hidden, const Weight& head, DeviceSpan storage, int bits,
                          int eligible_rows, float margin, Tensor& logits, Tensor& ids,
                          DeviceSpan scratch, hipStream_t stream);
void draft_head_q4_sample(const Tensor& hidden, const Weight& head, DeviceSpan storage, int bits,
                          int eligible_rows, float margin, Tensor& logits, Tensor& ids,
                          const SamplingConfig* configs, const Tensor& positions, int hop,
                          std::int32_t* selector_ids, float* selector_q, int selector_stride,
                          DeviceSpan scratch, hipStream_t stream);

} // namespace ninfer::ops
