#pragma once

#include "core/tensor.h"
#include "ninfer/ops/qsa.h"

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * Op: qwen4_mtp_hidden_norm
 *
 * The MTP stem pairs the token at a position with the hidden state one position earlier. For
 * each output column t in [first, first + count) of a W-wide, B-row panel (column t = w + W b):
 *   src = w == 0 ? lead[:, :, lead_slots ? lead_slots[b] : b] : residual[:, :, t - 1]
 *   out[d,i,t - first] = BF16(src[d,i] * inv * (1 + weight[i H + d]))
 * with inv = 1 / sqrt(mean(src^2) + eps) over stream i, FP32 sums. residual is BF16 [H,4,W B] and
 * may be null when W == 1; lead is BF16 [H,4,B]; weight is BF16 [4 H]; out is BF16 [H,4,count]. H =
 * 2048. Views are contiguous, 16-byte aligned and out is disjoint from the inputs. No scratch;
 * asynchronous and graph-capturable.
 */
void qwen4_mtp_hidden_norm(const Tensor& residual, const Tensor& lead, const Tensor* lead_slots,
                           const Tensor& weight, std::int32_t width, std::int32_t first, float eps,
                           Tensor& out, hipStream_t stream);

/**
 * Op: qwen4_mtp_embedding_norm
 *
 * out[d,t] = BF16(x[d,t] * inv_t * (1 + weight[d])), inv_t = 1 / sqrt(mean_d(x[d,t]^2) + eps),
 * for BF16 x and out [H,T] and BF16 weight [H]: rmsnorm with unit offset at H = 2048, with the
 * square sum reduced in parallel. out is disjoint from the inputs. No scratch.
 */
void qwen4_mtp_embedding_norm(const Tensor& x, const Tensor& weight, float eps, Tensor& out,
                              hipStream_t stream);

/**
 * Op: qwen4_mtp_stem_add
 *
 * out[d,i,t] = BF16(hidden[d,i,t] + embedding[d,t]) with one FP32 addition, for BF16 hidden
 * and out [H,4,T] and BF16 embedding [H,T]. out may alias hidden exactly. No scratch.
 */
void qwen4_mtp_stem_add(const Tensor& hidden, const Tensor& embedding, Tensor& out,
                        hipStream_t stream);

/**
 * Op: qwen4_mtp_draft_panels
 *
 * Derives the single-column append panels of `steps` serial draft steps from the staged lane
 * controls of the round that will verify them. Step j of row b is live while j + 1 is below the
 * round's max_append: it gets slot and all three positions first_position + j and a control
 * with that first position and max_append 1. A dead step gets slot -1 and max_append 0.
 * slots is I32 [B,steps], positions I32 [3 B,steps] (step j's [1,3,B] panel is contiguous) and
 * lanes [steps][B]. No scratch; asynchronous and graph-capturable.
 */
void qwen4_mtp_draft_panels(const QsaAppendLane* round, std::int32_t rows, std::int32_t steps,
                            Tensor& slots, Tensor& positions, QsaAppendLane* lanes,
                            hipStream_t stream);

} // namespace ninfer::ops
