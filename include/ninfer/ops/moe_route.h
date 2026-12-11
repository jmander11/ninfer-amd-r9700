#pragma once

#include "core/tensor.h"
#include "ninfer/ops/moe_expert_record.h"

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace ninfer::ops {

/**
 * Op: moe_route
 *
 * For each token, select the eight greatest logits from rows [0,256), in descending
 * order, ties to the lower expert index. With selected logits v, weight_j is
 * exp(v_j - v_0) / sum_i exp(v_i - v_0) (equivalently softmax over all experts and
 * renormalize the selected eight). shared_scale = sigmoid(logits[256]); rows 257..287
 * are ignored. The BF16 control projection is a separate Op; its FP32 result is read here.
 *
 * Shapes: logits FP32 [288,T], expert_ids I32 [8,T], route_weights FP32 [8,T],
 * shared_scale FP32 [T]. T is positive. Logits to be read are finite. With a nonempty
 * valid_columns I32 [B], T = B*packed_width and each row b has 1..packed_width valid
 * columns, as specified by valid_columns[b] on the device. Each padding column repeats
 * the route (including shared_scale) of its row's last valid column, ignoring its own
 * logits. Empty valid_columns requires packed_width == 1 and routes all columns as valid.
 *
 * Exact ids, FP32 weights and scale. Operands are contiguous, 16-byte aligned and
 * pairwise disjoint. No workspace. Asynchronous and graph-capturable on stream for
 * fixed shapes and addresses, including when valid_columns changes on replay.
 */
void moe_route(const Tensor& logits, Tensor& expert_ids, Tensor& route_weights,
               Tensor& shared_scale, const Tensor& valid_columns, std::int32_t packed_width,
               hipStream_t stream);

/**
 * Op: moe_route_count
 *
 * Add one, modulo 2^64, to route_counts[e,layer] for each distinct e in expert_ids;
 * repeated ids (including packed padding repeats) count once. Leave all other entries
 * unchanged. expert_ids I32 [8,T] contains ids in [0,256), 0 < 8*T < 2^31;
 * route_counts I64 [256,L], 0 <= layer < L. Operands are contiguous, 16-byte aligned
 * and disjoint. No workspace. Asynchronous and graph-capturable on stream. Calls sharing
 * counters are ordered by the caller.
 */
void moe_route_count(const Tensor& expert_ids, Tensor& route_counts, std::int32_t layer,
                     hipStream_t stream);

} // namespace ninfer::ops
