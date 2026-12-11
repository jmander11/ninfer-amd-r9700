#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

namespace ninfer::ops {

/**
 * Depthwise causal width-4 convolution followed by SiLU. Let u[c,-3..-1] be the three values in
 * the input state and u[c,t]=x[c,t] for t>=0. Then
 *
 *   ideal[c,t] = SiLU(sum_{j=0..3} weight[c,j] * u[c,t-3+j]).
 *
 * `x` and `out` are contiguous BF16 [C,T], `weight` is contiguous BF16 [C,4], and a state is
 * contiguous BF16 [C,3] ordered oldest to newest. The supported Qwen3.8 geometry is C=10240 and
 * T may be any positive value. The oracle evaluates `ideal` naively in FP64 from
 * the represented inputs. The BF16 output is promoted and compared directly with that result;
 * output storage rounding belongs to the Op's numerical criterion, not the oracle. Kernel
 * accumulator and staging precision are implementation choices. Input, weight, output, and state
 * storage do not overlap except for the explicitly allowed exact alias between state input and
 * state output. No caller workspace is used. Execution is ordered on a non-null HIP stream.
 */

// Reads conv_state as the initial window and replaces it with the final three values after x.
void causal_conv1d_silu(const Tensor& x, const Tensor& weight, Tensor& conv_state, Tensor& out,
                        hipStream_t stream);

// Distinct-state form. conv_state_in and conv_state_out may be disjoint or exactly the same
// storage; conv_state_out receives the trailing width-3 window of concat(conv_state_in,x).
void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                        Tensor& conv_state_out, Tensor& out, hipStream_t stream);

// Qwen4 convolution over projected BF16 Q|K|V [8192,T], with tap-major BF16 weight
// [8192,4] and in-place oldest-first history [8192,3]. Outputs are contiguous BF16
// [2048,T], [2048,T], [4096,T]. The separate projected Z bypasses convolution.
void causal_conv1d_silu_split(const Tensor& x, const Tensor& weight, Tensor& history,
                              Tensor& query, Tensor& key, Tensor& value, hipStream_t stream);

// Batched split form, with columns [W,B] replacing T in x and the outputs (W=1..8, B=1..12).
// Pools are BF16 [8192,3,S], initial_slots and snapshot_bases are device I32 [B]. Each
// valid column j saves its post-column history to snapshot_bases[b]+j. Reservations [base,
// base+W) are disjoint and cannot overwrite other rows' initial slots. For W=1 the slot vectors
// may be identical for in-place decode. valid_columns is I32 [B] in [1,W], or empty for dense
// rows. Invalid-tail outputs are zero. No operands overlap except the slot-vector alias.
void causal_conv1d_silu_split_snapshot(const Tensor& x, const Tensor& weight, Tensor& histories,
                                       const Tensor& valid_columns, const Tensor& initial_slots,
                                       const Tensor& snapshot_bases, Tensor& query, Tensor& key,
                                       Tensor& value, hipStream_t stream);

// Same packed inputs/outputs and initial slots. Reads but never writes the history pool.
// raw_record gets the original Q|K|V BF16 words for each valid column (invalid suffix unchanged),
// ready for gdn_replay_fold. As with snapshot, invalid-tail Q/K/V outputs are zero.
void causal_conv1d_silu_split_record(const Tensor& x, const Tensor& weight, const Tensor& histories,
                                     const Tensor& valid_columns, const Tensor& initial_slots,
                                     Tensor& raw_record, Tensor& query, Tensor& key, Tensor& value,
                                     hipStream_t stream);

} // namespace ninfer::ops
