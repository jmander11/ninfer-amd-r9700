#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Qwen4 A16 projection of contiguous BF16 x[2048,T] through the FP8 E4M3FN parent
// [12288,2048] with FP32 row multipliers. Physical order Q2048|K2048|V4096|Z4096.
// Writes two disjoint contiguous BF16 planes qkv[8192,T] and z[4096,T]; no scratch.
// T is in [1,16384]. All calls in this header require a non-null stream. The FP8
// parent and the BF16 activation, output, and projection record bases must be
// 16-byte aligned in every route. Taps, histories, and I32 selectors/counts must
// be naturally aligned.
void gdn_input_proj(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                    hipStream_t stream);

// Scratch for prefill (T) or snapshot (T=W*B), zero at T=1. Record needs no scratch.
// The arena cursor is rewound on return, not the lifetime of the bytes: backing
// storage must stay at a fixed address until enqueued work and, if captured, the
// last graph replay have completed. Reuse of those bytes must be stream-ordered
// with every use, including graph execution.
[[nodiscard]] std::size_t gdn_input_proj_conv_workspace_capacity_bytes(std::int32_t tokens);

// Single-lane prefill: split causal width-four conv + SiLU of projected Q/K/V, with
// BF16 tap-major weights [8192,4] and in-place BF16 oldest-first history [8192,3].
// Outputs are BF16 q[2048,T], k[2048,T], v[4096,T], z[4096,T]; Z bypasses conv.
// Each projected value entering history is BF16-rounded. Scratch follows the lifetime above.
// With an activation workspace the parent projection is the lossy a8_projection.
void gdn_input_proj_conv(const Tensor& x, const Weight& weight, const Tensor& taps, Tensor& history,
                         Tensor& q, Tensor& k, Tensor& v, Tensor& z, WorkspaceArena& workspace,
                         hipStream_t stream, DeviceSpan activation = {});

// Snapshot: [W,B] replaces T in all column operands; W=1..8, B=1..16. Select the
// initial BF16 history from the pool [8192,3,S] by I32 initial_slots[B]. Each valid
// column j writes its post-column history to snapshot_bases[b]+j. Caller reserves
// non-overlapping full width intervals that do not overwrite another row's initial slot.
// W=1 can use the same slot vector for both selectors (in-place decode). valid_columns
// is absent (dense) or I32[B] with counts in [1,W]. Q/K/V are zero past valid; Z is
// projected at every physical column. Operands other than the shared slot vector
// are disjoint from one another and from scratch, which follows the lifetime above.
void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& weight, const Tensor& taps,
                                  Tensor& histories, const Tensor& valid_columns,
                                  const Tensor& initial_slots, const Tensor& snapshot_bases,
                                  Tensor& q, Tensor& k, Tensor& v, Tensor& z,
                                  WorkspaceArena& workspace, hipStream_t stream);

// Same packed chain domain and output contract as snapshot, but reads the initial
// histories without modifying them. Writes the BF16 Q|K|V projections directly into
// record[8192,W,B], for subsequent accepted-prefix replay; invalid suffix is unspecified.
// No scratch and no tree mode (Qwen4 uses a chain).
void gdn_input_proj_conv_record(const Tensor& x, const Weight& weight, const Tensor& taps,
                                const Tensor& histories, const Tensor& valid_columns,
                                const Tensor& initial_slots, Tensor& record, Tensor& q, Tensor& k,
                                Tensor& v, Tensor& z, hipStream_t stream);

} // namespace ninfer::ops
