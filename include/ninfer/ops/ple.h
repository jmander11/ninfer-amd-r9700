#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr int kPleHeads       = 16;
inline constexpr int kPleRowWidth    = 128;
inline constexpr int kPleRecordBytes = 2 + kPleRowWidth;
inline constexpr int kPleHidden      = kPleHeads * kPleRowWidth;
inline constexpr int kPleStreams     = 4;
inline constexpr int kPleChannels    = kPleStreams * kPleHidden;
inline constexpr int kPleTaps        = 4;
inline constexpr int kPleDilation    = 3;
inline constexpr int kPleHistory     = (kPleTaps - 1) * kPleDilation;

// U8 [130,16,T] (little-endian binary16 scale then 128 signed int8 codes per record) to
// BF16 [2048,T] in head order: BF16_rne(scale * code). Contiguous, disjoint; rows aligned
// to two bytes, output to 16. T >= 1. No scratch. Asynchronous and graph-capturable.
void ple_decode_rows(const Tensor& rows, Tensor& embedding, hipStream_t stream);

struct PleWeights {
    Tensor norm_key;   // BF16 [8192], offset RMSNorm weights (gamma = 1 + weight).
    Tensor norm_query; // BF16 [8192], same convention.
    Tensor norm_conv;  // BF16 [8192], same convention.
    Tensor conv;       // BF16 [4,8192], taps fastest, oldest to newest.
};

[[nodiscard]] std::size_t ple_inject_workspace_bytes(std::int32_t max_tokens);

/**
 * Inject PLE into BF16 residual [2048,4,W,B], with FP32 key [8192,W,B] and value [2048,W,B]
 * from the decoded embedding's BF16 projections. W >= 1, 1 <= B <= 12. Inside each stream
 * (width 2048), apply independent offset RMSNorm (epsilon 1e-6) to key and residual. Let s be
 * their dot / sqrt(2048), g = sign(s) * sqrt(max(abs(s),1e-6)), G = sigmoid(g) * value.
 * The represented convolution input C is BF16_rne(offset_RMSNorm(G)). Compute the depthwise
 * convolution of C with dilation 3, using the old history for negative positions, then write
 * BF16_rne(residual + (G + SiLU(conv))).
 *
 * All tensors contiguous; floats/weights/history/residual aligned to 16 bytes; selectors aligned
 * to four bytes. Writable tensors disjoint from all other operands and workspace. History is
 * BF16 [9,8192,S], positions fastest, oldest first. For each batch row, update only its valid
 * prefix (I32 [B] in [0,W], or empty for all valid); padding changes neither residual nor state.
 * Valid rows have in-range device I32 slot selectors. ple_inject reads and replaces distinct
 * slots with the last nine convolution inputs through each row's valid prefix. The snapshot
 * variant (W <= 16) partitions S into equal banks of snapshot_slots_per_lane > W slots.
 * Rows must name committed slots in distinct banks. The state through valid column j is staged
 * at offset (initial_offset + j + 1) modulo the bank size, so no snapshot can overwrite the
 * committed slot or touch another lane's bank. Only at resolution does the caller select the
 * accepted state; zero acceptance keeps the original selector.
 *
 * Caller owns the device selector values and workspace lifetime. No device allocation, host
 * synchronization, or host-side read of the selectors; fixed-address HIP graph capture is valid.
 */
void ple_inject(Tensor& residual, const Tensor& key_projection, const Tensor& value_projection,
                const PleWeights& weights, Tensor& conv_states, const Tensor& valid_columns,
                const Tensor& state_slots, WorkspaceArena& workspace, hipStream_t stream);

void ple_inject_snapshot(Tensor& residual, const Tensor& key_projection,
                         const Tensor& value_projection, const PleWeights& weights,
                         Tensor& conv_states, const Tensor& valid_columns,
                         const Tensor& initial_state_slots, std::int32_t snapshot_slots_per_lane,
                         WorkspaceArena& workspace, hipStream_t stream);

} // namespace ninfer::ops
