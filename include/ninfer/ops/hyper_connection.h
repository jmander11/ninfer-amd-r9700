#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kHyperConnectionStreams = 4;

struct HyperConnectionGeometry {
    std::int32_t hidden;
    std::int32_t rank;

    [[nodiscard]] constexpr std::int32_t flat() const noexcept {
        return hidden * kHyperConnectionStreams;
    }

    [[nodiscard]] constexpr bool
    operator==(const HyperConnectionGeometry&) const noexcept = default;
};

// The only registered geometry (H = 2048, F = 4H = 8192, rank = 256).
inline constexpr HyperConnectionGeometry kQwen4HyperConnection{2048, 256};

struct HyperConnectionWeights {
    Tensor norm;  // BF16 [F], zero-centered (gamma = 1 + norm).
    Weight down;  // [rank,F] (output rows, input columns).
    Weight up;    // [F,rank]. Both matrices use F8E4M3_ROW_F32S / RowScaled.
    Tensor write; // BF16 [F,4]; null data means final read, with no write projection.
};

/**
 * Op: hyper_connection_broadcast
 *
 * residual[d,i,t] = embedding[d,t] exactly for BF16 [H,T] -> BF16 [H,4,T]. Tensor
 * axes are fastest first; the four streams are consecutive within each token. T > 0.
 * Views are contiguous, 16-byte aligned, device-resident and disjoint. No scratch.
 * All HC entries enqueue on stream, are capturable with fixed views/addresses, and
 * reject invalid descriptors before submitting any work.
 */
void hyper_connection_broadcast(const Tensor& embedding, Tensor& residual, hipStream_t stream);

// High-water scratch from a 256-byte-aligned cursor for all 1 <= T <= max_tokens.
// Throws std::invalid_argument for an unregistered geometry or nonpositive max_tokens.
[[nodiscard]] std::size_t hyper_connection_read_workspace_bytes(HyperConnectionGeometry geometry,
                                                                std::int32_t max_tokens);

/**
 * Op: hyper_connection_read
 *
 * Per token, from BF16 residual [H,4,T], normalize each stream independently:
 *   z[i,d] = residual[d,i,t] / sqrt(mean_d(residual[d,i,t]^2) + 1e-6) * (1 + norm[i*H+d])
 *   u = SiLU(down @ flatten(z) / 4)
 *   g = reshape(sigmoid(up @ u), [4,H])
 *   x[d,t] = BF16(sum_i(g[i,d] * z[i,d]) / 4)
 *   write_scale[i,t] = 2 * sigmoid((write @ flatten(z))[i] / 4)  (only if write is present)
 * Matrices represent E4M3FN codes times their FP32 row multiplier, with unpadded row-major
 * codes and the scales following the code plane. The math targets FP32 intermediate
 * accuracy; projection staging is private and qualified against the represented-input
 * FP64 oracle. The admitted finite domain has |residual| <= 2^58, |norm| <= 2^47 and
 * |write| <= 2^9. These bounds keep the FP32 square sums and the down/write dots
 * formed before inverse RMS in range (absolute sums per stream <= 2^127 and < 2^126,
 * respectively). Down preactivations and compact unscaled up dots must fit FP32.
 * For relative accuracy of WMMA's scaled FP16 split, each nonzero gate-significant
 * |u[r]| must be >= 2^-28 * max(max_j |u[j]|, 1e-30) per token. Smaller terms are subject
 * to an absolute error floor (in u units, half a scaled FP16 subnormal quantum) and
 * must not materially affect the up gates at that error. These are caller bounds,
 * not device checks. Near-cancelling dots are not guaranteed relative accuracy.
 * Nonfinite splitting preserves IEEE propagation: an infinite/NaN term is passed
 * once, not subtracted from itself (e.g. SiLU(+Inf) is +Inf, SiLU(-Inf) is NaN,
 * and a zero code times an infinite latent yields NaN).
 * x is BF16 [H,T], write_scale FP32 [4,T]. When write.data is null, write_scale is ignored.
 * All used views are contiguous, 16-byte aligned, device-resident and pairwise disjoint.
 * T > 0. Caller provides the queried scratch; suballocations are scoped to the call and
 * may be reused in stream order. Inputs remain unchanged.
 */
void hyper_connection_read(const Tensor& residual, const HyperConnectionWeights& weights, Tensor& x,
                           Tensor& write_scale, WorkspaceArena& workspace, hipStream_t stream);

/**
 * Op: hyper_connection_inject
 *
 * residual_out[d,i,t] = BF16(residual[d,i,t] + write_scale[i,t] * block_output[d,t]),
 * with FP32 multiply-add and one BF16 rounding. residual and residual_out are BF16 [H,4,T]
 * and may alias exactly or be disjoint. block_output is BF16 [H,T], write_scale FP32 [4,T];
 * neither may overlap residual_out. T > 0. All views are contiguous, 16-byte aligned and
 * device-resident. No scratch.
 */
void hyper_connection_inject(const Tensor& residual, const Tensor& block_output,
                             const Tensor& write_scale, Tensor& residual_out, hipStream_t stream);

inline constexpr std::size_t kHyperConnectionChainBytes = 256;

/**
 * Op: hyper_connection_inject_read
 *
 * In-place hyper_connection_inject(residual, block_output, write_scale) followed by
 * hyper_connection_read(residual, weights, x, write_scale), with bitwise the same results.
 * write_scale supplies the inject scales and then receives the read's scales (it is left
 * unchanged when weights.write is null). Between 3 and 96 tokens both run as one launch.
 * chain is kHyperConnectionChainBytes of device storage, zero before its first use and
 * owned by these calls; one stream may use it at a time. Views are as for the two Ops,
 * and residual, block_output, x, write_scale and chain are pairwise disjoint.
 */
void hyper_connection_inject_read(Tensor& residual, const Tensor& block_output,
                                  const HyperConnectionWeights& weights, Tensor& x,
                                  Tensor& write_scale, DeviceSpan chain, WorkspaceArena& workspace,
                                  hipStream_t stream);

} // namespace ninfer::ops
