#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/moe_expert_record.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kMoeMaxTokens = 16384;

enum class MoeActivationProfile : std::uint8_t { A16 };

/** Weights of one layer. Shapes below use Tensor order (first axis contiguous). */
struct MoeExpertBank {
    // I64 [256] device table of U64 address bits, one 256-byte aligned device address per
    // expert (VRAM or mapped pinned host). Only selected experts need valid entries. The
    // resident NVFP4G16 codec has tag zero, so no transformation of the address is needed.
    Tensor expert_table;
    // FP32 [3,256], in gate, up, down order per expert. These multiply the respective
    // matrices decoded from moe-expert-tiles-v1 (moe_expert_record.h).
    Tensor matrix_scales;
    // The shared expert uses the canonical row-scaled FP8 Linear payloads. Its row
    // multipliers carry the whole scale (no separate, unit matrix multiplier plane).
    Weight shared_gate;
    Weight shared_up;
    Weight shared_down;
};

/** Scratch high-water bytes from a 256-byte aligned cursor for T in [min_tokens,max_tokens]. */
[[nodiscard]] std::size_t moe_experts_workspace_capacity_bytes(const MoeGeometry& geometry,
                                                               std::int32_t min_tokens,
                                                               std::int32_t max_tokens,
                                                               MoeActivationProfile profile);

/** Scratch high-water bytes for T in [1,max_tokens]. */
[[nodiscard]] inline std::size_t
moe_experts_workspace_capacity_bytes(const MoeGeometry& geometry, std::int32_t max_tokens,
                                     MoeActivationProfile profile) {
    return moe_experts_workspace_capacity_bytes(geometry, 1, max_tokens, profile);
}

/**
 * Op: moe_experts
 *
 * For a token x_t, let E(x_t) = D (SiLU(G x_t) * (U x_t)), where
 * SiLU(z) = z / (1 + exp(-z)) and * is elementwise.
 * The routed sum is sum_j route_weights[j,t] * E_{expert_ids[j,t]}(x_t).
 * Add shared_scale[t] * E_shared(x_t) and round the result to BF16. G,U are [512,2048]
 * and D is [2048,512] (rows, K), with the represented values defined by MoeExpertBank.
 *
 * Shapes: x, y BF16 [2048,T], expert_ids I32 [8,T], route_weights FP32 [8,T],
 * shared_scale FP32 [T], 1 <= T <= 16384. The eight ids per token must be distinct
 * and within [0,256). The A16 implementation uses the represented BF16 x, rounds
 * SiLU(g)*u once to BF16 for the down projection, and uses FP32 accumulation, scales,
 * SiLU and route weighting. Contributions are rounded to FP32 for T <= 48 and BF16
 * for wider calls (implementation precision, not semantic casts). Each token then
 * sums them in slot order, shared last, without float atomics or cross-token dependence.
 *
 * Tensor operands are contiguous and 16-byte aligned. Output and workspace are disjoint
 * from each other and all inputs (including the addressed records). The Op writes only y
 * and caller-owned workspace, reused in stream order; the scope is released on return.
 * Host descriptor and alias errors are rejected before any work is enqueued.
 * Asynchronous on stream and graph-capturable at fixed shapes and addresses. Device table
 * entries, routes and other inputs may vary between replays, not while being consumed.
 */
void moe_experts(const Tensor& x, const Tensor& expert_ids, const Tensor& route_weights,
                 const Tensor& shared_scale, const MoeExpertBank& bank,
                 MoeActivationProfile profile, Tensor& y, WorkspaceArena& workspace,
                 hipStream_t stream);

} // namespace ninfer::ops
