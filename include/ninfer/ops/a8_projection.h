#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops {

// Lossy form of the row-scaled FP8 A16 projection for wide prefill panels: BF16 x[K,T] is rounded
// once to E4M3FN with one FP32 scale a token (its largest magnitude maps to 448), and FP8 x FP8
// products accumulate in FP32. Operands, outputs and aliasing are those of the A16 projection, with
// BF16 outputs only; K is 2048 or 4096. scratch holds the rounded input, 256-byte aligned and
// disjoint from every operand, for the duration of the enqueued work.
inline constexpr int kA8ProjectionMinTokens = 1024; // narrower panels keep the A16 projection

[[nodiscard]] std::size_t a8_projection_workspace_bytes(std::int32_t tokens, std::int32_t columns);
void a8_projection(const Tensor& x, const Weight& w, std::span<const Tensor> outputs,
                   DeviceSpan scratch, hipStream_t stream);

} // namespace ninfer::ops
