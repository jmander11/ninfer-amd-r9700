#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

// Qwen4 DFlash weight-only A16 projection. BF16 [K,W*B] -> BF16 [N,W*B],
// column t + W*b. Immutable NVFP4 blockscale-k16-m128x4 weights are decoded
// in the tile; the ideal dot product uses E2M1(code)*E4M3(scale)/divisor.
// Registered (N,K): (2048,10240), (2560,2048), (2048,2048), (12288,2048),
// (2048,6144), (512,2048), (256,2048). 1<=B<=12, 1<=W<=8, or B=1 and
// W<=2048 for context projection. The calculation does not change with B.
// Matrices must be contiguous, 16-byte aligned and the output must not overlap
// the inputs. The caller owns workspace and all operands through stream completion.
// The workspace query covers any width up to max_columns. Only the 96-column
// gate/up route uses scratch: a lossless, temporary BF16 activation tile image.
[[nodiscard]] std::size_t dflash_linear_workspace_capacity_bytes(int n, int max_columns);
void linear_packed_sequences(const Tensor& x, const Weight& w, Tensor& out,
                             WorkspaceArena& workspace, hipStream_t stream,
                             std::int32_t sequence_width);

// Same packed contract, with the original Q|K|V matrix [2560,2048]. Projects
// only its K and V rows directly into disjoint [256,W*B] BF16 outputs.
void linear_kv_projection(const Tensor& x, const Weight& w, Tensor& key, Tensor& value,
                          hipStream_t stream, std::int32_t sequence_width);

} // namespace ninfer::ops
