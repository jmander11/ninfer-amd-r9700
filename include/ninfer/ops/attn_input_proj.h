#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

namespace ninfer::ops {

// Qwen4 A16 attention projection: BF16 x[2048,T] times a row-scaled E4M3FN parent
// [9216,2048] (FP32 row multipliers). The physical row order is Q4096 | K512 |
// gate4096 | V512. Stores directly to four separate contiguous BF16 matrices.
// Gate contains raw logits; its consumer applies sigmoid after attention. Indexer Q/K
// projections are separate bf16_projection calls. No scratch; 1 <= T <= 16384.
void attn_input_proj(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                     Tensor& k, Tensor& v, hipStream_t stream);

} // namespace ninfer::ops
