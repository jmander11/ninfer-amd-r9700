#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

namespace ninfer::ops {

/**
 * Bias-free projection y[n,t] = sum_k(w[n,k] * x[k,t]) from represented BF16 inputs.
 * x has Tensor extents {2048,T}, w {2048,N} (one contiguous row per output), and y {N,T}.
 * For 1 <= T <= 16384, N is 64 (GDN a|b), 288 (router), 8192 or 2048 (PLE K/V), all
 * with FP32 output; or 512 or 128 (index Q/K), with round-to-nearest-even BF16 output.
 * The dot product accumulates in FP32; the FP32 outputs have no intermediate BF16 cast.
 * All tensors are contiguous and 16-byte aligned. y is disjoint from x and w.
 * No workspace, mutation of inputs or host synchronization.
 */
void bf16_projection(const Tensor& x, const Tensor& w, Tensor& y, hipStream_t stream);

} // namespace ninfer::ops
