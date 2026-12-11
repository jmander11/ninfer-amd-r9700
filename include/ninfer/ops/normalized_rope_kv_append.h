#pragma once

#include "ninfer/ops/kv_cache_append_prefix.h"

namespace ninfer::ops {

/**
 * Normalize and rotate represented DFlash2 K, and append selected K/V prefixes to its BF16 ring.
 * fused_kv is contiguous BF16 [2048,W*B], containing K[128,8] then V[128,8] per column.
 * positions is contiguous device I32 [W,B]; counts and lanes are contiguous device I32 [B].
 * key_norm is contiguous BF16 [128], eps is positive and finite. For every i < counts[b],
 * K = BF16(RoPE(RMSNorm(raw K, key_norm, eps), positions[i,b], theta=1e7));
 * V is copied exactly. RMS uses plain gains. The oracle evaluates normalization and rotation
 * naively in FP64 from represented public inputs. The native implementation retains BF16
 * normalization staging; that private arithmetic profile is checked against the same oracle.
 * Cyclic storage and caller promises are those of kv_cache_append_prefix: 2048 slots, D128/H8,
 * B1..8, sequential nonnegative positions, distinct selected lanes, at most one ring of writes.
 * Rejected rows and every other cache byte remain unchanged. Inputs and cache planes are disjoint.
 * No transient workspace, allocation, frontier publication or growing-cache state.
 */
void normalized_rope_kv_append(const Tensor& fused_kv, const Tensor& key_norm,
                               const Tensor& positions, const Tensor& counts, const Tensor& lanes,
                               float eps, KVCacheAppendPrefixExecutionEnvelope envelope,
                               const CyclicKVCacheLayerView& cache, hipStream_t stream);

// Qwen4 variant: separate contiguous K and V [128,2,W,B], B<=12,
// W<=2048, fixed theta 1e7 and window 2048. Same prefix/state contract.
void normalized_rope_kv_append(const Tensor& k, const Tensor& v, const Tensor& key_norm,
                               const Tensor& positions, const Tensor& counts, const Tensor& lanes,
                               float eps, KVCacheAppendPrefixExecutionEnvelope envelope,
                               const CyclicKVCacheLayerView& cache, hipStream_t stream);

// Qwen4 proposal front: BF16 [2560,W*B] fused Q|K|V, plain Q and K
// RMS at D=128, full NeoX with theta 1e7 at I32 [W*B] positions, then
// publish contiguous Q [128,16,W*B] and K/V [128,2,W*B]. V is exact.
// No workspace; all tensors are disjoint; 1<=W*B<=96.
void qwen4_dflash_qkv_norm_rope(const Tensor& fused, const Tensor& q_norm, const Tensor& k_norm,
                                const Tensor& positions, float eps, Tensor& q, Tensor& k,
                                Tensor& v, hipStream_t stream);

} // namespace ninfer::ops
