#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/types.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kDflash2PathSelectTopK = 16;
inline constexpr std::int32_t kDflash2PathSelectRank = 256;
// Qwen4 chain selection also admits D=2048 with a block-scaled NVFP4
// hidden projection [256,2048]; its codebooks remain BF16.
[[nodiscard]] std::size_t dflash2_path_select_workspace_capacity_bytes(QType qtype,
                                                                       std::int32_t hidden,
                                                                       std::int32_t min_tokens,
                                                                       std::int32_t max_tokens,
                                                                       std::int32_t batch);

inline constexpr std::int32_t kDflash2PathSelectHidden        = 5120;
inline constexpr std::int32_t kDflash2PathSelectCodebookRows  = 248320;
inline constexpr std::int32_t kDflash2PathSelectShortlistRows = 131072;
inline constexpr std::int32_t kDflash2PathSelectMaxBatch =
    static_cast<std::int32_t>(kDFlashMaximumConcurrency);
inline constexpr std::int32_t kDflash2PathSelectMaxWidthWhenBatched = 16;
inline constexpr int kDflash2PathSelectRngPurpose                   = 16;
inline constexpr std::int32_t kDflash2TreeFrontier                  = 2;
inline constexpr std::int32_t kDflash2TreeExpandWidth               = 16;
inline constexpr std::int32_t kDflash2VerifyWidth                   = 12;

/**
 * Op: dflash2_path_select
 *
 * Math / indexing:
 *   For each column (t,b), let rows[0..15] be the top-16 eligible logit rows, in descending
 *   represented logit order with lower row index first on ties.
 *   candidates[c] = logit_token_ids[rows[c]] when logit_token_ids is non-null, else rows[c].
 *   unary[c] = logits[rows[c], t, b]. Project the hidden state
 *
 *     h[r,t,b] = sum_{k=0}^{D-1} W_h[r,k] * hidden[k,t,b],   r in [0,256).
 *
 *   prev[-1,b] = anchors[b]. Anchors are vocabulary ids (not shortlist rows). For t = 0..T-1
 *   and each candidate c,
 *
 *     score[t,b,c] = unary[c]
 *       + sum_{r=0}^{255} (pred_code[r, prev[t-1,b]] * h[r,t,b]) * succ_code[r, candidates[c]].
 *
 *   configs is a device-resident SamplingConfig[B] (same buffer the round copies into ingress).
 *   The draft temperature is configs[b].temperature, or configs[b].draft_temperature when
 *   configs[b].p_less != 0 (the p-less temperature controls the target distribution). If it is
 *   <= 0, path[t,b] is the candidate with the greatest score; equal scores select the lower
 *   token id. Otherwise the 16 scores are softmax-normalized
 *   after dividing by that temperature and one candidate is drawn by inverse-CDF using
 *
 *     u = splitmix64(configs[b].seed ^ seed_xor,
 *                    logical_positions[b] + position_offset + 1,
 *                    purpose=16, hop=t) in [0,1),
 *
 *   keyed by the round's first position and the hop so a later round never reuses a draft
 *   uniform.
 *
 *   Then prev[t,b] = path[t,b]. Greedy is independent of shortlist order; the inverse CDF
 *   traverses the shortlist in rank order, which is significant for a seeded pick.
 *   An internal force_greedy call may override temperature for an intermediate refinement pass.
 *   When selector_ids / selector_q are non-null they receive the 16 candidate token ids and
 *   the proposal distribution q: one-hot at a greedy pick, else the 16-way softmax the draft
 *   was drawn from. Chain accept uses this q for truncated-sampling Leviathan and p-less block
 *   verification alike.
 *   Null selectors imply one-hot at path[t,b].
 *
 * Logical shapes:
 *   logits is contiguous BF16 [V,T,B], hidden is contiguous BF16 [D,T,B]. Predecessor and
 *   successor codebooks are contiguous token-indexed BF16 [256, codebook_rows] (rank fastest).
 *   Qwen4 (D=2048) reads a 16-byte-aligned BF16 head panel with V=248320,
 *   codebook_rows >= 248320, and identity token rows. Only IDs [0,248077) are eligible:
 *   mask token 248077 and subsequent padding are excluded.
 *   For 27B (D=5120), V>=16 and every row is eligible. With non-null logit_token_ids, that I32
 *   [V] maps rows to tokens and codebook_rows >= 248320. With identity rows, codebook_rows must
 *   cover the full candidate domain. anchors and logical_positions are contiguous I32 [B], or
 * scalars for B=1. logical_positions[b] is the current anchor position. path is contiguous I32 [T]
 * or [T,B]. selector_ids is contiguous I32 [16,T] or [16,T,B] and selector_q is contiguous FP32 of
 * the same shape; both null or both non-null. Every anchor and every selected token id is in [0,
 * codebook_rows).
 *
 * Supported domain:
 *   Qwen4: T=1..7 at B=1..12, NVFP4 [256,2048] blockscale-k16-m128x4-v1 projection.
 *   27B: any positive T at B=1; T=1..16 at B=2..12. The [256,5120] projection is BF16_CTRL
 *   Contiguous, W8G32_F16S RowSplit, or Q4G64_F16S Q4N16K16. It preserves each sequence's
 *   C=1 Linear arithmetic route, independent of B.
 *
 * Numeric:
 *   Top-k and greedy path ids are exact functions of the represented BF16 logits/scores. The
 *   score formula is evaluated by the oracle in FP64 from represented inputs and the logical FP32
 *   dequantized W_h. Stochastic draws are a function of (seeds[b], logical position, purpose); the
 * Op does not promise a particular host RNG bitstream as a public numeric output.
 *
 * Effects:
 *   Writes all of path. When selector tensors are provided, writes all of them. Inputs are
 *   unchanged. path must not alias logits, hidden, codebooks, anchors, selector tensors, or
 *   any projection-weight plane.
 *
 * Workspace:
 *   Caller-owned transient storage sized by dflash2_path_select_workspace_capacity_bytes() holds
 *   the [256,T*B] projection, per-column top-16 scratch (including split partials on Qwen4),
 *   and any Linear child scratch.
 */
[[nodiscard]] std::size_t dflash2_path_select_workspace_capacity_bytes(QType qtype,
                                                                       std::int32_t min_tokens,
                                                                       std::int32_t max_tokens,
                                                                       std::int32_t batch = 1);

void dflash2_path_select(const Tensor& logits, const Tensor& hidden,
                         const Weight& hidden_projection, const Tensor& pred_code,
                         const Tensor& succ_code, const Tensor& anchors,
                         const Tensor& logical_positions, const SamplingConfig* configs,
                         Tensor& path, WorkspaceArena& workspace, hipStream_t stream,
                         const Tensor* logit_token_ids = nullptr, Tensor* selector_ids = nullptr,
                         Tensor* selector_q = nullptr, unsigned long long seed_xor = 0,
                         std::int32_t position_offset = 0, bool force_greedy = false);

/**
 * Op: dflash2_tree_select
 *
 * Builds a packed parent-conditioned draft tree from the same DFlash2 shortlist scores as
 * dflash2_path_select, without sampling. Ranking is always greedy on the Markov score. Block
 * size T is logits.ne[1]. The selector expands a kDflash2TreeFrontier-wide beam up to
 * kDflash2TreeExpandWidth nodes, then keeps the BFS prefix of W nodes where W is
 * verify_ids.ne[0] (complete early depths, one truncated last depth). Column 0 is the
 * anchor. Unused columns copy the last live node and are excluded by valid_columns.
 * Product k=7 uses kDflash2VerifyWidth=12; k=4/5 tree A/B uses W=6.
 *
 * cache_positions[j,b] = frontiers[b] + j. rope_positions[j,b] = frontiers[b] + depth[j].
 * ancestor_mask[j,b] bit i is set iff packed column i is an ancestor of j, including j.
 * parent_index[0,b] = -1; every other valid column has parent in [0, j).
 */
void dflash2_tree_select(const Tensor& logits, const Tensor& hidden,
                         const Weight& hidden_projection, const Tensor& pred_code,
                         const Tensor& succ_code, const Tensor& anchors, const Tensor& frontiers,
                         Tensor& verify_ids, Tensor& parent_index, Tensor& cache_positions,
                         Tensor& rope_positions, Tensor& ancestor_mask, Tensor& valid_columns,
                         WorkspaceArena& workspace, hipStream_t stream,
                         const Tensor* logit_token_ids = nullptr);

} // namespace ninfer::ops
