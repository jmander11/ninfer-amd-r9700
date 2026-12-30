#pragma once

#include "core/tensor.h"
#include "ninfer/ops/sampling.h"

#include <hip/hip_runtime_api.h>

#include <cstdint>

namespace ninfer::ops::detail {

void dflash2_column_topk_launch(const Tensor& logits, float* cand_val, int* cand_idx,
                                const Tensor* logit_token_ids, hipStream_t stream);
void qwen4_dflash2_column_topk_launch(const Tensor& logits, unsigned* partial, float* cand_val,
                                      int* cand_idx, hipStream_t stream);
void dflash2_path_select_launch(const float* cand_val, const int* cand_idx,
                                const Tensor& hidden_proj, const Tensor& pred_bf16,
                                const Tensor& succ_bf16, const Tensor& anchors,
                                const Tensor& logical_positions, Tensor& path, std::int32_t tokens,
                                std::int32_t batch, const SamplingConfig* configs,
                                hipStream_t stream, Tensor* selector_ids = nullptr,
                                Tensor* selector_q = nullptr, unsigned long long seed_xor = 0,
                                std::int32_t position_offset = 0, bool force_greedy = false);
void dflash2_tree_select_launch(const float* cand_val, const int* cand_idx,
                                const Tensor& hidden_proj, const Tensor& pred_bf16,
                                const Tensor& succ_bf16, const Tensor& anchors,
                                const Tensor& frontiers, Tensor& verify_ids, Tensor& parent_index,
                                Tensor& cache_positions, Tensor& rope_positions,
                                Tensor& ancestor_mask, Tensor& valid_columns, std::int32_t tokens,
                                std::int32_t batch, std::int32_t out_width, hipStream_t stream);

} // namespace ninfer::ops::detail
