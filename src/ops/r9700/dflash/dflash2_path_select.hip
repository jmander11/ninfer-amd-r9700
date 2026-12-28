// Implements: include/ninfer/ops/dflash2_path_select.h
#include "ops/r9700/dflash/dflash2_path_select_launch.h"

#include "ops/r9700/dflash/dflash2_path_select_kernels.h"
#include "ops/r9700/dflash/qwen4_dflash_topk.h"
#include "core/device.h"

#include <cstdint>

namespace ninfer::ops::detail {

void dflash2_column_topk_launch(const Tensor& logits, float* cand_val, int* cand_idx,
                                const Tensor* logit_token_ids, hipStream_t stream) {
    const std::int32_t vocab   = logits.ne[0];
    const std::int32_t columns = logits.ne[1] * logits.ne[2];
    dflash2_column_topk_kernel<<<static_cast<unsigned int>(columns), kDflash2ColumnTopkThreads, 0,
                                 stream>>>(
        static_cast<const hip_bfloat16*>(logits.data), cand_val, cand_idx,
        logit_token_ids != nullptr ? static_cast<const std::int32_t*>(logit_token_ids->data)
                                   : nullptr,
        vocab, columns);
    HIP_CHECK(hipGetLastError());
}

void qwen4_dflash2_column_topk_launch(const Tensor& logits, unsigned* partial, float* cand_val,
                                      int* cand_idx, hipStream_t stream) {
    const int columns = logits.ne[1] * logits.ne[2];
    qwen4_topk_split<<<dim3(kQwen4TopkSplits, columns), kQwen4TopkThreads, 0, stream>>>(
        static_cast<const std::uint16_t*>(logits.data), partial);
    HIP_CHECK(hipGetLastError());
    qwen4_topk_merge<<<columns, kQwen4TopkThreads, 0, stream>>>(partial, cand_val, cand_idx);
    HIP_CHECK(hipGetLastError());
}

Dflash2CodebookDevice codebook_device(const Tensor& bf16) {
    return Dflash2CodebookDevice{static_cast<const hip_bfloat16*>(bf16.data)};
}

void dflash2_path_select_launch(const float* cand_val, const int* cand_idx,
                                const Tensor& hidden_proj, const Tensor& pred_bf16,
                                const Tensor& succ_bf16, const Tensor& anchors,
                                const Tensor& logical_positions, Tensor& path, std::int32_t tokens,
                                std::int32_t batch, const SamplingConfig* configs,
                                hipStream_t stream, Tensor* selector_ids, Tensor* selector_q,
                                unsigned long long seed_xor, std::int32_t position_offset,
                                bool force_greedy) {
    dflash2_path_select_kernel<<<static_cast<unsigned int>(batch), kDflash2PathSelectBlock, 0,
                                 stream>>>(
        cand_val, cand_idx, static_cast<const hip_bfloat16*>(hidden_proj.data),
        codebook_device(pred_bf16), codebook_device(succ_bf16),
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(logical_positions.data),
        static_cast<std::int32_t*>(path.data),
        selector_ids != nullptr ? static_cast<std::int32_t*>(selector_ids->data) : nullptr,
        selector_q != nullptr ? static_cast<float*>(selector_q->data) : nullptr, tokens, batch,
        configs, seed_xor, position_offset, force_greedy);
    HIP_CHECK(hipGetLastError());
}

void dflash2_tree_select_launch(const float* cand_val, const int* cand_idx,
                                const Tensor& hidden_proj, const Tensor& pred_bf16,
                                const Tensor& succ_bf16, const Tensor& anchors,
                                const Tensor& frontiers, Tensor& verify_ids, Tensor& parent_index,
                                Tensor& cache_positions, Tensor& rope_positions,
                                Tensor& ancestor_mask, Tensor& valid_columns, std::int32_t tokens,
                                std::int32_t batch, std::int32_t out_width, hipStream_t stream) {
    dflash2_tree_select_kernel<<<static_cast<unsigned int>(batch), kDflash2PathSelectBlock, 0,
                                 stream>>>(
        cand_val, cand_idx, static_cast<const hip_bfloat16*>(hidden_proj.data),
        codebook_device(pred_bf16), codebook_device(succ_bf16),
        static_cast<const std::int32_t*>(anchors.data),
        static_cast<const std::int32_t*>(frontiers.data),
        static_cast<std::int32_t*>(verify_ids.data), static_cast<std::int32_t*>(parent_index.data),
        static_cast<std::int32_t*>(cache_positions.data),
        static_cast<std::int32_t*>(rope_positions.data),
        static_cast<std::int32_t*>(ancestor_mask.data),
        static_cast<std::int32_t*>(valid_columns.data), tokens, batch, out_width);
    HIP_CHECK(hipGetLastError());
}

} // namespace ninfer::ops::detail
