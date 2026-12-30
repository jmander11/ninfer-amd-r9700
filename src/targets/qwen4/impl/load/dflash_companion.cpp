#include "targets/qwen4/impl/load/dflash_companion.h"

#include "artifact/materializer.h"
#include "artifact/typed_binding.h"

#include <cstddef>
#include <string>

namespace ninfer::targets::qwen4 {
namespace {

using artifact::NumericFormat;

// The grouped dynamic convolution's kernel projection: two taps by two phases per group of 16
// channels.
constexpr std::int32_t kKernelRows = kHidden / 16 * 4;
// Rank of the candidate selector's projection and codebooks.
constexpr std::int32_t kSelectorRank = 256;

std::uint64_t u64(std::int32_t value) { return static_cast<std::uint64_t>(value); }

Weight matrix(const artifact::MaterializedArtifact& materialized, const DflashMatrixPlan& plan) {
    return artifact::materialized_nvfp4_weight(materialized, plan.object, plan.rows, plan.columns,
                                               plan.weight_scale_divisor);
}

Tensor vector(const artifact::MaterializedArtifact& materialized, artifact::ObjectHandle handle,
              std::int32_t elems) {
    return artifact::materialized_tensor(materialized, handle, NumericFormat::BF16, {elems});
}

Tensor kernel(const artifact::MaterializedArtifact& materialized, artifact::ObjectHandle handle) {
    return artifact::materialized_tensor(materialized, handle, NumericFormat::BF16,
                                         {kHidden, 2, 2});
}

} // namespace

std::optional<DflashCompanionPlan> bind_dflash_companion(artifact::Binder& binder,
                                                         artifact::TensorPlacement placement) {
    if (!binder.contains("dflash/feature_projection")) { return std::nullopt; }
    const auto bind_bf16 = [&](std::string_view name, std::initializer_list<std::uint64_t> shape) {
        return artifact::bind_tensor(binder, name, NumericFormat::BF16, shape, placement);
    };
    const auto bind_matrix = [&](std::string_view name, int rows, int columns) {
        const auto object = artifact::bind_tensor(binder, name, NumericFormat::NVFP4,
                                                  {u64(rows), u64(columns)}, placement);
        return DflashMatrixPlan{object, rows, columns,
                                artifact::nvfp4_weight_divisor(binder, object)};
    };
    DflashCompanionPlan plan;
    plan.feature_projection = bind_matrix("dflash/feature_projection", kHidden, kDflashFeatures);
    plan.context_norm       = bind_bf16("dflash/context_norm", {u64(kHidden)});
    for (std::size_t layer = 0; layer < plan.layers.size(); ++layer) {
        const std::string prefix = "dflash/layers/" + std::to_string(layer) + "/";
        DflashLayerPlan& target  = plan.layers.at(layer);
        target.input_norm        = bind_bf16(prefix + "input_norm", {u64(kHidden)});
        target.query_key_value   = bind_matrix(prefix + "attention/query_key_value",
                                               kDflashQueryDim + 2 * kDflashKvDim, kHidden);
        target.query_norm = bind_bf16(prefix + "attention/query_norm", {u64(kDflashHeadDim)});
        target.key_norm   = bind_bf16(prefix + "attention/key_norm", {u64(kDflashHeadDim)});
        target.attention_output =
            bind_matrix(prefix + "attention/output", kHidden, kDflashQueryDim);
        target.attention_kernel =
            bind_bf16(prefix + "attention_conv/base_kernel", {u64(kHidden), 2, 2});
        target.attention_kernel_projection =
            bind_matrix(prefix + "attention_conv/kernel_projection", kKernelRows, kHidden);
        target.post_attention_norm = bind_bf16(prefix + "post_attention_norm", {u64(kHidden)});
        target.gate_up    = bind_matrix(prefix + "mlp/gate_up", 2 * kDflashIntermediate, kHidden);
        target.down       = bind_matrix(prefix + "mlp/down", kHidden, kDflashIntermediate);
        target.mlp_kernel = bind_bf16(prefix + "mlp_conv/base_kernel", {u64(kHidden), 2, 2});
        target.mlp_kernel_projection =
            bind_matrix(prefix + "mlp_conv/kernel_projection", kKernelRows, kHidden);
    }
    plan.final_norm = bind_bf16("dflash/final_norm", {u64(kHidden)});
    plan.hidden_projection =
        bind_matrix("dflash/selector/hidden_projection", kSelectorRank, kHidden);
    plan.predecessor_codebook =
        bind_bf16("dflash/selector/predecessor_codebook", {u64(kSelectorRank), u64(kVocabRows)});
    plan.successor_codebook =
        bind_bf16("dflash/selector/successor_codebook", {u64(kSelectorRank), u64(kVocabRows)});
    return plan;
}

DflashWeights materialize_dflash_companion(const artifact::MaterializedArtifact& materialized,
                                           const DflashCompanionPlan& plan) {
    const auto& m = materialized;
    DflashWeights weights;
    weights.feature_projection = matrix(m, plan.feature_projection);
    weights.context_norm       = vector(m, plan.context_norm, kHidden);
    for (std::size_t layer = 0; layer < plan.layers.size(); ++layer) {
        const DflashLayerPlan& source = plan.layers.at(layer);
        DflashLayerWeights& target    = weights.layers.at(layer);
        target.input_norm             = vector(m, source.input_norm, kHidden);
        target.query_key_value        = matrix(m, source.query_key_value);
        target.query_norm             = vector(m, source.query_norm, kDflashHeadDim);
        target.key_norm               = vector(m, source.key_norm, kDflashHeadDim);
        target.attention_output       = matrix(m, source.attention_output);
        target.attention_conv         = {kernel(m, source.attention_kernel),
                                         matrix(m, source.attention_kernel_projection)};
        target.post_attention_norm    = vector(m, source.post_attention_norm, kHidden);
        target.gate_up                = matrix(m, source.gate_up);
        target.down                   = matrix(m, source.down);
        target.mlp_conv = {kernel(m, source.mlp_kernel), matrix(m, source.mlp_kernel_projection)};
    }
    weights.final_norm           = vector(m, plan.final_norm, kHidden);
    weights.hidden_projection    = matrix(m, plan.hidden_projection);
    weights.predecessor_codebook = artifact::materialized_tensor(
        m, plan.predecessor_codebook, NumericFormat::BF16, {kSelectorRank, kVocabRows});
    weights.successor_codebook = artifact::materialized_tensor(
        m, plan.successor_codebook, NumericFormat::BF16, {kSelectorRank, kVocabRows});
    return weights;
}

} // namespace ninfer::targets::qwen4
