#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <span>

namespace ninfer::ops::r9700::linear {

// Host-only preflight for composed Ops that must validate before enqueuing any work.
// Uses the same descriptor and alias checks as fp8_a16_projection.
void validate_fp8_a16_projection(const Tensor& x, const Weight& w, std::span<const Tensor> outputs);

// Validates the workspace-free A16 FP8 tensor boundary, then dispatches the shared A16 tiles.
void fp8_a16_projection(const Tensor& x, const Weight& w, std::span<const Tensor> outputs,
                        hipStream_t stream);

// Qualifier entry points for the alternate 64-token tile at T=64, where the Op uses a 32-token
// tile. These use the same operand validation and kernels as the production routes.
void fp8_a16_projection_tile64(const Tensor& x, const Weight& w, std::span<const Tensor> outputs,
                               hipStream_t stream);
void bf16_projection_tile64(const Tensor& x, const Tensor& w, Tensor& y, hipStream_t stream);

} // namespace ninfer::ops::r9700::linear
