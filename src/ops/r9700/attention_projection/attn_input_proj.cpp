#include "ninfer/ops/attn_input_proj.h"

#include "ops/r9700/linear/a16_projection.h"

#include <stdexcept>

namespace ninfer::ops {

void attn_input_proj(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                     Tensor& v, hipStream_t stream) {
    constexpr int query_rows = 4096;
    constexpr int kv_rows    = 512;
    if (weight.k != 2048 || weight.n != 2 * (query_rows + kv_rows) || q.ne[0] != query_rows ||
        gate.ne[0] != query_rows || k.ne[0] != kv_rows || v.ne[0] != kv_rows || stream == nullptr) {
        throw std::invalid_argument("attn_input_proj: invalid parent, output split, or stream");
    }
    const Tensor outputs[]{q, k, gate, v};
    r9700::linear::fp8_a16_projection(x, weight, outputs, stream);
}

} // namespace ninfer::ops
