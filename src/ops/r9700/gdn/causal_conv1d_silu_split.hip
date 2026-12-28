#include "ninfer/ops/causal_conv1d_silu.h"

#include "core/device.h"
#include "ninfer/ops/gdn_input_proj.h"
#include "ops/r9700/gdn/gdn_projected_decode.h"
#include "ninfer/ops/a8_projection.h"
#include "ops/r9700/linear/a16_projection.h"

#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace ninfer::ops {
namespace {

using namespace r9700::gdn;
constexpr int kBlock = 128;
constexpr int kTile  = 8;

enum class History { Prefill, Snapshot, Record, ReadProjectedRecord };

template <History Mode, bool Tiled = false>
__global__ __launch_bounds__(kBlock) void split_kernel(
    const hip_bfloat16* input, const hip_bfloat16* weight, const hip_bfloat16* histories,
    hip_bfloat16* snapshots, hip_bfloat16* records, const int* valid_columns,
    const int* initial_slots, const int* snapshot_bases, hip_bfloat16* q, hip_bfloat16* k,
    hip_bfloat16* v, int width, int slots) {
    const int channel = static_cast<int>(blockIdx.x * kBlock + threadIdx.x);
    const int batch   = Mode == History::Prefill ? 0 : static_cast<int>(blockIdx.y);
    const int start   = Tiled ? static_cast<int>(blockIdx.y) * kTile : 0;
    const int end     = Tiled && start + kTile < width ? start + kTile : width;
    const int valid   = valid_columns == nullptr ? width : valid_columns[batch];
    const int initial = Mode == History::Prefill ? 0 : initial_slots[batch];
    int destination   = 0;
    bool usable       = initial >= 0 && initial < slots && valid >= 1 && valid <= width;
    if constexpr (Mode == History::Snapshot) {
        destination = snapshot_bases[batch];
        usable      = usable && destination >= 0 && destination <= slots - width;
    }
    const auto col_base = static_cast<std::size_t>(batch) * width;
    auto* out           = channel < kKeyRows ? q : (channel < 2 * kKeyRows ? k : v);
    const int row       = channel < 2 * kKeyRows ? channel % kKeyRows : channel - 2 * kKeyRows;
    const int rows      = channel < 2 * kKeyRows ? kKeyRows : kValueRows;
    if (!usable) {
        for (int t = start; t < end; ++t) out[(col_base + t) * rows + row] = hip_bfloat16(NAN);
        return;
    }
    const auto first       = static_cast<std::size_t>(initial) * (3 * kChannels);
    const auto from_window = [&](int t) {
        if (t < 0) return histories[first + (t + 3) * kChannels + channel];
        return input[(col_base + t) * kChannels + channel];
    };
    hip_bfloat16 h0          = from_window(start - 3);
    hip_bfloat16 h1          = from_window(start - 2);
    hip_bfloat16 h2          = from_window(start - 1);
    const float w0           = float(weight[channel]);
    const float w1           = float(weight[kChannels + channel]);
    const float w2           = float(weight[2 * kChannels + channel]);
    const float w3           = float(weight[3 * kChannels + channel]);
    const auto write_history = [&](int slot) {
        auto* dst          = snapshots + static_cast<std::size_t>(slot) * (3 * kChannels) + channel;
        dst[0]             = h0;
        dst[kChannels]     = h1;
        dst[2 * kChannels] = h2;
    };
    for (int t = start; t < end; ++t) {
        const auto col = col_base + t;
        if (t >= valid) {
            out[col * rows + row] = hip_bfloat16(0.0F);
            continue;
        }
        const auto current    = input[col * kChannels + channel];
        float sum             = fmaf(w0, float(h0), 0.0F);
        sum                   = fmaf(w1, float(h1), sum);
        sum                   = fmaf(w2, float(h2), sum);
        sum                   = fmaf(w3, float(current), sum);
        out[col * rows + row] = hip_bfloat16(sum / (1.0F + expf(-sum)));
        h0                    = h1;
        h1                    = h2;
        h2                    = current;
        if constexpr (Mode == History::Snapshot) write_history(destination + t);
        if constexpr (Mode == History::Record) records[col * kChannels + channel] = current;
    }
    if constexpr (Mode == History::Prefill && !Tiled) write_history(0);
}

void require(const Tensor& tensor, DType dtype, std::array<int, 4> shape) {
    if (tensor.data == nullptr || tensor.dtype != dtype || !tensor.is_contiguous() ||
        !std::equal(shape.begin(), shape.end(), tensor.ne)) {
        throw std::invalid_argument("causal_conv1d_silu_split: invalid tensor shape or dtype");
    }
}

void disjoint(std::initializer_list<const Tensor*> tensors) {
    for (auto i = tensors.begin(); i != tensors.end(); ++i) {
        if (*i == nullptr || (*i)->data == nullptr) continue;
        for (auto j = i + 1; j != tensors.end(); ++j) {
            if (*j == nullptr || (*j)->data == nullptr) continue;
            const auto a = reinterpret_cast<std::uintptr_t>((*i)->data);
            const auto b = reinterpret_cast<std::uintptr_t>((*j)->data);
            if (a <= b ? b - a < (*i)->bytes() : a - b < (*j)->bytes()) {
                throw std::invalid_argument("causal_conv1d_silu_split: overlapping tensors");
            }
        }
    }
}

void require_alignment(std::initializer_list<const Tensor*> tensors, std::uintptr_t alignment) {
    for (const auto* tensor : tensors) {
        if (reinterpret_cast<std::uintptr_t>(tensor->data) % alignment != 0) {
            throw std::invalid_argument("gdn_input_proj: unaligned operand");
        }
    }
}

struct ProjectionInput {
    const Tensor& hidden;
    const Weight& parent;
    const Tensor& z;
    DeviceSpan activation{};
};

template <History Mode>
void launch(const Tensor& x, const Tensor& weight, const Tensor& histories, const Tensor& valid,
            const Tensor& slots, const Tensor& bases, Tensor* snapshots, Tensor* records, Tensor& q,
            Tensor& k, Tensor& v, hipStream_t stream, const ProjectionInput* projection = nullptr) {
    constexpr bool prefill = Mode == History::Prefill;
    const int width        = x.ne[1];
    const int batch        = x.ne[2];
    const int slots_count  = histories.ne[2];
    if (width < 1 || width > (prefill ? 16384 : 8) || batch < 1 || batch > (prefill ? 1 : 16) ||
        slots_count < 1 || stream == nullptr) {
        throw std::invalid_argument("causal_conv1d_silu_split: invalid launch domain");
    }
    const int tokens = width * batch;
    const bool fused_decode =
        projection != nullptr && tokens == 1 && projection->parent.fitq_dense == nullptr;
    if (!fused_decode || x.data != nullptr) require(x, DType::BF16, {kChannels, width, batch, 1});
    require(weight, DType::BF16, {kChannels, 4, 1, 1});
    require(histories, DType::BF16, {kChannels, 3, prefill ? 1 : slots_count, 1});
    require(q, DType::BF16, {kKeyRows, width, batch, 1});
    require(k, DType::BF16, {kKeyRows, width, batch, 1});
    require(v, DType::BF16, {kValueRows, width, batch, 1});
    if constexpr (!prefill) {
        require(slots, DType::I32, {batch, 1, 1, 1});
        if (valid.data != nullptr) require(valid, DType::I32, {batch, 1, 1, 1});
    }
    if constexpr (Mode == History::Snapshot) require(bases, DType::I32, {batch, 1, 1, 1});
    if constexpr (Mode == History::Record)
        require(*records, DType::BF16, {kChannels, width, batch, 1});
    if (projection != nullptr) {
        const auto& [hidden, parent, z, activation] = *projection;
        require(hidden, DType::BF16, {kInputRows, width, batch, 1});
        require(z, DType::BF16, {kValueRows, width, batch, 1});
        // The projected boundary is the same whether Q/K/V or the record is written by
        // the A16 epilogue or by a separate launch. Absent scratch/selectors are null.
        require_alignment({&hidden, &x, &q, &k, &v, &z}, 16);
        require_alignment({&weight, &histories}, alignof(hip_bfloat16));
        require_alignment({&valid, &slots, &bases}, alignof(int));
        if (parent.n != kParentRows || parent.k != kInputRows)
            throw std::invalid_argument("gdn_input_proj: invalid FP8 parent shape");
        // Include the bound parent in the alias check before projection enqueues any work.
        const Tensor payload(const_cast<void*>(parent.payload), DType::U8,
                             {kParentRows * (kInputRows + static_cast<int>(sizeof(float)))});
        disjoint({&x, &weight, &histories, &q, &k, &v, &valid, &slots,
                  slots.data == bases.data ? nullptr : &bases, &hidden, &z, &payload});
        const auto flat_x = hidden.view({kInputRows, tokens});
        auto flat_z       = z.view({kValueRows, tokens});
        if (fused_decode) {
            fp8_projected_decode(
                flat_x, parent, q, k, v, flat_z,
                {static_cast<const hip_bfloat16*>(weight.data),
                 static_cast<const hip_bfloat16*>(histories.data),
                 snapshots == nullptr ? nullptr : static_cast<hip_bfloat16*>(snapshots->data),
                 Mode == History::ReadProjectedRecord ? static_cast<hip_bfloat16*>(x.data)
                                                      : nullptr,
                 static_cast<const int*>(valid.data), static_cast<const int*>(slots.data),
                 static_cast<const int*>(bases.data), slots_count},
                stream);
            return;
        }
        auto flat_qkv = x.view({kChannels, tokens});
        if (activation.data != nullptr) {
            const Tensor outputs[]{flat_qkv, flat_z};
            a8_projection(flat_x, parent, outputs, activation, stream);
        } else {
            gdn_input_proj(flat_x, parent, flat_qkv, flat_z, stream);
        }
    } else {
        disjoint({&x, &weight, &histories, &q, &k, &v, &valid, &slots, records,
                  slots.data == bases.data ? nullptr : &bases});
    }

    const auto* input   = static_cast<const hip_bfloat16*>(x.data);
    const auto* taps    = static_cast<const hip_bfloat16*>(weight.data);
    const auto* history = static_cast<const hip_bfloat16*>(histories.data);
    auto* query         = static_cast<hip_bfloat16*>(q.data);
    auto* key           = static_cast<hip_bfloat16*>(k.data);
    auto* value         = static_cast<hip_bfloat16*>(v.data);
    auto* saved = snapshots == nullptr ? nullptr : static_cast<hip_bfloat16*>(snapshots->data);
    if constexpr (prefill) {
        if (width > kTile) {
            // Tiled readers need an immutable initial history. Publish only after all read it.
            hipLaunchKernelGGL((split_kernel<Mode, true>),
                               dim3(kChannels / kBlock, (width + kTile - 1) / kTile), dim3(kBlock),
                               0, stream, input, taps, history, nullptr, nullptr, nullptr, nullptr,
                               nullptr, query, key, value, width, 1);
            HIP_CHECK(hipGetLastError());
            HIP_CHECK(hipMemcpyAsync(saved, input + static_cast<std::size_t>(width - 3) * kChannels,
                                     3 * kChannels * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice,
                                     stream));
            return;
        }
    }
    hipLaunchKernelGGL((split_kernel<Mode>), dim3(kChannels / kBlock, batch), dim3(kBlock), 0,
                       stream, input, taps, history, saved,
                       records == nullptr ? nullptr : static_cast<hip_bfloat16*>(records->data),
                       static_cast<const int*>(valid.data), static_cast<const int*>(slots.data),
                       static_cast<const int*>(bases.data), query, key, value, width, slots_count);
    HIP_CHECK(hipGetLastError());
}

template <History Mode>
Tensor projection_scratch(const Tensor& x, WorkspaceArena& workspace) {
    constexpr bool prefill = Mode == History::Prefill;
    const int width = x.ne[1], batch = x.ne[2];
    if (width < 1 || width > (prefill ? 16384 : 8) || batch < 1 || batch > (prefill ? 1 : 16))
        throw std::invalid_argument("gdn_input_proj: invalid width or batch");
    const auto bytes = gdn_input_proj_conv_workspace_capacity_bytes(width * batch);
    return Tensor(bytes == 0 ? nullptr : workspace.alloc_bytes(bytes).data, DType::BF16,
                  {kChannels, width, batch});
}

} // namespace

void causal_conv1d_silu_split(const Tensor& x, const Tensor& weight, Tensor& history, Tensor& q,
                              Tensor& k, Tensor& v, hipStream_t stream) {
    launch<History::Prefill>(x, weight, history, {}, {}, {}, &history, nullptr, q, k, v, stream);
}

void causal_conv1d_silu_split_snapshot(const Tensor& x, const Tensor& weight, Tensor& histories,
                                       const Tensor& valid, const Tensor& slots,
                                       const Tensor& bases, Tensor& q, Tensor& k, Tensor& v,
                                       hipStream_t stream) {
    launch<History::Snapshot>(x, weight, histories, valid, slots, bases, &histories, nullptr, q, k,
                              v, stream);
}

void causal_conv1d_silu_split_record(const Tensor& x, const Tensor& weight, const Tensor& histories,
                                     const Tensor& valid, const Tensor& slots, Tensor& records,
                                     Tensor& q, Tensor& k, Tensor& v, hipStream_t stream) {
    launch<History::Record>(x, weight, histories, valid, slots, {}, nullptr, &records, q, k, v,
                            stream);
}

void gdn_input_proj(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                    hipStream_t stream) {
    if (weight.n != kParentRows || weight.k != kInputRows || qkv.ne[0] != kChannels ||
        z.ne[0] != kValueRows || stream == nullptr)
        throw std::invalid_argument("gdn_input_proj: invalid parent, output split, or stream");
    const Tensor outputs[]{qkv, z};
    r9700::linear::fp8_a16_projection(x, weight, outputs, stream);
}

std::size_t gdn_input_proj_conv_workspace_capacity_bytes(std::int32_t tokens) {
    if (tokens < 1 || tokens > 16384)
        throw std::invalid_argument("gdn_input_proj: expected 1 <= T <= 16384");
    return static_cast<std::size_t>(tokens) * kChannels * sizeof(hip_bfloat16);
}

void gdn_input_proj_conv(const Tensor& x, const Weight& weight, const Tensor& taps, Tensor& history,
                         Tensor& q, Tensor& k, Tensor& v, Tensor& z, WorkspaceArena& workspace,
                         hipStream_t stream, DeviceSpan activation) {
    auto scope = workspace.scope();
    const ProjectionInput projection{x, weight, z, activation};
    launch<History::Prefill>(projection_scratch<History::Prefill>(x, workspace), taps, history, {},
                             {}, {}, &history, nullptr, q, k, v, stream, &projection);
}

void gdn_input_proj_conv_snapshot(const Tensor& x, const Weight& weight, const Tensor& taps,
                                  Tensor& histories, const Tensor& valid, const Tensor& slots,
                                  const Tensor& bases, Tensor& q, Tensor& k, Tensor& v, Tensor& z,
                                  WorkspaceArena& workspace, hipStream_t stream) {
    auto scope = workspace.scope();
    const ProjectionInput projection{x, weight, z};
    launch<History::Snapshot>(projection_scratch<History::Snapshot>(x, workspace), taps, histories,
                              valid, slots, bases, &histories, nullptr, q, k, v, stream,
                              &projection);
}

void gdn_input_proj_conv_record(const Tensor& x, const Weight& weight, const Tensor& taps,
                                const Tensor& histories, const Tensor& valid, const Tensor& slots,
                                Tensor& record, Tensor& q, Tensor& k, Tensor& v, Tensor& z,
                                hipStream_t stream) {
    if (record.data == nullptr)
        throw std::invalid_argument("gdn_input_proj_conv_record: missing record storage");
    const ProjectionInput projection{x, weight, z};
    launch<History::ReadProjectedRecord>(record, taps, histories, valid, slots, {}, nullptr,
                                         nullptr, q, k, v, stream, &projection);
}

} // namespace ninfer::ops
