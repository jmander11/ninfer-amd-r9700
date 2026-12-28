// Fixed-address two-frame composition of the five DFlash layers using the real companion.
// Not an Engine, Program, or alternative runtime path.
#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/typed_binding.h"
#include "core/device.h"
#include "ninfer/ops/dflash2_path_select.h"
#include "ninfer/ops/dflash_linear.h"
#include "ninfer/ops/embedding.h"
#include "ninfer/ops/grouped_dynamic_conv.h"
#include "ninfer/ops/linear.h"
#include "ninfer/ops/normalized_rope_kv_append.h"
#include "ninfer/ops/prepare_masked_block.h"
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/silu_mul.h"
#include "ninfer/ops/swa.h"
#include "targets/qwen4/impl/load/dflash_companion.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ninfer;
namespace ar = ninfer::artifact;
namespace op = ninfer::ops;
namespace q4 = ninfer::targets::qwen4;

namespace {
constexpr int H = q4::kHidden, F = q4::kDflashFeatures, Append = 32;
constexpr int B = 2, Slots = 3, Window = 2048;
constexpr int W = q4::kDflashWidth, K = W - 1, Vocab = q4::kVocabRows;
constexpr float Eps = 1e-6F, Scale = 0.08838834764831844F;

struct Ingress {
    std::array<int, B> anchors, frontiers, counts, lanes;
};

constexpr std::array<Ingress, 2> Frames{{
    {{1516, 198}, {32, 17}, {32, 17}, {0, 2}},
    {{271, 785}, {2051, 37}, {8, 5}, {2, 0}},
}};

void upload(const Tensor& t, const void* data) {
    HIP_CHECK(hipMemcpy(t.data, data, t.bytes(), hipMemcpyHostToDevice));
}

void load(const std::filesystem::path& file, const Tensor& t) {
    std::vector<char> bytes(t.bytes());
    std::ifstream in(file, std::ios::binary);
    if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size())) ||
        in.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("read " + file.string());
    upload(t, bytes.data());
}

void dump(const std::filesystem::path& dir, const std::string& name, const Tensor& t) {
    std::vector<char> data(t.bytes());
    HIP_CHECK(hipMemcpy(data.data(), t.data, t.bytes(), hipMemcpyDeviceToHost));
    std::ofstream out(dir / name, std::ios::binary);
    if (!out.write(data.data(), static_cast<std::streamsize>(data.size())))
        throw std::runtime_error("write DFlash capture");
}

void run(const std::filesystem::path& artifact, const std::filesystem::path& dir) {
    ar::Reader reader(artifact);
    ar::Binder binder(reader);
    auto plan = q4::bind_dflash_companion(binder);
    if (!plan) throw std::runtime_error("expected the complete Qwen4 companion");
    using enum ar::NumericFormat;
    const auto embedding = ar::bind_device_tensor(binder, "text/token_embedding", BF16, {Vocab, H});
    const auto head =
        ar::bind_device_tensor(binder, "text/output_head", F8E4M3_ROW_F32S, {Vocab, H});
    for (const auto& object : reader.objects()) {
        const auto name = ar::object_name(object);
        if (name.starts_with("dflash/") || name == "text/token_embedding" ||
            name == "text/output_head")
            continue;
        if (const auto* t = std::get_if<ar::TensorDescriptor>(&object)) {
            binder.validate_only(binder.require_tensor(name, t->format, t->layout, t->shape));
        } else {
            binder.validate_only(
                binder.require_resource(name, std::get<ar::ResourceDescriptor>(object).encoding));
        }
    }
    DeviceContext dev;
    const auto materialized = ar::materialize(reader, binder.finish(), dev);
    const auto weights      = q4::materialize_dflash_companion(materialized, *plan);
    const auto embedding_w  = ar::materialized_weight(materialized, embedding, BF16, Vocab, H);
    const auto head_w = ar::materialized_weight(materialized, head, F8E4M3_ROW_F32S, Vocab, H);
    const auto stream = dev.stream;
    LayoutBuilder layout;
    const auto ring_plan  = plan_cyclic_kv_cache(layout, q4::kDflashLayers, Window, 2, 128, Slots);
    const auto ring_bytes = layout.finish();
    DeviceArena ring_storage(ring_bytes);
    CyclicKVCache ring(ring_storage.alloc_bytes(ring_bytes), ring_plan);
    for (int i = 0; i < q4::kDflashLayers; ++i) {
        const auto view = ring.layer_view(i);
        load(dir / "initial-k.bf16", view.k);
        load(dir / "initial-v.bf16", view.v);
    }
    DeviceArena m(32ULL << 20);
    auto features  = m.alloc(DType::BF16, {F, Append * B});
    auto positions = m.alloc(DType::I32, {Append, B}), count = m.alloc(DType::I32, {B});
    auto lane = m.alloc(DType::I32, {B}), frontier = m.alloc(DType::I32, {B});
    auto projected   = m.alloc(DType::BF16, {H, Append * B});
    auto context     = m.alloc(DType::BF16, {H, Append * B});
    auto ck          = m.alloc(DType::BF16, {256, Append * B});
    auto value_trace = m.alloc(DType::BF16, {256, Append * B, q4::kDflashLayers});
    auto anchor = m.alloc(DType::I32, {B}), valid = m.alloc(DType::I32, {B});
    constexpr std::array<int, B> valid_cols{W, W};
    upload(valid, valid_cols.data());
    auto id = m.alloc(DType::I32, {W, B}), pos = m.alloc(DType::I32, {W, B});
    auto residual = m.alloc(DType::BF16, {H, W, B}), norm = m.alloc(DType::BF16, {H, W, B});
    auto prep = m.alloc(DType::BF16, {H, W, B}), dyn = m.alloc(DType::BF16, {128, 2, W, B});
    auto qkv = m.alloc(DType::BF16, {2560, W * B}), q = m.alloc(DType::BF16, {128, 16, W * B});
    auto k = m.alloc(DType::BF16, {128, 2, W * B}), v = m.alloc(DType::BF16, {128, 2, W * B});
    auto attention = m.alloc(DType::BF16, {128, 16, W, B});
    auto delta = m.alloc(DType::BF16, {H, W, B}), gu = m.alloc(DType::BF16, {12288, W * B});
    auto mlp = m.alloc(DType::BF16, {6144, W * B}), hidden = m.alloc(DType::BF16, {H, K * B});
    auto full = m.alloc(DType::BF16, {Vocab, K * B});
    auto path = m.alloc(DType::I32, {K, B});
    auto top = m.alloc(DType::I32, {16, K, B}), prob = m.alloc(DType::FP32, {16, K, B});
    auto config = m.alloc(DType::U8, {sizeof(op::SamplingConfig) * B});
    const std::array<op::SamplingConfig, B> greedy{};
    upload(config, greedy.data());
    constexpr op::SwaContextExecutionEnvelope env{17, 2051};
    auto trace = m.alloc(DType::BF16, {H, W * B, q4::kDflashLayers});
    WorkspaceArena ws(
        std::max({op::causal_swa_workspace_capacity_bytes(env, W, W, B),
                  op::grouped_dynamic_conv_prepare_workspace_capacity_bytes(W, B),
                  op::dflash2_path_select_workspace_capacity_bytes(QType::NVFP4, H, K, K, B),
                  op::dflash_linear_workspace_capacity_bytes(gu.ne[0], W * B)}));

    // Both append and proposal run in the same captured graph. Replay changes both
    // frontiers, permutes compact rows, crosses the ring wrap, and shrinks append counts.
    hipGraph_t graph = nullptr;
    HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    op::linear_packed_sequences(features, weights.feature_projection, projected, ws, stream,
                                Append * B);
    op::rmsnorm(projected, weights.context_norm, Eps, false, context, stream);
    for (int i = 0; i < q4::kDflashLayers; ++i) {
        const auto& w = weights.layers[i];
        auto cv       = value_trace.slice(2, i, 1).view({256, Append * B});
        op::linear_kv_projection(context, w.query_key_value, ck, cv, stream, Append * B);
        op::normalized_rope_kv_append(ck.view({128, 2, Append, B}), cv.view({128, 2, Append, B}),
                                      w.key_norm, positions, count, lane, Eps, {0, Append},
                                      ring.layer_view(i), stream);
    }
    op::prepare_masked_block(anchor, frontier, valid, q4::kDflashMaskToken, id, pos, stream);
    auto flat_r = residual.view({H, W * B}), flat_n = norm.view({H, W * B});
    auto flat_delta = delta.view({H, W * B});
    op::embedding(id.view({W * B}), embedding_w, flat_r, stream);
    op::rmsnorm(flat_r, weights.layers.front().input_norm, Eps, false, flat_n, stream);
    for (int i = 0; i < q4::kDflashLayers; ++i) {
        const auto& w = weights.layers[i];
        op::grouped_dynamic_conv_prepare(norm, w.attention_conv.base_kernel,
                                         w.attention_conv.kernel_projection, prep, dyn, ws, stream);
        op::linear_packed_sequences(prep.view({H, W * B}), w.query_key_value, qkv, ws, stream, W);
        op::qwen4_dflash_qkv_norm_rope(qkv, w.query_norm, w.key_norm, pos.view({W * B}), Eps, q, k,
                                       v, stream);
        op::causal_swa(q.view({128, 16, W, B}), k.view({128, 2, W, B}), v.view({128, 2, W, B}), pos,
                       valid, lane, Scale, ring.layer_view(i), env, ws, attention, stream);
        op::linear_packed_sequences(attention.view({H, W * B}), w.attention_output, flat_delta, ws,
                                    stream, W);
        op::grouped_dynamic_conv_finish_residual_rmsnorm(delta, w.attention_conv.base_kernel, dyn,
                                                         residual, w.post_attention_norm, Eps, norm,
                                                         stream);
        op::grouped_dynamic_conv_prepare(norm, w.mlp_conv.base_kernel, w.mlp_conv.kernel_projection,
                                         prep, dyn, ws, stream);
        op::linear_packed_sequences(prep.view({H, W * B}), w.gate_up, gu, ws, stream, W);
        op::silu_mul(gu.slice(0, 0, 6144), gu.slice(0, 6144, 6144), mlp, stream);
        op::linear_packed_sequences(mlp, w.down, flat_delta, ws, stream, W);
        if (i + 1 < q4::kDflashLayers) {
            op::grouped_dynamic_conv_finish_residual_rmsnorm(
                delta, w.mlp_conv.base_kernel, dyn, residual, weights.layers[i + 1].input_norm, Eps,
                norm, stream);
        } else {
            op::grouped_dynamic_conv_finish(delta, w.mlp_conv.base_kernel, dyn, residual, stream);
        }
        HIP_CHECK(hipMemcpyAsync(trace.slice(2, i, 1).data, residual.data, residual.bytes(),
                                 hipMemcpyDeviceToDevice, stream));
    }
    for (int row = 0; row < B; ++row) {
        auto out = hidden.slice(1, row * K, K);
        op::rmsnorm(flat_r.slice(1, row * W + 1, K), weights.final_norm, Eps, false, out, stream);
    }
    op::linear(hidden, head_w, full, stream);
    op::dflash2_path_select(full.view({Vocab, K, B}), hidden.view({H, K, B}),
                            weights.hidden_projection, weights.predecessor_codebook,
                            weights.successor_codebook, anchor, frontier,
                            static_cast<const op::SamplingConfig*>(config.data), path, ws, stream,
                            nullptr, &top, &prob);
    HIP_CHECK(hipStreamEndCapture(stream, &graph));
    hipGraphExec_t exec = nullptr;
    HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (std::size_t frame = 0; frame < Frames.size(); ++frame) {
        const auto frame_dir = dir / ("frame" + std::to_string(frame));
        const auto& f        = Frames[frame];
        std::array<int, Append * B> ps{};
        for (int row = 0; row < B; ++row)
            for (int i = 0; i < Append; ++i)
                ps[row * Append + i] = f.frontiers[row] - f.counts[row] + i;
        load(frame_dir / "taps.bf16", features);
        upload(anchor, f.anchors.data());
        upload(frontier, f.frontiers.data());
        upload(count, f.counts.data());
        upload(lane, f.lanes.data());
        upload(positions, ps.data());
        HIP_CHECK(hipGraphLaunch(exec, stream));
        dev.synchronize();
        dump(frame_dir, "layers.bf16", trace);
        dump(frame_dir, "hidden.bf16", hidden);
        dump(frame_dir, "logits.bf16", full);
        dump(frame_dir, "top.i32", top);
        dump(frame_dir, "path.i32", path);
        dump(frame_dir, "q.f32", prob);
        dump(frame_dir, "append-v.bf16", value_trace);
        for (int i = 0; i < q4::kDflashLayers; ++i) {
            const auto view = ring.layer_view(i);
            dump(frame_dir, "ring-k-" + std::to_string(i) + ".bf16", view.k);
            dump(frame_dir, "ring-v-" + std::to_string(i) + ".bf16", view.v);
        }
    }
    HIP_CHECK(hipGraphExecDestroy(exec));
    HIP_CHECK(hipGraphDestroy(graph));
    std::cout << "Qwen4 DFlash W8 capture: two changing, permuted B2 replay frames\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: ninfer_r9700_qwen4_dflash_forward ARTIFACT CAPTURE_DIR\n";
        return 1;
    }
    try {
        run(argv[1], argv[2]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
