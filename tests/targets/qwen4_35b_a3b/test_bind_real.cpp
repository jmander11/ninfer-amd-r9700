// Explicit-artifact GPU diagnostic for the closed Qwen4 base and optional DFlash2 inventories.

#include "artifact/reader.h"
#include "artifact_fixture.h"
#include "core/device.h"
#include "targets/qwen4/impl/load/dflash_companion.h"
#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

namespace q4   = ninfer::targets::qwen4;
namespace leaf = ninfer::targets::qwen4_35b_a3b;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

void check_tensor(const ninfer::Tensor& tensor, ninfer::DType dtype,
                  std::initializer_list<std::int32_t> ne, const std::string& what) {
    bool ok       = tensor.data != nullptr && tensor.dtype == dtype;
    std::size_t i = 0;
    for (const std::int32_t extent : ne) { ok = ok && tensor.ne[i++] == extent; }
    for (; i < 4; ++i) { ok = ok && tensor.ne[i] == 1; }
    check(ok, what);
}

void check_fp8(const ninfer::Weight& weight, std::int32_t rows, std::int32_t columns,
               const std::string& what) {
    check(weight.payload != nullptr && weight.qtype == ninfer::QType::F8E4M3_ROW_F32S &&
              weight.layout == ninfer::QuantLayout::RowScaled &&
              weight.scale_dtype == ninfer::DType::FP32 && weight.scales != nullptr &&
              weight.scale_bytes == static_cast<std::uint64_t>(rows) * sizeof(float) &&
              weight.n == rows && weight.k == columns,
          what + " is FP8 [" + std::to_string(rows) + "," + std::to_string(columns) + "]");
}

void check_connection(const ninfer::ops::HyperConnectionWeights& c, bool has_write,
                      const std::string& what) {
    constexpr auto kConnection = q4::kHyperConnection;
    check_tensor(c.norm, ninfer::DType::BF16, {kConnection.flat()}, what + "/norm");
    check_fp8(c.down, kConnection.rank, kConnection.flat(), what + "/down");
    check_fp8(c.up, kConnection.flat(), kConnection.rank, what + "/up");
    if (has_write) {
        check_tensor(c.write, ninfer::DType::BF16,
                     {kConnection.flat(), ninfer::ops::kHyperConnectionStreams}, what + "/write");
    } else {
        check(c.write.data == nullptr, what + " has no write");
    }
}

void check_nvfp4(const ninfer::Weight& weight, std::int32_t rows, std::int32_t columns,
                 const std::string& what) {
    const auto elements = static_cast<std::uint64_t>(rows) * columns;
    check(weight.payload != nullptr && weight.qtype == ninfer::QType::NVFP4 && weight.n == rows &&
              weight.k == columns && weight.layout == ninfer::QuantLayout::BlockScaleK16M128x4 &&
              weight.scale_dtype == ninfer::DType::FP8_E4M3FN && weight.group == 16 &&
              weight.qdata == weight.payload && weight.qdata_bytes == elements / 2 &&
              weight.scales == static_cast<const std::byte*>(weight.payload) + elements / 2 &&
              weight.scale_bytes == elements / 16 && std::isfinite(weight.weight_scale_divisor) &&
              weight.weight_scale_divisor > 0.0F,
          what + " is NVFP4 [" + std::to_string(rows) + "," + std::to_string(columns) + "]");
}

// The companion of artifact Section 11 at the leaf's drafter geometry.
void check_dflash(const q4::DflashWeights& d) {
    constexpr std::int32_t h = q4::kHidden;
    check_nvfp4(d.feature_projection, h, q4::kDflashFeatures, "dflash/feature_projection");
    check_tensor(d.context_norm, ninfer::DType::BF16, {h}, "dflash/context_norm");
    for (std::size_t layer = 0; layer < d.layers.size(); ++layer) {
        const std::string p             = "dflash layer " + std::to_string(layer);
        const q4::DflashLayerWeights& l = d.layers.at(layer);
        check_tensor(l.input_norm, ninfer::DType::BF16, {h}, p + " input_norm");
        check_nvfp4(l.query_key_value, q4::kDflashQueryDim + 2 * q4::kDflashKvDim, h, p + " qkv");
        check_tensor(l.query_norm, ninfer::DType::BF16, {q4::kDflashHeadDim}, p + " query_norm");
        check_tensor(l.key_norm, ninfer::DType::BF16, {q4::kDflashHeadDim}, p + " key_norm");
        check_nvfp4(l.attention_output, h, q4::kDflashQueryDim, p + " attention output");
        check_tensor(l.attention_conv.base_kernel, ninfer::DType::BF16, {h, 2, 2},
                     p + " attention kernel");
        check_nvfp4(l.attention_conv.kernel_projection, h / 4, h, p + " attention projection");
        check_tensor(l.post_attention_norm, ninfer::DType::BF16, {h}, p + " post norm");
        check_nvfp4(l.gate_up, 2 * q4::kDflashIntermediate, h, p + " gate_up");
        check_nvfp4(l.down, h, q4::kDflashIntermediate, p + " down");
        check_tensor(l.mlp_conv.base_kernel, ninfer::DType::BF16, {h, 2, 2}, p + " mlp kernel");
        check_nvfp4(l.mlp_conv.kernel_projection, h / 4, h, p + " mlp projection");
    }
    check_tensor(d.final_norm, ninfer::DType::BF16, {h}, "dflash/final_norm");
    check_nvfp4(d.hidden_projection, 256, h, "dflash/selector/hidden_projection");
    check_tensor(d.predecessor_codebook, ninfer::DType::BF16, {256, q4::kVocabRows},
                 "dflash/selector/predecessor_codebook");
    check_tensor(d.successor_codebook, ninfer::DType::BF16, {256, q4::kVocabRows},
                 "dflash/selector/successor_codebook");
}

template <class T>
std::vector<T> to_host(const void* device, std::size_t count) {
    std::vector<T> host(count);
    HIP_CHECK(hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost));
    return host;
}

void check_fused_rows(const ninfer::Weight& weight, std::span<const std::byte> encoded,
                      const std::array<std::size_t, 4>& widths, const std::string& name) {
    // The artifact contract stores the code rows contiguously, followed by all FP32 scales.
    // Compute both source offsets from the documented shape, not from the bound Weight.
    constexpr std::size_t kRowBytes = 2048;
    const std::size_t code_bytes    = (widths[0] + widths[1] + widths[2] + widths[3]) * kRowBytes;
    std::size_t first               = 0;
    for (const std::size_t width : widths) {
        for (const std::size_t row : {first, first + width - 1}) {
            const std::size_t code_offset = row * kRowBytes;
            const auto code               = to_host<std::byte>(
                static_cast<const std::byte*>(weight.qdata) + code_offset, kRowBytes);
            const auto scale = to_host<std::uint32_t>(
                static_cast<const std::byte*>(weight.scales) + row * sizeof(float), 1);
            check(std::memcmp(code.data(), encoded.data() + code_offset, kRowBytes) == 0 &&
                      std::memcmp(scale.data(), encoded.data() + code_bytes + row * sizeof(float),
                                  sizeof(float)) == 0,
                  name + " codes and scale at row " + std::to_string(row));
        }
        first += width;
    }
}

void check_model(const leaf::LoadedModel& model, const ninfer::artifact::Reader& reader,
                 bool companion) {
    const q4::ModelView& v = model.view();
    const auto& stats      = model.materialization_stats();
    check(reader.objects().size() == (companion ? 858 : 792) && stats.resource_count == 6 &&
              stats.tensor_count == (companion ? 848 : 782),
          "closed inventory; routed records and three host n-gram constants are validate-only");
    check_fp8(v.head, q4::kVocabRows, q4::kHidden, "head");
    const auto head_scales  = to_host<std::uint32_t>(v.head.scales, q4::kVocabRows);
    const auto head_payload = reader.payload("text/output_head").data;
    check(std::memcmp(head_scales.data(), head_payload.data() + v.head.qdata_bytes,
                      v.head.scale_bytes) == 0,
          "FP32 row-scale view reads the original head multiplier bytes");
    check_connection(v.final_connection, false, "final_hyper_connection");
    check(v.dflash.has_value() == companion, "the drafter view follows the companion's presence");
    if (v.dflash) { check_dflash(*v.dflash); }
    check_tensor(v.ple.key_projection, ninfer::DType::BF16, {q4::kHidden, q4::kPleKeyRows},
                 "ple/key_projection");
    check_tensor(v.ple.value_projection, ninfer::DType::BF16, {q4::kHidden, q4::kHidden},
                 "ple/value_projection");
    check_tensor(v.ple.inject.conv, ninfer::DType::BF16, {q4::kPleConvWidth, q4::kPleChannels},
                 "ple/convolution");
    check_tensor(v.ple.inject.norm_key, ninfer::DType::BF16, {q4::kPleChannels}, "ple/key_norm");
    check_tensor(v.ple.inject.norm_query, ninfer::DType::BF16, {q4::kPleChannels},
                 "ple/query_norm");
    check_tensor(v.ple.inject.norm_conv, ninfer::DType::BF16, {q4::kPleChannels}, "ple/conv_norm");
    for (std::size_t i = 0; i < v.gdn.size(); ++i) {
        const std::string p          = "gdn " + std::to_string(i);
        const q4::GdnLayerWeights& g = v.gdn.at(i);
        check_fp8(g.query_key_value_z, q4::kGdnProjectionRows, q4::kHidden, p + " input");
        // Layers 0,1,2,4,5,6,... store the Q|K|V|Z groups in that order.
        const auto name = "text/layers/" + std::to_string(i + i / 3) + "/gdn/query_key_value_z";
        check_fused_rows(g.query_key_value_z, reader.payload(name).data, {2048, 2048, 4096, 4096},
                         name);
        check_tensor(g.convolution, ninfer::DType::BF16, {q4::kGdnConvChannels, 4}, p + " conv");
        check_tensor(g.gate_projection, ninfer::DType::BF16, {q4::kHidden, q4::kGdnGateRows},
                     p + " a|b");
        check_tensor(g.a_log, ninfer::DType::FP32, {q4::kGdnValueHeads}, p + " a_log");
        check_tensor(g.dt_bias, ninfer::DType::FP32, {q4::kGdnValueHeads}, p + " dt_bias");
        check_tensor(g.norm, ninfer::DType::BF16, {q4::kGdnHeadDim}, p + " norm");
        check_fp8(g.output, q4::kHidden, q4::kMixerOutputColumns, p + " output");
    }
    for (std::size_t i = 0; i < v.qsa.size(); ++i) {
        const std::string p          = "qsa " + std::to_string(i);
        const q4::QsaLayerWeights& q = v.qsa.at(i);
        check_fp8(q.query_key_gate_value, q4::kQsaProjectionRows, q4::kHidden, p + " input");
        // Layers 3,7,... store the Q|K|gate|V groups (not Q|K|V|gate).
        const auto name =
            "text/layers/" + std::to_string(4 * i + 3) + "/attention/query_key_gate_value";
        check_fused_rows(q.query_key_gate_value, reader.payload(name).data, {4096, 512, 4096, 512},
                         name);
        check_tensor(q.index_query, ninfer::DType::BF16, {q4::kHidden, q4::kQsaIndexQueryDim},
                     p + " index_query");
        check_tensor(q.index_key, ninfer::DType::BF16, {q4::kHidden, 128}, p + " index_key");
        check_tensor(q.query_norm, ninfer::DType::BF16, {256}, p + " query_norm");
        check_tensor(q.key_norm, ninfer::DType::BF16, {256}, p + " key_norm");
        check_tensor(q.index_query_norm, ninfer::DType::BF16, {128}, p + " index_query_norm");
        check_tensor(q.index_key_norm, ninfer::DType::BF16, {128}, p + " index_key_norm");
        check_fp8(q.output, q4::kHidden, q4::kMixerOutputColumns, p + " output");
    }
    for (std::size_t layer = 0; layer < v.layers.size(); ++layer) {
        const std::string p       = "layer " + std::to_string(layer);
        const q4::LayerWeights& l = v.layers.at(layer);
        check_connection(l.mixer_connection, true, p + " mixer");
        check_connection(l.moe_connection, true, p + " moe");
        check_tensor(l.moe_control, ninfer::DType::BF16, {q4::kHidden, q4::kMoeControlRows},
                     p + " control");
        const ninfer::ops::MoeExpertBank& e = l.experts;
        check(e.expert_table.data == nullptr, p + " does not allocate a routed expert table");
        check_fp8(e.shared_gate, q4::kMoe.intermediate, q4::kHidden, p + " shared_gate");
        check_fp8(e.shared_up, q4::kMoe.intermediate, q4::kHidden, p + " shared_up");
        check_fp8(e.shared_down, q4::kHidden, q4::kMoe.intermediate, p + " shared_down");
        check_tensor(e.matrix_scales, ninfer::DType::FP32, {3, q4::kMoeExperts}, p + " scales");
        const std::vector<float> scales =
            to_host<float>(e.matrix_scales.data, 3 * static_cast<std::size_t>(q4::kMoeExperts));
        bool scales_ok = true;
        for (std::size_t expert = 0; expert < static_cast<std::size_t>(q4::kMoeExperts); ++expert) {
            const float gate = scales[3 * expert];
            const float down = scales[3 * expert + 2];
            scales_ok = scales_ok && std::isfinite(gate) && gate > 0.0F && std::isfinite(down) &&
                        down > 0.0F && scales[3 * expert + 1] == gate;
        }
        check(scales_ok, p + " multipliers are finite, positive, gate equal to up");
    }

    const auto& records = model.expert_records();
    const auto* object  = reader.find("text/routed_experts/records");
    check(object && records.record_count == 10240 && records.record_bytes == 1769472 &&
              records.bytes == 18119393280ULL &&
              records.absolute_offset == reader.payload_offset() + object_offset(*object) &&
              stats.file_bytes < records.bytes && stats.h2d_bytes < records.bytes,
          "10,240 NVFP4G16 records are described by file range, not loaded");

    const q4::NgramHashConstants& ngram = model.ngram_constants();
    bool contiguous                     = ngram.head_offsets.front() == 0;
    for (std::size_t head = 1; head < ngram.head_offsets.size(); ++head) {
        contiguous = contiguous && ngram.head_offsets.at(head) == ngram.head_offsets.at(head - 1) +
                                                                      ngram.head_sizes.at(head - 1);
    }
    // The heads end at row 160,003,086; the table's last 498 rows pad the checkpoint's row count
    // to a multiple of 512 and no hash addresses them (artifact contract, Section 9).
    const std::int64_t rows = ngram.head_offsets.back() + ngram.head_sizes.back();
    check(contiguous && rows == 160003086, "n-gram heads are contiguous rows [0, 160,003,086)");

    const auto& resources     = model.frontend_resources();
    const auto template_bytes = reader.payload("frontend/chat_template.jinja").data;
    check(resources.chat_template_jinja ==
              std::string_view(reinterpret_cast<const char*>(template_bytes.data()),
                               template_bytes.size()),
          "retained frontend template equals the validated bytes");
}

void check_real(ninfer::DeviceContext& device, const char* path, bool companion) {
    using ninfer::artifact::Reader;
    constexpr std::size_t kRowBytes = 2048 * 2;
    constexpr std::array<std::size_t, 2> kRows{0, 248077}; // text token and DFlash mask token
    std::array<std::array<std::byte, kRowBytes>, kRows.size()> expected_rows{};
    std::array<std::byte, 256> expected_record_prefix{};
    std::uint64_t embedding_bytes = 0;
    const auto model              = [&] {
        const Reader reader(path);
        const auto embedding = reader.payload("text/token_embedding").data;
        embedding_bytes      = embedding.size();
        for (std::size_t i = 0; i < kRows.size(); ++i) {
            std::memcpy(expected_rows[i].data(), embedding.data() + kRows[i] * kRowBytes,
                        kRowBytes);
        }
        const auto records = reader.payload("text/routed_experts/records").data;
        std::memcpy(expected_record_prefix.data(), records.data(), expected_record_prefix.size());
        auto loaded = std::make_unique<leaf::LoadedModel>(reader, device);
        check_model(*loaded, reader, companion);
        return loaded;
    }(); // destroys the construction Reader and its mapping

    const auto& embedding = model->view().embedding;
    check(embedding.payload != nullptr && embedding.n == q4::kVocabRows &&
              embedding.k == q4::kHidden && embedding.qtype == ninfer::QType::BF16_CTRL &&
              embedding.layout == ninfer::QuantLayout::Contiguous &&
              model->materialization_stats().mapped_host_bytes == embedding_bytes,
          "embedding is BF16 [248320,2048]");
    hipPointerAttribute_t attributes{};
    HIP_CHECK(hipPointerGetAttributes(&attributes, embedding.payload));
    const auto* host = static_cast<const std::byte*>(attributes.hostPointer);
    check(attributes.type == hipMemoryTypeHost && attributes.devicePointer == embedding.payload &&
              host != nullptr,
          "embedding is device-mapped host memory");
    for (std::size_t i = 0; i < kRows.size(); ++i) {
        check(host &&
                  std::memcmp(host + kRows[i] * kRowBytes, expected_rows[i].data(), kRowBytes) == 0,
              "embedding row " + std::to_string(kRows[i]) + " survives Reader destruction");
    }

    const auto& records      = model->expert_records();
    constexpr auto alignment = Reader::direct_io_alignment;
    const auto page_offset   = records.absolute_offset / alignment * alignment;
    const auto prefix_offset = records.absolute_offset - page_offset;
    alignas(alignment) std::array<std::byte, 2 * alignment> staged{};
    check(records.file.read_direct(page_offset, staged) == staged.size() &&
              std::memcmp(staged.data() + prefix_offset, expected_record_prefix.data(),
                          expected_record_prefix.size()) == 0,
          "retained direct file reads the routed bank after Reader destruction");
    std::cout << "checked " << path << '\n';
}

void check_wrong_identity(ninfer::DeviceContext& device, const char* field) {
    using namespace ninfer::test::artifact_fixture;
    Json directory{
        {"identity", {{"model_id", leaf::kModelId}, {"weights_id", leaf::kWeightsId}}},
        {"objects", Json::array({{{"name", "dummy"},
                                  {"kind", "resource"},
                                  {"encoding", "raw-bytes-v1"},
                                  {"offset", 0},
                                  {"bytes", 1}}})},
    };
    directory["identity"][field] = "wrong";
    const auto fixture           = write_fixture(directory, field);
    const ninfer::artifact::Reader reader(fixture.path);
    try {
        const leaf::LoadedModel model(reader, device);
        check(false, std::string("reject wrong ") + field);
    } catch (const ninfer::artifact::ArtifactError& err) {
        check(std::string_view(err.what()).starts_with("artifact is "),
              std::string("reject wrong ") + field + " before inventory binding");
    }
}

void check_partial_companions() {
    using namespace ninfer::test::artifact_fixture;
    using ninfer::artifact::ArtifactError;
    using ninfer::artifact::Binder;
    using ninfer::artifact::Reader;
    Json directory{{"identity", {{"model_id", leaf::kModelId}, {"weights_id", leaf::kWeightsId}}}};
    constexpr std::uint64_t elements = 2048ULL * 10240;
    constexpr std::uint64_t divisor  = elements / 2 + elements / 16;
    directory["objects"]             = Json::array({{{"name", "dflash/feature_projection"},
                                                     {"kind", "tensor"},
                                                     {"format", "NVFP4"},
                                                     {"layout", "blockscale-k16-m128x4-v1"},
                                                     {"shape", {2048, 10240}},
                                                     {"offset", 0},
                                                     {"bytes", divisor + 4}}});
    const auto sentinel              = write_fixture(directory, "qwen4_dflash_sentinel_only");
    {
        // The fixture's code and scale fill bytes are valid; set the divisor to exact FP32 1.
        std::fstream file(sentinel.path, std::ios::in | std::ios::out | std::ios::binary);
        const auto payload_offset = align_up(16 + directory.dump().size(), 4096);
        file.seekp(static_cast<std::streamoff>(payload_offset + divisor));
        constexpr std::array<char, 4> one{0, 0, char(0x80), char(0x3f)};
        file.write(one.data(), one.size());
        if (!file) { throw std::runtime_error("failed to set companion fixture divisor"); }
    }
    {
        const Reader reader(sentinel.path);
        Binder binder(reader);
        try {
            (void)q4::bind_dflash_companion(binder);
            check(false, "sentinel requires the companion peers during binding");
        } catch (const ArtifactError& error) {
            check(error.what() ==
                      std::string_view("required artifact object is missing: dflash/context_norm"),
                  "sentinel with missing peer reports the required companion object");
        }
    }
    directory["objects"] = Json::array({{{"name", "dflash/context_norm"},
                                         {"kind", "tensor"},
                                         {"format", "BF16"},
                                         {"layout", "contiguous-le-v1"},
                                         {"shape", {2048}},
                                         {"offset", 0},
                                         {"bytes", 4096}}});
    const auto orphan    = write_fixture(directory, "qwen4_dflash_orphan");
    const Reader reader(orphan.path);
    Binder binder(reader);
    check(!q4::bind_dflash_companion(binder), "no sentinel leaves the peer unconsumed");
    try {
        (void)binder.finish();
        check(false, "closing the inventory rejects orphan companion objects");
    } catch (const ArtifactError& error) {
        check(
            error.what() ==
                std::string_view(
                    "artifact object was not consumed by the selected target: dflash/context_norm"),
            "closing the inventory reports the orphan companion object");
    }
}

// With NINFER_FITQ_EXPERTS set: a model gives back all its VRAM, a second one fits in its place,
// and the reported weight bytes are the ones allocated.
void check_reload(ninfer::DeviceContext& device, const char* path) {
    constexpr std::size_t kTolerance = 16U << 20; // allocation rounding
    const ninfer::artifact::Reader reader(path);
    const auto settled = [&](std::size_t floor) {
        for (int i = 0; i < 200 && device.available_vram() < floor; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return device.available_vram();
    };
    // The first load also makes the HIP runtime's own allocations, which stay for the process.
    { const leaf::LoadedModel warm(reader, device, nullptr, false, true); }
    std::this_thread::sleep_for(std::chrono::seconds(1));
    const auto before = device.available_vram();
    for (int pass = 0; pass < 2; ++pass) {
        std::size_t reported = 0, used = 0;
        {
            const leaf::LoadedModel model(reader, device, nullptr, false, true);
            reported = model.device_weight_bytes();
            used     = before - device.available_vram();
            check(model.view().fitq_dense != nullptr && model.view().head.fitq_dense != nullptr &&
                      model.weight_files().size() == 5,
                  "the dense, expert and MTP sidecars are in use");
        }
        const auto after = settled(before - kTolerance);
        std::cout << "load " << pass << ": reported " << (reported >> 20) << " MiB, used "
                  << (used >> 20) << " MiB, not returned "
                  << ((before - std::min(before, after)) >> 20) << " MiB\n";
        check(used >= reported && used - reported < kTolerance, "reported weight bytes");
        check(after + kTolerance >= before, "the weights are released with the model");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string_view(argv[1]) == "--reload") {
            ninfer::DeviceContext device(0);
            check_reload(device, argv[2]);
            return failures == 0 ? 0 : 1;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--host-only") {
            check_partial_companions();
            if (failures == 0) { std::cout << "qwen4 partial-companion rejection: pass\n"; }
            return failures == 0 ? 0 : 1;
        }
        if (argc != 1) { return 2; }
        const char* base      = std::getenv("NINFER_QWEN4_35B_A3B_WEIGHTS");
        const char* companion = std::getenv("NINFER_QWEN4_35B_A3B_DFLASH_WEIGHTS");
        if (base == nullptr || *base == '\0' || companion == nullptr || *companion == '\0') {
            std::cout << "skip: set NINFER_QWEN4_35B_A3B_WEIGHTS and "
                         "NINFER_QWEN4_35B_A3B_DFLASH_WEIGHTS\n";
            return 77;
        }
        ninfer::DeviceContext device(0);
        check_wrong_identity(device, "model_id");
        check_wrong_identity(device, "weights_id");
        check_real(device, base, false);
        check_real(device, companion, true);
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    if (failures != 0) { return 1; }
    std::cout << "qwen4-35b-a3b binder: pass\n";
    return 0;
}
