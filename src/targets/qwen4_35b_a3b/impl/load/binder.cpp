#include "targets/qwen4_35b_a3b/impl/load/binder.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "artifact/typed_binding.h"
#include "ops/r9700/linear/fitq_dense.h"
#include "targets/qwen3/impl/frontend/digest.h"
#include "targets/qwen3/impl/frontend/tokenizer.h"
#include "targets/qwen4/impl/load/dflash_companion.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {

using artifact::NumericFormat;
using artifact::ObjectHandle;
using namespace qwen4;

constexpr std::string_view kRecords         = "text/routed_experts/records";
constexpr std::string_view kMatrixScales    = "text/routed_experts/matrix_scales";
constexpr std::string_view kMtpRecords      = "mtp/routed_experts/records";
constexpr std::string_view kMtpMatrixScales = "mtp/routed_experts/matrix_scales";
constexpr std::int32_t kExpertMatrices      = 3; // gate, up, down
constexpr std::int32_t kRoutedExpertsTotal  = kLayers * kMoeExperts;

constexpr NumericFormat kFp8 = NumericFormat::F8E4M3_ROW_F32S;

std::uint64_t u64(std::int32_t value) { return static_cast<std::uint64_t>(value); }

std::uint32_t read_u32_le(std::span<const std::byte> bytes, std::size_t offset,
                          std::string_view label) {
    if (offset > bytes.size() || bytes.size() - offset < sizeof(std::uint32_t)) {
        throw artifact::ArtifactError(std::string(label) + ": word is outside the payload");
    }
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < sizeof(std::uint32_t); ++i) {
        value |= std::to_integer<std::uint32_t>(bytes[offset + i]) << (8U * i);
    }
    return value;
}

// One FP8 row-scaled projection or the BF16 embedding.
struct MatrixPlan {
    ObjectHandle object;
    NumericFormat format                              = NumericFormat::BF16;
    std::int32_t rows                                 = 0;
    std::int32_t columns                              = 0;
    const ops::r9700::linear::FitqDenseMatrix* packed = nullptr; // of the FITQ dense file
};

// The FITQ file prefix from the environment, empty when unset.
std::string fitq_experts() {
    const char* prefix = std::getenv("NINFER_FITQ_EXPERTS");
    return prefix == nullptr ? std::string() : std::string(prefix);
}

// Whether PREFIX.dense stands for some of the artifact's FP8 matrices.
bool fitq_dense() {
    return !fitq_experts().empty() && std::filesystem::exists(fitq_experts() + ".dense");
}

// The artifact's binder and the matrices that come from elsewhere.
struct WeightBinder : artifact::Binder {
    WeightBinder(const artifact::Reader& reader, const ops::r9700::linear::FitqDenseFile* dense)
        : Binder(reader), fitq(dense) {}

    // An object that a FITQ file replaces is checked when present, but an artifact may omit it.
    ObjectHandle replaced(const std::string& name, NumericFormat format,
                          std::initializer_list<std::uint64_t> shape) {
        return contains(name) ? artifact::bind_tensor(*this, name, format, shape,
                                                      artifact::TensorPlacement::ValidateOnly)
                              : ObjectHandle{};
    }

    const ops::r9700::linear::FitqDenseFile* fitq; // may be null
};

// An FP8 row-scaled projection resident on the device.
using Placement = artifact::TensorPlacement;

MatrixPlan bind_fp8(WeightBinder& binder, const std::string& name, std::int32_t rows,
                    std::int32_t columns, Placement placement = Placement::Device) {
    if (const auto* packed = binder.fitq != nullptr ? binder.fitq->find(name) : nullptr) {
        if (packed->rows != rows || packed->columns != columns)
            throw artifact::ArtifactError(name + ": the FITQ dense file has another shape");
        return {binder.replaced(name, kFp8, {u64(rows), u64(columns)}), kFp8, rows, columns,
                packed};
    }
    const auto handle =
        artifact::bind_tensor(binder, name, kFp8, {u64(rows), u64(columns)}, placement);
    const auto geometry = artifact::row_scaled_geometry(kFp8, std::array{u64(rows), u64(columns)});
    const auto payload  = binder.payload(handle).data;
    const auto codes    = payload.first(geometry.code_plane_bytes);
    // E4M3FN has two NaN words, one per sign. This is a Qwen4 contract, not a change to
    // the generic row-scaled FP8 binding used by the 27B target.
    if (std::count_if(codes.begin(), codes.end(), [](std::byte code) {
            return (code & std::byte{0x7f}) == std::byte{0x7f};
        }) != 0) {
        throw artifact::ArtifactError(name + ": FP8 code plane contains NaN");
    }
    const auto scales = payload.subspan(geometry.scale_plane_offset);
    for (std::size_t offset = 0; offset < scales.size(); offset += sizeof(float)) {
        const auto word = read_u32_le(scales, offset, name);
        // The stored scale is nonnegative finite BF16 widened exactly to FP32, including +0.
        if ((word & 0xffffU) != 0 || word > 0x7f7f0000U) {
            throw artifact::ArtifactError(name + ": invalid widened BF16 row scale");
        }
    }
    return {handle, kFp8, rows, columns};
}

Weight materialize_matrix(const artifact::MaterializedArtifact& materialized,
                          const MatrixPlan& plan) {
    if (plan.packed != nullptr) {
        const std::size_t codes = static_cast<std::size_t>(plan.rows) * plan.columns;
        Weight out{};
        out.payload         = plan.packed->address;
        out.payload_bytes   = codes + plan.rows * sizeof(float);
        out.qtype           = QType::F8E4M3_ROW_F32S;
        out.layout          = QuantLayout::RowScaled;
        out.fitq_dense      = plan.packed;
        out.qdata           = plan.packed->address;
        out.qdata_bytes     = codes;
        out.scales          = static_cast<const std::byte*>(plan.packed->address) + codes;
        out.scale_bytes     = plan.rows * sizeof(float);
        out.n               = plan.rows;
        out.k               = plan.columns;
        out.scale_dtype     = DType::FP32;
        out.scale_ne[0]     = plan.rows;
        out.scale_nb[0]     = sizeof(float);
        out.ndim            = 2;
        out.shape[0]        = plan.rows;
        out.shape[1]        = plan.columns;
        out.padded_shape[0] = plan.rows;
        out.padded_shape[1] = plan.columns;
        return out;
    }
    return artifact::materialized_weight(materialized, plan.object, plan.format, plan.rows,
                                         plan.columns);
}

struct BlobPlan {
    ObjectHandle object;
    std::array<std::int32_t, 2> shape{}; // internal ne {fastest, slowest}, zero for absent axis
    NumericFormat format = NumericFormat::BF16;
};

// A contiguous BF16/FP32 tensor bound to the device. `shape` lists the artifact's rows-first
// dimensions (at most two); the internal Tensor reverses them.
BlobPlan bind_blob(artifact::Binder& binder, const std::string& name, NumericFormat format,
                   std::initializer_list<std::int32_t> shape,
                   Placement placement = Placement::Device) {
    BlobPlan plan{.format = format};
    if (shape.size() == 1) {
        plan.object = artifact::bind_tensor(binder, name, format, {u64(*shape.begin())}, placement);
        plan.shape  = {*shape.begin(), 0};
    } else if (shape.size() == 2) {
        const std::int32_t rows    = *shape.begin();
        const std::int32_t columns = *(shape.begin() + 1);
        plan.object =
            artifact::bind_tensor(binder, name, format, {u64(rows), u64(columns)}, placement);
        plan.shape = {columns, rows};
    } else {
        throw std::logic_error("bind_blob: rank must be one or two");
    }
    return plan;
}

Tensor materialize_blob(const artifact::MaterializedArtifact& materialized, const BlobPlan& plan) {
    if (plan.shape[1] == 0) {
        return artifact::materialized_tensor(materialized, plan.object, plan.format,
                                             {plan.shape[0]});
    }
    return artifact::materialized_tensor(materialized, plan.object, plan.format,
                                         {plan.shape[0], plan.shape[1]});
}

struct HyperConnectionPlan {
    BlobPlan norm;
    MatrixPlan down;
    MatrixPlan up;
    BlobPlan write;
    bool has_write = false;
};

// A decoder block's read carries a write (block-inject) projection; the model's final read has
// none.
enum class HyperConnectionKind : std::uint8_t {
    BlockRead,
    FinalRead,
};

HyperConnectionPlan bind_hyper_connection(WeightBinder& binder, const std::string& prefix,
                                          HyperConnectionKind kind,
                                          Placement placement = Placement::Device) {
    const bool has_write = kind == HyperConnectionKind::BlockRead;
    HyperConnectionPlan plan{
        .norm  = bind_blob(binder, prefix + "/norm", NumericFormat::BF16, {kHyperConnection.flat()},
                           placement),
        .down  = bind_fp8(binder, prefix + "/down", kHyperConnection.rank, kHyperConnection.flat(),
                          placement),
        .up    = bind_fp8(binder, prefix + "/up", kHyperConnection.flat(), kHyperConnection.rank,
                          placement),
        .write = {},
        .has_write = has_write,
    };
    if (has_write) {
        plan.write = bind_blob(binder, prefix + "/write", NumericFormat::BF16,
                               {ops::kHyperConnectionStreams, kHyperConnection.flat()}, placement);
    }
    return plan;
}

ops::HyperConnectionWeights
materialize_hyper_connection(const artifact::MaterializedArtifact& materialized,
                             const HyperConnectionPlan& plan) {
    ops::HyperConnectionWeights out{
        .norm  = materialize_blob(materialized, plan.norm),
        .down  = materialize_matrix(materialized, plan.down),
        .up    = materialize_matrix(materialized, plan.up),
        .write = Tensor(),
    };
    if (plan.has_write) { out.write = materialize_blob(materialized, plan.write); }
    return out;
}

struct GdnPlan;
struct QsaPlan;
struct LayerPlan;

struct GdnPlan {
    MatrixPlan query_key_value_z;
    BlobPlan convolution;
    BlobPlan gate_projection;
    BlobPlan a_log;
    BlobPlan dt_bias;
    BlobPlan norm;
    MatrixPlan output;
};

struct QsaPlan {
    MatrixPlan query_key_gate_value;
    BlobPlan query_norm;
    BlobPlan key_norm;
    BlobPlan index_query;
    BlobPlan index_key;
    BlobPlan index_query_norm;
    BlobPlan index_key_norm;
    MatrixPlan output;
};

struct LayerPlan {
    HyperConnectionPlan mixer_connection;
    HyperConnectionPlan moe_connection;
    BlobPlan moe_control;
    MatrixPlan shared_gate;
    MatrixPlan shared_up;
    MatrixPlan shared_down;
};

struct PlePlan {
    BlobPlan key_projection;
    BlobPlan value_projection;
    BlobPlan key_norm;
    BlobPlan query_norm;
    BlobPlan conv_norm;
    BlobPlan convolution;
};

struct MtpPlan {
    BlobPlan hidden_norm;
    BlobPlan embedding_norm;
    MatrixPlan hidden_projection;
    MatrixPlan embedding_projection;
    LayerPlan layer;
    QsaPlan attention;
    HyperConnectionPlan final_connection;
    BlobPlan matrix_scales;
    ObjectHandle records;
};

struct ModelPlan {
    MatrixPlan embedding;
    MatrixPlan head;
    std::array<LayerPlan, kLayers> layers;
    std::array<GdnPlan, kGdnLayers> gdn;
    std::array<QsaPlan, kQsaLayers> qsa;
    PlePlan ple;
    HyperConnectionPlan final_connection;
    BlobPlan matrix_scales;
    qwen3::FrontendResourcePlan frontend;
    // Host-read hash constants, validated during binding.
    NgramHashConstants ngram;
    ObjectHandle records;
    std::optional<DflashCompanionPlan> dflash;
    std::optional<MtpPlan> mtp;
};

QsaLayerWeights materialize_qsa(const artifact::MaterializedArtifact& d, const QsaPlan& q) {
    return QsaLayerWeights{
        .query_key_gate_value = materialize_matrix(d, q.query_key_gate_value),
        .query_norm           = materialize_blob(d, q.query_norm),
        .key_norm             = materialize_blob(d, q.key_norm),
        .index_query          = materialize_blob(d, q.index_query),
        .index_key            = materialize_blob(d, q.index_key),
        .index_query_norm     = materialize_blob(d, q.index_query_norm),
        .index_key_norm       = materialize_blob(d, q.index_key_norm),
        .output               = materialize_matrix(d, q.output),
    };
}

LayerWeights materialize_layer(const artifact::MaterializedArtifact& d, const LayerPlan& l,
                               const Tensor& matrix_scales) {
    return LayerWeights{
        .mixer_connection = materialize_hyper_connection(d, l.mixer_connection),
        .moe_connection   = materialize_hyper_connection(d, l.moe_connection),
        .moe_control      = materialize_blob(d, l.moe_control),
        .experts =
            ops::MoeExpertBank{
                .expert_table  = {},
                .matrix_scales = matrix_scales,
                .shared_gate   = materialize_matrix(d, l.shared_gate),
                .shared_up     = materialize_matrix(d, l.shared_up),
                .shared_down   = materialize_matrix(d, l.shared_down),
            },
    };
}

// I32 [n,2] (low word, high word) little-endian words of a host-read int64 [n] tensor.
template <std::size_t N>
std::array<std::int64_t, N> read_i64_words(artifact::Binder& binder, std::string_view name) {
    const ObjectHandle handle = artifact::bind_tensor(binder, name, NumericFormat::I32, {N, 2},
                                                      artifact::TensorPlacement::ValidateOnly);
    const std::span<const std::byte> bytes = binder.payload(handle).data;
    std::array<std::int64_t, N> out{};
    for (std::size_t i = 0; i < N; ++i) {
        const std::uint64_t low  = read_u32_le(bytes, 8 * i, name);
        const std::uint64_t high = read_u32_le(bytes, 8 * i + 4, name);
        out.at(i)                = std::bit_cast<std::int64_t>(low | (high << 32U));
    }
    return out;
}

NgramHashConstants bind_ngram_constants(artifact::Binder& binder, const std::string& prefix) {
    NgramHashConstants constants;
    const std::array<std::int64_t, 3> multipliers =
        read_i64_words<3>(binder, prefix + "/ngram_hash_multipliers");
    for (std::size_t i = 0; i < multipliers.size(); ++i) {
        constants.multipliers.at(i) = static_cast<std::uint64_t>(multipliers.at(i));
    }
    constants.head_offsets = read_i64_words<kNgramHeads>(binder, prefix + "/ngram_head_offsets");
    constants.head_sizes   = read_i64_words<kNgramHeads>(binder, prefix + "/ngram_head_sizes");
    constexpr auto end     = Geometry::ngram_addressed_rows;
    std::int64_t next      = 0;
    for (std::size_t head = 0; head < constants.head_sizes.size(); ++head) {
        const auto size = constants.head_sizes[head];
        if (constants.head_offsets[head] != next || size <= 0 || size > end - next) {
            throw artifact::ArtifactError(prefix + ": invalid n-gram head ranges");
        }
        next += size;
    }
    if (next != end) {
        throw artifact::ArtifactError(prefix + ": n-gram head ranges do not cover the token table");
    }
    return constants;
}

// Gate and up share one multiplier word. Unlike group scales these must be strictly positive.
void check_matrix_scales(std::span<const std::byte> words, std::int32_t experts,
                         std::string_view name) {
    for (std::int32_t expert = 0; expert < experts; ++expert) {
        const auto base      = static_cast<std::size_t>(expert) * kExpertMatrices * sizeof(float);
        const auto gate_word = read_u32_le(words, base, name);
        const auto up_word   = read_u32_le(words, base + sizeof(float), name);
        const float gate     = std::bit_cast<float>(gate_word);
        const float down = std::bit_cast<float>(read_u32_le(words, base + 2 * sizeof(float), name));
        if (gate_word != up_word || !std::isfinite(gate) || gate <= 0 || !std::isfinite(down) ||
            down <= 0) {
            throw artifact::ArtifactError(std::string(name) + ": invalid multipliers for expert " +
                                          std::to_string(expert));
        }
    }
}

void bind_routed_experts(WeightBinder& binder, ModelPlan& plan) {
    const ObjectHandle scales = binder.require_tensor(
        kMatrixScales, NumericFormat::FP32, artifact::StorageLayout::ContiguousLeV1,
        std::array<std::uint64_t, 3>{u64(kLayers), u64(kMoeExperts), u64(kExpertMatrices)});
    check_matrix_scales(binder.payload(scales).data, kRoutedExpertsTotal, kMatrixScales);
    binder.materialize_on_device(scales);
    plan.matrix_scales = BlobPlan{.object = scales,
                                  .shape  = {kExpertMatrices * kMoeExperts, kLayers},
                                  .format = NumericFormat::FP32};

    // S2b will stream these bytes from the file to their final placement, not the dense arena.
    const std::initializer_list<std::uint64_t> shape{u64(kRoutedExpertsTotal), u64(kHidden),
                                                     u64(kMoe.intermediate)};
    plan.records =
        fitq_experts().empty()
            ? artifact::bind_tensor(binder, kRecords, NumericFormat::E2M1G16_E4M3FN, shape,
                                    artifact::TensorPlacement::ValidateOnly)
            : binder.replaced(std::string(kRecords), NumericFormat::E2M1G16_E4M3FN, shape);
}

// The BF16 token embedding stays in device-mapped pinned host memory: each token reads one 4 KiB
// row over PCIe, so the table costs no VRAM.
MatrixPlan bind_embedding(artifact::Binder& binder) {
    return MatrixPlan{.object = artifact::bind_tensor(
                          binder, "text/token_embedding", NumericFormat::BF16,
                          {u64(kVocabRows), u64(kHidden)}, artifact::TensorPlacement::MappedHost),
                      .format  = NumericFormat::BF16,
                      .rows    = kVocabRows,
                      .columns = kHidden};
}

PlePlan bind_ple(artifact::Binder& binder, const std::string& ple) {
    return PlePlan{
        .key_projection =
            bind_blob(binder, ple + "/key_projection", NumericFormat::BF16, {kPleKeyRows, kHidden}),
        .value_projection = bind_blob(binder, ple + "/value_projection", NumericFormat::BF16,
                                      {kPleValueRows, kHidden}),
        .key_norm   = bind_blob(binder, ple + "/key_norm", NumericFormat::BF16, {kPleChannels}),
        .query_norm = bind_blob(binder, ple + "/query_norm", NumericFormat::BF16, {kPleChannels}),
        .conv_norm  = bind_blob(binder, ple + "/conv_norm", NumericFormat::BF16, {kPleChannels}),
        // Artifact [8192,4], taps fastest: Tensor ne {4,8192} as ple_inject reads it.
        .convolution = bind_blob(binder, ple + "/convolution", NumericFormat::BF16,
                                 {kPleChannels, kPleConvWidth}),
    };
}

QsaPlan bind_qsa(WeightBinder& binder, const std::string& a,
                 Placement placement = Placement::Device) {
    const auto bf16 = [&](const char* name, std::initializer_list<std::int32_t> shape) {
        return bind_blob(binder, a + name, NumericFormat::BF16, shape, placement);
    };
    return QsaPlan{
        // FP8 parent [query, key, gate, value], A16 only like every FP8 row-scaled weight.
        .query_key_gate_value =
            bind_fp8(binder, a + "/query_key_gate_value", kQsaProjectionRows, kHidden, placement),
        .query_norm       = bf16("/query_norm", {kQsaHeadDim}),
        .key_norm         = bf16("/key_norm", {kQsaHeadDim}),
        .index_query      = bf16("/index_query", {kQsaIndexQueryDim, kHidden}),
        .index_key        = bf16("/index_key", {kQsaIndexHeadDim, kHidden}),
        .index_query_norm = bf16("/index_query_norm", {kQsaIndexHeadDim}),
        .index_key_norm   = bf16("/index_key_norm", {kQsaIndexHeadDim}),
        .output = bind_fp8(binder, a + "/output", kHidden, kMixerOutputColumns, placement),
    };
}

GdnPlan bind_gdn(WeightBinder& binder, const std::string& g) {
    return GdnPlan{
        .query_key_value_z =
            bind_fp8(binder, g + "/query_key_value_z", kGdnProjectionRows, kHidden),
        // Artifact [4,8192], tap-major: Tensor ne {8192,4} as causal_conv1d reads it.
        .convolution = bind_blob(binder, g + "/convolution", NumericFormat::BF16,
                                 {kGdnConvKernel, kGdnConvChannels}),
        .gate_projection =
            bind_blob(binder, g + "/a_b_projection", NumericFormat::BF16, {kGdnGateRows, kHidden}),
        .a_log   = bind_blob(binder, g + "/a_log", NumericFormat::FP32, {kGdnValueHeads}),
        .dt_bias = bind_blob(binder, g + "/dt_bias", NumericFormat::FP32, {kGdnValueHeads}),
        .norm    = bind_blob(binder, g + "/norm", NumericFormat::BF16, {kGdnHeadDim}),
        .output  = bind_fp8(binder, g + "/output", kHidden, kMixerOutputColumns),
    };
}

void validate_frontend(const artifact::Binder& binder, const qwen3::FrontendResourcePlan& plan) {
    using namespace qwen3::frontend_internal;
    // Qwen4 tokenizer-compat/chat_template.jinja (upstream Qwen4 template identity).
    constexpr Sha256Digest kQwen4TemplateDigest{
        0x33, 0xd8, 0xfe, 0x1c, 0xbc, 0x49, 0xb3, 0x32, 0x0a, 0xf4, 0xaf,
        0xe5, 0x4b, 0x00, 0xb9, 0xcb, 0x14, 0xdb, 0xf2, 0x67, 0x45, 0xe2,
        0x28, 0x4f, 0xa6, 0x01, 0xbb, 0xf4, 0x6e, 0xb9, 0x58, 0xe0,
    };
    const auto resource = [&](ObjectHandle handle) {
        const auto bytes = binder.payload(handle).data;
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    const auto digest = sha256(resource(plan.chat_template_jinja));
    if (digest != kQwen4TemplateDigest) {
        throw artifact::ArtifactError("unsupported Qwen4 frontend/chat_template.jinja (sha256 " +
                                      sha256_hex(digest) + ")");
    }
    try {
        const Tokenizer tokenizer(
            {.tokenizer_json         = resource(plan.tokenizer_json),
             .tokenizer_config_json  = resource(plan.tokenizer_config_json),
             .generation_config_json = resource(plan.generation_config_json)});
        if (!tokenizer.has_exact_token_domain(Geometry::token_domain)) {
            throw artifact::ArtifactError("Qwen4 frontend/tokenizer.json: expected exact token "
                                          "domain [0," +
                                          std::to_string(Geometry::token_domain) + ")");
        }
    } catch (const std::invalid_argument& error) {
        throw artifact::ArtifactError(std::string("invalid Qwen4 tokenizer resources: ") +
                                      error.what());
    }
}

// The MoE hyper-connection, control projection and shared expert of one block.
void bind_moe(WeightBinder& binder, const std::string& prefix, LayerPlan& layer_plan,
              Placement placement = Placement::Device) {
    layer_plan.moe_connection = bind_hyper_connection(binder, prefix + "/moe_hyper_connection",
                                                      HyperConnectionKind::BlockRead, placement);
    const std::string moe     = prefix + "/moe";
    layer_plan.moe_control    = bind_blob(binder, moe + "/control", NumericFormat::BF16,
                                          {kMoeControlRows, kHidden}, placement);
    // The shared expert: three FP8 row-scaled matrices, gate and up [I,H], down [H,I].
    layer_plan.shared_gate =
        bind_fp8(binder, moe + "/shared_gate", kMoe.intermediate, kHidden, placement);
    layer_plan.shared_up =
        bind_fp8(binder, moe + "/shared_up", kMoe.intermediate, kHidden, placement);
    layer_plan.shared_down =
        bind_fp8(binder, moe + "/shared_down", kHidden, kMoe.intermediate, placement);
}

bool fitq_mtp() {
    const std::string prefix = fitq_experts();
    return !prefix.empty() && std::filesystem::exists(prefix + ".mtp.records");
}

// The optional `mtp/` companion: all or nothing, keyed by its first object.
std::optional<MtpPlan> bind_mtp(WeightBinder& binder, Placement placement) {
    if (!binder.contains("mtp/hidden_norm")) { return std::nullopt; }
    MtpPlan plan;
    plan.hidden_norm = bind_blob(binder, "mtp/hidden_norm", NumericFormat::BF16,
                                 {kHyperConnection.flat()}, placement);
    plan.embedding_norm =
        bind_blob(binder, "mtp/embedding_norm", NumericFormat::BF16, {kHidden}, placement);
    plan.hidden_projection = bind_fp8(binder, "mtp/hidden_projection", kHidden, kHidden, placement);
    plan.embedding_projection =
        bind_fp8(binder, "mtp/embedding_projection", kHidden, kHidden, placement);
    const std::string layer     = "mtp/layer";
    plan.layer.mixer_connection = bind_hyper_connection(binder, layer + "/mixer_hyper_connection",
                                                        HyperConnectionKind::BlockRead, placement);
    plan.attention              = bind_qsa(binder, layer + "/attention", placement);
    bind_moe(binder, layer, plan.layer, placement);
    plan.final_connection = bind_hyper_connection(binder, "mtp/final_hyper_connection",
                                                  HyperConnectionKind::FinalRead, placement);
    const ObjectHandle scales =
        artifact::bind_tensor(binder, kMtpMatrixScales, NumericFormat::FP32,
                              {1, u64(kMoeExperts), u64(kExpertMatrices)}, placement);
    check_matrix_scales(binder.payload(scales).data, kMoeExperts, kMtpMatrixScales);
    const std::initializer_list<std::uint64_t> shape{u64(kMoeExperts), u64(kHidden),
                                                     u64(kMoe.intermediate)};
    plan.records =
        fitq_mtp() ? binder.replaced(std::string(kMtpRecords), NumericFormat::E2M1G16_E4M3FN, shape)
                   : artifact::bind_tensor(binder, kMtpRecords, NumericFormat::E2M1G16_E4M3FN,
                                           shape, placement);
    plan.matrix_scales = BlobPlan{
        .object = scales, .shape = {kExpertMatrices, kMoeExperts}, .format = NumericFormat::FP32};
    return plan;
}

ModelPlan bind_model(WeightBinder& binder, bool enable_dflash, bool enable_mtp) {
    ModelPlan plan;
    plan.frontend = qwen3::bind_frontend_resources(binder);
    validate_frontend(binder, plan.frontend);
    plan.embedding = bind_embedding(binder);
    for (std::int32_t layer = 0; layer < kLayers; ++layer) {
        const std::string prefix = "text/layers/" + std::to_string(layer);
        LayerPlan& layer_plan    = plan.layers.at(static_cast<std::size_t>(layer));
        if (layer == kPleLayer) {
            plan.ple   = bind_ple(binder, prefix + "/ple");
            plan.ngram = bind_ngram_constants(binder, prefix + "/ple");
        }
        layer_plan.mixer_connection = bind_hyper_connection(
            binder, prefix + "/mixer_hyper_connection", HyperConnectionKind::BlockRead);
        if (is_qsa_layer(layer)) {
            plan.qsa.at(static_cast<std::size_t>(qsa_index(layer))) =
                bind_qsa(binder, prefix + "/attention");
        } else {
            plan.gdn.at(static_cast<std::size_t>(gdn_index(layer))) =
                bind_gdn(binder, prefix + "/gdn");
        }
        bind_moe(binder, prefix, layer_plan);
    }
    plan.final_connection = bind_hyper_connection(binder, "text/final_hyper_connection",
                                                  HyperConnectionKind::FinalRead);
    plan.head             = bind_fp8(binder, "text/output_head", kVocabRows, kHidden);
    bind_routed_experts(binder, plan);
    plan.dflash =
        bind_dflash_companion(binder, enable_dflash ? artifact::TensorPlacement::Device
                                                    : artifact::TensorPlacement::ValidateOnly);
    plan.mtp = bind_mtp(binder, enable_mtp ? Placement::Device : Placement::ValidateOnly);
    return plan;
}

} // namespace

namespace {

constexpr std::size_t kFitqSideHeader     = 256;
constexpr std::size_t kFitqSideLayerBytes = 3268864;
// 32-bit words a tile of fq2p5, fq3, fq3p5, fq4, fq4p5, fq5, fq2, fq1p75.
constexpr std::array<std::uint32_t, 8> kFitqWords{20, 24, 28, 32, 36, 40, 16, 14};
constexpr std::size_t kFitqSideBlob = kFitqSideHeader + std::size_t{kLayers} * kFitqSideLayerBytes;

std::vector<char> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) { throw artifact::ArtifactError("cannot read " + path); }
    std::vector<char> data(static_cast<std::size_t>(file.tellg()));
    file.seekg(0);
    file.read(data.data(), static_cast<std::streamsize>(data.size()));
    if (!file) { throw artifact::ArtifactError("cannot read " + path); }
    return data;
}

std::vector<char> read_fitq_side(const std::string& path) {
    auto data = read_file(path);
    std::uint32_t words[4]{};
    std::uint64_t sizes[4]{};
    if (data.size() < kFitqSideBlob) {
        throw artifact::ArtifactError("truncated FITQ side file " + path);
    }
    std::memcpy(words, data.data() + 8, sizeof words);
    std::memcpy(sizes, data.data() + 24, sizeof sizes);
    if (std::memcmp(data.data(), "NIFITQ2S", 8) != 0 || words[0] != 1 || words[1] != u64(kLayers) ||
        words[2] != u64(kMoeExperts) || sizes[0] != kFitqSideLayerBytes ||
        sizes[1] != kFitqSideBlob || sizes[2] != data.size() - kFitqSideBlob ||
        sizes[3] != u64(kMoe.record_bytes())) {
        throw artifact::ArtifactError("unsupported FITQ side file " + path);
    }
    return data;
}

} // namespace

LoadedModel::LoadedModel(const artifact::Reader& reader, DeviceContext& device,
                         artifact::LoadProgress* progress, bool enable_dflash, bool enable_mtp)
    : experts_{.file = fitq_experts().empty()
                           ? reader.retain_direct_file()
                           : artifact::Reader::open_direct_file(fitq_experts() + ".records")} {
    const artifact::ArtifactIdentity& identity = reader.identity();
    if (identity.model_id != kModelId || identity.weights_id != kWeightsId) {
        throw artifact::ArtifactError("artifact is " + identity.model_id + "/" +
                                      identity.weights_id + ", not " + std::string(kModelId) + "/" +
                                      std::string(kWeightsId));
    }
    if (fitq_dense()) {
        fitq_dense_ =
            std::make_unique<ops::r9700::linear::FitqDenseFile>(fitq_experts() + ".dense");
    }
    WeightBinder binder(reader, fitq_dense_.get());
    const ModelPlan plan = bind_model(binder, enable_dflash, enable_mtp);
    ngram_               = plan.ngram;
    // Bound with these shapes, so the artifact's records have the stride of the MoE kernels.
    const auto bank_bytes = [](std::int32_t experts) {
        const std::array shape{u64(experts), u64(kHidden), u64(kMoe.intermediate)};
        const auto geometry = artifact::expert_tiles_geometry(shape);
        if (geometry.record_bytes != u64(kMoe.record_bytes())) {
            throw artifact::ArtifactError(
                "routed-expert layout disagrees with the MoE record stride");
        }
        return u64(experts) * geometry.record_bytes;
    };
    experts_.bytes        = bank_bytes(kRoutedExpertsTotal);
    experts_.record_count = u64(kRoutedExpertsTotal);
    experts_.record_bytes = u64(kMoe.record_bytes());
    if (fitq_experts().empty()) {
        experts_.absolute_offset =
            reader.payload_offset() +
            std::get<artifact::TensorDescriptor>(binder.descriptor(plan.records)).offset;
    }
    const std::size_t mtp_record_bytes = bank_bytes(kMoeExperts);
    dense_    = artifact::materialize(reader, binder.finish(), device, progress);
    frontend_ = qwen3::take_frontend_resources(dense_, plan.frontend);

    const auto& d   = dense_;
    view_.embedding = materialize_matrix(d, plan.embedding);
    view_.head      = materialize_matrix(d, plan.head);
    if (enable_dflash && plan.dflash) {
        view_.dflash = materialize_dflash_companion(d, *plan.dflash);
    }
    view_.ple = PleModelWeights{
        .key_projection   = materialize_blob(d, plan.ple.key_projection),
        .value_projection = materialize_blob(d, plan.ple.value_projection),
        .inject =
            PleInjectWeights{
                .norm_key   = materialize_blob(d, plan.ple.key_norm),
                .norm_query = materialize_blob(d, plan.ple.query_norm),
                .norm_conv  = materialize_blob(d, plan.ple.conv_norm),
                .conv       = materialize_blob(d, plan.ple.convolution),
            },
    };
    view_.final_connection     = materialize_hyper_connection(d, plan.final_connection);
    const Tensor matrix_scales = materialize_blob(d, plan.matrix_scales);
    for (std::size_t i = 0; i < view_.gdn.size(); ++i) {
        const GdnPlan& g = plan.gdn.at(i);
        view_.gdn.at(i)  = GdnLayerWeights{
            .query_key_value_z = materialize_matrix(d, g.query_key_value_z),
            .convolution       = materialize_blob(d, g.convolution),
            .gate_projection   = materialize_blob(d, g.gate_projection),
            .a_log             = materialize_blob(d, g.a_log),
            .dt_bias           = materialize_blob(d, g.dt_bias),
            .norm              = materialize_blob(d, g.norm),
            .output            = materialize_matrix(d, g.output),
        };
    }
    for (std::size_t i = 0; i < view_.qsa.size(); ++i) {
        view_.qsa.at(i) = materialize_qsa(d, plan.qsa.at(i));
    }
    // A layer's [256,3] multipliers start 3,072 bytes after the previous layer's.
    constexpr std::size_t kScaleLayerBytes = sizeof(float) * kExpertMatrices * kMoeExperts;
    for (std::size_t layer = 0; layer < view_.layers.size(); ++layer) {
        view_.layers.at(layer) = materialize_layer(
            d, plan.layers.at(layer),
            Tensor(static_cast<std::byte*>(matrix_scales.data) + layer * kScaleLayerBytes,
                   DType::FP32, {kExpertMatrices, kMoeExperts}));
    }
    if (const std::string prefix = fitq_experts(); !prefix.empty()) {
        const auto side = read_fitq_side(prefix + ".side");
        weight_files_   = {prefix + ".records", prefix + ".side"};
        fitq_side_      = DeviceBuffer(side.size());
        fitq_side_.copy_from_host(side.data(), side.size());
        // The streams fill only the start of a record: resident copies keep that part.
        experts_.used_bytes.assign(experts_.record_count,
                                   static_cast<std::uint32_t>(experts_.record_bytes));
        const auto* base = static_cast<const std::uint8_t*>(fitq_side_.data());
        // A layer outside the mask keeps the artifact's own records (copied into the records file).
        std::uint64_t mask = 0;
        std::memcpy(&mask, side.data() + 56, sizeof mask);
        for (std::size_t layer = 0; layer < view_.layers.size(); ++layer) {
            if (((mask >> layer) & 1U) == 0U) { continue; }
            for (std::size_t expert = 0; expert < u64(kMoeExperts); ++expert) {
                const auto* head = reinterpret_cast<const std::uint8_t*>(side.data()) +
                                   kFitqSideHeader + layer * kFitqSideLayerBytes + expert * 32;
                std::uint32_t down_offset = 0;
                std::memcpy(&down_offset, head + 12, sizeof down_offset);
                if (head[0] >= kFitqWords.size() || head[1] >= kFitqWords.size()) {
                    throw artifact::ArtifactError("unsupported FITQ code in " + prefix + ".side");
                }
                // 128 x 64 gate_up tiles, 32 x 128 down tiles, W words each.
                const std::uint32_t gate_up = 8192U * 4U * kFitqWords.at(head[0]);
                const std::uint32_t down    = 4096U * 4U * kFitqWords.at(head[1]);
                const std::uint32_t used    = head[2] != 0 ? gate_up : gate_up + down;
                // Down streams outside the record lie whole in the side file's blob.
                if (used > experts_.record_bytes ||
                    (head[2] == 0 ? down_offset != gate_up
                                  : down_offset < kFitqSideBlob ||
                                        std::uint64_t{down_offset} + down > side.size())) {
                    throw artifact::ArtifactError("inconsistent FITQ record in " + prefix +
                                                  ".side");
                }
                experts_.used_bytes.at(layer * u64(kMoeExperts) + expert) = used;
            }
            view_.layers.at(layer).experts.fitq_side =
                base + kFitqSideHeader + layer * kFitqSideLayerBytes;
            view_.layers.at(layer).experts.fitq_base = base;
        }
        // Whole slots, or else packed: the record source checks the sum of the used bytes.
        const auto file_bytes = std::filesystem::file_size(prefix + ".records");
        experts_.packed       = file_bytes != experts_.bytes;
        experts_.bytes        = file_bytes;
    }
    if (enable_mtp) {
        if (!plan.mtp) {
            throw artifact::ArtifactError("the artifact has no mtp/ companion (--spec mtp)");
        }
        const MtpPlan& m = *plan.mtp;
        view_.mtp        = MtpWeights{
            .hidden_norm          = materialize_blob(d, m.hidden_norm),
            .embedding_norm       = materialize_blob(d, m.embedding_norm),
            .hidden_projection    = materialize_matrix(d, m.hidden_projection),
            .embedding_projection = materialize_matrix(d, m.embedding_projection),
            .layer            = materialize_layer(d, m.layer, materialize_blob(d, m.matrix_scales)),
            .attention        = materialize_qsa(d, m.attention),
            .final_connection = materialize_hyper_connection(d, m.final_connection),
            .expert_records   = {},
        };
        if (!fitq_mtp()) {
            view_.mtp->expert_records = DeviceSpan{d.device_data(m.records), mtp_record_bytes};
        } else {
            // One code for each matrix kind, so the records lie back to back at one stride.
            const std::string path = fitq_experts() + ".mtp";
            const auto side        = read_file(path + ".side");
            const auto streams     = read_file(path + ".records");
            if (side.size() != kFitqSideLayerBytes || streams.size() % kMoeExperts != 0) {
                throw artifact::ArtifactError("unsupported FITQ files " + path);
            }
            for (std::size_t expert = 0; expert < u64(kMoeExperts); ++expert) {
                const auto* head = reinterpret_cast<const std::uint8_t*>(side.data()) + expert * 32;
                std::uint32_t down_offset = 0;
                std::memcpy(&down_offset, head + 12, sizeof down_offset);
                if (head[0] >= kFitqWords.size() || head[1] >= kFitqWords.size() || head[2] != 0 ||
                    down_offset != 8192U * 4U * kFitqWords.at(head[0]) ||
                    down_offset + 4096U * 4U * kFitqWords.at(head[1]) !=
                        streams.size() / kMoeExperts) {
                    throw artifact::ArtifactError("inconsistent FITQ record in " + path + ".side");
                }
            }
            weight_files_.insert(weight_files_.end(), {path + ".records", path + ".side"});
            fitq_mtp_side_ = DeviceBuffer(side.size());
            fitq_mtp_side_.copy_from_host(side.data(), side.size());
            fitq_mtp_records_ = DeviceBuffer(streams.size());
            fitq_mtp_records_.copy_from_host(streams.data(), streams.size());
            view_.mtp->expert_records = DeviceSpan{fitq_mtp_records_.data(), streams.size()};
            auto& bank                = view_.mtp->layer.experts;
            bank.fitq_side            = static_cast<const std::uint8_t*>(fitq_mtp_side_.data());
            bank.fitq_base            = bank.fitq_side;
        }
    }
    if (fitq_dense_) {
        fitq_dense_->upload();
        weight_files_.emplace_back(fitq_experts() + ".dense");
        view_.fitq_dense = fitq_dense_.get();
    }
}

std::size_t LoadedModel::device_weight_bytes() const noexcept {
    return dense_.stats().device_capacity_bytes + fitq_side_.size() + fitq_mtp_side_.size() +
           fitq_mtp_records_.size() + (fitq_dense_ ? fitq_dense_->device_bytes() : 0);
}

} // namespace ninfer::targets::qwen4_35b_a3b
