#include "artifact/reader.h"

#include <limits>

namespace ninfer::artifact {
namespace {

constexpr std::uint64_t kTensorAlignment = 256;
constexpr std::uint64_t kKAlignment      = 128;

std::uint64_t checked_add(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (b > std::numeric_limits<std::uint64_t>::max() - a) {
        throw ArtifactError(std::string(label) + " overflows u64");
    }
    return a + b;
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b, std::string_view label) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw ArtifactError(std::string(label) + " overflows u64");
    }
    return a * b;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment, std::string_view label) {
    const auto biased = checked_add(value, alignment - 1, label);
    return biased / alignment * alignment;
}

struct QuantGeometry {
    std::uint64_t group_size;
    std::uint64_t base_bytes_per_group;
    std::uint64_t high_bytes_per_group;
};

QuantGeometry quant_geometry(NumericFormat format) {
    switch (format) {
    case NumericFormat::Q4G64_F16S:
        return {64, 32, 0};
    case NumericFormat::Q5G64_F16S:
        return {64, 32, 8};
    case NumericFormat::Q6G64_F16S:
        return {64, 32, 16};
    case NumericFormat::W8G32_F16S:
        return {32, 32, 0};
    default:
        throw ArtifactError("row-split-k128-v1 requires a grouped quantized format");
    }
}

std::uint64_t direct_word_bytes(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
        return 2;
    case NumericFormat::FP32:
    case NumericFormat::I32:
        return 4;
    default:
        throw ArtifactError("contiguous-le-v1 requires BF16, FP32, or I32");
    }
}

} // namespace

std::string_view format_name(NumericFormat format) noexcept {
    switch (format) {
    case NumericFormat::BF16:
        return "BF16";
    case NumericFormat::FP32:
        return "FP32";
    case NumericFormat::I32:
        return "I32";
    case NumericFormat::Q4G64_F16S:
        return "Q4G64_F16S";
    case NumericFormat::Q5G64_F16S:
        return "Q5G64_F16S";
    case NumericFormat::Q6G64_F16S:
        return "Q6G64_F16S";
    case NumericFormat::W8G32_F16S:
        return "W8G32_F16S";
    case NumericFormat::F8E4M3_ROW_F32S:
        return "F8E4M3_ROW_F32S";
    case NumericFormat::LQ4:
        return "LQ4";
    case NumericFormat::E2M1G16_E4M3FN:
        return "E2M1G16_E4M3FN";
    case NumericFormat::NVFP4:
        return "NVFP4";
    }
    return {};
}

std::string_view layout_name(StorageLayout layout) noexcept {
    switch (layout) {
    case StorageLayout::ContiguousLeV1:
        return "contiguous-le-v1";
    case StorageLayout::RowSplitK128V1:
        return "row-split-k128-v1";
    case StorageLayout::RowScaledK128V1:
        return "row-scaled-k128-v1";
    case StorageLayout::R9700Q4G64N16K16V1:
        return "r9700-q4g64-n16-k16-v1";
    case StorageLayout::R9700W8G32N16K16V1:
        return "r9700-w8g32-n16-k16-v1";
    case StorageLayout::R9700Lq4N16K64V1:
        return "r9700-lq4-n16k64-v1";
    case StorageLayout::MoeExpertTilesV1:
        return "moe-expert-tiles-v1";
    case StorageLayout::BlockScaleK16M128x4V1:
        return "blockscale-k16-m128x4-v1";
    }
    return {};
}

std::string_view encoding_name(ResourceEncoding encoding) noexcept {
    switch (encoding) {
    case ResourceEncoding::RawBytesV1:
        return "raw-bytes-v1";
    }
    return {};
}

std::uint64_t tensor_alignment(StorageLayout) noexcept { return kTensorAlignment; }

std::uint64_t resource_alignment(ResourceEncoding) noexcept { return 1; }

std::uint64_t tensor_encoded_size(StorageLayout layout, NumericFormat format,
                                  std::span<const std::uint64_t> shape) {
    if (layout == StorageLayout::ContiguousLeV1) {
        if (shape.size() > 16) {
            throw ArtifactError("contiguous-le-v1 supports rank 0 through 16");
        }
        std::uint64_t elements = 1;
        for (const auto dim : shape) {
            if (dim == 0) { throw ArtifactError("tensor shape dimensions must be positive"); }
            elements = checked_mul(elements, dim, "tensor element count");
        }
        return checked_mul(elements, direct_word_bytes(format), "tensor encoded size");
    }

    if (layout == StorageLayout::RowSplitK128V1) {
        if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
            throw ArtifactError("row-split-k128-v1 requires a positive rank-two shape");
        }
        return row_split_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::RowScaledK128V1) {
        if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
            throw ArtifactError("row-scaled-k128-v1 requires a positive rank-two shape");
        }
        return row_scaled_geometry(format, shape).encoded_bytes;
    }
    if (layout == StorageLayout::R9700Q4G64N16K16V1) {
        if (format != NumericFormat::Q4G64_F16S) {
            throw ArtifactError("r9700-q4g64-n16-k16-v1 requires Q4G64_F16S");
        }
        return r9700_q4g64_n16k16_geometry(shape).encoded_bytes;
    }
    if (layout == StorageLayout::R9700Lq4N16K64V1) {
        if (format != NumericFormat::LQ4) {
            throw ArtifactError("r9700-lq4-n16k64-v1 requires LQ4");
        }
        return r9700_lq4_geometry(shape).encoded_bytes;
    }
    if (layout == StorageLayout::R9700W8G32N16K16V1) {
        if (format != NumericFormat::W8G32_F16S) {
            throw ArtifactError("r9700-w8g32-n16-k16-v1 requires W8G32_F16S");
        }
        return r9700_w8g32_n16k16_geometry(shape).encoded_bytes;
    }
    if (layout == StorageLayout::MoeExpertTilesV1) {
        if (format != NumericFormat::E2M1G16_E4M3FN) {
            throw ArtifactError("moe-expert-tiles-v1 requires E2M1G16_E4M3FN");
        }
        return expert_tiles_geometry(shape).encoded_bytes;
    }
    if (layout == StorageLayout::BlockScaleK16M128x4V1) {
        if (format != NumericFormat::NVFP4) {
            throw ArtifactError("blockscale-k16-m128x4-v1 requires NVFP4");
        }
        return block_scale_geometry(shape).encoded_bytes;
    }
    throw ArtifactError("unknown tensor layout");
}

ExpertTilesGeometry expert_tiles_geometry(std::span<const std::uint64_t> shape) {
    if (shape.size() != 3 || shape[0] == 0 || shape[1] == 0 || shape[2] == 0 ||
        shape[1] % 128 != 0 || shape[2] % 128 != 0) {
        throw ArtifactError(
            "moe-expert-tiles-v1 requires positive [E,H,I] with H and I divisible by 128");
    }
    const auto gate_up = checked_mul(shape[2] / 16, shape[1] / 128, "gate/up chunks");
    const auto down    = checked_mul(shape[1] / 32, shape[2] / 128, "down chunks");
    // 32 x 128 elements per chunk, one nibble per element and one scale per 16.
    constexpr std::uint64_t kChunkBytes = 32 * 128 / 2 + 32 * 128 / 16;
    const auto chunks                   = checked_add(gate_up, down, "expert chunks per record");
    const auto stride = align_up(checked_mul(chunks, kChunkBytes, "expert record bytes"),
                                 kTensorAlignment, "expert record stride");
    return {gate_up, down, stride, checked_mul(shape[0], stride, "expert bank bytes")};
}

BlockScaleGeometry block_scale_geometry(std::span<const std::uint64_t> shape) {
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0 || shape[0] % 128 != 0 ||
        shape[1] % 64 != 0) {
        throw ArtifactError(
            "blockscale-k16-m128x4-v1 requires positive [N,K] with N divisible by 128 and K by 64");
    }
    const auto codes        = checked_mul(shape[0], shape[1] / 2, "NVFP4 code bytes");
    const auto scale_offset = align_up(codes, kTensorAlignment, "NVFP4 scale offset");
    const auto scales       = checked_mul(shape[0], shape[1] / 16, "NVFP4 scale bytes");
    const auto divisor      = checked_add(scale_offset, scales, "NVFP4 divisor offset");
    return {codes, scale_offset, scales, divisor, checked_add(divisor, 4, "NVFP4 tensor bytes")};
}

RowSplitGeometry r9700_w8g32_n16k16_geometry(std::span<const std::uint64_t> shape) {
    if (shape.size() != 2 || shape[0] == 0 || shape[0] % 16 != 0 || shape[1] == 0) {
        throw ArtifactError(
            "r9700-w8g32-n16-k16-v1 requires positive rank-two shape and N divisible by 16");
    }
    return row_split_geometry(NumericFormat::W8G32_F16S, shape);
}

RowSplitGeometry row_split_geometry(NumericFormat format, std::span<const std::uint64_t> shape) {
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
        throw ArtifactError("row-split-k128-v1 requires a positive rank-two shape");
    }
    const auto format_geometry = quant_geometry(format);
    RowSplitGeometry out;
    out.rows                 = shape[0];
    out.columns              = shape[1];
    out.padded_columns       = align_up(shape[1], kKAlignment, "padded K");
    out.group_size           = format_geometry.group_size;
    out.groups_per_row       = out.padded_columns / out.group_size;
    out.low_bytes_per_group  = format_geometry.base_bytes_per_group;
    out.high_bytes_per_group = format_geometry.high_bytes_per_group;
    const auto groups        = checked_mul(out.rows, out.groups_per_row, "physical group count");
    out.low_plane_bytes      = checked_mul(groups, out.low_bytes_per_group, "base plane bytes");
    out.high_plane_bytes     = checked_mul(groups, out.high_bytes_per_group, "high plane bytes");
    out.scale_plane_bytes    = checked_mul(groups, 2, "scale plane bytes");
    out.high_plane_offset    = align_up(out.low_plane_bytes, kTensorAlignment, "high plane offset");
    const auto aligned_high =
        align_up(out.high_plane_bytes, kTensorAlignment, "scale plane alignment");
    out.scale_plane_offset = checked_add(out.high_plane_offset, aligned_high, "scale plane offset");
    out.encoded_bytes =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "tensor encoded size");
    return out;
}

RowSplitGeometry r9700_q4g64_n16k16_geometry(std::span<const std::uint64_t> shape) {
    if (shape.size() != 2 || shape[0] == 0 || shape[0] % 16 != 0 || shape[1] == 0) {
        throw ArtifactError(
            "r9700-q4g64-n16-k16-v1 requires a positive rank-two shape with N divisible by 16");
    }
    RowSplitGeometry out;
    out.rows                = shape[0];
    out.columns             = shape[1];
    out.padded_columns      = align_up(shape[1], kKAlignment, "padded K");
    out.group_size          = 64;
    out.groups_per_row      = out.padded_columns / 64;
    out.low_bytes_per_group = 32;
    const auto groups       = checked_mul(out.rows, out.groups_per_row, "physical group count");
    out.low_plane_bytes     = checked_mul(groups, 32, "Q4 code plane bytes");
    out.high_plane_offset   = align_up(out.low_plane_bytes, kTensorAlignment, "high plane offset");
    out.scale_plane_offset  = out.high_plane_offset;
    out.scale_plane_bytes   = checked_mul(groups, 2, "Q4 scale plane bytes");
    out.encoded_bytes =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "tensor encoded size");
    return out;
}

RowScaledGeometry row_scaled_geometry(NumericFormat format, std::span<const std::uint64_t> shape) {
    if (format != NumericFormat::F8E4M3_ROW_F32S) {
        throw ArtifactError("row-scaled-k128-v1 requires F8E4M3_ROW_F32S");
    }
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
        throw ArtifactError("row-scaled-k128-v1 requires a positive rank-two shape");
    }
    RowScaledGeometry out;
    out.rows             = shape[0];
    out.columns          = shape[1];
    out.padded_columns   = align_up(shape[1], kKAlignment, "padded K");
    out.code_plane_bytes = checked_mul(out.rows, out.padded_columns, "FP8 code plane bytes");
    out.scale_plane_offset =
        align_up(out.code_plane_bytes, kTensorAlignment, "FP8 scale plane offset");
    out.scale_plane_bytes = checked_mul(out.rows, 4, "FP8 scale plane bytes");
    out.encoded_bytes =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "tensor encoded size");
    return out;
}

CodebookGeometry r9700_lq4_geometry(std::span<const std::uint64_t> shape) {
    if (shape.size() != 2 || shape[0] == 0 || shape[0] % 16 != 0 || shape[1] == 0) {
        throw ArtifactError(
            "r9700-lq4-n16k64-v1 requires a positive rank-two shape with N % 16 == 0");
    }
    CodebookGeometry out;
    out.rows               = shape[0];
    out.columns            = shape[1];
    out.padded_columns     = align_up(shape[1], kKAlignment, "padded K");
    out.code_plane_bytes   = checked_mul(out.rows, out.padded_columns / 2, "LQ4 code plane bytes");
    out.group_plane_offset = align_up(out.code_plane_bytes, kTensorAlignment, "LQ4 group offset");
    out.group_plane_bytes  = checked_mul(out.rows, out.padded_columns / 32, "LQ4 group bytes");
    out.scale_plane_offset =
        align_up(checked_add(out.group_plane_offset, out.group_plane_bytes, "LQ4 group plane end"),
                 kTensorAlignment, "LQ4 scale offset");
    out.scale_plane_bytes = checked_mul(out.rows, 4, "LQ4 scale plane bytes");
    out.encoded_bytes =
        checked_add(out.scale_plane_offset, out.scale_plane_bytes, "tensor encoded size");
    return out;
}

} // namespace ninfer::artifact
