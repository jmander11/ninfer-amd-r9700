#include "artifact/typed_binding.h"

#include "artifact/materializer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

namespace ninfer::artifact {

StorageLayout storage_layout_for(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
    case NumericFormat::FP32:
    case NumericFormat::I32:
        return StorageLayout::ContiguousLeV1;
    case NumericFormat::Q4G64_F16S:
        return StorageLayout::R9700Q4G64N16K16V1;
    case NumericFormat::Q5G64_F16S:
    case NumericFormat::Q6G64_F16S:
    case NumericFormat::W8G32_F16S:
        return StorageLayout::RowSplitK128V1;
    case NumericFormat::F8E4M3_ROW_F32S:
        return StorageLayout::RowScaledK128V1;
    case NumericFormat::LQ4:
        return StorageLayout::R9700Lq4N16K64V1;
    case NumericFormat::E2M1G16_E4M3FN:
        return StorageLayout::MoeExpertTilesV1;
    case NumericFormat::NVFP4:
        return StorageLayout::BlockScaleK16M128x4V1;
    }
    throw std::logic_error("unhandled numeric format");
}

namespace {
QType qtype_for(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
        return QType::BF16_CTRL;
    case NumericFormat::FP32:
        return QType::FP32_CTRL;
    case NumericFormat::I32:
        return QType::I32_CTRL;
    case NumericFormat::Q4G64_F16S:
        return QType::Q4G64_F16S;
    case NumericFormat::Q5G64_F16S:
        return QType::Q5G64_F16S;
    case NumericFormat::Q6G64_F16S:
        return QType::Q6G64_F16S;
    case NumericFormat::W8G32_F16S:
        return QType::W8G32_F16S;
    case NumericFormat::F8E4M3_ROW_F32S:
        return QType::F8E4M3_ROW_F32S;
    case NumericFormat::LQ4:
        return QType::LQ4;
    case NumericFormat::NVFP4:
        return QType::NVFP4;
    case NumericFormat::E2M1G16_E4M3FN:
        throw std::logic_error("expert banks are not matrix weights");
    }
    throw std::logic_error("unhandled numeric format");
}

DType dtype_for(NumericFormat format) {
    switch (format) {
    case NumericFormat::BF16:
        return DType::BF16;
    case NumericFormat::FP32:
        return DType::FP32;
    case NumericFormat::I32:
        return DType::I32;
    default:
        throw std::logic_error("quantized format has no direct dtype");
    }
}

Weight contiguous_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                         NumericFormat format, std::int32_t rows, std::int32_t columns) {
    Weight out{};
    out.payload       = materialized.device_data(handle);
    out.qdata         = out.payload;
    out.payload_bytes = static_cast<std::uint64_t>(rows) * columns * dtype_size(dtype_for(format));
    out.qdata_bytes   = out.payload_bytes;
    out.qtype         = qtype_for(format);
    out.layout        = QuantLayout::Contiguous;
    out.n             = rows;
    out.k             = columns;
    out.ndim          = 2;
    out.shape[0]      = rows;
    out.shape[1]      = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = columns;
    return out;
}

Weight row_split_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                        NumericFormat format, std::int32_t rows, std::int32_t columns) {
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const RowSplitGeometry geometry          = row_split_geometry(format, shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(handle));

    Weight out{};
    out.payload          = bytes;
    out.payload_bytes    = geometry.encoded_bytes;
    out.high_plane_bytes = geometry.high_plane_bytes;
    out.qtype            = qtype_for(format);
    out.layout           = QuantLayout::RowSplit;
    out.group_size       = static_cast<std::uint32_t>(geometry.group_size);
    out.qdata            = bytes;
    out.qdata_bytes      = geometry.low_plane_bytes;
    out.qhigh       = geometry.high_plane_bytes == 0 ? nullptr : bytes + geometry.high_plane_offset;
    out.scales      = bytes + geometry.scale_plane_offset;
    out.scale_bytes = geometry.scale_plane_bytes;
    out.n           = rows;
    out.k           = columns;
    out.group       = static_cast<std::int32_t>(geometry.group_size);
    out.scale_dtype = DType::FP16;
    out.ndim        = 2;
    out.shape[0]    = rows;
    out.shape[1]    = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = static_cast<std::int32_t>(geometry.padded_columns);
    return out;
}

Weight row_scaled_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                         NumericFormat format, std::int32_t rows, std::int32_t columns) {
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const RowScaledGeometry geometry         = row_scaled_geometry(format, shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(handle));

    Weight out{};
    out.payload         = bytes;
    out.payload_bytes   = geometry.encoded_bytes;
    out.qtype           = qtype_for(format);
    out.layout          = QuantLayout::RowScaled;
    out.qdata           = bytes;
    out.qdata_bytes     = geometry.code_plane_bytes;
    out.scales          = bytes + geometry.scale_plane_offset;
    out.scale_bytes     = geometry.scale_plane_bytes;
    out.n               = rows;
    out.k               = columns;
    out.scale_dtype     = DType::FP32;
    out.scale_ne[0]     = rows;
    out.scale_nb[0]     = sizeof(float);
    out.ndim            = 2;
    out.shape[0]        = rows;
    out.shape[1]        = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = static_cast<std::int32_t>(geometry.padded_columns);
    return out;
}

// Codes in qdata, group codes in qhigh, FP32 row multipliers in scales.
Weight r9700_lq4_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                        std::int32_t rows, std::int32_t columns) {
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const CodebookGeometry geometry          = r9700_lq4_geometry(shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(handle));
    Weight out{};
    out.payload          = bytes;
    out.payload_bytes    = geometry.encoded_bytes;
    out.high_plane_bytes = geometry.group_plane_bytes;
    out.qtype            = QType::LQ4;
    out.layout           = QuantLayout::Lq4N16K64;
    out.group_size       = 32;
    out.qdata            = bytes;
    out.qdata_bytes      = geometry.code_plane_bytes;
    out.qhigh            = bytes + geometry.group_plane_offset;
    out.scales           = bytes + geometry.scale_plane_offset;
    out.scale_bytes      = geometry.scale_plane_bytes;
    out.n                = rows;
    out.k                = columns;
    out.group            = 32;
    out.scale_dtype      = DType::FP32;
    out.scale_ne[0]      = rows;
    out.scale_nb[0]      = sizeof(float);
    out.ndim             = 2;
    out.shape[0]         = rows;
    out.shape[1]         = columns;
    out.padded_shape[0]  = rows;
    out.padded_shape[1]  = static_cast<std::int32_t>(geometry.padded_columns);
    return out;
}

Weight r9700_q4_n16k16_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                              std::int32_t rows, std::int32_t columns) {
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const RowSplitGeometry geometry          = r9700_q4g64_n16k16_geometry(shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(handle));
    Weight out{};
    out.payload         = bytes;
    out.payload_bytes   = geometry.encoded_bytes;
    out.qtype           = QType::Q4G64_F16S;
    out.layout          = QuantLayout::Q4N16K16;
    out.group_size      = 64;
    out.qdata           = bytes;
    out.qdata_bytes     = geometry.low_plane_bytes;
    out.scales          = bytes + geometry.scale_plane_offset;
    out.scale_bytes     = geometry.scale_plane_bytes;
    out.n               = rows;
    out.k               = columns;
    out.group           = 64;
    out.scale_dtype     = DType::FP16;
    out.ndim            = 2;
    out.shape[0]        = rows;
    out.shape[1]        = columns;
    out.padded_shape[0] = rows;
    out.padded_shape[1] = static_cast<std::int32_t>(geometry.padded_columns);
    return out;
}

} // namespace

ObjectHandle bind_tensor(Binder& binder, std::string_view name, NumericFormat format,
                         std::initializer_list<std::uint64_t> shape, TensorPlacement placement) {
    return bind_tensor(binder, name, format, storage_layout_for(format), shape, placement);
}

ObjectHandle bind_tensor(Binder& binder, std::string_view name, NumericFormat format,
                         StorageLayout layout, std::initializer_list<std::uint64_t> shape,
                         TensorPlacement placement) {
    const ObjectHandle handle = binder.require_tensor(
        name, format, layout, std::span<const std::uint64_t>(shape.begin(), shape.size()));
    if (placement == TensorPlacement::Device) {
        binder.materialize_on_device(handle);
    } else if (placement == TensorPlacement::MappedHost) {
        binder.materialize_on_mapped_host(handle);
    } else {
        binder.validate_only(handle);
    }
    return handle;
}

ObjectHandle bind_device_tensor(Binder& binder, std::string_view name, NumericFormat format,
                                std::initializer_list<std::uint64_t> shape) {
    return bind_tensor(binder, name, format, shape, TensorPlacement::Device);
}

ObjectHandle bind_raw_resource(Binder& binder, std::string_view name) {
    const ObjectHandle handle = binder.require_resource(name, ResourceEncoding::RawBytesV1);
    binder.retain_on_host(handle);
    return handle;
}

Tensor materialized_tensor(const MaterializedArtifact& materialized, ObjectHandle handle,
                           NumericFormat format,
                           std::initializer_list<std::int32_t> internal_shape) {
    return Tensor(materialized.device_data(handle), dtype_for(format), internal_shape);
}

Weight materialized_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                           NumericFormat format, std::int32_t rows, std::int32_t columns) {
    return materialized_weight(materialized, handle, format, rows, columns,
                               storage_layout_for(format));
}

Weight materialized_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                           NumericFormat format, std::int32_t rows, std::int32_t columns,
                           StorageLayout layout) {
    const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(rows),
                                             static_cast<std::uint64_t>(columns)};
    (void)tensor_encoded_size(layout, format, shape);
    if (layout == StorageLayout::R9700W8G32N16K16V1) {
        auto out   = row_split_weight(materialized, handle, format, rows, columns);
        out.layout = QuantLayout::W8N16K16;
        return out;
    }
    if (layout == StorageLayout::ContiguousLeV1) {
        return contiguous_weight(materialized, handle, format, rows, columns);
    }
    if (layout == StorageLayout::RowScaledK128V1) {
        return row_scaled_weight(materialized, handle, format, rows, columns);
    }
    if (layout == StorageLayout::R9700Q4G64N16K16V1) {
        return r9700_q4_n16k16_weight(materialized, handle, rows, columns);
    }
    if (layout == StorageLayout::R9700Lq4N16K64V1) {
        return r9700_lq4_weight(materialized, handle, rows, columns);
    }
    if (layout == StorageLayout::RowSplitK128V1) {
        return row_split_weight(materialized, handle, format, rows, columns);
    }
    throw std::logic_error("layout requires a dedicated materialized weight binder");
}

float nvfp4_weight_divisor(const Binder& binder, ObjectHandle handle) {
    const auto* tensor = std::get_if<TensorDescriptor>(&binder.descriptor(handle));
    if (tensor == nullptr || tensor->format != NumericFormat::NVFP4 ||
        tensor->layout != StorageLayout::BlockScaleK16M128x4V1) {
        throw ArtifactError("expected a block-scaled NVFP4 tensor");
    }
    const auto geometry = block_scale_geometry(tensor->shape);
    const auto data     = binder.payload(handle).data;
    const auto padding  = data.subspan(geometry.code_plane_bytes,
                                       geometry.scale_plane_offset - geometry.code_plane_bytes);
    if (std::ranges::any_of(padding, [](std::byte word) { return word != std::byte{0}; })) {
        throw ArtifactError(tensor->name + ": NVFP4 padding must be zero");
    }
    const auto scales = data.subspan(geometry.scale_plane_offset, geometry.scale_plane_bytes);
    if (std::ranges::any_of(scales, [](std::byte word) { return word > std::byte{0x7e}; })) {
        throw ArtifactError(tensor->name + ": invalid NVFP4 E4M3FN group scale");
    }
    std::uint32_t word = 0;
    for (unsigned int i = 0; i < 4; ++i) {
        word |= std::to_integer<std::uint32_t>(data[geometry.weight_divisor_offset + i]) << (8 * i);
    }
    const float divisor = std::bit_cast<float>(word);
    if (!std::isfinite(divisor) || divisor <= 0.0F) {
        throw ArtifactError(tensor->name + ": NVFP4 divisor must be finite and positive");
    }
    return divisor;
}

Weight materialized_nvfp4_weight(const MaterializedArtifact& materialized, ObjectHandle handle,
                                 std::int32_t rows, std::int32_t columns, float weight_divisor) {
    if (rows <= 0 || columns <= 0 || !std::isfinite(weight_divisor) || weight_divisor <= 0.0F) {
        throw ArtifactError("invalid NVFP4 matrix dimensions or divisor");
    }
    const std::array<std::uint64_t, 2> shape{static_cast<std::uint64_t>(rows),
                                             static_cast<std::uint64_t>(columns)};
    const auto geometry = block_scale_geometry(shape);
    const auto* bytes   = static_cast<const std::byte*>(materialized.device_data(handle));
    Weight out{};
    out.payload              = bytes;
    out.payload_bytes        = geometry.encoded_bytes;
    out.qtype                = QType::NVFP4;
    out.group_size           = 16;
    out.shape[0]             = rows;
    out.shape[1]             = columns;
    out.padded_shape[0]      = rows;
    out.padded_shape[1]      = columns;
    out.ndim                 = 2;
    out.qdata                = bytes;
    out.qdata_bytes          = geometry.code_plane_bytes;
    out.scales               = bytes + geometry.scale_plane_offset;
    out.scale_bytes          = geometry.scale_plane_bytes;
    out.n                    = rows;
    out.k                    = columns;
    out.group                = 16;
    out.layout               = QuantLayout::BlockScaleK16M128x4;
    out.scale_dtype          = DType::FP8_E4M3FN;
    out.weight_scale_divisor = weight_divisor;
    return out;
}

} // namespace ninfer::artifact
