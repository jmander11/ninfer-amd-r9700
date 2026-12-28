#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace ninfer::artifact {

class ArtifactError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

enum class NumericFormat {
    BF16,
    FP32,
    I32,
    Q4G64_F16S,
    Q5G64_F16S,
    Q6G64_F16S,
    W8G32_F16S,
    F8E4M3_ROW_F32S,
    LQ4,
    E2M1G16_E4M3FN,
    NVFP4,
};

enum class StorageLayout {
    ContiguousLeV1,
    RowSplitK128V1,
    RowScaledK128V1,
    R9700Q4G64N16K16V1,
    R9700W8G32N16K16V1,
    R9700Lq4N16K64V1,
    MoeExpertTilesV1,
    BlockScaleK16M128x4V1,
};

enum class ResourceEncoding {
    RawBytesV1,
};

std::string_view format_name(NumericFormat format) noexcept;
std::string_view layout_name(StorageLayout layout) noexcept;
std::string_view encoding_name(ResourceEncoding encoding) noexcept;

std::uint64_t tensor_alignment(StorageLayout layout) noexcept;
std::uint64_t resource_alignment(ResourceEncoding encoding) noexcept;
std::uint64_t tensor_encoded_size(StorageLayout layout, NumericFormat format,
                                  std::span<const std::uint64_t> shape);

struct RowSplitGeometry {
    std::uint64_t rows                 = 0;
    std::uint64_t columns              = 0;
    std::uint64_t padded_columns       = 0;
    std::uint64_t group_size           = 0;
    std::uint64_t groups_per_row       = 0;
    std::uint64_t low_bytes_per_group  = 0;
    std::uint64_t high_bytes_per_group = 0;
    std::uint64_t low_plane_bytes      = 0;
    std::uint64_t high_plane_offset    = 0;
    std::uint64_t high_plane_bytes     = 0;
    std::uint64_t scale_plane_offset   = 0;
    std::uint64_t scale_plane_bytes    = 0;
    std::uint64_t encoded_bytes        = 0;
};

RowSplitGeometry row_split_geometry(NumericFormat format, std::span<const std::uint64_t> shape);
RowSplitGeometry r9700_q4g64_n16k16_geometry(std::span<const std::uint64_t> shape);
RowSplitGeometry r9700_w8g32_n16k16_geometry(std::span<const std::uint64_t> shape);

struct RowScaledGeometry {
    std::uint64_t rows               = 0;
    std::uint64_t columns            = 0;
    std::uint64_t padded_columns     = 0;
    std::uint64_t code_plane_bytes   = 0;
    std::uint64_t scale_plane_offset = 0;
    std::uint64_t scale_plane_bytes  = 0;
    std::uint64_t encoded_bytes      = 0;
};

RowScaledGeometry row_scaled_geometry(NumericFormat format, std::span<const std::uint64_t> shape);

// r9700-lq4-n16k64-v1 (N % 16 == 0, K128 padding): N16 x K64 tiles, tile index
// (r / 16) * (K / 64) + k / 64; slot 16 * ((k % 64) / 32) + r % 16 of a tile holds 16 packed code
// bytes (32 four-bit codes, low nibble = even k) in the 512-byte code tile and one group code in
// the 32-byte group tile; FP32 row multipliers [N] follow. Planes are 256-byte aligned.
struct CodebookGeometry {
    std::uint64_t rows               = 0;
    std::uint64_t columns            = 0;
    std::uint64_t padded_columns     = 0;
    std::uint64_t code_plane_bytes   = 0;
    std::uint64_t group_plane_offset = 0;
    std::uint64_t group_plane_bytes  = 0;
    std::uint64_t scale_plane_offset = 0;
    std::uint64_t scale_plane_bytes  = 0;
    std::uint64_t encoded_bytes      = 0;
};

CodebookGeometry r9700_lq4_geometry(std::span<const std::uint64_t> shape);

struct ExpertTilesGeometry {
    std::uint64_t gate_up_chunks;
    std::uint64_t down_chunks;
    std::uint64_t record_bytes;
    std::uint64_t encoded_bytes;
};

ExpertTilesGeometry expert_tiles_geometry(std::span<const std::uint64_t> shape);

struct BlockScaleGeometry {
    std::uint64_t code_plane_bytes;
    std::uint64_t scale_plane_offset;
    std::uint64_t scale_plane_bytes;
    std::uint64_t weight_divisor_offset;
    std::uint64_t encoded_bytes;
};

BlockScaleGeometry block_scale_geometry(std::span<const std::uint64_t> shape);

struct TensorDescriptor {
    std::string name;
    std::vector<std::uint64_t> shape;
    NumericFormat format;
    StorageLayout layout;
    std::uint64_t offset;
    std::uint64_t bytes;
};

struct ResourceDescriptor {
    std::string name;
    ResourceEncoding encoding;
    std::uint64_t offset;
    std::uint64_t bytes;
};

using ObjectDescriptor = std::variant<TensorDescriptor, ResourceDescriptor>;

std::string_view object_name(const ObjectDescriptor& object) noexcept;
std::uint64_t object_offset(const ObjectDescriptor& object) noexcept;
std::uint64_t object_bytes(const ObjectDescriptor& object) noexcept;

struct PayloadSpan {
    std::uint64_t absolute_offset;
    std::span<const std::byte> data;
};

struct ArtifactIdentity {
    std::string model_id;
    std::string weights_id;

    bool operator==(const ArtifactIdentity&) const = default;
};

struct TensorRowRange {
    std::uint64_t first_row;
    std::uint64_t rows;
};

// The name borrows from the Reader's inventory. An absent row range selects the whole tensor;
// row ranges select a rank-two matrix, including its corresponding codes, scales, and divisor.
struct TensorContentSelection {
    std::string_view name;
    std::optional<TensorRowRange> rows;
};

class Reader {
public:
    static constexpr std::size_t direct_io_alignment = 4096;

    // An owned direct-I/O handle to the same open file, without keeping the mapping or
    // directory alive. Reads use the same alignment and short-read contract as Reader.
    class DirectFile {
    public:
        ~DirectFile();
        DirectFile(DirectFile&& other) noexcept;
        DirectFile(const DirectFile&)            = delete;
        DirectFile& operator=(const DirectFile&) = delete;

        std::size_t read_direct(std::uint64_t absolute_offset,
                                std::span<std::byte> destination) const;

    private:
        friend class Reader;

        explicit DirectFile(int fd) noexcept : fd_(fd) {}

        int fd_;
    };

    [[nodiscard]] DirectFile retain_direct_file() const;
    // A direct-I/O handle to another immutable file (records kept outside the artifact).
    [[nodiscard]] static DirectFile open_direct_file(const std::filesystem::path& path);

    explicit Reader(const std::filesystem::path& path);
    ~Reader();

    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&)            = delete;
    Reader& operator=(const Reader&) = delete;

    const ArtifactIdentity& identity() const noexcept;
    const std::vector<ObjectDescriptor>& objects() const noexcept;
    const ObjectDescriptor* find(std::string_view name) const noexcept;

    const std::filesystem::path& path() const noexcept;
    std::uint64_t file_bytes() const noexcept;
    // Stable digest of selected tensor descriptors and encoded bytes. Native tiled row ranges
    // align to N16 and NVFP4 to N128; expert banks are whole-tensor only. File metadata,
    // resources and unselected bytes are excluded.
    [[nodiscard]] std::string
    tensor_content_identity(std::span<const TensorContentSelection> selections) const;
    // Digest of whole files that stand beside an artifact, in the given order: sizes and bytes,
    // no names.
    [[nodiscard]] static std::string
    file_content_identity(std::span<const std::filesystem::path> files);
    std::uint64_t payload_offset() const noexcept;
    PayloadSpan payload(const ObjectDescriptor& object) const;
    PayloadSpan payload(std::string_view name) const;
    std::size_t read_direct(std::uint64_t absolute_offset, std::span<std::byte> destination) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::artifact
