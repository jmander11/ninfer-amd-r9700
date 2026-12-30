#pragma once

#include "core/paged_kv_cache.h"
#include "ninfer/types.h"

#include <cstdint>
#include <span>
#include <vector>

namespace ninfer {

// Growing-cache storage. Fp8KInt4V: one OCP E4M3FN byte per K feature, two signed INT4 V codes per
// byte, and one IEEE binary16 scale per V group, with no K scale, K mean or fourth plane. Nvfp4:
// two E2M1 codes per byte for K and for V, and one E4M3FN scale per G16 group of each. TqK4V3: two
// rotated 4-bit K codes per byte, 3-bit V codes as twelve bytes per 32 features (two 2-bit
// magnitude words and one sign word), and one binary16 scale per head vector of each; its value
// group is unused. Planes of a layer are ordered K, V, V scale, then the K scale of the four-plane
// codecs, which shares K's layout. Target code selects the model geometry and codec profile.
enum class Fp8KInt4VPlaneLayout : std::uint8_t {
    FeatureFastestPageMajor,
    TokenFastestHeadMajor,
};

struct Fp8KInt4VPlaneLayouts {
    Fp8KInt4VPlaneLayout key         = Fp8KInt4VPlaneLayout::FeatureFastestPageMajor;
    Fp8KInt4VPlaneLayout value       = Fp8KInt4VPlaneLayout::FeatureFastestPageMajor;
    Fp8KInt4VPlaneLayout value_scale = Fp8KInt4VPlaneLayout::FeatureFastestPageMajor;

    friend bool operator==(const Fp8KInt4VPlaneLayouts&, const Fp8KInt4VPlaneLayouts&) = default;
};

[[nodiscard]] constexpr std::size_t kv_planes_per_layer(KvCacheFormat format) noexcept {
    return format == KvCacheFormat::Fp8KInt4V ? 3U : 4U;
}

struct Fp8KInt4VPagedKVSpec {
    KvCacheFormat format                = KvCacheFormat::Fp8KInt4V;
    std::uint32_t page_group_count      = 0;
    std::uint32_t logical_page_capacity = 0;
    std::int32_t table_rows             = 0;
    std::int32_t layer_count            = 0;
    std::int32_t head_dim               = 0;
    std::int32_t num_kv_heads           = 0;
    std::int32_t value_group            = 0;
    Fp8KInt4VPlaneLayouts plane_layouts;
};

struct Fp8KInt4VPagedKVPoolLayout {
    Fp8KInt4VPagedKVSpec spec;
    PagedKVPoolLayout storage;
};

// RAM images bind this semantic identity before any physical byte is restored. Tensor extents
// alone cannot distinguish a future codec revision with the same storage widths.
struct Fp8KInt4VSemanticFingerprint {
    static constexpr std::uint32_t kFormatVersion = 1;
    std::uint32_t format_version                  = kFormatVersion;
    KvCacheFormat format                          = KvCacheFormat::Fp8KInt4V;
    std::uint32_t page_size                       = kPagedKVPageSize;
    std::uint32_t page_group_count                = 0;
    std::uint32_t logical_page_capacity           = 0;
    std::int32_t layer_count                      = 0;
    std::int32_t head_dim                         = 0;
    std::int32_t num_kv_heads                     = 0;
    std::int32_t value_group                      = 0;
    Fp8KInt4VPlaneLayouts plane_layouts;

    friend bool operator==(const Fp8KInt4VSemanticFingerprint&,
                           const Fp8KInt4VSemanticFingerprint&) = default;
};

[[nodiscard]] Fp8KInt4VSemanticFingerprint
fp8_k_int4_v_semantic_fingerprint(const Fp8KInt4VPagedKVSpec& spec) noexcept;
void require_fp8_k_int4_v_semantic_fingerprint(const Fp8KInt4VSemanticFingerprint& stored,
                                               const Fp8KInt4VSemanticFingerprint& expected);

// A semantic view for one Qwen text or MTP layer. Every field of the format is a required
// persistent plane (key_scale_pages only for the four-plane codecs); append status and position
// uniqueness are transaction inputs owned by the calling Op, not persistent cache planes.
// block_table is the allocation-owned row selected for this sequence.
struct Fp8KInt4VPagedKVLayerView {
    KvCacheFormat format = KvCacheFormat::Fp8KInt4V;
    Tensor key_pages;
    Tensor value_pages;
    Tensor value_scale_pages;
    Tensor key_scale_pages;
    Tensor block_table;
    std::int32_t head_dim     = 0;
    std::int32_t num_kv_heads = 0;
    std::int32_t value_group  = 0;
    Fp8KInt4VPlaneLayouts plane_layouts;
};

// The host-side half of an append transaction. The target constructs this before launching the
// HIP codec, using the exact logical positions it will append. This makes page-table coverage and
// non-overlapping packed-byte writes a checked cache invariant instead of a kernel convention.
//
// The caller owns a zeroed device status word for the matching launch. It must inspect that word
// after the launch is complete and publish neither the valid frontier nor generated tokens unless
// it remains zero. The raw HIP codec ORs its rejection bits into that word; this binding contains
// only represented cache state and no runtime API handle.
struct Fp8KInt4VAppendBinding {
    Fp8KInt4VPagedKVLayerView cache;
    std::span<const std::uint32_t> logical_positions;
    std::uint32_t mapped_pages = 0;
};

[[nodiscard]] Fp8KInt4VPagedKVPoolLayout
plan_fp8_k_int4_v_paged_kv_pool(LayoutBuilder& builder, const Fp8KInt4VPagedKVSpec& spec);

// Core plane inventory in layer-major order; callers may append their own sidecars.
[[nodiscard]] std::vector<PagedKVPlaneSpec>
fp8_k_int4_v_paged_kv_plane_specs(const Fp8KInt4VPagedKVSpec& spec);

// Checks and binds a complete core subrange from larger storage. The owning typed pool must
// separately check its total inventory. The original core-only binder below still requires an
// exact core-only pool.
[[nodiscard]] Fp8KInt4VPagedKVLayerView
fp8_k_int4_v_paged_kv_layer_subrange(const PagedKVPool& pool, const Fp8KInt4VPagedKVSpec& spec,
                                     std::size_t first_core_plane, std::int32_t layer_index,
                                     std::int32_t table_row);

// Binds exactly the planes belonging to layer_index and one already-owned block-table row.
// This validates the physical geometry before a device Op receives raw pointers.
[[nodiscard]] Fp8KInt4VPagedKVLayerView
fp8_k_int4_v_paged_kv_layer_view(const PagedKVPool& pool, const Fp8KInt4VPagedKVSpec& spec,
                                 std::int32_t layer_index, std::int32_t table_row);

// Validates the cache-owned allocation mapping and distinct logical positions, then produces the
// device-Op binding. Positions may be unordered, but every logical page they name must already be
// materialized by allocation. Duplicate positions are rejected because packed INT4 V bytes and V
// scales are single-writer storage.
[[nodiscard]] Fp8KInt4VAppendBinding
bind_fp8_k_int4_v_append(const PagedKVAllocation& allocation, const PagedKVPool& pool,
                         const Fp8KInt4VPagedKVSpec& spec, std::int32_t layer_index,
                         std::span<const std::uint32_t> logical_positions);

} // namespace ninfer
