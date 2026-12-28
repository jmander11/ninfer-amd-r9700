#include "core/fp8_int4_paged_kv_cache.h"

#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace ninfer {
namespace {

void validate_spec(const Fp8KInt4VPagedKVSpec& spec) {
    if (spec.layer_count <= 0 || spec.head_dim <= 0 || spec.num_kv_heads <= 0) {
        throw std::invalid_argument(
            "FP8-K/INT4-V cache requires positive layers, dimension, and heads");
    }
    if (spec.value_group != 16 && spec.value_group != 32) {
        throw std::invalid_argument("FP8-K/INT4-V cache V group must be 16 or 32");
    }
    if (spec.head_dim % spec.value_group != 0 || spec.head_dim % 2 != 0) {
        throw std::invalid_argument(
            "FP8-K/INT4-V cache dimension must be even and divisible by V group");
    }
    if ((spec.format == KvCacheFormat::Nvfp4 || spec.format == KvCacheFormat::TqK4V3) &&
        spec.value_group != 16) {
        throw std::invalid_argument(
            "NVFP4 and TQ-K4-V3 caches require NINFER_R9700_KV_VALUE_GROUP=16; "
            "rebuild with G16 or explicitly select --kv-cache fp8-int4 for G32 evaluation");
    }
    if (spec.format != KvCacheFormat::Fp8KInt4V && spec.format != KvCacheFormat::Nvfp4 &&
        spec.format != KvCacheFormat::TqK4V3) {
        throw std::invalid_argument("KV cache has an invalid format");
    }
    if (spec.format == KvCacheFormat::TqK4V3 && spec.head_dim % 32 != 0) {
        throw std::invalid_argument("TQ-K4-V3 cache dimension must be a multiple of 32");
    }
}

// Per-layer plane geometry of each codec, in the fixed plane order K, V, V scale, K scale.
struct PlaneShape {
    DType dtype;
    std::int32_t leading_extent;
};

struct LayerPlanes {
    PlaneShape key, value, value_scale, key_scale;
};

LayerPlanes layer_planes(const Fp8KInt4VPagedKVSpec& spec) {
    const std::int32_t groups = spec.head_dim / spec.value_group;
    switch (spec.format) {
    case KvCacheFormat::Nvfp4:
        return {{DType::U8, spec.head_dim / 2},
                {DType::U8, spec.head_dim / 2},
                {DType::FP8_E4M3FN, groups},
                {DType::FP8_E4M3FN, groups}};
    case KvCacheFormat::TqK4V3:
        // 4-bit K nibbles; 3-bit V as a 2-bit magnitude plane and a sign plane per 32 features;
        // one binary16 scale per head vector of each.
        return {{DType::U8, spec.head_dim / 2},
                {DType::U8, spec.head_dim * 3 / 8},
                {DType::FP16, 1},
                {DType::FP16, 1}};
    case KvCacheFormat::Fp8KInt4V:
        break;
    }
    return {{DType::FP8_E4M3FN, spec.head_dim},
            {DType::U8, spec.head_dim / 2},
            {DType::FP16, groups},
            {DType::FP16, 0}};
}

PagedKVPlaneOrder slab_order(Fp8KInt4VPlaneLayout layout) {
    if (layout != Fp8KInt4VPlaneLayout::FeatureFastestPageMajor &&
        layout != Fp8KInt4VPlaneLayout::TokenFastestHeadMajor) {
        throw std::invalid_argument("FP8-K/INT4-V cache has an invalid plane layout");
    }
    return layout == Fp8KInt4VPlaneLayout::FeatureFastestPageMajor ? PagedKVPlaneOrder::PageMajor
                                                                   : PagedKVPlaneOrder::HeadMajor;
}

PagedKVIntraPageOrder intra_page_order(Fp8KInt4VPlaneLayout layout) {
    return layout == Fp8KInt4VPlaneLayout::FeatureFastestPageMajor
               ? PagedKVIntraPageOrder::FeatureFastest
               : PagedKVIntraPageOrder::TokenFastest;
}

void check_plane(const PagedKVPool& pool, std::size_t index, DType dtype,
                 std::int32_t leading_extent, Fp8KInt4VPlaneLayout layout,
                 const Fp8KInt4VPagedKVSpec& spec, const char* name) {
    const Tensor& plane = pool.plane(index);
    if (plane.dtype != dtype || pool.plane_order(index) != slab_order(layout) ||
        pool.plane_intra_page_order(index) != intra_page_order(layout)) {
        throw std::logic_error(std::string("FP8-K/INT4-V ") + name + " plane format mismatch");
    }
    const bool feature_fastest = intra_page_order(layout) == PagedKVIntraPageOrder::FeatureFastest;
    const bool page_major      = slab_order(layout) == PagedKVPlaneOrder::PageMajor;
    const std::int32_t expected[] = {
        feature_fastest ? leading_extent : kPagedKVPageSize,
        feature_fastest ? kPagedKVPageSize : leading_extent,
        page_major ? spec.num_kv_heads : static_cast<std::int32_t>(spec.page_group_count),
        page_major ? static_cast<std::int32_t>(spec.page_group_count) : spec.num_kv_heads,
    };
    for (int axis = 0; axis < 4; ++axis) {
        if (plane.ne[axis] != expected[axis]) {
            throw std::logic_error(std::string("FP8-K/INT4-V ") + name +
                                   " plane geometry mismatch");
        }
    }
}

} // namespace

Fp8KInt4VSemanticFingerprint
fp8_k_int4_v_semantic_fingerprint(const Fp8KInt4VPagedKVSpec& spec) noexcept {
    return {.format                = spec.format,
            .page_group_count      = spec.page_group_count,
            .logical_page_capacity = spec.logical_page_capacity,
            .layer_count           = spec.layer_count,
            .head_dim              = spec.head_dim,
            .num_kv_heads          = spec.num_kv_heads,
            .value_group           = spec.value_group,
            .plane_layouts         = spec.plane_layouts};
}

void require_fp8_k_int4_v_semantic_fingerprint(const Fp8KInt4VSemanticFingerprint& stored,
                                               const Fp8KInt4VSemanticFingerprint& expected) {
    if (stored != expected) {
        throw std::invalid_argument(
            "RAM cache fingerprint is incompatible with FP8-K/INT4-V storage");
    }
}

std::vector<PagedKVPlaneSpec> fp8_k_int4_v_paged_kv_plane_specs(const Fp8KInt4VPagedKVSpec& spec) {
    validate_spec(spec);
    const LayerPlanes shape = layer_planes(spec);
    std::vector<PagedKVPlaneSpec> planes;
    planes.reserve(static_cast<std::size_t>(spec.layer_count) * kv_planes_per_layer(spec.format));
    for (std::int32_t layer = 0; layer < spec.layer_count; ++layer) {
        planes.push_back({shape.key.dtype, shape.key.leading_extent, spec.num_kv_heads, 256,
                          slab_order(spec.plane_layouts.key),
                          intra_page_order(spec.plane_layouts.key)});
        planes.push_back({shape.value.dtype, shape.value.leading_extent, spec.num_kv_heads, 256,
                          slab_order(spec.plane_layouts.value),
                          intra_page_order(spec.plane_layouts.value)});
        planes.push_back({shape.value_scale.dtype, shape.value_scale.leading_extent,
                          spec.num_kv_heads, 256, slab_order(spec.plane_layouts.value_scale),
                          intra_page_order(spec.plane_layouts.value_scale)});
        if (kv_planes_per_layer(spec.format) == 4U) {
            planes.push_back({shape.key_scale.dtype, shape.key_scale.leading_extent,
                              spec.num_kv_heads, 256, slab_order(spec.plane_layouts.key),
                              intra_page_order(spec.plane_layouts.key)});
        }
    }
    return planes;
}

Fp8KInt4VPagedKVPoolLayout plan_fp8_k_int4_v_paged_kv_pool(LayoutBuilder& builder,
                                                           const Fp8KInt4VPagedKVSpec& spec) {
    Fp8KInt4VPagedKVPoolLayout result;
    result.spec = spec;
    result.storage =
        plan_paged_kv_pool(builder, {.page_group_count      = spec.page_group_count,
                                     .logical_page_capacity = spec.logical_page_capacity,
                                     .table_rows            = spec.table_rows,
                                     .planes = fp8_k_int4_v_paged_kv_plane_specs(spec)});
    return result;
}

namespace {

Fp8KInt4VPagedKVLayerView bind_layer(const PagedKVPool& pool, const Fp8KInt4VPagedKVSpec& spec,
                                     std::size_t first_core_plane, std::int32_t layer_index,
                                     std::int32_t table_row, bool exact_plane_count) {
    validate_spec(spec);
    if (layer_index < 0 || layer_index >= spec.layer_count) {
        throw std::out_of_range("FP8-K/INT4-V layer index is out of range");
    }
    const auto core_planes =
        static_cast<std::size_t>(spec.layer_count) * kv_planes_per_layer(spec.format);
    if (pool.page_group_count() != spec.page_group_count ||
        pool.logical_page_capacity() != spec.logical_page_capacity ||
        pool.table_row_count() != spec.table_rows ||
        (exact_plane_count ? pool.plane_count() != core_planes
                           : first_core_plane > pool.plane_count() ||
                                 core_planes > pool.plane_count() - first_core_plane)) {
        throw std::logic_error("FP8-K/INT4-V pool does not match its typed specification");
    }
    const LayerPlanes shape = layer_planes(spec);
    const bool key_scale    = kv_planes_per_layer(spec.format) == 4U;
    const std::size_t base =
        first_core_plane + static_cast<std::size_t>(layer_index) * kv_planes_per_layer(spec.format);
    check_plane(pool, base, shape.key.dtype, shape.key.leading_extent, spec.plane_layouts.key, spec,
                "K");
    check_plane(pool, base + 1U, shape.value.dtype, shape.value.leading_extent,
                spec.plane_layouts.value, spec, "V");
    check_plane(pool, base + 2U, shape.value_scale.dtype, shape.value_scale.leading_extent,
                spec.plane_layouts.value_scale, spec, "V scale");
    if (key_scale) {
        check_plane(pool, base + 3U, shape.key_scale.dtype, shape.key_scale.leading_extent,
                    spec.plane_layouts.key, spec, "K scale");
    }
    return {.format            = spec.format,
            .key_pages         = pool.plane(base),
            .value_pages       = pool.plane(base + 1U),
            .value_scale_pages = pool.plane(base + 2U),
            .key_scale_pages   = key_scale ? pool.plane(base + 3U) : Tensor{},
            .block_table       = pool.block_table_row(table_row),
            .head_dim          = spec.head_dim,
            .num_kv_heads      = spec.num_kv_heads,
            .value_group       = spec.value_group,
            .plane_layouts     = spec.plane_layouts};
}

} // namespace

Fp8KInt4VPagedKVLayerView fp8_k_int4_v_paged_kv_layer_view(const PagedKVPool& pool,
                                                           const Fp8KInt4VPagedKVSpec& spec,
                                                           std::int32_t layer_index,
                                                           std::int32_t table_row) {
    return bind_layer(pool, spec, 0, layer_index, table_row, true);
}

Fp8KInt4VPagedKVLayerView fp8_k_int4_v_paged_kv_layer_subrange(const PagedKVPool& pool,
                                                               const Fp8KInt4VPagedKVSpec& spec,
                                                               std::size_t first_core_plane,
                                                               std::int32_t layer_index,
                                                               std::int32_t table_row) {
    return bind_layer(pool, spec, first_core_plane, layer_index, table_row, false);
}

Fp8KInt4VAppendBinding bind_fp8_k_int4_v_append(const PagedKVAllocation& allocation,
                                                const PagedKVPool& pool,
                                                const Fp8KInt4VPagedKVSpec& spec,
                                                std::int32_t layer_index,
                                                std::span<const std::uint32_t> logical_positions) {
    if (!allocation.valid() || !allocation.belongs_to(pool)) {
        throw std::invalid_argument("FP8-K/INT4-V append requires an allocation from its pool");
    }
    if (allocation.bound_row() < 0) {
        throw std::logic_error("FP8-K/INT4-V append requires a bound block-table row");
    }
    std::unordered_set<std::uint32_t> seen;
    seen.reserve(logical_positions.size());
    const std::uint32_t mapped_pages = allocation.mapped_page_count();
    for (const std::uint32_t position : logical_positions) {
        const std::uint32_t page = position / static_cast<std::uint32_t>(kPagedKVPageSize);
        if (page >= mapped_pages || page >= spec.logical_page_capacity) {
            throw std::out_of_range("FP8-K/INT4-V append position is not materialized");
        }
        if (!seen.insert(position).second) {
            throw std::invalid_argument("FP8-K/INT4-V append positions must be distinct");
        }
    }
    return {.cache =
                fp8_k_int4_v_paged_kv_layer_view(pool, spec, layer_index, allocation.bound_row()),
            .logical_positions = logical_positions,
            .mapped_pages      = mapped_pages};
}

} // namespace ninfer
