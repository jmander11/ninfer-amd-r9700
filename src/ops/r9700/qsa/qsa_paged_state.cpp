#include "ninfer/ops/qsa.h"

#include <array>
#include <stdexcept>

namespace ninfer::ops {
namespace {

// The generic pool has a 64-slot axis in every plane. A sealed-key page uses that axis
// only for storage; the typed view below exposes sixteen 128-feature vectors instead.
constexpr std::array<PagedKVPlaneSpec, 3> kIndexPlanes{{
    {DType::BF16, kQsaIndexHeadDim, 1},
    {DType::I32, 1, 3},
    {DType::FP32, kQsaIndexHeadDim / kQsaBlockTokens, 1},
}};

void check_core_spec(const Fp8KInt4VPagedKVSpec& core) {
    using enum Fp8KInt4VPlaneLayout;
    constexpr Fp8KInt4VPlaneLayouts orders{TokenFastestHeadMajor, FeatureFastestPageMajor,
                                           FeatureFastestPageMajor};
    if ((core.format != KvCacheFormat::Nvfp4 && core.format != KvCacheFormat::TqK4V3) ||
        core.value_group != 16 || NINFER_R9700_KV_VALUE_GROUP != 16 ||
        core.head_dim != kQsaHeadDim || core.num_kv_heads != kQsaKvHeads ||
        core.plane_layouts != orders || core.layer_count <= 0 || core.table_rows <= 0 ||
        core.table_rows > kQsaMaximumBatch || core.logical_page_capacity == 0 ||
        core.logical_page_capacity > kQsaMaximumContext / kPagedKVPageSize ||
        core.page_group_count < core.logical_page_capacity ||
        core.page_group_count >
            static_cast<unsigned>(core.table_rows) * core.logical_page_capacity) {
        throw std::invalid_argument(
            "QSA requires the two-head NVFP4 or TQ-K4-V3 G16 cache profile");
    }
}

Tensor check_sidecar(const PagedKVPool& pool, std::size_t plane, const PagedKVPlaneSpec& spec) {
    const Tensor& t = pool.plane(plane);
    if (t.dtype != spec.dtype || !t.is_contiguous() || t.ne[0] != spec.leading_extent ||
        t.ne[1] != kPagedKVPageSize || t.ne[2] != spec.head_extent ||
        t.ne[3] != static_cast<int>(pool.page_group_count()) ||
        pool.plane_order(plane) != spec.order ||
        pool.plane_intra_page_order(plane) != spec.intra_page_order) {
        throw std::invalid_argument("QSA sidecar plane does not match its typed layout");
    }
    return t;
}

} // namespace

std::vector<PagedKVPlaneSpec> qsa_paged_plane_specs(const Fp8KInt4VPagedKVSpec& core) {
    check_core_spec(core);
    auto planes = fp8_k_int4_v_paged_kv_plane_specs(core);
    planes.reserve(planes.size() +
                   static_cast<std::size_t>(core.layer_count) * kIndexPlanes.size());
    for (int layer = 0; layer < core.layer_count; ++layer) {
        planes.insert(planes.end(), kIndexPlanes.begin(), kIndexPlanes.end());
    }
    return planes;
}

QsaPagedLayer bind_qsa_paged_layer(const PagedKVPool& pool, const Fp8KInt4VPagedKVSpec& core,
                                   int layer) {
    check_core_spec(core);
    const auto layers     = static_cast<std::size_t>(core.layer_count);
    const auto core_count = layers * kv_planes_per_layer(core.format);
    if (pool.plane_count() != core_count + layers * kIndexPlanes.size() ||
        !pool.block_tables().is_contiguous() || pool.block_tables().ne[2] != 1 ||
        pool.block_tables().ne[3] != 1) {
        throw std::invalid_argument("QSA pool does not match its plane or block-table inventory");
    }
    auto typed        = fp8_k_int4_v_paged_kv_layer_subrange(pool, core, 0, layer, 0);
    typed.block_table = {}; // a checked view of the pool, not any specific allocation
    const auto base   = core_count + static_cast<std::size_t>(layer) * kIndexPlanes.size();
    const int pages   = static_cast<int>(pool.page_group_count());
    return {pool, typed,
            check_sidecar(pool, base, kIndexPlanes[0])
                .view({kQsaIndexHeadDim, kPagedKVPageSize, pages}),
            check_sidecar(pool, base + 1, kIndexPlanes[1]).view({kPagedKVPageSize, 3, pages}),
            check_sidecar(pool, base + 2, kIndexPlanes[2])
                .view({kQsaIndexHeadDim, kQsaPageBlocks, pages})};
}

} // namespace ninfer::ops
