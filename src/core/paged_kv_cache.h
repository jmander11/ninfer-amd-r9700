#pragma once

#include "core/layout.h"
#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer {

inline constexpr std::int32_t kPagedKVPageSize = 64;

enum class PagedKVPlaneOrder : std::uint8_t {
    PageMajor,
    HeadMajor,
};

// The order of the two coordinates inside one 64-token physical page. This is deliberately
// independent from page/head-major slab placement: R9700 decode candidates use both
// [feature, token, ...] and [token, feature, ...] encodings.
enum class PagedKVIntraPageOrder : std::uint8_t {
    FeatureFastest,
    TokenFastest,
};

// A pool plane is storage-only. Consumers assign K/V/layer meaning to plane indices.
struct PagedKVPlaneSpec {
    DType dtype                            = DType::BF16;
    std::int32_t leading_extent            = 0;
    std::int32_t head_extent               = 0;
    std::size_t alignment                  = 256;
    PagedKVPlaneOrder order                = PagedKVPlaneOrder::PageMajor;
    PagedKVIntraPageOrder intra_page_order = PagedKVIntraPageOrder::FeatureFastest;
};

struct PagedKVPoolSpec {
    std::uint32_t page_group_count      = 0;
    std::uint32_t logical_page_capacity = 0;
    std::int32_t table_rows             = 0;
    std::vector<PagedKVPlaneSpec> planes;
};

struct PagedKVPlaneLayout {
    PagedKVPlaneSpec spec;
    TensorRegion storage;
};

struct PagedKVPoolLayout {
    PagedKVPoolSpec spec;
    std::vector<PagedKVPlaneLayout> planes;
    TensorRegion block_tables;

    [[nodiscard]] std::size_t payload_bytes() const noexcept;
    [[nodiscard]] std::size_t metadata_bytes() const noexcept;
};

[[nodiscard]] PagedKVPoolLayout plan_paged_kv_pool(LayoutBuilder& builder,
                                                   const PagedKVPoolSpec& spec);

[[nodiscard]] std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept;

class PagedKVAllocation;
struct PagedKVResize;

class PagedKVPool {
public:
    PagedKVPool(DeviceSpan backing, const PagedKVPoolLayout& layout);

    PagedKVPool(const PagedKVPool&)            = delete;
    PagedKVPool& operator=(const PagedKVPool&) = delete;
    PagedKVPool(PagedKVPool&&)                 = delete;
    PagedKVPool& operator=(PagedKVPool&&)      = delete;

    [[nodiscard]] std::uint32_t page_group_count() const noexcept;
    [[nodiscard]] std::uint32_t logical_page_capacity() const noexcept;
    [[nodiscard]] std::int32_t table_row_count() const noexcept;
    [[nodiscard]] std::size_t plane_count() const noexcept;
    [[nodiscard]] PagedKVPlaneOrder plane_order(std::size_t index) const;
    [[nodiscard]] PagedKVIntraPageOrder plane_intra_page_order(std::size_t index) const;
    [[nodiscard]] const Tensor& plane(std::size_t index) const;
    [[nodiscard]] const Tensor& block_tables() const noexcept;
    [[nodiscard]] Tensor block_table_row(std::int32_t row) const;

    [[nodiscard]] std::uint32_t entitled_pages() const noexcept;
    [[nodiscard]] std::uint32_t mapped_pages() const noexcept;
    [[nodiscard]] std::uint32_t free_pages() const noexcept;
    [[nodiscard]] bool pages_free(std::uint32_t first, std::uint32_t count) const noexcept;
    [[nodiscard]] bool can_reserve(std::uint32_t page_entitlement) const noexcept;
    [[nodiscard]] PagedKVAllocation reserve(std::uint32_t page_entitlement);

    // Zeros only the named physical page groups across every storage plane.
    void zero_pages(std::span<const std::int32_t> page_ids, hipStream_t stream = nullptr);

private:
    friend class PagedKVAllocation;
    friend void resize_paged_kv_bundle(std::span<const PagedKVResize> changes);

    [[nodiscard]] bool can_replace_entitlement(std::uint32_t old_pages,
                                               std::uint32_t new_pages) const noexcept;
    [[nodiscard]] std::vector<std::int32_t> take_pages(std::uint32_t count,
                                                       std::int32_t preferred_first);
    void return_pages(std::span<const std::int32_t> pages) noexcept;
    void add_entitlement(std::uint32_t pages) noexcept;
    void replace_entitlement(std::uint32_t old_pages, std::uint32_t new_pages) noexcept;
    void acquire_row(std::int32_t row);
    void release_row(std::int32_t row) noexcept;

    PagedKVPoolSpec spec_;
    std::vector<Tensor> planes_;
    Tensor block_tables_;
    std::vector<std::int32_t> free_page_ids_;
    std::vector<bool> row_in_use_;
    std::uint32_t entitled_pages_ = 0;
    std::uint32_t mapped_pages_   = 0;
};

class PagedKVAllocation {
public:
    PagedKVAllocation() noexcept = default;
    ~PagedKVAllocation();

    PagedKVAllocation(const PagedKVAllocation&)            = delete;
    PagedKVAllocation& operator=(const PagedKVAllocation&) = delete;
    PagedKVAllocation(PagedKVAllocation&& other) noexcept;
    PagedKVAllocation& operator=(PagedKVAllocation&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] std::uint32_t page_entitlement() const noexcept;
    [[nodiscard]] std::uint32_t mapped_page_count() const noexcept;
    [[nodiscard]] std::uint32_t mapped_token_capacity() const noexcept;
    [[nodiscard]] std::int32_t bound_row() const noexcept;
    [[nodiscard]] std::uint64_t mapping_generation() const noexcept;
    [[nodiscard]] std::span<const std::int32_t> page_ids() const noexcept;
    [[nodiscard]] bool belongs_to(const PagedKVPool& pool) const noexcept;

    void set_page_entitlement(std::uint32_t pages);
    void cancel_unmapped_entitlement() noexcept;
    void materialize_pages(std::uint32_t pages, hipStream_t stream = nullptr);
    void materialize_tokens(std::uint32_t tokens, hipStream_t stream = nullptr);
    void trim_pages(std::uint32_t pages);
    void trim_tokens(std::uint32_t tokens);

    void bind_row(std::int32_t row, hipStream_t stream = nullptr);
    void publish_mapping(hipStream_t stream = nullptr) const;
    void unbind_row() noexcept;
    [[nodiscard]] Tensor block_table() const;

    void release() noexcept;

private:
    friend class PagedKVPool;
    friend void resize_paged_kv_bundle(std::span<const PagedKVResize> changes);

    PagedKVAllocation(PagedKVPool& pool, std::uint32_t page_entitlement);
    void publish_range(std::uint32_t first_page, std::uint32_t page_count,
                       hipStream_t stream) const;

    PagedKVPool* pool_ = nullptr;
    std::vector<std::int32_t> page_ids_;
    std::uint32_t page_entitlement_   = 0;
    std::int32_t bound_row_           = -1;
    std::uint64_t mapping_generation_ = 0;
};

struct PagedKVReservation {
    PagedKVPool* pool              = nullptr;
    std::uint32_t page_entitlement = 0;
};

// Reserves every requested pool or leaves all pools unchanged.
[[nodiscard]] std::vector<PagedKVAllocation>
reserve_paged_kv_bundle(std::span<const PagedKVReservation> reservations);

struct PagedKVResize {
    PagedKVAllocation* allocation  = nullptr;
    std::uint32_t mapped_pages     = 0;
    std::uint32_t page_entitlement = 0;
};

// Atomically validates a retained-claim/truncate resize vector, then applies it at a GPU boundary.
void resize_paged_kv_bundle(std::span<const PagedKVResize> changes);

[[nodiscard]] std::size_t paged_kv_host_image_bytes(const PagedKVPool& pool,
                                                    std::uint32_t page_count);

void pack_paged_kv_allocation_to_host(const PagedKVAllocation& allocation, const PagedKVPool& pool,
                                      void* dst, hipStream_t stream);
// Packs only the first `page_count` mapped pages, in the same image layout.
void pack_paged_kv_allocation_to_host(const PagedKVAllocation& allocation, const PagedKVPool& pool,
                                      void* dst, std::uint32_t page_count, hipStream_t stream);

void unpack_paged_kv_allocation_from_host(PagedKVAllocation& allocation, const PagedKVPool& pool,
                                          const void* src, std::uint32_t src_page_count,
                                          std::uint32_t dst_extent, hipStream_t stream);

// A host image in groups of `group_pages` logical pages; the last group may hold fewer. Each
// group is the packed image of its own pages, so groups can live in separate host blocks.
struct PagedKVHostGroups {
    std::span<std::byte* const> groups;
    std::uint32_t pages       = 0;
    std::uint32_t group_pages = 0;

    [[nodiscard]] std::uint32_t first(std::size_t group) const noexcept {
        return static_cast<std::uint32_t>(group) * group_pages;
    }

    [[nodiscard]] std::uint32_t count(std::size_t group) const noexcept {
        return std::min(group_pages, pages - first(group));
    }

    [[nodiscard]] bool valid() const noexcept {
        return pages != 0 && group_pages != 0 &&
               groups.size() == (static_cast<std::size_t>(pages) + group_pages - 1) / group_pages;
    }
};

void pack_paged_kv_allocation_to_host(const PagedKVAllocation& allocation, const PagedKVPool& pool,
                                      const PagedKVHostGroups& dst, hipStream_t stream);

// Restores the leading `dst_extent` pages of the image.
void unpack_paged_kv_allocation_from_host(PagedKVAllocation& allocation, const PagedKVPool& pool,
                                          const PagedKVHostGroups& src, std::uint32_t dst_extent,
                                          hipStream_t stream);

// Immutable device scatter geometry for one packed logical page. The caller owns the device copy
// of this table and the packed device staging buffer; the raw transfer path allocates neither.
struct PagedKVScatterPlane {
    unsigned char* base         = nullptr;
    std::uint64_t packed_offset = 0;
    std::uint64_t packed_bytes  = 0;
    std::int64_t page_stride    = 0;
    std::int64_t row_pitch      = 0;
    std::uint32_t row_bytes     = 0;
    std::uint32_t rows          = 0;
};

struct PagedKVScatterPlan {
    std::vector<PagedKVScatterPlane> planes;
    std::size_t page_bytes      = 0;
    std::size_t max_plane_bytes = 0;
};

// Copies leading logical pages between distinct allocations in the same pool without
// changing their mapping or representation. Both owners remain alive through stream completion.
// Rejects out-of-range extents, foreign allocations, and overlapping physical pages.
void copy_paged_kv_allocation(const PagedKVAllocation& source, PagedKVAllocation& destination,
                              const PagedKVPool& pool, std::uint32_t page_count,
                              hipStream_t stream);

[[nodiscard]] std::size_t paged_kv_logical_page_bytes(const PagedKVPool& pool);

void pack_paged_kv_logical_page_to_host(const PagedKVAllocation& allocation,
                                        const PagedKVPool& pool, std::uint32_t logical_index,
                                        void* dst, hipStream_t stream);

void unpack_paged_kv_logical_page_from_host(PagedKVAllocation& allocation, const PagedKVPool& pool,
                                            const void* src, std::uint32_t logical_index,
                                            hipStream_t stream);

[[nodiscard]] PagedKVScatterPlan make_paged_kv_scatter_plan(const PagedKVPool& pool);

void scatter_paged_kv_logical_page_from_device(PagedKVAllocation& allocation,
                                               const PagedKVPool& pool, const void* device_staging,
                                               const PagedKVScatterPlane* device_planes,
                                               std::size_t plane_count, std::size_t max_plane_bytes,
                                               std::uint32_t logical_index, hipStream_t stream);

void gather_logical_page_from_host_image(const void* image, const PagedKVPool& pool,
                                         std::uint32_t src_page_count, std::uint32_t logical_index,
                                         void* dst);

void logical_page_host_slices(const void* image, const PagedKVPool& pool,
                              std::uint32_t src_page_count, std::uint32_t logical_index,
                              std::vector<std::pair<const void*, std::size_t>>& out);

} // namespace ninfer
