#pragma once

#include "core/paged_kv_cache.h"
#include "ninfer/types.h"

namespace ninfer::targets::qwen4 {

[[nodiscard]] constexpr std::uint32_t idle_extent_pages(KvCacheFormat codec) noexcept {
    // The pressure unit is upstream's NVFP4 extent, 244 * 622080 = 151787520 payload bytes,
    // rounded up to whole pages of 409600 (NVFP4) or 332800 (TQ) bytes.
    return codec == KvCacheFormat::Nvfp4 ? 371 : 457;
}

[[nodiscard]] inline std::uint32_t free_whole_extents(const PagedKVPool& pool, KvCacheFormat codec,
                                                      std::uint32_t limit = UINT32_MAX) noexcept {
    const auto extent   = idle_extent_pages(codec);
    std::uint32_t count = 0;
    for (auto end = pool.page_group_count(); count < limit && end >= extent; end -= extent) {
        count += pool.pages_free(end - extent, extent);
    }
    return count;
}

} // namespace ninfer::targets::qwen4
