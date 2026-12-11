#pragma once

#include <cstdint>

namespace ninfer::ops {

inline constexpr std::int32_t kMoeChunkRows       = 32;
inline constexpr std::int32_t kMoeChunkK          = 128;
inline constexpr std::int32_t kMoeNvfp4ChunkBytes = 2304;
inline constexpr std::int32_t kMoeRecordAlignment = 256;

/**
 * E2M1G16_E4M3FN / moe-expert-tiles-v1, the fixed routed-expert record of this geometry.
 * G and U are [I,H], D is [H,I] (row, K). All addresses below are byte offsets.
 * Gate|up chunks precede down chunks. Within each plane chunk (r,q) is at
 * (r * chunks_per_row + q) * 2304. It holds local K 128*q + kappa (kappa in [0,128)).
 * Gate|up local rows [0,16) are gate rows 16*r+[0,16); [16,32) are the corresponding
 * up rows. Down local rows [0,32) are down rows 32*r+[0,32).
 *
 * For local row rho and column kappa, let k=rho/8, L=4*(rho%8)+kappa/32, i=kappa%32.
 *   scale_byte = 8*L + 2*k + i/16
 *   code_byte  = 256 + 16*(32*(i/8) + L) + 4*k + (i%8)/2
 *   code_shift = 4*(i%2)       (low nibble for even K)
 * The stored matrix value is signed E2M1(code) * E4M3FN(scale) times the external FP32
 * matrix multiplier. The record has no header or inline matrix multipliers. Multi-byte
 * loads use little-endian byte order. The address and stride are 256-byte aligned.
 */
struct MoeGeometry {
    std::int32_t experts;
    std::int32_t top_k;
    std::int32_t hidden;
    std::int32_t intermediate;
    std::int32_t control_rows;

    [[nodiscard]] constexpr std::int32_t shared_gate_row() const { return experts; }

    [[nodiscard]] constexpr std::int32_t gate_up_tiles() const { return intermediate / 16; }

    [[nodiscard]] constexpr std::int32_t gate_up_k_chunks() const { return hidden / kMoeChunkK; }

    [[nodiscard]] constexpr std::int32_t down_tiles() const { return hidden / kMoeChunkRows; }

    [[nodiscard]] constexpr std::int32_t down_k_chunks() const { return intermediate / kMoeChunkK; }

    [[nodiscard]] constexpr std::int32_t gate_up_chunks() const {
        return gate_up_tiles() * gate_up_k_chunks();
    }

    [[nodiscard]] constexpr std::int32_t down_chunks() const {
        return down_tiles() * down_k_chunks();
    }

    [[nodiscard]] constexpr std::int64_t record_bytes() const {
        return (std::int64_t{gate_up_chunks()} + down_chunks()) * kMoeNvfp4ChunkBytes;
    }

    [[nodiscard]] constexpr bool operator==(const MoeGeometry&) const = default;
};

inline constexpr MoeGeometry kQwen4Moe{256, 8, 2048, 512, 288};
static_assert(kQwen4Moe.gate_up_chunks() == 512 && kQwen4Moe.down_chunks() == 256);
static_assert(kQwen4Moe.record_bytes() == 1769472 &&
              kQwen4Moe.record_bytes() % kMoeRecordAlignment == 0);

} // namespace ninfer::ops
