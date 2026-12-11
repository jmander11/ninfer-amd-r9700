#pragma once

#include "core/fp8_int4_paged_kv_cache.h"

#include <cstdint>
#include <vector>

namespace ninfer::ops {

inline constexpr int kQsaHeadDim = 256;
inline constexpr int kQsaKvHeads = 2;
inline constexpr int kQsaIndexHeadDim = 128;
inline constexpr int kQsaBlockTokens = 4;
inline constexpr int kQsaPageBlocks = kPagedKVPageSize / kQsaBlockTokens;
inline constexpr int kQsaMaximumContext = 1048576;
inline constexpr int kQsaMaximumWidth = 16384;
inline constexpr int kQsaMaximumBatch = 12;
inline constexpr int kQsaMaximumVerifyWidth = 8;

[[nodiscard]] constexpr bool qsa_append_shape_supported(int width, int rows) noexcept {
    return rows >= 1 && rows <= kQsaMaximumBatch && width >= 1 &&
           width <= (rows == 1 ? kQsaMaximumWidth : kQsaMaximumVerifyWidth);
}

struct QsaAppendPanel;

// All core layers first, then three sidecars per layer. The same physical page ID from
// block_tables addresses all seven planes. The core view's block_table is not used: the
// Op selects rows from the pool-wide table using allocation-owned lane controls.
class QsaPagedLayer {
public:
    [[nodiscard]] const Fp8KInt4VPagedKVLayerView& core() const noexcept { return core_; }
    [[nodiscard]] const Tensor& index_keys() const noexcept { return index_keys_; }
    [[nodiscard]] const Tensor& positions() const noexcept { return positions_; }
    [[nodiscard]] const Tensor& block_keys() const noexcept { return block_keys_; }
    [[nodiscard]] const Tensor& block_tables() const noexcept { return pool_->block_tables(); }

private:
    friend QsaPagedLayer bind_qsa_paged_layer(const PagedKVPool&, const Fp8KInt4VPagedKVSpec&, int);
    friend void qsa_validate_append_layer(const Tensor&, const Tensor&, const Tensor&, const Tensor&,
                                          const Tensor&, const QsaAppendPanel&,
                                          const QsaPagedLayer&, const Tensor&, hipStream_t);
    QsaPagedLayer(const PagedKVPool& pool, Fp8KInt4VPagedKVLayerView core, Tensor index_keys,
                  Tensor positions, Tensor block_keys)
        : pool_(&pool), core_(core), index_keys_(index_keys), positions_(positions), block_keys_(block_keys) {}

    const PagedKVPool* pool_;
    Fp8KInt4VPagedKVLayerView core_;
    Tensor index_keys_;   // BF16 [128,64,physical_pages], raw projection outputs
    Tensor positions_;    // I32  [64,3,physical_pages], axis-major inside a page
    Tensor block_keys_;   // FP32 [128,16,physical_pages], one key per four slots
};

[[nodiscard]] std::vector<PagedKVPlaneSpec> qsa_paged_plane_specs(const Fp8KInt4VPagedKVSpec& core);
[[nodiscard]] QsaPagedLayer bind_qsa_paged_layer(const PagedKVPool& pool,
                                                 const Fp8KInt4VPagedKVSpec& core, int layer);

// Immutable device ingress for one compact row. Staged by the owner of the block table,
// not by a model kernel. max_append bounds the suffix by both entitlement and context.
struct QsaAppendLane {
    std::int32_t table_row;
    std::uint32_t first_position;
    std::uint32_t max_append;
    std::uint32_t mapped_pages;
    std::uint64_t mapping_generation;
    std::uint64_t round_id;
};

struct QsaAppendResult {
    std::int32_t count;
    std::uint32_t status; // Fp8Int4KvAppendStatus bits, accumulated across all layers
    std::uint64_t completed_round; // zero until all layers have executed
};

// Caller-owned fixed-address inputs and result. slots is I32 [W,B] and positions is I32
// [W,3,B]. Active slots must be first_position + column, followed by -1 padding;
// all axes of an active column are in [0,kQsaMaximumContext). Padding positions are ignored.
// The panel is one prefill row or a compact batch of at most eight columns per row.
// Each of the B controls names a different owned table row with a stable mapping.
struct QsaAppendPanel {
    Tensor slots;
    Tensor positions;
    QsaAppendLane* lanes;      // device [B], read-only for kernels
    QsaAppendResult* results;   // device [B]
};

// On the append stream, validate the shared columns once before the first layer. Initializes
// count and status (a malformed row gets count zero and nonzero status). The panel and mapping
// must stay immutable through every layer's append. No allocation or host readback.
void qsa_prepare_append(const QsaAppendPanel& panel, const PagedKVPool& pool, hipStream_t stream);

// Check fixed workspace before writing slots, positions or lane controls. None may overlap
// any persistent plane or the block table. The completion marker runs after all layers.
void qsa_validate_append_workspace(const QsaAppendPanel& panel, const Tensor& represented_k,
                                   const PagedKVPool& pool, hipStream_t stream);
void qsa_complete_append(const QsaAppendPanel& panel, hipStream_t stream);

/**
 * Op: qsa_state_append
 *
 * For each active column of a prepared panel, append projected BF16 K/V [256,2,W,B].
 * K gets zero-centered RMSNorm (epsilon 1e-6, gamma 1 + BF16 weight [256]) and a
 * BF16 cast, then rotate-half RoPE of the first 64 features and a BF16 cast. Core Q
 * and K use the same TextMrope coefficient profile: FP32 inverse frequency and
 * FP32 angle multiplication, FP32 sin/cos and rotate, then BF16 output (upstream).
 * HF also forms the angle in FP32, but rounds coefficients and products to BF16.
 * Encode
 * the represented K and unchanged V with the startup-selected NVFP4 G16 or TQ-K4-V3
 * codec. TQ rotates only these core vectors, after K's RoPE.
 *
 * Copy BF16 index_k [128,W,B] and all three positions exactly. For each written last
 * slot of a four-token block, compute BF16_rne((k0+k1+k2+k3)*0.25) in FP32 slot order,
 * then FP32 zero-centered RMSNorm (BF16 weight [128]) and RoPE at the block's first
 * slot. Store the sealed vector as FP32. Unlike core Q/K, index sealing follows
 * upstream's FP64 angle formation and modulo-2pi reduction before FP32 sin/cos,
 * with no BF16 cast between norm and rotation. Both profiles use 32 rotate-half
 * pairs with angle position[pair%3] * 1e7^(-pair/32). An overwrite of
 * the last slot re-seals the block. The prior slots must be either in the valid
 * prefix or written by this append. Never read raw keys of an incomplete block.
 *
 * Padding does not read any input or write any page data. Nonfinite input and codec
 * failures set only that row's status; failed bytes are provisional and must not be
 * published. This Op has no frontier. Consumers of pending state must honor the row
 * status and each query's causal prefix (at most floor(prefix/4) sealed blocks).
 *
 * All tensors are dense and disjoint except for read-only layer inputs, with their natural
 * type alignment. Layer inputs cannot overlap any persistent pool storage (even at other
 * layers). Workspace is caller-owned BF16 [256,2,W,B] for represented codec K.
 * Asynchronous and graph-capturable on the same explicit stream as preparation.
 */
// Host preflight also used before staging ingress for the first layer of an eager round.
void qsa_validate_append_layer(const Tensor& k, const Tensor& v, const Tensor& index_k,
                               const Tensor& k_norm, const Tensor& index_k_norm,
                               const QsaAppendPanel& panel, const QsaPagedLayer& layer,
                               const Tensor& represented_k, hipStream_t stream);

void qsa_state_append(const Tensor& k, const Tensor& v, const Tensor& index_k,
                      const Tensor& k_norm, const Tensor& index_k_norm, const QsaAppendPanel& panel,
                      const QsaPagedLayer& layer, const Tensor& represented_k, hipStream_t stream);

} // namespace ninfer::ops
