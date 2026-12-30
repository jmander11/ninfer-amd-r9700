#pragma once

#include "core/fp8_int4_paged_kv_cache.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace ninfer::ops {

inline constexpr int kQsaHeadDim            = 256;
inline constexpr int kQsaKvHeads            = 2;
inline constexpr int kQsaQueryHeads         = 16;
inline constexpr int kQsaIndexHeadDim       = 128;
inline constexpr int kQsaIndexQueryHeads    = 4;
inline constexpr int kQsaBlockTokens        = 4;
inline constexpr int kQsaPageBlocks         = kPagedKVPageSize / kQsaBlockTokens;
inline constexpr int kQsaMaximumContext     = 1048576;
inline constexpr int kQsaMaximumWidth       = 16384;
inline constexpr int kQsaMaximumBatch       = 16;
inline constexpr int kQsaMaximumVerifyWidth = 8;

[[nodiscard]] constexpr bool qsa_append_shape_supported(int width, int rows) noexcept {
    return rows >= 1 && rows <= kQsaMaximumBatch && width >= 1 &&
           width <= (rows == 1 ? kQsaMaximumWidth : kQsaMaximumVerifyWidth);
}

struct QsaAppendPanel;

// Budget in complete blocks, not tokens. The checkpoint's 2048 tokens are 512
// blocks; 1024 and 2048 blocks are wider runtime choices.
enum class QsaSelectBudget : int { Blocks512 = 512, Blocks1024 = 1024, Blocks2048 = 2048 };

// Bf16 applies to panels wider than kQsaMaximumVerifyWidth only: queries and block keys are
// rounded to BF16 for the score products, so blocks near the cutoff may swap. Narrower panels
// (decode, verify) always score in FP32.
enum class QsaBlockScore : std::uint8_t { Fp32, Bf16 };

[[nodiscard]] constexpr int qsa_selected_capacity(QsaSelectBudget budget) noexcept {
    return kQsaBlockTokens * static_cast<int>(budget) + kQsaBlockTokens - 1;
}

// Raw index keys live outside the pages: only an unsealed block needs them. For each layer and
// table row the open-block ring keeps kQsaOpenSlots entries indexed by slot % kQsaOpenSlots,
// each a BF16 raw key [128] followed by its three I32 positions. An append stores the newest
// kQsaOpenColumns columns of a row, so the three slots before its first position survive it.
inline constexpr int kQsaOpenSlots   = 16;
inline constexpr int kQsaOpenColumns = 12;
inline constexpr std::size_t kQsaOpenEntryBytes =
    kQsaIndexHeadDim * sizeof(std::uint16_t) + 3 * sizeof(std::int32_t);

// Row-major, then ring slot, then layer: the entries of one row's consecutive slots are
// contiguous over all layers (the open block of a continuation image).
[[nodiscard]] constexpr std::size_t qsa_open_slot_bytes(int layers) noexcept {
    return static_cast<std::size_t>(layers) * kQsaOpenEntryBytes;
}

[[nodiscard]] constexpr std::size_t qsa_open_block_bytes(int layers, int table_rows) noexcept {
    return static_cast<std::size_t>(table_rows) * kQsaOpenSlots * qsa_open_slot_bytes(layers);
}

// One layer's view: the entry of (table_row, slot) starts at
// data + table_row * row_stride + (slot % kQsaOpenSlots) * slot_stride.
struct QsaOpenBlocks {
    std::byte* data         = nullptr;
    std::size_t slot_stride = 0;
    std::size_t row_stride  = 0;
};

// All core layers first, then one sealed-key plane per layer. The same physical page ID from
// block_tables addresses all five planes. The core view's block_table is not used: the
// Op selects rows from the pool-wide table using allocation-owned lane controls.
class QsaPagedLayer {
public:
    [[nodiscard]] const Fp8KInt4VPagedKVLayerView& core() const noexcept { return core_; }

    [[nodiscard]] const Tensor& block_keys() const noexcept { return block_keys_; }

    [[nodiscard]] const Tensor& block_tables() const noexcept { return pool_->block_tables(); }

    [[nodiscard]] const QsaOpenBlocks& open_blocks() const noexcept { return open_; }

    // The whole pool's ring storage, for alias checks.
    [[nodiscard]] DeviceSpan open_block_storage() const noexcept { return open_storage_; }

private:
    friend QsaPagedLayer bind_qsa_paged_layer(const PagedKVPool&, const Fp8KInt4VPagedKVSpec&, int,
                                              DeviceSpan);
    friend void qsa_validate_append_layer(const Tensor&, const Tensor&, const Tensor&,
                                          const Tensor&, const Tensor&, const QsaAppendPanel&,
                                          const QsaPagedLayer&, const Tensor&, hipStream_t);
    friend void qsa_index_select(const Tensor&, const Tensor&, const QsaAppendPanel&,
                                 const QsaPagedLayer&, QsaSelectBudget, int, const Tensor&,
                                 const Tensor&, DeviceSpan, hipStream_t, QsaBlockScore);
    friend void qsa_selected_attention(const Tensor&, const Tensor&, const QsaAppendPanel&,
                                       const QsaPagedLayer&, QsaSelectBudget, int, const Tensor&,
                                       const Tensor&, const Tensor&, DeviceSpan, hipStream_t);

    QsaPagedLayer(const PagedKVPool& pool, Fp8KInt4VPagedKVLayerView core, Tensor block_keys,
                  QsaOpenBlocks open, DeviceSpan open_storage)
        : pool_(&pool), core_(core), block_keys_(block_keys), open_(open),
          open_storage_(open_storage) {}

    const PagedKVPool* pool_;
    Fp8KInt4VPagedKVLayerView core_;
    Tensor block_keys_; // BF16 [128,16,physical_pages], one key per four slots
    QsaOpenBlocks open_;
    DeviceSpan open_storage_;
};

[[nodiscard]] std::vector<PagedKVPlaneSpec> qsa_paged_plane_specs(const Fp8KInt4VPagedKVSpec& core);
// open_blocks is qsa_open_block_bytes(layers, table_rows) of I32-aligned device storage at a
// fixed address, disjoint from the pool and shared by all layers of that pool.
[[nodiscard]] QsaPagedLayer bind_qsa_paged_layer(const PagedKVPool& pool,
                                                 const Fp8KInt4VPagedKVSpec& core, int layer,
                                                 DeviceSpan open_blocks);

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
    std::uint32_t status;          // Fp8Int4KvAppendStatus bits, accumulated across all layers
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
    QsaAppendLane* lanes;     // device [B], read-only for kernels
    QsaAppendResult* results; // device [B]
};

// On the append stream, validate the shared columns once before the first layer. Initializes
// count and status (a malformed row gets count zero and nonzero status). The panel and mapping
// must stay immutable through every layer's append. No allocation or host readback.
void qsa_prepare_append(const QsaAppendPanel& panel, const PagedKVPool& pool, hipStream_t stream);

// Check fixed workspace before writing slots, positions or lane controls. None may overlap
// any persistent plane, the block table or the pool's open-block ring. The completion marker
// runs after all layers.
void qsa_validate_append_workspace(const QsaAppendPanel& panel, const Tensor& represented_k,
                                   const PagedKVPool& pool, DeviceSpan open_blocks,
                                   hipStream_t stream);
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
 * Seal first: for each active last slot of a four-token block, compute
 * BF16_rne((k0+k1+k2+k3)*0.25) in FP32 slot order, then FP32 zero-centered RMSNorm (BF16
 * weight [128]) and RoPE at the block's first slot. Store the sealed vector as BF16_rne of
 * that FP32 result (lossy; upstream scores the FP32 vector). A slot at or past the row's
 * first position takes its BF16 index_k [128,W,B] and positions from the panel; an earlier
 * slot (at most three) from the open-block ring. Unlike core Q/K, index
 * sealing follows upstream's FP64 angle formation and modulo-2pi reduction before FP32
 * sin/cos, with no BF16 cast between norm and rotation. Both profiles use 32 rotate-half
 * pairs with angle position[pair%3] * 1e7^(-pair/32). An overwrite of the last slot
 * re-seals the block. The prior slots must be either in the valid prefix or written by this
 * append. Never read raw keys of an incomplete block.
 *
 * Then copy index_k and all three positions of the row's newest kQsaOpenColumns active
 * columns exactly into the ring. After a wider panel the ring holds only those columns, not
 * the slots before the row's first position: resolve such a row in full or discard it.
 *
 * Padding does not read any input or write any page data. Nonfinite input and codec
 * failures set only that row's status; failed bytes are provisional and must not be
 * published. This Op has no frontier. Consumers of pending state must honor the row
 * status and each query's causal prefix (at most floor(prefix/4) sealed blocks).
 *
 * All tensors are dense and disjoint except for read-only layer inputs, with their natural
 * type alignment. Layer inputs cannot overlap any persistent pool storage (even at other
 * layers) or the ring. Workspace is caller-owned BF16 [256,2,W,B] for represented codec K.
 * Asynchronous and graph-capturable on the same explicit stream as preparation.
 */
// Host preflight also used before staging ingress for the first layer of an eager round.
void qsa_validate_append_layer(const Tensor& k, const Tensor& v, const Tensor& index_k,
                               const Tensor& k_norm, const Tensor& index_k_norm,
                               const QsaAppendPanel& panel, const QsaPagedLayer& layer,
                               const Tensor& represented_k, hipStream_t stream);

void qsa_state_append(const Tensor& k, const Tensor& v, const Tensor& index_k, const Tensor& k_norm,
                      const Tensor& index_k_norm, const QsaAppendPanel& panel,
                      const QsaPagedLayer& layer, const Tensor& represented_k, hipStream_t stream);

/**
 * Select from the pending layer after its append, on the same stream. BF16 index_q
 * [128,4,W,B] and q_norm [128] are represented projections and a zero-centered gamma.
 * Normalize each head (epsilon 1e-6) and apply FP64-reduced index RoPE at its own
 * panel position as in sealing, without an intermediate BF16 cast. Rank the sealed
 * keys (stored BF16, widened exactly to FP32) by sum_h max(0, dot(q_h, key)) / sqrt(128),
 * using FP32 dots and the unscaled sum for ranking. Only floor((slot+1)/4) blocks are
 * visible, even when later verify columns have sealed more. Exact FP32 ties prefer smaller logical
 * IDs within each route; different FP32 dot reduction orders need not agree near the cutoff.
 *
 * This is the upstream arithmetic profile, not BF16 Transformers parity. HF uses
 * the same logical formula (including ReLU per head before summation), but forms
 * angles in FP32 and rounds RMSNorm, rotary coefficients, products and sums to BF16
 * before the FP32 score. Membership can differ at long positions or close cutoffs
 * without a tie. HF's default topk does not guarantee the lower-ID tie winner and
 * returns blocks in score order; the deterministic ordering below is ours/upstream's.
 *
 * selected_ids [4*budget+3,W,B] contains the four logical slots of each winning
 * block in increasing order, then the incomplete causal tail and -1 padding.
 * selected_count [W,B] counts the occupied entries. If undersubscribed, include
 * the whole visible prefix without scoring. There are no mandatory sink or recent
 * complete blocks. Padded columns and failed rows have count zero and all -1 IDs.
 *
 * max_visible_tokens is a fixed host envelope, not the causal frontier. Live
 * queries exceeding it, invalid visible mappings, or nonfinite ranked Q set the
 * pending row's status so it cannot publish. Inputs, results and the consumed
 * scratch range must not overlap pool storage; writes must not alias other live
 * inputs. Scratch is caller-owned, 256-byte aligned, and may be reused on the
 * stream after this Op. No allocation or host readback; fixed-address graph safe.
 */
// Scratch only, for the exact dispatched (width, rows, max_visible_tokens, budget)
// envelope; does NOT include selected_ids or selected_count. Scratch can be larger
// for shorter contexts due to slab/tile geometry. For a shared startup arena reserve
// the maximum over the envelopes actually dispatched, not just the longest context,
// and size the I32 outputs separately.
[[nodiscard]] std::size_t qsa_index_select_workspace_bytes(int width, int rows,
                                                           int max_visible_tokens,
                                                           QsaSelectBudget budget);
void qsa_index_select(const Tensor& index_q, const Tensor& q_norm, const QsaAppendPanel& panel,
                      const QsaPagedLayer& layer, QsaSelectBudget budget, int max_visible_tokens,
                      const Tensor& selected_ids, const Tensor& selected_count, DeviceSpan scratch,
                      hipStream_t stream, QsaBlockScore score = QsaBlockScore::Fp32);

/**
 * Core QSA attention on the pending layer and selection from qsa_index_select.
 * BF16 raw q and BF16 output are [256,16,W,B], q_norm is BF16 [256] (zero-centered).
 * Apply RMSNorm (epsilon 1e-6, gamma 1 + q_norm), BF16 cast, then the core FP32
 * rotate-half RoPE on the first 64 features and BF16 cast, as for K in append.
 * Heads 0..7 read KV head 0, heads 8..15 read KV head 1. Attend to the selected
 * complete blocks and incomplete causal tail with scale 1/sqrt(256). At the fourth
 * slot of a block the query's own key is eligible, not mandatory: it is visible only
 * if that complete block wins selection. No separate self-key, sink or window.
 *
 * Read represented NVFP4 or TQ K/V directly via the lane's page table. With TQ,
 * rotate the represented Q before its dot and inverse-rotate the reduced V before
 * rounding the output to BF16. The output is ungated; the caller applies the
 * sigmoid gate (raw rows of attn_input_proj) to this BF16 result, then projects.
 * Padded columns and rows with failed status emit exact +0. A malformed selection,
 * invalid visible address or nonfinite Q sets the pending row status before attention.
 * A failed row is always rejected, but its diagnostic bits need not report every
 * defect: other columns may skip validation once the row has failed.
 * Use the same budget and max_visible_tokens envelope as selection. Inputs and
 * consumed scratch are disjoint from the pool and writes cannot overlap live inputs.
 * Scratch is caller-owned, 256-byte aligned. No allocation/readback; graph safe on
 * the same explicit stream as append and selection.
 */
[[nodiscard]] std::size_t qsa_selected_attention_workspace_bytes(int width, int rows,
                                                                 int max_visible_tokens,
                                                                 QsaSelectBudget budget);
void qsa_selected_attention(const Tensor& q, const Tensor& q_norm, const QsaAppendPanel& panel,
                            const QsaPagedLayer& layer, QsaSelectBudget budget,
                            int max_visible_tokens, const Tensor& selected_ids,
                            const Tensor& selected_count, const Tensor& output, DeviceSpan scratch,
                            hipStream_t stream);

} // namespace ninfer::ops
