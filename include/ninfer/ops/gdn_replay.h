#pragma once

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"
#include "ninfer/types.h"

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstdint>
#include <span>

namespace ninfer::ops {

struct GdnReplayFoldRow {
    std::int32_t linear_state_slot;
    std::int32_t commit_columns;
    std::array<std::int32_t, 16> path{};
    std::int32_t path_length = -1;
};

/**
 * Op: gdn_replay_fold
 *
 * Replays each row's accepted records across every registered GDN layer and updates the
 * caller-selected absolute linear-attention state slot in place. rows[b] always maps to physical
 * record row b; rows are not filtered, compressed, or reordered. The active row count is
 * rows.size() and must be in [1,records.spec.record_capacity].
 *
 * linear_state_slot is in [0,states.spec.slot_count), is distinct across rows that fold (commit or
 * path length nonzero), and is the same absolute slot used to produce that row's records.
 * commit_columns is in [0,T] and is the linear/MTP packed prefix. Zero is a strict no-op for the
 * row: no record or state is read and neither recurrent state nor convolution history is written.
 * path_length < 0 keeps that prefix behavior: the Op consumes raw key/value/{g,beta} records in
 * packed order [0,commit_columns) and sets convolution history to tail_3(old_history ||
 * conv_record[0:commit_columns]).
 *
 * path_length == 0 is also a strict no-op. path_length > 0 replays records at
 * path[0], path[1], ..., path[path_length-1] in that time order. Each path[i] is in [0,T). The
 * convolution history is tail_3(old_history || conv_record[path[0]], ...,
 * conv_record[path[path_length-1]]).
 *
 * The Op admits Qwen3.8-27B (L=48, Hv=48, C=10240, W=2..16, B=1..16) and Qwen4
 * (L=30, Hv=32, C=8192, W=1..8, B=1..12, packed prefixes only), both with Hqk=16 and
 * K=V=128. It owns no workspace or metadata allocation, and does not read query or
 * generate token output. The four record planes are read-only, disjoint, and do not overlap
 * either state region.
 */
void gdn_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                     std::span<const GdnReplayFoldRow> rows, hipStream_t stream);

// Device-resident rows of a fold deferred to the next verification round: record row
// `record_row` of the previous round folds `commit_columns` packed columns into absolute slot
// `linear_state_slot` (0 columns: no-op). Written in stream order before the consumer runs.
struct GdnDeferredFoldRow {
    std::int32_t linear_state_slot = 0;
    std::int32_t commit_columns    = 0;
    std::int32_t record_row        = 0;
    std::int32_t writer_width      = 0; // Qwen4 only; ignored for an empty prefix.
};

struct GdnDeferredFoldRows {
    std::array<GdnDeferredFoldRow, kMaximumConcurrency> row{};
};

// One GDN layer's share of a deferred fold: rows [0, batch) of the device `rows` applied to this
// layer's recurrent state pool (FP32 [128,128,Hv,S]) and convolution history (BF16 [C,3,S]),
// exactly gdn_replay_fold's chain fold for that layer. Each folding row's slot is in [0,S) and
// distinct, its columns in [0,writer_width], and its record row in
// [0,records.spec.record_capacity). Qwen4 packs the source planes using writer_width (common to
// all nonempty rows, in [1,records.spec.width]); the captured records view describes backing
// capacity, not the current packing. The 27B route uses records.spec.width as before.
struct GdnLayerFold {
    const GdnReplayRecords* records = nullptr;
    Tensor recurrent;
    Tensor conv;
    std::int32_t layer              = 0;
    const GdnDeferredFoldRows* rows = nullptr;
    std::int32_t batch              = 0;
    // Required for Qwen4: I32 [B], cleared by the caller before a round. A malformed nonempty
    // descriptor sets its row to 1 and applies no fold. Check status before publishing the round.
    Tensor status;
};

/**
 * Op: gdn_replay_fold_layer
 *
 * Applies one layer of a deferred fold (GdnLayerFold) on `stream`. Consumers that fuse the same
 * fold into another launch (the FP8 GDN front) produce bitwise the same state and history.
 */
void gdn_replay_fold_layer(const GdnLayerFold& fold, hipStream_t stream);

// Immutable packed records of a deferred layer fold, staged before a new round can overwrite
// its record rows. Row b holds the previous row selected by rows->row[b].record_row, with
// BF16 key [128,16,T,B], BF16 value [128,Hv,T,B], FP32 gate [2,Hv,T,B], with T equal to the
// backing bank's width ceiling on Qwen4. Only the committed prefix is defined. A zero-column
// row touches no records or state. The rows remain device resident and stream ordered until
// gated_delta_net_replay_record consumes this value.
struct GdnRecordFold {
    Tensor key;
    Tensor value;
    Tensor gate;
    const GdnDeferredFoldRows* rows = nullptr;
    // Qwen4: supply the same I32 [B] selector as the subsequent record consumer. Prepare checks
    // the destination against it before publishing history and attaches the fold's row status.
    Tensor initial_state_slots;
    Tensor status;
};

/**
 * Op: gdn_replay_prepare_layer
 *
 * Copies the committed raw K/V/{g,beta} prefixes selected by fold into caller-owned staging,
 * and publishes tail_3(old convolution history || committed convolution records). The FP32
 * recurrent state is unchanged. Staging must be disjoint from all source records and state;
 * no allocation is performed. The subsequent replay_record with this GdnRecordFold finishes
 * the recurrent fold before computing the current round, with exactly the ordinary fold's
 * state transition and skips rows flagged in status. This preserves old record lifetimes
 * independently of current output rows.
 */
void gdn_replay_prepare_layer(const GdnLayerFold& fold, GdnRecordFold& staged, hipStream_t stream);

} // namespace ninfer::ops
