#pragma once

#include "core/decode_graph.h"
#include "ninfer/ops/qsa.h"
#include "targets/qwen4/impl/config.h"

#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ninfer::targets::qwen4 {

static_assert(kQsaHeadDim == ops::kQsaHeadDim && kQsaKvHeads == ops::kQsaKvHeads &&
              kQsaIndexHeadDim == ops::kQsaIndexHeadDim && kMaxLanes == ops::kQsaMaximumBatch &&
              kMaxPrefillChunk == ops::kQsaMaximumWidth && kMaxContext == ops::kQsaMaximumContext &&
              kDflashWidth == ops::kQsaMaximumVerifyWidth);

// Checkpoint indexer_budget=2048 tokens, with indexer_compress_ratio=4.
inline constexpr auto kQsaDefaultSelectBudget = ops::QsaSelectBudget::Blocks512;

struct QsaCacheLayout {
    Fp8KInt4VPagedKVSpec core;
    PagedKVPoolLayout storage;
    LayoutRegion open_blocks; // ops::qsa_open_block_bytes(layers, table_rows)
    std::uint32_t max_context;
};

[[nodiscard]] QsaCacheLayout plan_qsa_cache(LayoutBuilder& builder, KvCacheFormat codec,
                                            std::uint32_t max_context, std::uint32_t physical_pages,
                                            int table_rows, int layers = kQsaLayers);

class QsaCache;
class QsaAppendBatch;
class QsaAppendGraph;

// The lane owns both allocation and publication. The cache stream orders all mapping
// uploads and consumers; destructive operations drain it before recycling a table row
// or page. Lanes and the cache/stream outlive any transaction or read using them.
class QsaLane {
public:
    QsaLane(QsaCache& cache, std::uint32_t entitlement);
    ~QsaLane() noexcept;
    QsaLane(const QsaLane&)            = delete;
    QsaLane& operator=(const QsaLane&) = delete;

    [[nodiscard]] std::span<const std::int32_t> page_ids() const noexcept {
        return allocation_.page_ids();
    }

    [[nodiscard]] std::uint64_t mapping_generation() const noexcept {
        return allocation_.mapping_generation();
    }

    [[nodiscard]] std::uint32_t frontier() const noexcept { return frontier_; }

    [[nodiscard]] bool healthy() const noexcept { return healthy_; }

    [[nodiscard]] std::uint32_t entitlement() const noexcept {
        return allocation_.page_entitlement();
    }

    void bind_row(int row);
    void unbind_row();
    void materialize_pages(std::uint32_t pages);
    void trim_pages(std::uint32_t pages);
    // Resize the claim, returning any now-unfunded trailing pages. Growth funds pages but does
    // not materialize them. Like trim, shrink cannot intersect the committed prefix.
    void resize_entitlement(std::uint32_t pages);
    // The raw keys of the retained prefix's unsealed block must still be in the ring.
    void truncate(std::uint32_t retained);

    // Ring entries of the unsealed block at `frontier` (frontier % 4 slots of every layer,
    // contiguous) in this lane's bound row. Continuation transport, not a committed read.
    [[nodiscard]] DeviceSpan open_block(std::uint32_t frontier) const;

    // Raw mapped-page transport, not a committed read. Bytes beyond frontier() are provisional.
    // A pinned destination and this lane must live through the ordered copy's completion.
    void pack_mapped_page_to_host(std::uint32_t page, std::span<std::byte> dst) const;

private:
    friend class QsaCache;
    friend class QsaLayerRead;
    friend class QsaPendingLayerRead;
    friend class QsaAppendBatch;
    friend class Program;
    void require_settled() const;
    // The caller has installed every corresponding state component on the ordered stream.
    // That includes the frontier's open block in this lane's ring row.
    void install_frontier(std::uint32_t frontier);
    [[nodiscard]] bool open_block_kept(std::uint32_t frontier) const noexcept;
    // A round may write up to the verify width from the frontier, on any layer.
    void open_round() noexcept;
    void resolve_round(std::uint32_t count, std::uint32_t accept) noexcept;

    const QsaCache* cache_;
    PagedKVAllocation allocation_;
    std::uint32_t frontier_ = 0;
    // Every slot in [ring_floor_, frontier_) still has its raw key and positions in the ring.
    std::uint32_t ring_floor_ = 0;
    std::uint64_t generation_ = 0;
    bool healthy_             = true;
    bool busy_                = false;
};

// Settled, eager read. Not graph ingress: captured consumers use QsaPendingLayerRead.
class QsaLayerRead {
public:
    [[nodiscard]] bool valid_for(hipStream_t stream) const noexcept;

    [[nodiscard]] const ops::QsaPagedLayer& layer() const noexcept { return *layer_; }

    [[nodiscard]] int table_row() const noexcept { return row_; }

    [[nodiscard]] std::uint32_t mapped_pages() const noexcept { return mapped_; }

    [[nodiscard]] std::uint32_t frontier_limit() const noexcept { return limit_; }

private:
    friend class QsaCache;
    QsaLayerRead(const ops::QsaPagedLayer& layer, const QsaLane& lane);

    const ops::QsaPagedLayer* layer_;
    const QsaLane* lane_;
    std::uint64_t generation_;
    std::uint64_t mapping_;
    int row_;
    std::uint32_t mapped_;
    std::uint32_t limit_;
};

// One compact row at a ready layer on the ordered stream. Dereference the lane/result on
// device, not at capture: honor status, mapped_pages and first_position + count, further
// limited by the query's causal slot. The lane control is the checked mapping snapshot;
// mapping generation cannot change from ingress to completion of this submission.
class QsaPendingLayerRead {
public:
    [[nodiscard]] bool valid_for(hipStream_t stream) const noexcept;

    [[nodiscard]] const ops::QsaPagedLayer& layer() const noexcept { return *layer_; }

    [[nodiscard]] const ops::QsaAppendLane* device_lane() const noexcept { return control_; }

    [[nodiscard]] const ops::QsaAppendResult* device_result() const noexcept { return result_; }

private:
    friend class QsaAppendBatch;
    QsaPendingLayerRead(const ops::QsaPagedLayer& layer, const QsaLane& lane,
                        const ops::QsaAppendLane* control, const ops::QsaAppendResult* result);

    const ops::QsaPagedLayer* layer_;
    const QsaLane* lane_;
    std::uint64_t generation_;
    std::uint64_t mapping_;
    const ops::QsaAppendLane* control_;
    const ops::QsaAppendResult* result_;
};

class QsaCache {
public:
    QsaCache(DeviceSpan backing, const QsaCacheLayout& layout, hipStream_t stream);
    ~QsaCache() noexcept;
    QsaCache(const QsaCache&)            = delete;
    QsaCache& operator=(const QsaCache&) = delete;

    [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

    [[nodiscard]] QsaLayerRead published_read(const QsaLane& lane, int layer) const;

    [[nodiscard]] int layer_count() const noexcept { return static_cast<int>(layers_.size()); }

    // For provisional single-layer writes past the frontier of an open round's lanes (the MTP
    // draft chain). The verifying round rewrites every slot it can publish.
    [[nodiscard]] const ops::QsaPagedLayer& provisional_layer(int layer) const {
        return layers_.at(static_cast<std::size_t>(layer));
    }

    [[nodiscard]] const PagedKVPool& pool() const noexcept { return pool_; }

private:
    friend class Program;
    friend class QsaLane;
    friend class QsaAppendBatch;
    PagedKVPool pool_;
    DeviceSpan open_blocks_; // fixed for the life of the pool, indexed by table row
    std::vector<ops::QsaPagedLayer> layers_;
    std::uint32_t max_context_;
    hipStream_t stream_;
    hipEvent_t results_done_  = nullptr; // one result fence: only one round may be open
    std::uint64_t last_round_ = 0;
    bool busy_                = false;
};

struct QsaAppendRequest {
    QsaLane* lane;
    std::uint32_t max_append; // funded columns, possibly narrower than the captured W
};

// All spans have at least B elements; host endpoints are pinned. They and the input
// tensors remain stable until resolution, and at the same addresses across graph replays.
struct QsaAppendWorkspace {
    std::span<ops::QsaAppendLane> host_lanes;
    std::span<ops::QsaAppendResult> host_results;
    ops::QsaAppendPanel panel;
    Tensor represented_k;
};

// Fixed-B, fixed-W append round. Opens one provisional append per lane, covering all of the
// pool's layers; the prepared row controls are populated only from checked allocation owners.
// Open the round before writing slots and positions so their addresses are validated first.
class QsaAppendBatch {
public:
    QsaAppendBatch(QsaCache& cache, std::span<const QsaAppendRequest> requests,
                   QsaAppendWorkspace work);
    ~QsaAppendBatch() noexcept;
    QsaAppendBatch(const QsaAppendBatch&)            = delete;
    QsaAppendBatch& operator=(const QsaAppendBatch&) = delete;

    void append_layer(int layer, const Tensor& k, const Tensor& v, const Tensor& index_k,
                      const Tensor& k_norm, const Tensor& index_k_norm);
    [[nodiscard]] QsaPendingLayerRead pending_read(int layer, std::size_t row) const;
    void select_layer(int layer, const Tensor& index_q, const Tensor& q_norm,
                      int max_visible_tokens, const Tensor& selected_ids,
                      const Tensor& selected_count, DeviceSpan scratch,
                      ops::QsaSelectBudget budget = kQsaDefaultSelectBudget,
                      ops::QsaBlockScore score    = ops::QsaBlockScore::Fp32);
    // Queue lane controls before the PLE dependency is ready. This does not start writes.
    void stage_graph_ingress();
    // Submit the exact executable and workspace verified at capture. No separate replay mark.
    void submit(QsaAppendGraph& graph);

    [[nodiscard]] bool writes_possible() const noexcept { return started_ && !capturing_; }

    void enqueue_results();
    void wait_results() const;
    [[nodiscard]] bool row_complete(std::size_t row) const;
    // Resolve after the result copy's fence, independently of any later stream work. accept is
    // the licensed prefix length of each row; zero is legal. A bad status or count poisons only
    // that row.
    void finish(std::span<const std::uint32_t> accept);

private:
    friend class QsaAppendGraph;

    [[nodiscard]] unsigned all_layers() const noexcept { return (1U << cache_.layer_count()) - 1U; }

    struct Member {
        QsaLane* lane         = nullptr;
        std::uint64_t mapping = 0;
        int row               = -1;
        std::uint32_t limit   = 0;
    };

    void upload_ingress();
    void check_capture() const;
    void check_mappings() const;
    [[nodiscard]] bool mapping_matches(const Member& member) const noexcept;
    void close(bool poison) noexcept;

    QsaCache& cache_;
    QsaAppendWorkspace work_;
    hipStream_t stream_;
    std::size_t rows_;
    std::array<Member, ops::kQsaMaximumBatch> members_{};
    std::uint64_t round_id_;
    unsigned ready_                = 0;
    bool ingress_queued_           = false;
    bool started_                  = false;
    bool capturing_                = false;
    unsigned long long capture_id_ = 0;
    bool submitted_                = false;
    bool failed_                   = false;
    bool copying_                  = false;
    bool closed_                   = false;
};

// Owns the validated executable; exposes no raw launch/reset. The capture body records the
// ten append layers and any same-stream consumers. Capture itself publishes nothing.
class QsaAppendGraph {
public:
    QsaAppendGraph(QsaCache& cache, std::span<const QsaAppendRequest> capture_members,
                   QsaAppendWorkspace work, const std::function<void(QsaAppendBatch&)>& body);
    ~QsaAppendGraph() noexcept;
    QsaAppendGraph(const QsaAppendGraph&)            = delete;
    QsaAppendGraph& operator=(const QsaAppendGraph&) = delete;

private:
    friend class QsaAppendBatch;
    const QsaCache* cache_;
    QsaAppendWorkspace work_;
    hipGraphExec_t executable_ = nullptr;
};

} // namespace ninfer::targets::qwen4
