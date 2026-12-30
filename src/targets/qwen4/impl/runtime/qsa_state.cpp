#include "targets/qwen4/impl/runtime/qsa_state.h"

#include "targets/qwen4/impl/runtime/stream_safety.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::qwen4 {
namespace {

using enum Fp8KInt4VPlaneLayout;

void check_context(std::uint32_t capacity) {
    if (capacity == 0 || capacity > ops::kQsaMaximumContext)
        throw std::invalid_argument("QSA context is outside the native capacity");
}

void check_generation(std::uint64_t generation) {
    if (generation == std::numeric_limits<std::uint64_t>::max())
        throw std::overflow_error("QSA publication generation exhausted");
}

void require_uncaptured(hipStream_t stream) {
    hipStreamCaptureStatus status;
    check_hip(hipStreamIsCapturing(stream, &status), "check QSA capture status");
    if (status != hipStreamCaptureStatusNone)
        throw std::logic_error("QSA requires its own graph capture transaction");
}

bool same_view(const Tensor& a, const Tensor& b) {
    return a.data == b.data && a.dtype == b.dtype && std::ranges::equal(a.ne, b.ne) &&
           std::ranges::equal(a.nb, b.nb);
}

bool same_workspace(const QsaAppendWorkspace& a, const QsaAppendWorkspace& b) {
    return a.host_lanes.data() == b.host_lanes.data() &&
           a.host_results.data() == b.host_results.data() && a.panel.lanes == b.panel.lanes &&
           a.panel.results == b.panel.results && same_view(a.panel.slots, b.panel.slots) &&
           same_view(a.panel.positions, b.panel.positions) &&
           same_view(a.represented_k, b.represented_k);
}

} // namespace

QsaCacheLayout plan_qsa_cache(LayoutBuilder& builder, KvCacheFormat codec,
                              std::uint32_t max_context, std::uint32_t physical_pages,
                              int table_rows, int layers) {
    check_context(max_context);
    if (layers < kQsaLayers || layers > kMaxQsaPoolLayers)
        throw std::invalid_argument("QSA pool layer count is outside the target geometry");
    const Fp8KInt4VPagedKVSpec core{
        .format                = codec,
        .page_group_count      = physical_pages,
        .logical_page_capacity = pages_for_tokens(max_context),
        .table_rows            = table_rows,
        .layer_count           = layers,
        .head_dim              = ops::kQsaHeadDim,
        .num_kv_heads          = ops::kQsaKvHeads,
        .value_group           = 16,
        .plane_layouts = {TokenFastestHeadMajor, FeatureFastestPageMajor, FeatureFastestPageMajor},
    };
    auto storage = plan_paged_kv_pool(builder, {.page_group_count      = core.page_group_count,
                                                .logical_page_capacity = core.logical_page_capacity,
                                                .table_rows            = table_rows,
                                                .planes = ops::qsa_paged_plane_specs(core)});
    const auto open_blocks =
        builder.add(ops::qsa_open_block_bytes(layers, table_rows), 256, "QSA open-block ring");
    return {core, std::move(storage), open_blocks, max_context};
}

QsaCache::QsaCache(DeviceSpan backing, const QsaCacheLayout& layout, hipStream_t stream)
    : pool_(backing, layout.storage), open_blocks_(layout.open_blocks.bind(backing)),
      max_context_(layout.max_context), stream_(stream) {
    check_context(max_context_);
    const int layers = layout.core.layer_count;
    if (stream_ == nullptr || layers < kQsaLayers || layers > kMaxQsaPoolLayers ||
        pages_for_tokens(max_context_) != pool_.logical_page_capacity())
        throw std::invalid_argument(
            "QSA cache requires the target geometry and an explicit stream");
    layers_.reserve(static_cast<std::size_t>(layers));
    for (int l = 0; l < layers; ++l)
        layers_.push_back(ops::bind_qsa_paged_layer(pool_, layout.core, l, open_blocks_));
    check_hip(hipEventCreateWithFlags(&results_done_, hipEventDisableTiming | hipEventBlockingSync),
              "create QSA result fence");
}

QsaCache::~QsaCache() noexcept { (void)hipEventDestroy(results_done_); }

QsaLane::QsaLane(QsaCache& cache, std::uint32_t entitlement)
    : cache_(&cache), allocation_(cache.pool_.reserve(entitlement)) {}

QsaLane::~QsaLane() noexcept {
    if (allocation_.bound_row() >= 0 || allocation_.mapped_page_count() != 0)
        drain_or_abort(cache_->stream());
}

void QsaLane::require_settled() const {
    if (!healthy_ || cache_->busy_)
        throw std::logic_error("QSA mapping requires a healthy settled lane");
}

void QsaLane::bind_row(int row) {
    require_settled();
    require_uncaptured(cache_->stream());
    const auto generation = allocation_.mapping_generation();
    try {
        allocation_.bind_row(row, cache_->stream());
    } catch (...) {
        healthy_ = allocation_.mapping_generation() == generation;
        throw;
    }
}

void QsaLane::unbind_row() {
    require_settled();
    if (frontier_ != 0) throw std::logic_error("QSA must truncate its prefix before unbinding");
    if (allocation_.bound_row() >= 0) {
        require_uncaptured(cache_->stream());
        drain_or_abort(cache_->stream());
        allocation_.unbind_row();
    }
}

void QsaLane::materialize_pages(std::uint32_t pages) {
    require_settled();
    require_uncaptured(cache_->stream());
    const auto generation = allocation_.mapping_generation();
    try {
        allocation_.materialize_pages(pages, cache_->stream());
    } catch (...) {
        healthy_ = allocation_.mapping_generation() == generation;
        throw;
    }
}

void QsaLane::trim_pages(std::uint32_t pages) {
    require_settled();
    if (pages < pages_for_tokens(frontier_))
        throw std::logic_error("QSA must truncate its prefix before returning any committed page");
    if (pages < allocation_.mapped_page_count()) {
        require_uncaptured(cache_->stream());
        drain_or_abort(cache_->stream());
    }
    allocation_.trim_pages(pages);
}

void QsaLane::resize_entitlement(std::uint32_t pages) {
    require_settled();
    if (pages < pages_for_tokens(frontier_))
        throw std::logic_error("QSA entitlement cannot remove a committed page");
    const auto old_pages = allocation_.mapped_page_count();
    const PagedKVResize change{&allocation_, std::min(old_pages, pages), pages};
    require_uncaptured(cache_->stream());
    // Recycling pages or reallocating the host table source cannot race a prior upload/read.
    if (pages < old_pages ||
        (allocation_.bound_row() >= 0 && pages > allocation_.page_entitlement()))
        drain_or_abort(cache_->stream());
    resize_paged_kv_bundle(std::span(&change, 1));
}

void QsaLane::pack_mapped_page_to_host(std::uint32_t page, std::span<std::byte> dst) const {
    if (cache_->busy_) throw std::logic_error("QSA page transport requires a settled cache");
    require_uncaptured(cache_->stream());
    const auto bytes = paged_kv_logical_page_bytes(cache_->pool_);
    if (dst.size_bytes() != bytes) throw std::invalid_argument("QSA page image has the wrong size");
    pack_paged_kv_logical_page_to_host(allocation_, cache_->pool_, page, dst.data(),
                                       cache_->stream());
}

namespace {

constexpr std::uint32_t kBlock = ops::kQsaBlockTokens;
static_assert(ops::kQsaOpenSlots % kBlock == 0 &&
              ops::kQsaOpenColumns + kBlock - 1 <= ops::kQsaOpenSlots &&
              ops::kQsaMaximumVerifyWidth <= ops::kQsaOpenColumns);

} // namespace

bool QsaLane::open_block_kept(std::uint32_t frontier) const noexcept {
    return frontier % kBlock == 0 || frontier - frontier % kBlock >= ring_floor_;
}

void QsaLane::open_round() noexcept {
    // Draft steps and a narrow panel overwrite at most the slots sixteen below their own.
    const std::uint32_t end = frontier_ + ops::kQsaMaximumVerifyWidth;
    ring_floor_             = std::min(ring_floor_, frontier_);
    if (end > ops::kQsaOpenSlots) ring_floor_ = std::max(ring_floor_, end - ops::kQsaOpenSlots);
}

void QsaLane::resolve_round(std::uint32_t count, std::uint32_t accept) noexcept {
    const std::uint32_t end = frontier_ + count;
    if (count > ops::kQsaOpenColumns) {
        ring_floor_ = end - ops::kQsaOpenColumns; // a wide panel stores only its newest columns
    } else if (end > ops::kQsaOpenSlots) {
        ring_floor_ = std::max(ring_floor_, end - ops::kQsaOpenSlots);
    }
    frontier_ += accept;
    if (!open_block_kept(frontier_)) healthy_ = false;
}

DeviceSpan QsaLane::open_block(std::uint32_t frontier) const {
    const int row = allocation_.bound_row();
    if (row < 0) throw std::logic_error("QSA open block requires a bound lane");
    const auto slot  = ops::qsa_open_slot_bytes(cache_->layer_count());
    const auto first = (frontier - frontier % kBlock) % ops::kQsaOpenSlots;
    return {static_cast<std::byte*>(cache_->open_blocks_.data) +
                (static_cast<std::size_t>(row) * ops::kQsaOpenSlots + first) * slot,
            (frontier % kBlock) * slot};
}

void QsaLane::truncate(std::uint32_t retained) {
    require_settled();
    if (retained > frontier_ || !open_block_kept(retained))
        throw std::logic_error("QSA cannot truncate to the requested settled prefix");
    if (retained == frontier_) return;
    check_generation(generation_);
    ++generation_;
    frontier_ = retained;
}

void QsaLane::install_frontier(std::uint32_t frontier) {
    require_settled();
    if (frontier == 0 || frontier > cache_->max_context_ || allocation_.bound_row() < 0 ||
        frontier > allocation_.mapped_token_capacity())
        throw std::logic_error("QSA continuation exceeds its destination mapping");
    check_generation(generation_);
    ++generation_;
    frontier_   = frontier;
    ring_floor_ = frontier - frontier % kBlock;
}

QsaLayerRead::QsaLayerRead(const ops::QsaPagedLayer& layer, const QsaLane& lane)
    : layer_(&layer), lane_(&lane), generation_(lane.generation_),
      mapping_(lane.allocation_.mapping_generation()), row_(lane.allocation_.bound_row()),
      mapped_(lane.allocation_.mapped_page_count()), limit_(lane.frontier_) {}

bool QsaLayerRead::valid_for(hipStream_t stream) const noexcept {
    return stream == lane_->cache_->stream() && lane_->healthy_ && !lane_->busy_ &&
           lane_->generation_ == generation_ && lane_->allocation_.mapping_generation() == mapping_;
}

QsaPendingLayerRead::QsaPendingLayerRead(const ops::QsaPagedLayer& layer, const QsaLane& lane,
                                         const ops::QsaAppendLane* control,
                                         const ops::QsaAppendResult* result)
    : layer_(&layer), lane_(&lane), generation_(lane.generation_),
      mapping_(lane.allocation_.mapping_generation()), control_(control), result_(result) {}

bool QsaPendingLayerRead::valid_for(hipStream_t stream) const noexcept {
    return stream == lane_->cache_->stream() && lane_->healthy_ && lane_->busy_ &&
           lane_->generation_ == generation_ && lane_->allocation_.mapping_generation() == mapping_;
}

QsaLayerRead QsaCache::published_read(const QsaLane& lane, int layer) const {
    if (lane.cache_ != this || !lane.healthy_ || lane.busy_ || lane.allocation_.bound_row() < 0 ||
        lane.frontier_ == 0)
        throw std::logic_error("QSA committed layer is unavailable");
    require_uncaptured(stream_);
    return QsaLayerRead(layers_.at(layer), lane);
}

QsaAppendBatch::QsaAppendBatch(QsaCache& cache, std::span<const QsaAppendRequest> requests,
                               QsaAppendWorkspace work)
    : cache_(cache), work_(work), stream_(cache.stream()), rows_(requests.size()) {
    const int width = work.panel.slots.ne[0];
    if (cache.busy_) throw std::logic_error("QSA cache already has an open append round");
    if (rows_ > members_.size() ||
        !ops::qsa_append_shape_supported(width, static_cast<int>(rows_)) ||
        work.panel.slots.ne[1] != static_cast<int>(rows_) || work.host_lanes.size() < rows_ ||
        work.host_results.size() < rows_)
        throw std::invalid_argument("QSA transaction workspace does not match its packed batch");
    ops::qsa_validate_append_workspace(work.panel, work.represented_k, cache.pool_,
                                       cache.open_blocks_, stream_);
    for (std::size_t i = 0; i < rows_; ++i) {
        const auto [lane, count] = requests[i];
        if (lane == nullptr || lane->cache_ != &cache || !lane->healthy_ || lane->busy_ ||
            lane->allocation_.bound_row() < 0 || count > static_cast<std::uint32_t>(width))
            throw std::invalid_argument("QSA transaction requires a settled bound lane");
        const auto row   = lane->allocation_.bound_row();
        const auto limit = std::min(cache.max_context_, lane->allocation_.mapped_token_capacity());
        if (lane->frontier_ > limit || count > limit - lane->frontier_)
            throw std::invalid_argument(
                "QSA append envelope is not materialized or exceeds context");
        for (std::size_t j = 0; j < i; ++j) {
            if (members_[j].row == row)
                throw std::invalid_argument("QSA transaction cannot alias table rows");
        }
        check_generation(lane->generation_);
        members_[i] = {lane, lane->allocation_.mapping_generation(), row, count};
    }
    check_generation(cache_.last_round_);
    round_id_    = ++cache_.last_round_;
    cache_.busy_ = true;
    for (std::size_t i = 0; i < rows_; ++i) {
        auto& lane = *members_[i].lane;
        ++lane.generation_;
        lane.busy_ = true;
        lane.open_round();
    }
}

bool QsaAppendBatch::mapping_matches(const Member& m) const noexcept {
    const auto& a = m.lane->allocation_;
    return a.bound_row() == m.row && a.mapping_generation() == m.mapping;
}

void QsaAppendBatch::check_capture() const {
    if (!capturing_) {
        require_uncaptured(stream_);
        return;
    }
    hipStreamCaptureStatus status;
    unsigned long long id = 0;
    check_hip(hipStreamGetCaptureInfo(stream_, &status, &id), "check active QSA capture");
    if (status != hipStreamCaptureStatusActive || id != capture_id_)
        throw std::logic_error("QSA layer is outside its owning graph capture");
}

void QsaAppendBatch::check_mappings() const {
    for (std::size_t i = 0; i < rows_; ++i) {
        if (!mapping_matches(members_[i]))
            throw std::logic_error("QSA append mapping changed while the round was open");
    }
}

void QsaAppendBatch::upload_ingress() {
    for (std::size_t i = 0; i < rows_; ++i) {
        const auto& m       = members_[i];
        work_.host_lanes[i] = {m.row,     m.lane->frontier_,
                               m.limit,   m.lane->allocation_.mapped_page_count(),
                               m.mapping, round_id_};
    }
    check_hip(hipMemcpyAsync(work_.panel.lanes, work_.host_lanes.data(),
                             work_.host_lanes.first(rows_).size_bytes(), hipMemcpyHostToDevice,
                             stream_),
              "upload QSA lane controls");
    ingress_queued_ = true;
}

void QsaAppendBatch::append_layer(int layer, const Tensor& k, const Tensor& v,
                                  const Tensor& index_k, const Tensor& k_norm,
                                  const Tensor& index_k_norm) {
    if (closed_ || failed_ || layer < 0 || layer >= cache_.layer_count() ||
        (ready_ & (1U << layer)) != 0)
        throw std::logic_error("QSA append requires a new layer in an open round");
    check_capture();
    check_mappings();
    const auto& view = cache_.layers_[layer];
    if (!started_) {
        ops::qsa_validate_append_layer(k, v, index_k, k_norm, index_k_norm, work_.panel, view,
                                       work_.represented_k, stream_);
        if (!capturing_ && !ingress_queued_) upload_ingress();
        ops::qsa_prepare_append(work_.panel, cache_.pool_, stream_);
        started_ = true;
    }
    failed_ = true;
    ops::qsa_state_append(k, v, index_k, k_norm, index_k_norm, work_.panel, view,
                          work_.represented_k, stream_);
    ready_ |= 1U << layer;
    failed_ = false;
}

QsaPendingLayerRead QsaAppendBatch::pending_read(int layer, std::size_t row) const {
    if (closed_ || failed_ || copying_ || layer < 0 || layer >= cache_.layer_count() ||
        (ready_ & (1U << layer)) == 0 || row >= rows_ || !mapping_matches(members_[row]))
        throw std::logic_error("QSA pending layer is unavailable");
    check_capture();
    return QsaPendingLayerRead(cache_.layers_[layer], *members_[row].lane, &work_.panel.lanes[row],
                               &work_.panel.results[row]);
}

void QsaAppendBatch::select_layer(int layer, const Tensor& index_q, const Tensor& q_norm,
                                  int max_visible_tokens, const Tensor& selected_ids,
                                  const Tensor& selected_count, DeviceSpan scratch,
                                  ops::QsaSelectBudget budget, ops::QsaBlockScore score) {
    const auto read = pending_read(layer, 0);
    check_mappings();
    if (max_visible_tokens <= 0 || static_cast<unsigned>(max_visible_tokens) > cache_.max_context_)
        throw std::invalid_argument("QSA selection envelope exceeds the cache context");
    // A launch failure must prevent resolution, even if some selector kernels were queued.
    failed_ = true;
    ops::qsa_index_select(index_q, q_norm, work_.panel, read.layer(), budget, max_visible_tokens,
                          selected_ids, selected_count, scratch, stream_, score);
    failed_ = false;
}

QsaAppendGraph::QsaAppendGraph(QsaCache& cache, std::span<const QsaAppendRequest> capture_members,
                               QsaAppendWorkspace work,
                               const std::function<void(QsaAppendBatch&)>& body)
    : cache_(&cache), work_(work) {
    QsaAppendBatch batch(cache, capture_members, work);
    require_uncaptured(cache.stream());
    batch.capturing_      = true;
    const auto stream     = cache.stream();
    hipGraph_t definition = nullptr;
    check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "begin QSA capture");
    try {
        hipStreamCaptureStatus status;
        check_hip(hipStreamGetCaptureInfo(stream, &status, &batch.capture_id_),
                  "query QSA capture");
        if (status != hipStreamCaptureStatusActive)
            throw std::logic_error("QSA graph capture did not start");
        body(batch);
        batch.check_capture();
        if (batch.failed_ || batch.ready_ != batch.all_layers())
            throw std::logic_error("QSA graph did not capture a complete append round");
        ops::qsa_complete_append(work.panel, stream);
    } catch (...) {
        (void)hipStreamEndCapture(stream, &definition);
        if (definition) (void)hipGraphDestroy(definition);
        throw;
    }
    try {
        check_hip(hipStreamEndCapture(stream, &definition), "end QSA capture");
        check_hip(hipGraphInstantiate(&executable_, definition, nullptr, nullptr, 0),
                  "instantiate QSA graph");
        check_hip(hipGraphUpload(executable_, stream), "upload QSA graph");
        check_hip(hipStreamSynchronize(stream), "complete QSA graph upload");
    } catch (...) {
        drain_or_abort(stream);
        if (executable_) (void)hipGraphExecDestroy(executable_);
        if (definition) (void)hipGraphDestroy(definition);
        throw;
    }
    (void)hipGraphDestroy(definition);
    batch.close(false);
}

QsaAppendGraph::~QsaAppendGraph() noexcept { (void)hipGraphExecDestroy(executable_); }

void QsaAppendBatch::stage_graph_ingress() {
    if (closed_ || capturing_ || started_ || ingress_queued_)
        throw std::logic_error("QSA graph ingress requires a fresh round");
    require_uncaptured(stream_);
    check_mappings();
    upload_ingress();
}

void QsaAppendBatch::submit(QsaAppendGraph& graph) {
    if (closed_ || capturing_ || started_ || graph.cache_ != &cache_ ||
        !same_workspace(graph.work_, work_))
        throw std::logic_error(
            "QSA graph replay requires a fresh round with its captured cache and workspace");
    require_uncaptured(stream_);
    check_mappings();
    if (!ingress_queued_) upload_ingress();
    // Only the launch attempt (not the control H2D) can have mutated model state.
    started_ = true;
    failed_  = true;
    check_hip(hipGraphLaunch(graph.executable_, stream_), "launch QSA graph");
    submitted_ = true;
    ready_     = all_layers();
    failed_    = false;
}

void QsaAppendBatch::enqueue_results() {
    if (closed_ || failed_ || capturing_ || copying_ || ready_ != all_layers())
        throw std::logic_error("QSA result copy requires a complete submitted append");
    require_uncaptured(stream_);
    check_mappings();
    failed_ = true;
    if (!submitted_) ops::qsa_complete_append(work_.panel, stream_);
    check_hip(hipMemcpyAsync(work_.host_results.data(), work_.panel.results,
                             work_.host_results.first(rows_).size_bytes(), hipMemcpyDeviceToHost,
                             stream_),
              "copy QSA row results");
    check_hip(hipEventRecord(cache_.results_done_, stream_), "record QSA result fence");
    copying_ = true;
    failed_  = false;
}

void QsaAppendBatch::wait_results() const {
    if (closed_ || !copying_) throw std::logic_error("QSA has no active result copy to wait for");
    check_hip(hipEventSynchronize(cache_.results_done_), "wait for QSA results");
}

bool QsaAppendBatch::row_complete(std::size_t row) const {
    if (closed_ || !copying_ || row >= rows_) throw std::logic_error("QSA row has no result");
    const auto& m                               = members_[row];
    const auto [count, status, completed_round] = work_.host_results[row];
    return mapping_matches(m) && completed_round == round_id_ && status == 0 &&
           count == static_cast<int>(m.limit);
}

void QsaAppendBatch::finish(std::span<const std::uint32_t> accept) {
    if (closed_ || !copying_ || accept.size() != rows_)
        throw std::logic_error("QSA append cannot resolve without one result and decision per row");
    check_hip(hipEventQuery(cache_.results_done_), "query QSA result fence");
    for (std::size_t i = 0; i < rows_; ++i) {
        const Member& m                             = members_[i];
        const auto [count, status, completed_round] = work_.host_results[i];
        if (!mapping_matches(m) || completed_round != round_id_ || status != 0 || count < 0 ||
            static_cast<std::uint32_t>(count) > m.limit ||
            accept[i] > static_cast<std::uint32_t>(count)) {
            m.lane->healthy_ = false;
        } else {
            m.lane->resolve_round(static_cast<std::uint32_t>(count), accept[i]);
        }
    }
    close(false);
}

void QsaAppendBatch::close(bool poison) noexcept {
    for (std::size_t i = 0; i < rows_; ++i) {
        auto& lane = *members_[i].lane;
        if (poison) lane.healthy_ = false;
        lane.busy_ = false;
    }
    cache_.busy_ = false;
    closed_      = true;
}

QsaAppendBatch::~QsaAppendBatch() noexcept {
    if (closed_) return;
    if (ingress_queued_ || writes_possible()) drain_or_abort(stream_);
    close(writes_possible());
}

} // namespace ninfer::targets::qwen4
