#include "targets/qwen4/impl/runtime/program.h"

#include "ninfer/ops/ple.h"
#include "targets/qwen4/impl/runtime/speculation.h"
#include "targets/qwen4/impl/runtime/stream_safety.h"

#include <algorithm>
#include <atomic>
#include <cstring>

namespace ninfer::targets::qwen4 {
namespace {
constexpr std::size_t kTapBytes = kDflashFeatures * sizeof(std::uint16_t);
constexpr std::size_t kRingBytes =
    kDflashLayers * 2 * kDflashHeadDim * kDflashWindow * kDflashKvHeads * sizeof(std::uint16_t);
constexpr std::size_t kMtpHiddenBytes =
    kHidden * ops::kHyperConnectionStreams * sizeof(std::uint16_t);
} // namespace

std::uint64_t next_continuation_binding() noexcept {
    static std::atomic<std::uint64_t> next{1};
    return next.fetch_add(1, std::memory_order_relaxed);
}

ContinuationLayout::ContinuationLayout(std::size_t conv_bytes, std::size_t recurrence_bytes,
                                       bool ring_active, bool mtp_active)
    : recurrence(conv_bytes), ple(recurrence + recurrence_bytes),
      logits(ple + ops::kPleHistory * kPleChannels * sizeof(std::uint16_t)),
      ring(logits + kVocabRows * sizeof(std::uint16_t)),
      taps(ring + (ring_active ? kRingBytes : 0)),
      mtp_hidden(taps + (ring_active ? kDflashWidth * kTapBytes : 0)),
      open_block(mtp_hidden + (mtp_active ? kMtpHiddenBytes : 0)),
      bytes(open_block + (ops::kQsaBlockTokens - 1) *
                             ops::qsa_open_slot_bytes(mtp_active ? kMaxQsaPoolLayers : kQsaLayers)),
      mtp(mtp_active) {}

HostCheckpoints::HostCheckpoints(std::size_t images, std::size_t image_bytes, DeviceSpan staging,
                                 hipStream_t compute)
    : images_(images), image_bytes_(image_bytes), staging_(staging), compute_(compute),
      host_(images * image_bytes) {
    if (!images || !image_bytes || !compute || !staging.data ||
        staging.bytes != kStagingSlots * image_bytes)
        throw std::logic_error("Qwen4 host checkpoints have an inconsistent extent");
    std::memset(host_.data(), 0, host_.size()); // commit the pinned pages at startup
    const auto release = [&]() noexcept {
        for (auto& slot : slots_) {
            if (slot.packed) (void)hipEventDestroy(slot.packed);
            if (slot.drained) (void)hipEventDestroy(slot.drained);
        }
        if (drain_) (void)hipStreamDestroy(drain_);
    };
    try {
        check_hip(hipStreamCreateWithFlags(&drain_, hipStreamNonBlocking),
                  "create checkpoint drain stream");
        for (auto& slot : slots_) {
            check_hip(hipEventCreateWithFlags(&slot.packed, hipEventDisableTiming),
                      "create checkpoint save fence");
            check_hip(hipEventCreateWithFlags(&slot.drained,
                                              hipEventDisableTiming | hipEventBlockingSync),
                      "create checkpoint drain fence");
        }
    } catch (...) {
        release();
        throw;
    }
}

HostCheckpoints::~HostCheckpoints() {
    // The drains read the staging slots and write the pinned images.
    drain_or_abort(drain_);
    for (auto& slot : slots_) {
        (void)hipEventDestroy(slot.packed);
        (void)hipEventDestroy(slot.drained);
    }
    (void)hipStreamDestroy(drain_);
}

void HostCheckpoints::wait(Slot& slot) {
    if (!slot.pending) return;
    check_hip(hipEventSynchronize(slot.drained), "wait for a checkpoint drain");
    slot.pending = false;
}

std::span<std::byte> HostCheckpoints::settled(std::size_t image) {
    if (image >= images_) throw std::logic_error("Qwen4 host checkpoint index is out of range");
    // Drains are in save order on one stream, so the latest save of the image lands last.
    for (auto& slot : slots_) {
        if (slot.image == image) wait(slot);
    }
    return {static_cast<std::byte*>(host_.data()) + image * image_bytes_, image_bytes_};
}

std::span<std::byte> HostCheckpoints::begin_save() {
    wait(slots_[next_]); // its drain still reads the slot
    return {static_cast<std::byte*>(staging_.data) + next_ * image_bytes_, image_bytes_};
}

void HostCheckpoints::finish_save(std::size_t image) {
    if (image >= images_) throw std::logic_error("Qwen4 host checkpoint index is out of range");
    auto& slot = slots_[next_];
    // Nothing reaches the image if a call before the copy fails; the slot stays free.
    check_hip(hipEventRecord(slot.packed, compute_), "record checkpoint save fence");
    check_hip(hipStreamWaitEvent(drain_, slot.packed, 0), "order checkpoint drain after its save");
    check_hip(hipMemcpyAsync(static_cast<std::byte*>(host_.data()) + image * image_bytes_,
                             static_cast<std::byte*>(staging_.data) + next_ * image_bytes_,
                             image_bytes_, hipMemcpyDeviceToHost, drain_),
              "drain checkpoint to host");
    const auto status = hipEventRecord(slot.drained, drain_);
    if (status != hipSuccess) {
        drain_or_abort(drain_); // No event owns the submitted copy on this path.
        check_hip(status, "record checkpoint drain fence");
    }
    slot.image   = image;
    slot.pending = true;
    next_        = (next_ + 1) % kStagingSlots;
}

DeviceSpan Program::open_block(int lane, std::uint32_t frontier) const {
    const auto& qsa = state_.members_.at(state_.lane_index(lane)).qsa;
    const auto bytes =
        (ops::kQsaBlockTokens - 1) * ops::qsa_open_slot_bytes(state_.qsa_->layer_count());
    if (!qsa || continuation_.open_block + bytes != continuation_.bytes)
        throw std::logic_error("Qwen4 continuation does not match its QSA lane");
    return qsa->open_block(frontier);
}

bool Program::continuation_ready(int lane) const {
    const auto& slot = state_.members_.at(state_.lane_index(lane));
    return state_.healthy(lane) && slot.tail_ready && !state_.qsa_->busy_ &&
           slot.qsa->frontier() > 0 && feeder_.pending_lane() != lane;
}

std::uint32_t Program::entitlement(int lane) const { return state_.active(lane).entitlement(); }

std::uint32_t Program::mapped_pages(int lane) const {
    return state_.active(lane).allocation_.mapped_page_count();
}

void Program::resize(int lane, int reserve_tokens, std::uint32_t minimum_pages) {
    auto& member = state_.members_.at(state_.lane_index(lane));
    if (reserve_tokens < state_.position(lane) || reserve_tokens > state_.context_)
        throw std::logic_error("Qwen4 continuation reservation excludes its frontier");
    state_.active(lane).resize_entitlement(
        std::max(pages_for_tokens(reserve_tokens), minimum_pages));
    member.reserve_tokens = reserve_tokens;
}

ContinuationHeader Program::continuation_header(int lane) const {
    if (!continuation_ready(lane)) throw std::logic_error("Qwen4 continuation is not ready");
    return {.binding       = continuation_binding_,
            .frontier      = state_.active(lane).frontier(),
            .draft_pending = static_cast<std::uint32_t>(state_.members_[lane].draft_pending)};
}

bool Program::matches_continuation(const ContinuationHeader& header, std::size_t bytes,
                                   std::size_t ledger_tokens) const noexcept {
    const auto width = draft_ceiling_ ? static_cast<std::uint32_t>(draft_ceiling_ + 1) : 0U;
    return header.version == ContinuationHeader::kVersion &&
           header.binding == continuation_binding_ && bytes == continuation_.bytes &&
           header.frontier == ledger_tokens && header.frontier != 0 &&
           header.frontier <= static_cast<std::uint32_t>(state_.context_) &&
           header.draft_pending <= std::min(width, header.frontier);
}

void Program::validate_continuation(const ContinuationHeader& header, std::size_t bytes,
                                    std::size_t ledger_tokens) const {
    if (!matches_continuation(header, bytes, ledger_tokens)) {
        throw runtime::CacheRestoreFailure(
            "Qwen4 continuation fingerprint, frontier or shape differs");
    }
}

std::span<std::byte> Program::checkpoint_storage(int lane, int index) {
    if (index < 0 || index >= 2 || (!checkpoints_.size() && !host_checkpoints_))
        throw std::logic_error("Qwen4 continuation checkpoint storage is unavailable");
    const auto image = 2 * state_.lane_index(lane) + index;
    if (host_checkpoints_) return host_checkpoints_->settled(image);
    auto* base = static_cast<std::byte*>(checkpoints_.data());
    return {base + image * continuation_.bytes, continuation_.bytes};
}

void Program::save_checkpoint(int lane, int index) {
    if (!host_checkpoints_) {
        pack_continuation(lane, checkpoint_storage(lane, index), hipMemcpyDeviceToDevice,
                          state_.stream_);
        return;
    }
    if (index < 0 || index >= 2)
        throw std::logic_error("Qwen4 continuation checkpoint storage is unavailable");
    const auto image = 2 * state_.lane_index(lane) + index;
    // A failed pack leaves the slot free: its next pack follows on the same stream.
    pack_continuation(lane, host_checkpoints_->begin_save(), hipMemcpyDeviceToDevice,
                      state_.stream_);
    host_checkpoints_->finish_save(image);
}

void Program::read_checkpoint(int lane, int index, std::span<std::byte> dst, hipStream_t stream) {
    const auto image = checkpoint_storage(lane, index);
    if (dst.size() != image.size())
        throw std::logic_error("Qwen4 checkpoint read has an inconsistent image size");
    if (host_checkpoints_) {
        std::memcpy(dst.data(), image.data(), image.size());
        return;
    }
    HIP_CHECK(
        hipMemcpyAsync(dst.data(), image.data(), image.size(), hipMemcpyDeviceToHost, stream));
}

void Program::write_checkpoint(int lane, int index, std::span<const std::byte> src,
                               hipStream_t stream) {
    // A host image is settled: no drain lands on it later, and every restore from it has
    // been drained by restore_resident or fork_resident.
    const auto image = checkpoint_storage(lane, index);
    if (src.size() != image.size())
        throw std::logic_error("Qwen4 checkpoint write has an inconsistent image size");
    if (host_checkpoints_) {
        std::memcpy(image.data(), src.data(), image.size());
        return;
    }
    HIP_CHECK(
        hipMemcpyAsync(image.data(), src.data(), image.size(), hipMemcpyHostToDevice, stream));
}

void Program::pack_continuation(int lane, std::span<std::byte> dst, hipMemcpyKind kind,
                                hipStream_t stream) const {
    const auto header = continuation_header(lane);
    validate_continuation(header, dst.size(), header.frontier);
    auto* base    = dst.data();
    const auto& l = continuation_;
    state_.gdn_.pack_slot(lane, base, base + l.recurrence, kind, stream);
    const auto ple =
        state_.ple_history_.slice(2, forward_.spec_ ? feeder_.committed_conv_slot(lane) : lane, 1);
    const auto logits = state_.tail_logits_.slice(1, lane, 1);
    HIP_CHECK(hipMemcpyAsync(base + l.ple, ple.data, ple.bytes(), kind, stream));
    HIP_CHECK(hipMemcpyAsync(base + l.logits, logits.data, logits.bytes(), kind, stream));
    if (l.mtp) {
        const auto hidden = state_.mtp_hidden_.slice(2, lane, 1);
        HIP_CHECK(hipMemcpyAsync(base + l.mtp_hidden, hidden.data, hidden.bytes(), kind, stream));
    }
    const auto open = open_block(lane, header.frontier);
    if (open.bytes)
        HIP_CHECK(hipMemcpyAsync(base + l.open_block, open.data, open.bytes, kind, stream));
    if (draft_ceiling_ && forward_.spec_->drafter) {
        const auto& s = *forward_.spec_;
        s.drafter->ring_.pack_lane(lane, base + l.ring, kind, stream);
        if (header.draft_pending) {
            const auto taps = s.layout.saved_taps.bind(s.storage()).slice(2, lane, 1);
            HIP_CHECK(hipMemcpyAsync(base + l.taps, taps.data, kTapBytes * header.draft_pending,
                                     kind, stream));
        }
    }
}

void Program::unpack_continuation(int lane, const ContinuationHeader& header,
                                  std::span<const std::byte> src, hipMemcpyKind kind,
                                  hipStream_t stream) {
    const auto* base = src.data();
    const auto& l    = continuation_;
    state_.gdn_.unpack_slot(lane, base, base + l.recurrence, kind, stream);
    const auto reset_slot = lane * (state_.ple_history_.ne[2] / state_.lanes_);
    const auto ple        = state_.ple_history_.slice(2, reset_slot, 1);
    const auto logits     = state_.tail_logits_.slice(1, lane, 1);
    HIP_CHECK(hipMemcpyAsync(ple.data, base + l.ple, ple.bytes(), kind, stream));
    HIP_CHECK(hipMemcpyAsync(logits.data, base + l.logits, logits.bytes(), kind, stream));
    if (l.mtp) {
        const auto hidden = state_.mtp_hidden_.slice(2, lane, 1);
        HIP_CHECK(hipMemcpyAsync(hidden.data, base + l.mtp_hidden, hidden.bytes(), kind, stream));
    }
    const auto open = open_block(lane, header.frontier);
    if (open.bytes)
        HIP_CHECK(hipMemcpyAsync(open.data, base + l.open_block, open.bytes, kind, stream));
    if (draft_ceiling_ && forward_.spec_->drafter) {
        auto& s = *forward_.spec_;
        s.drafter->ring_.unpack_lane(base + l.ring, lane, kind, stream);
        if (header.draft_pending) {
            const auto taps = s.layout.saved_taps.bind(s.storage()).slice(2, lane, 1);
            HIP_CHECK(hipMemcpyAsync(taps.data, base + l.taps, kTapBytes * header.draft_pending,
                                     kind, stream));
        }
    }
}

const PagedKVPool& Program::kv_pool() const { return state_.qsa_->pool_; }

PagedKVPool& Program::kv_pool() { return state_.qsa_->pool_; }

PagedKVAllocation& Program::kv_allocation(int lane) { return state_.active(lane).allocation_; }

void Program::prepare_disk_restore(int lane, int reserve, std::uint32_t frontier) {
    open_image(lane, reserve, frontier, pages_for_tokens(frontier));
}

bool Program::disk_image_ready(std::span<const std::byte> image,
                               std::uint32_t frontier) const noexcept {
    if (image.size() < ContinuationHeader::kStorageBytes) return false;
    ContinuationHeader header;
    std::memcpy(&header, image.data(), sizeof(header));
    // On disk, binding comes from the enclosing store fingerprint, not a process-local tag.
    header.binding = continuation_binding_;
    return matches_continuation(header, image.size() - ContinuationHeader::kStorageBytes, frontier);
}

ContinuationHeader Program::disk_image_header(std::span<const std::byte> image,
                                              std::uint32_t frontier) const {
    if (!disk_image_ready(image, frontier))
        throw runtime::CacheRestoreFailure("Qwen4 disk continuation frontier or shape differs");
    ContinuationHeader header;
    std::memcpy(&header, image.data(), sizeof(header));
    header.binding = continuation_binding_;
    return header;
}

void Program::unpack_disk_image(int lane, const ContinuationHeader& header,
                                std::span<const std::byte> image, hipStream_t stream) {
    unpack_continuation(lane, header, image.subspan(ContinuationHeader::kStorageBytes),
                        hipMemcpyHostToDevice, stream);
}

std::size_t Program::page_image_bytes(std::uint32_t pages) const {
    return paged_kv_host_image_bytes(state_.qsa_->pool_, pages);
}

void Program::pack_pages(int lane, std::uint32_t pages, std::span<std::byte> dst,
                         hipStream_t stream) const {
    const auto& qsa = state_.active(lane);
    qsa.require_settled();
    if (dst.size() != page_image_bytes(pages))
        throw std::logic_error("Qwen4 page capture has an inconsistent image size");
    pack_paged_kv_allocation_to_host(qsa.allocation_, state_.qsa_->pool_, dst.data(), pages,
                                     stream);
}

void Program::publish_continuation(int lane, const ContinuationHeader& header,
                                   std::span<const TokenId> ledger,
                                   const runtime::AdaptiveDraftState& evidence) {
    validate_continuation(header, continuation_.bytes, ledger.size());
    feeder_.restore_history(lane, ledger);
    auto& member = state_.members_[lane];
    member.qsa->install_frontier(header.frontier);
    member.draft_pending  = header.draft_pending;
    member.tail_ready     = true;
    draft_evidence_[lane] = evidence;
}

void Program::restore_resident(int lane, int reserve_tokens, std::span<const TokenId> ledger,
                               const ContinuationHeader& header, std::span<const std::byte> image) {
    validate_continuation(header, image.empty() ? continuation_.bytes : image.size(),
                          ledger.size());
    auto& qsa = state_.active(lane);
    if (header.frontier > qsa.frontier() ||
        header.frontier > static_cast<std::uint32_t>(reserve_tokens))
        throw std::logic_error("Qwen4 checkpoint is outside its resident mapping");
    if (image.empty()) {
        if (header.frontier != qsa.frontier() || !continuation_ready(lane))
            throw std::logic_error("Qwen4 resident frontier lost its tail");
        draft_evidence_[lane] = {};
    } else {
        // `image` is one of this Program's checkpoints: a device image is ordered after its
        // save by the stream, a host image was complete when checkpoint_storage returned it.
        unpack_continuation(lane, header, image,
                            host_checkpoints_ ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice,
                            state_.stream_);
        drain_or_abort(state_.stream_);
        publish_continuation(lane, header, ledger);
    }
    resize(lane, reserve_tokens);
}

void Program::open_image(int lane, int reserve_tokens, std::uint32_t frontier,
                         std::uint32_t mapped_pages) {
    if (reserve_tokens < static_cast<int>(frontier))
        throw runtime::CacheRestoreFailure(
            "Qwen4 continuation exceeds its reservation",
            runtime::CacheRestoreFailureKind::DestinationUnavailable);
    state_.open(lane, reserve_tokens, false, mapped_pages);
    state_.active(lane).materialize_pages(mapped_pages);
}

void Program::fork_resident(int to, int from, int reserve_tokens, std::span<const TokenId> ledger,
                            const ContinuationHeader& header, std::span<const std::byte> image) {
    validate_continuation(header, image.empty() ? continuation_.bytes : image.size(),
                          ledger.size());
    const auto& source = state_.active(from);
    if (header.frontier > source.frontier() ||
        (image.empty() && header.frontier != source.frontier()))
        throw std::logic_error("Qwen4 fork exceeds its source frontier");
    open_image(to, reserve_tokens, header.frontier, pages_for_tokens(header.frontier));
    const auto stream = state_.stream_;
    copy_paged_kv_allocation(source.allocation_, state_.active(to).allocation_, state_.qsa_->pool_,
                             pages_for_tokens(header.frontier), stream);
    if (image.empty()) {
        state_.gdn_.copy_slot(from, to, stream);
        const auto src = state_.ple_history_.slice(
            2, forward_.spec_ ? feeder_.committed_conv_slot(from) : from, 1);
        const auto dst =
            state_.ple_history_.slice(2, to * (state_.ple_history_.ne[2] / state_.lanes_), 1);
        HIP_CHECK(hipMemcpyAsync(dst.data, src.data, src.bytes(), hipMemcpyDeviceToDevice, stream));
        const auto logits = state_.tail_logits_.slice(1, from, 1);
        HIP_CHECK(hipMemcpyAsync(state_.tail_logits_.slice(1, to, 1).data, logits.data,
                                 logits.bytes(), hipMemcpyDeviceToDevice, stream));
        if (continuation_.mtp) {
            const auto hidden = state_.mtp_hidden_.slice(2, from, 1);
            HIP_CHECK(hipMemcpyAsync(state_.mtp_hidden_.slice(2, to, 1).data, hidden.data,
                                     hidden.bytes(), hipMemcpyDeviceToDevice, stream));
        }
        const auto open = open_block(from, header.frontier);
        if (open.bytes)
            HIP_CHECK(hipMemcpyAsync(open_block(to, header.frontier).data, open.data, open.bytes,
                                     hipMemcpyDeviceToDevice, stream));
        if (draft_ceiling_ && forward_.spec_->drafter) {
            auto& s = *forward_.spec_;
            s.drafter->ring_.copy_lane_from(s.drafter->ring_, from, to, stream);
            if (header.draft_pending) {
                const auto taps = s.layout.saved_taps.bind(s.storage());
                HIP_CHECK(hipMemcpyAsync(taps.slice(2, to, 1).data, taps.slice(2, from, 1).data,
                                         kTapBytes * header.draft_pending, hipMemcpyDeviceToDevice,
                                         stream));
            }
        }
    } else {
        unpack_continuation(to, header, image,
                            host_checkpoints_ ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice,
                            stream);
    }
    drain_or_abort(stream);
    publish_continuation(to, header, ledger);
}

void Program::stage_ram_restore(int lane, int reserve_tokens, std::size_t ledger_tokens,
                                const ContinuationHeader& header, std::span<const std::byte> image,
                                std::span<const std::byte> pages, const DeviceContext& device,
                                std::uint32_t mapped_pages) {
    validate_continuation(header, image.size(), ledger_tokens);
    const auto committed = pages_for_tokens(header.frontier);
    const auto required  = mapped_pages ? mapped_pages : committed;
    const auto one_page  = page_image_bytes(1);
    if (required < committed || pages.size() % one_page || pages.size() / one_page < required ||
        (mapped_pages && pages.size() / one_page != mapped_pages) ||
        pages.size() / one_page > state_.qsa_->pool_.logical_page_capacity())
        throw runtime::CacheRestoreFailure("Qwen4 RAM continuation has an invalid page extent");
    open_image(lane, reserve_tokens, header.frontier, required);
    device.order_copy_after_compute();
    unpack_paged_kv_allocation_from_host(
        state_.active(lane).allocation_, state_.qsa_->pool_, pages.data(),
        static_cast<std::uint32_t>(pages.size() / one_page), required, device.copy_stream);
    unpack_continuation(lane, header, image, hipMemcpyHostToDevice, device.copy_stream);
}

} // namespace ninfer::targets::qwen4
