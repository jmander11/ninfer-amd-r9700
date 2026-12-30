// Included with the packed disk worker implementation. Only the exact
// continuation profile can open this transport.
bool KVDiskCache::begin_device_spill(const ExactDiskSource& source) {
    if (!direct_bounce_ || !source.pages || !source.stream)
        throw std::logic_error("direct spill requires an exact disk source");
    std::lock_guard lock(mutex_);
    if (direct_spill_) return false;
    DirectSpill direct;
    set_exact_spill(direct.session, source.ledger, source.heads);
    if (source.pages->mapped_page_count() < direct.session.image.text_pages)
        throw std::logic_error("direct spill source pages are not mapped");
    direct.session.direct_pages = source.pages;
    direct.session.ticket = source.parent;
    direct.session.emergency = true; // queue priority only; a restore claim still wins
    direct.session.direct_branch = source.branch;
    direct.state = source.state;
    direct.host_state = source.host_state;
    for (std::size_t i = 0; i < source.heads.size(); ++i) {
        if (!source.heads[i].frontier) continue;
        if (source.headers[i].size() + source.state[i].size() != config_.fingerprint.qwen4->image_bytes)
            throw std::logic_error("direct spill source image has wrong extent");
        direct.headers[i].assign(source.headers[i].begin(), source.headers[i].end());
    }
    const auto ready = hipEventRecord(direct_ready_, source.stream);
    if (ready == hipErrorOutOfMemory) {
        (void)hipGetLastError();
        throw std::bad_alloc(); // No spill holds this source yet.
    }
    check_hip(ready, "record direct KV spill source fence");
    direct_spill_.emplace(std::move(direct));
    cv_.notify_all();
    return true;
}

bool KVDiskCache::device_spill_pending() const {
    std::lock_guard lock(mutex_);
    return direct_spill_ && direct_spill_->phase != DirectSpill::Phase::Settled;
}

std::optional<DeviceSpillResult> KVDiskCache::finish_device_spill(bool wait, bool cancel) {
    using Phase = DirectSpill::Phase;
    std::unique_lock lock(mutex_);
    if (!direct_spill_) return DeviceSpillResult{};
    auto& pending = *direct_spill_;
    if (cancel) {
        if (pending.phase == Phase::Requested) pending.phase = Phase::Settled;
        if (pending.phase == Phase::Preparing) {
            worker_prepare_cancelled_.store(true, std::memory_order_release);
            idle_cv_.wait(lock, [&] { return pending.phase != Phase::Preparing; });
        }
        if (pending.phase == Phase::Installed) {
            spill_->cancelled = true;
            idle_cv_.wait(lock, [&] { return pending.phase == Phase::Settled || !payload_io_inflight_; });
            if (pending.phase == Phase::Installed) discard_spill(lock);
        }
    }
    if (wait) idle_cv_.wait(lock, [&] { return pending.phase == Phase::Settled; });
    if (pending.phase != Phase::Settled) return std::nullopt;
    const auto result = pending.result;
    direct_spill_.reset();
    return result;
}

void KVDiskCache::reset_spill() noexcept {
    if (spill_ && spill_->direct_pages) {
        auto& pending = *direct_spill_;
        if (spill_->direct_yielded) pending.result.status = DeviceSpillResult::Status::Yielded;
        pending.phase = DirectSpill::Phase::Settled;
    }
    spill_.reset();
    idle_cv_.notify_all();
}

bool KVDiskCache::device_spill_startable() const noexcept {
    return !stopping_ && direct_spill_ && direct_spill_->phase == DirectSpill::Phase::Requested &&
        !spill_ && !payload_io_inflight_ && !idle_pinning_ && !emergency_preparing_ &&
        !emergency_waiting_ && !map_checkpoint_publishing_;
}

void KVDiskCache::start_device_spill(std::unique_lock<std::mutex>& lock) {
    using Phase = DirectSpill::Phase;
    auto& pending = *direct_spill_;
    auto& session = pending.session;
    session.started = std::chrono::steady_clock::now();
    pending.phase        = Phase::Preparing;
    idle_pinning_        = true;
    idle_pinning_ram_    = 0;
    idle_pinning_urgent_ = true;
    worker_prepare_cancelled_.store(false, std::memory_order_release);
    lock.unlock();
    bool installed = false;
    DirectGpuCopy transfer(direct_gpu_copy_epoch_);
    try {
        check_hip(hipStreamWaitEvent(direct_stream_, direct_ready_, 0),
                  "wait for direct KV spill source");
        const auto bytes = config_.fingerprint.qwen4->image_bytes;
        for (std::size_t i = 0; i < pending.headers.size(); ++i) {
            if (pending.headers[i].empty()) continue;
            auto* dst = static_cast<std::byte*>(direct_states_->data()) + i * bytes;
            std::ranges::copy(pending.headers[i], dst);
            if (!pending.host_state[i])
                check_hip(hipMemcpyAsync(dst + pending.headers[i].size(), pending.state[i].data(),
                                         pending.state[i].size(), hipMemcpyDeviceToHost,
                                         direct_stream_),
                          "copy direct KV spill state");
            session.exact_images[i] = {dst, bytes};
        }
        check_hip(hipStreamSynchronize(direct_stream_), "complete direct KV state spill");
        // Host images were complete at begin_device_spill and are immutable like the rest.
        for (std::size_t i = 0; i < pending.headers.size(); ++i) {
            if (pending.headers[i].empty() || !pending.host_state[i]) continue;
            std::memcpy(static_cast<std::byte*>(direct_states_->data()) + i * bytes +
                            pending.headers[i].size(),
                        pending.state[i].data(), pending.state[i].size());
        }
        transfer.finish();
        lock.lock();
        if (!worker_prepare_cancelled_.load(std::memory_order_acquire)) {
            recover_index_epoch(&lock);
            if (!map_writes_failed_.load(std::memory_order_relaxed))
                installed = install_spill(std::move(session), lock);
        }
    } catch (...) {
        if (!lock.owns_lock()) {
            HIP_CHECK(hipStreamSynchronize(direct_stream_));
            transfer.finish();
            lock.lock();
        }
        note_drop(KvDiskDropReason::SpillFailed);
    }
    idle_pinning_ = idle_pinning_urgent_ = false;
    idle_pinning_ticket_ = 0;
    worker_prepare_cancelled_.store(false, std::memory_order_release);
    pending.phase = installed ? Phase::Installed : Phase::Settled;
    idle_cv_.notify_all();
    cv_.notify_all();
}
