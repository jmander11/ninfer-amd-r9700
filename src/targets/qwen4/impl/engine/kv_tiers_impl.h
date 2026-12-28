// Included after the adapter's Impl and request planner are defined.
bool EngineProgram::Impl::direct_covers(std::uint32_t lane, bool full) const {
    const auto& entry = lanes[lane];
    return entry.direct_image.entry &&
           (!full || (entry.direct_full && entry.direct_image.frontier == entry.ledger.size())) &&
           disk->covers_exact_image(entry.direct_image);
}

EngineProgram::Impl::DirectResult EngineProgram::Impl::spill_direct(std::uint32_t lane, bool full,
                                                                    bool wait) try {
    auto& entry = lanes[lane];
    for (;;) {
        if (direct_lane) {
            const auto owner   = *direct_lane;
            const auto settled = disk->finish_device_spill(wait);
            if (!settled) return DirectResult::Pending;
            auto& src = lanes[owner];
            direct_lane.reset();
            using Status = tier::DeviceSpillResult::Status;
            if (settled->status == Status::Durable) {
                src.direct_image = settled->image;
                src.direct_full  = direct_full;
                src.disk_parent  = settled->image.entry;
            } else if (settled->status == Status::Yielded) {
                // Replan out of place even if the claim is released by the time
                // the worker runs again. The source still owns its mapped image.
                src.direct_branch = true;
            } else if (owner == lane)
                return DirectResult::Failed;
        }
        if (direct_covers(lane, full)) return DirectResult::Durable;
        const auto [current, record, cut] = capture_image(lane, false, full, 0);
        tier::ExactDiskSource source{.ledger = std::span(entry.ledger).first(current.frontier),
                                     .heads  = record.images,
                                     .pages  = &program.kv_allocation(lane),
                                     .stream = device.stream,
                                     .parent = entry.disk_parent,
                                     .branch = entry.direct_branch};
        std::array<ContinuationHeader, 3> headers{current, entry.rewrite, entry.rollback};
        std::array<std::array<std::byte, ContinuationHeader::kStorageBytes>, 3> raw{};
        for (std::size_t i = 0; i < source.heads.size(); ++i) {
            if (!source.heads[i].frontier) continue;
            headers[i].binding = 0;
            std::memcpy(raw[i].data(), &headers[i], sizeof(ContinuationHeader));
            source.headers[i] = raw[i];
            if (!i && !cut) {
                auto image =
                    std::span(static_cast<std::byte*>(direct_image.data()), direct_image.size());
                program.pack_continuation(lane, image, hipMemcpyDeviceToDevice, device.stream);
                source.state[i] = image;
            } else {
                source.state[i] = program.checkpoint_storage(lane, i == 2 ? 1 : 0);
            }
        }
        if (!disk->begin_device_spill(source)) return DirectResult::Pending;
        entry.direct_branch = false;
        direct_lane         = lane;
        direct_full         = !cut;
        if (!wait) return DirectResult::Pending;
    }
} catch (const std::bad_alloc&) {

    return DirectResult::Failed; // Optional retention cannot fail an inference request.
}

void EngineProgram::Impl::release_ram_claim(std::uint64_t id) {
    ram->release(id);
    if (disk) disk->request_exact_write_behind(id);
}

void EngineProgram::Impl::leave_idle(std::uint32_t lane) {
    idle.activity(lane);
    lanes[lane].direct_image  = {};
    lanes[lane].direct_branch = false;
    if (direct_lane == lane) {
        (void)disk->finish_device_spill(true, true);
        direct_lane.reset();
    }
    if (const auto id = std::exchange(lanes[lane].idle_ram, 0)) {
        ram->wait_entry_copies(id);
        release_ram_claim(id);
    }
}

RequestPlan EngineProgram::plan_disk_reuse(const qwen3::PreparedPrompt& prompt,
                                           const RequestBasePlan& base) const {
    const auto& data = qwen3::PreparedPromptAccess::view(prompt);
    auto plan        = prompt_plan(data, base);
    if (impl_->disk && base.hashes && !base.execution.force_cold_prefill) {
        if (const auto hit = impl_->disk->plan_exact(data.token_ids, *base.hashes)) {
            auto& s                     = plan.resources;
            s.reusable_prompt_tokens    = hit->reuse_base;
            s.disk_reuse_path           = hit->reuse;
            s.reuse_source              = PrefixReuseSource::HostDisk;
            s.disk_entry_id             = hit->entry_id;
            s.disk_hash_f_lo            = hit->hash_f.lo;
            s.disk_hash_f_hi            = hit->hash_f.hi;
            s.disk_execution_frontier   = hit->execution_frontier;
            s.disk_committed_generation = hit->committed_generation;
            impl_->fund_admission(plan, hit->rewrite_frontier);
        }
    }
    return plan;
}

void EngineProgram::restore_disk_entry(std::uint32_t lane, std::uint64_t id,
                                       const RequestPlan& plan) try {
    auto& self  = *impl_;
    auto& entry = self.lanes.at(lane);
    if (entry.phase != Impl::Phase::Free || self.restore_ticket)
        throw std::logic_error("Qwen4 disk restore requires a free lane and restore slot");
    const auto& s = plan.summary();
    const auto n  = s.reusable_prompt_tokens;
    if (!self.disk->exact_head_ready(id, s.disk_committed_generation, s.disk_reuse_path, n)) {
        throw CacheRestoreFailure("Qwen4 disk head is no longer ready",
                                  CacheRestoreFailureKind::StalePlan);
    }
    auto host = self.disk->load_host(id, s.disk_committed_generation);
    if (!host || host->ledger.size() < n || !n)
        throw CacheRestoreFailure("Qwen4 disk source unavailable");
    entry.ledger.assign(host->ledger.begin(), host->ledger.begin() + n);
    entry.hashes.assign(plan.hashes->begin(), plan.hashes->begin() + n + 1);
    entry.disk_parent = id;
    const bool keep =
        plan.rewrite && host->rewrite_valid && host->rewrite_frontier <= n &&
        host->rewrite_frontier == plan.rewrite->frontier &&
        self.disk->exact_head_ready(id, s.disk_committed_generation,
                                    rewrite_path(plan.rewrite->kind), host->rewrite_frontier);
    self.program.prepare_disk_restore(lane, reserve_tokens(s), n);
    entry.phase = Impl::Phase::Staged;
    self.device.order_copy_after_compute();
    const auto rewrite = keep ? plan.rewrite : std::nullopt;
    tier::DiskRestoreTarget target;
    target.text_dst_pages          = pages_for_tokens(n);
    target.text                    = &self.program.kv_allocation(lane);
    target.text_pool               = &self.program.kv_pool();
    target.reuse                   = s.disk_reuse_path;
    target.reuse_base              = n;
    target.keep_rewrite_checkpoint = keep;
    target.committed_generation    = s.disk_committed_generation;
    target.stream                  = self.device.copy_stream;
    target.exact_unpack = [&self, lane, n, rewrite](auto current, auto saved, hipStream_t stream) {
        auto& dst        = self.lanes[lane];
        const auto bytes = std::as_bytes(current);
        const auto head  = self.program.disk_image_header(bytes, n);
        if (rewrite)
            dst.rewrite = self.program.disk_image_header(std::as_bytes(saved), rewrite->frontier);
        self.program.unpack_disk_image(lane, head, bytes, stream);
        if (rewrite) {
            const auto payload = saved.subspan(ContinuationHeader::kStorageBytes);
            HIP_CHECK(hipMemcpyAsync(self.program.checkpoint_storage(lane, 0).data(),
                                     payload.data(), payload.size(), hipMemcpyHostToDevice,
                                     stream));
            dst.rewrite_spec = rewrite;
        }
        dst.staged = head;
    };
    self.restore_ticket = self.disk->restore_device(id, target);
    if (!self.restore_ticket)
        throw CacheRestoreFailure("Qwen4 disk restore did not acquire a ticket");
} catch (const std::bad_alloc&) {

    throw CacheRestoreFailure("Qwen4 could not acquire disk restore metadata",
                              CacheRestoreFailureKind::DestinationUnavailable);
}

std::uint64_t EngineProgram::kv_disk_index_version() const {
    return impl_->disk ? impl_->disk->index_version() : 0;
}

std::optional<tier::KvDiskSnapshot> EngineProgram::try_kv_disk_snapshot() const {
    return impl_->disk ? impl_->disk->try_snapshot() : std::optional{tier::KvDiskSnapshot{}};
}

tier::KvDiskCopySeconds EngineProgram::harvest_kv_disk_copy_seconds() {
    return impl_->disk ? impl_->disk->harvest_copy_seconds() : tier::KvDiskCopySeconds{};
}

bool EngineProgram::claim_disk_entry(std::uint64_t id, std::uint32_t frontier, std::uint64_t lo,
                                     std::uint64_t hi, std::uint32_t reuse, PrefixReusePath path,
                                     std::uint64_t generation) {
    return impl_->disk && impl_->disk->claim(id, {lo, hi}, frontier, reuse, path, generation);
}

void EngineProgram::release_disk_entry(std::uint64_t id) { impl_->disk->release(id); }

void EngineProgram::consume_disk_entry(std::uint64_t id) { impl_->disk->consume(id); }

void EngineProgram::invalidate_disk_entry(std::uint64_t id) { impl_->disk->invalidate_entry(id); }

void EngineProgram::prefetch_disk_plan(std::uint64_t id, const RequestPlan& plan) {
    impl_->disk->prefetch_window(
        id, std::min(2U, pages_for_tokens(plan.summary().reusable_prompt_tokens)), 0);
}

bool EngineProgram::disk_restore_ready(std::uint64_t id) const {
    return impl_->disk->restore_setup_ready(id);
}

void EngineProgram::pump_disk_restore() try {
    if (impl_->disk && impl_->restore_ticket) impl_->disk->pump_restore(impl_->device.copy_stream);
} catch (const std::bad_alloc&) {

    cancel_disk_restore();
    impl_->device.synchronize_all();
    throw CacheRestoreFailure("Qwen4 disk copy metadata allocation failed",
                              CacheRestoreFailureKind::DestinationUnavailable);
}

bool EngineProgram::kv_disk_restore_failed() const {
    return impl_->disk && impl_->disk->restore_failed();
}

std::uint64_t EngineProgram::pending_disk_restore_ticket() const { return impl_->restore_ticket; }

void EngineProgram::wait_kv_disk_copies() try {
    if (impl_->restore_ticket) impl_->disk->wait_copies(impl_->restore_ticket);
} catch (const std::bad_alloc&) {

    cancel_disk_restore();
    impl_->device.synchronize_all();
    throw CacheRestoreFailure("Qwen4 disk copy metadata allocation failed",
                              CacheRestoreFailureKind::DestinationUnavailable);
}

void EngineProgram::cancel_disk_restore() {
    if (!impl_->disk) return;
    impl_->disk->cancel_restore();
    if (impl_->restore_ticket)
        impl_->disk->release_restore_ticket(std::exchange(impl_->restore_ticket, 0));
}

void EngineProgram::begin_copy_hold_cancel() {
    if (impl_->disk) impl_->disk->begin_cancel_restore();
}

bool EngineProgram::copy_hold_cancel_settled() const {
    return kv_ram_copies_ready() && (!impl_->disk || impl_->disk->restore_cancel_settled());
}

void EngineProgram::set_cache_idle(bool idle) {
    if (impl_->disk) impl_->disk->set_cache_idle(idle);
}

bool EngineProgram::kv_copies_ready() const {
    return kv_ram_copies_ready() && (!impl_->disk || impl_->disk->copies_ready());
}

bool EngineProgram::kv_ram_reclaim_pending() const {
    return impl_->disk &&
           (impl_->disk->ram_reclaim_pending() || impl_->disk->device_spill_pending());
}

bool EngineProgram::direct_spill_holds_lane(std::uint32_t lane) const {
    return impl_->direct_lane == lane && impl_->disk->device_spill_pending();
}

std::optional<Clock::time_point> EngineProgram::idle_lane_deadline() const {
    return impl_->idle.deadline();
}

std::optional<std::uint32_t> EngineProgram::expire_idle_lane() {
    auto& s = *impl_;
    if (!s.idle.deadline()) return std::nullopt;
    const auto extent_tokens = idle_extent_pages(s.options.codec) * kPagedKVPageSize;
    const auto required      = static_cast<std::uint32_t>(
        (std::uint64_t{s.options.idle_headroom_tokens} + extent_tokens - 1) / extent_tokens);
    const auto free = free_whole_extents(s.program.kv_pool(), s.options.codec, required);
    const auto now  = Clock::now();
    const auto due  = s.idle.due(now, free < required);
    if (!due) return std::nullopt;
    const auto lane = *due;
    auto& entry     = s.lanes[lane];
    if (!retained_lane_cache_writable(lane)) {
        evict_retained_lane(lane);
        return lane;
    }
    if (s.direct_lane == lane || (!entry.idle_ram && s.disk && [&] {
            return s.capture_image(lane, false, true, 0).bytes() > s.options.reserve_kv_ram_bytes;
        }())) {
        const auto result = s.spill_direct(lane, true, false);
        if (result == Impl::DirectResult::Pending && s.direct_lane == lane) {
            s.idle.await_capture(lane, now);
            return std::nullopt;
        }
        if (result == Impl::DirectResult::Durable && !s.idle.can_expire(lane, now)) {
            s.idle.settled_capture(lane);
            return std::nullopt;
        }
        if (result == Impl::DirectResult::Durable) {
            const auto image = entry.direct_image;
            // Hold the validated generation through GPU release, not just through the
            // earlier ticket poll. The disk worker may be reclaiming capacity concurrently.
            if (s.disk->claim(image.entry, {entry.hashes[image.frontier], 0}, image.frontier,
                              image.frontier, PrefixReusePath::AppendAtFrontier,
                              image.generation)) {
                evict_retained_lane(lane);
                s.disk->release(image.entry);
                return lane;
            }
        }
        s.idle.retry(lane, now);
        return std::nullopt;
    }
    if (!entry.idle_ram) {
        entry.idle_ram = s.capture(lane, false, true, {}, 0, false, nullptr, true);
        if (!entry.idle_ram) {
            s.idle.retry(lane, now);
            return std::nullopt;
        }
    }
    if (!s.ram->copies_ready(entry.idle_ram))
        s.idle.await_capture(lane, now);
    else if (!s.idle.can_expire(lane, now)) {
        s.release_ram_claim(std::exchange(entry.idle_ram, 0));
        s.idle.settled_capture(lane);
    } else {
        evict_retained_lane(lane);
        return lane;
    }
    return std::nullopt;
}
