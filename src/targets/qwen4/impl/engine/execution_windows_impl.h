// Included inside the Qwen4 namespace after the exact RAM capture implementation.

bool EngineProgram::chunked_execution_enabled() const noexcept { return impl_->ram.has_value(); }

AdmissionResources EngineProgram::completion_resources(const RequestBasePlan& base,
                                                       std::uint32_t prompt_bound) const {
    const auto& summary = base.summary();
    if (prompt_bound < summary.prompt_tokens)
        throw std::invalid_argument("Qwen4 completion bound is shorter than its prompt");
    const auto end = std::min<std::uint64_t>(impl_->options.context_tokens,
                                             static_cast<std::uint64_t>(prompt_bound) +
                                                 std::max(summary.effective_output_tokens, 1U) - 1);
    return {1, pages_for_tokens(static_cast<std::uint32_t>(end)), 0};
}

ExecutionWindow EngineProgram::plan_window(std::uint32_t lane, std::uint32_t output) const {
    return impl_->execution_window(impl_->lanes.at(lane), output,
                                   impl_->program.mapped_pages(lane));
}

ExecutionWindow EngineProgram::plan_suspended_window(std::uint64_t owner,
                                                     std::uint32_t output) const {
    const auto& saved = impl_->suspended.at(owner);
    if (saved.phase != Impl::Suspended::Phase::Parked)
        throw std::logic_error("Qwen4 window planning requires a parked continuation");
    return impl_->execution_window(saved.entry, output, saved.mapped_pages);
}

namespace {
void validate_window(const ExecutionWindow& window, const ExecutionWindow& expected) {
    if (window.admission.active_lanes != 1 || window.admission.backend_kv_pages != 0 ||
        window.admission.main_kv_pages != expected.admission.main_kv_pages ||
        window.suspension_bytes != expected.suspension_bytes)
        throw std::logic_error("Qwen4 execution window does not match its continuation");
}
} // namespace

bool EngineProgram::shrink_window(std::uint32_t lane, const ExecutionWindow& window) {
    auto& entry = impl_->lanes.at(lane);
    // An ordinary resample already has its predecessor appended. Every other
    // ready output needs room to append the committed anchor before sampling.
    const auto next_end = entry.ledger.size() + (entry.next_input >= 0);
    if (entry.phase != Impl::Phase::Ready || !window.output_tokens ||
        window.output_tokens >= entry.window_output ||
        window_end(entry.begin.prompt_tokens, window.output_tokens) < next_end)
        return false;
    validate_window(window, plan_window(lane, window.output_tokens));
    impl_->check_ledger(lane);
    impl_->program.resize(lane, entry.reservation_end(window.output_tokens),
                          window.admission.main_kv_pages);
    entry.window_output = window.output_tokens;
    return true;
}

bool EngineProgram::grant_window(std::uint32_t lane, const ExecutionWindow& window) {
    auto& entry = impl_->lanes.at(lane);
    if (entry.phase != Impl::Phase::Ready || window.output_tokens < entry.window_output)
        throw std::logic_error(
            "Qwen4 window grant requires a settled lane and a nondecreasing grant");
    validate_window(window, plan_window(lane, window.output_tokens));
    if (!kv_fits_after_releasing(lane, window.admission, {})) return false;
    impl_->check_ledger(lane);
    try {
        impl_->program.resize(lane, entry.reservation_end(window.output_tokens),
                              window.admission.main_kv_pages);
    } catch (const CapacityExhausted&) {
        throw; // preflight already proved the pool entitlement fits
    } catch (const std::bad_alloc&) { return false; }
    entry.window_output = window.output_tokens;
    return true;
}

bool EngineProgram::reserve_suspension_credit(std::uint64_t owner, std::size_t bytes) {
    auto& self = *impl_;
    if (!self.ram) return false;
    if (!self.disk) return self.ram->reserve_live_credit(owner, bytes);
    std::vector<std::uint64_t> retired;
    const bool funded = self.ram->reserve_live_credit(owner, bytes, &retired);
    // Never enter the disk index under the RAM mutex. A failed credit may
    // still have retired images (for example, blocks with pending copy fences).
    for (const auto id : retired) self.disk->forget_ram_resident(id);
    return funded;
}

void EngineProgram::release_suspension_credit(std::uint64_t owner) {
    if (impl_->ram) impl_->ram->release_live_credit(owner);
}

bool EngineProgram::start_suspend(std::uint32_t lane, std::uint64_t owner) {
    auto& self        = *impl_;
    const auto& entry = self.lanes.at(lane);
    // A settled completion can still be waiting for a recovery window in the executor.
    if (!self.ram || !owner ||
        (entry.phase != Impl::Phase::Ready && entry.phase != Impl::Phase::Settled) ||
        !self.program.continuation_ready(lane))
        throw std::logic_error("Qwen4 live capture requires a settled continuation");
    auto it = self.suspended.end();
    try {
        const auto [saved, inserted] = self.suspended.try_emplace(owner);
        if (!inserted) throw std::logic_error("Qwen4 suspension owner already has a live image");
        it                      = saved;
        it->second.lane         = lane;
        it->second.mapped_pages = self.program.mapped_pages(lane);
        it->second.evidence     = self.program.draft_evidence(lane);
        it->second.image        = self.capture(lane, false, true, {}, owner);
        if (it->second.image) return true;
    } catch (const std::bad_alloc&) {
        // No source ownership has changed; exact capture fences any partial submit.
    } catch (...) {
        if (it != self.suspended.end()) self.suspended.erase(it);
        throw;
    }
    if (it != self.suspended.end()) self.suspended.erase(it);
    return false;
}

bool EngineProgram::suspension_ready(std::uint64_t owner) const {
    const auto& saved = impl_->suspended.at(owner);
    return saved.phase == Impl::Suspended::Phase::Saving &&
           impl_->ram->live_image_ready(saved.image);
}

void EngineProgram::finish_suspend(std::uint32_t lane, std::uint64_t owner) {
    auto& self  = *impl_;
    auto& saved = self.suspended.at(owner);
    if (saved.lane != lane || !suspension_ready(owner))
        throw std::logic_error("Qwen4 live capture has not settled");
    self.check_ledger(lane);
    self.program.close(lane);
    saved.entry = std::exchange(self.lanes[lane], {});
    saved.phase = Impl::Suspended::Phase::Parked;
}

bool EngineProgram::start_resume(std::uint32_t lane, std::uint64_t owner,
                                 const ExecutionWindow& window) {
    auto& self  = *impl_;
    auto& saved = self.suspended.at(owner);
    if (self.lanes.at(lane).phase != Impl::Phase::Free ||
        window.output_tokens < saved.entry.window_output)
        throw std::logic_error("Qwen4 live restore needs a free lane and its funded window");
    validate_window(window, plan_suspended_window(owner, window.output_tokens));
    if (!kv_fits_after_releasing(lane, window.admission, {})) return false;
    try {
        self.ram->restore_exact(
            saved.image, self.device.copy_stream, [&](const tier::ExactRamView& view) {
                const auto [header, payload] = self.read_image(view, 0);
                const std::array checkpoints{saved.entry.rewrite, saved.entry.rollback};
                std::array<std::span<const std::byte>, 2> images;
                for (std::size_t i = 0; i < checkpoints.size(); ++i) {
                    const auto frontier = checkpoints[i].frontier;
                    if (frontier != view.record.images[i + 1].frontier)
                        throw std::logic_error("Qwen4 live image lost a checkpoint");
                    if (frontier) images[i] = self.read_image(view, i + 1).second;
                }
                const auto count_bytes =
                    tracks_counts(saved.entry.execution.sampling) ? kCountBytes : 0;
                if (view.live_tail.size() != count_bytes ||
                    !std::ranges::equal(view.ledger, saved.entry.ledger))
                    throw std::logic_error(
                        "Qwen4 live image has a different ledger or sampler extent");
                self.program.stage_ram_restore(lane,
                                               saved.entry.reservation_end(window.output_tokens),
                                               saved.entry.ledger.size(), header, payload,
                                               view.pages, self.device, saved.mapped_pages);
                for (std::size_t i = 0; i < images.size(); ++i) {
                    if (images[i].empty()) continue;
                    HIP_CHECK(hipMemcpyAsync(
                        self.program.checkpoint_storage(lane, static_cast<int>(i)).data(),
                        images[i].data(), images[i].size(), hipMemcpyHostToDevice,
                        self.device.copy_stream));
                }
                if (count_bytes) {
                    HIP_CHECK(hipMemcpyAsync(self.counts(lane).data, view.live_tail.data(),
                                             count_bytes, hipMemcpyHostToDevice,
                                             self.device.copy_stream));
                }
                saved.loaded = header;
            });
    } catch (const CapacityExhausted&) {
        self.program.close(lane);
        throw; // preflight already proved the pool entitlement fits
    } catch (const std::bad_alloc&) {
        self.program.close(
            lane); // restore_exact drained any partial DMA; the RAM image remains parked
        return false;
    } catch (...) {
        self.program.close(lane);
        throw;
    }
    saved.resumed_output = window.output_tokens;
    saved.lane           = lane;
    saved.phase          = Impl::Suspended::Phase::Loading;
    return true;
}

bool EngineProgram::resume_ready(std::uint64_t owner) const {
    const auto& saved = impl_->suspended.at(owner);
    return saved.phase == Impl::Suspended::Phase::Loading &&
           impl_->ram->live_image_ready(saved.image);
}

void EngineProgram::finish_resume(std::uint32_t lane, std::uint64_t owner) {
    auto& self  = *impl_;
    auto& saved = self.suspended.at(owner);
    if (saved.lane != lane || !resume_ready(owner))
        throw std::logic_error("Qwen4 live restore has not settled");
    self.program.publish_continuation(lane, saved.loaded, saved.entry.ledger, saved.evidence);
    saved.entry.window_output = saved.resumed_output;
    self.lanes[lane]          = std::move(saved.entry);
    self.check_ledger(lane);
    self.ram->retire_live_image(saved.image);
    self.suspended.erase(owner);
}

void EngineProgram::discard_suspended(std::uint64_t owner) {
    auto& self    = *impl_;
    const auto it = self.suspended.find(owner);
    if (it == self.suspended.end()) return;
    const auto& saved = it->second;
    self.ram->wait_live_image(saved.image);
    if (saved.phase != Impl::Suspended::Phase::Parked) abort_lane(saved.lane);
    self.ram->retire_live_image(saved.image);
    self.suspended.erase(it);
}
