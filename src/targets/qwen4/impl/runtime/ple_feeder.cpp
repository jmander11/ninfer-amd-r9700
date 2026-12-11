#include "targets/qwen4/impl/runtime/ple_feeder.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>

namespace ninfer::targets::qwen4 {
namespace {

std::size_t staging_bytes(std::int32_t max_tokens) {
    if (max_tokens < 1 || max_tokens > kMaxPrefillChunk) {
        throw std::invalid_argument("PleRowFeeder: max_tokens must be in [1,16384]");
    }
    return static_cast<std::size_t>(max_tokens) * kNgramTokenBytes;
}

std::size_t lane_count(std::int32_t lanes) {
    if (lanes < 1 || lanes > kMaxLanes) {
        throw std::invalid_argument("PleRowFeeder: lanes must be in [1,12]");
    }
    return static_cast<std::size_t>(lanes);
}

std::int32_t slots_per_lane(std::int32_t width) {
    if (width < 1 || width > 8) {
        throw std::invalid_argument("PleRowFeeder: proposal width must be in [1,8]");
    }
    return width + 1;
}

bool invalid_token(std::int32_t token) { return token < 0 || token >= kTokenDomain; }

} // namespace

PleRowFeeder::PleRowFeeder(NgramTable& table, std::int32_t max_tokens, std::int32_t lanes,
                           std::int32_t max_proposal_width)
    : table_(table), max_tokens_(max_tokens), conv_slots_per_lane_(slots_per_lane(max_proposal_width)),
      lanes_(lane_count(lanes)), anchors_(lanes_.size()),
      anchor_worker_([this](const std::stop_token& stop) { anchor_worker(stop); }) {
    staging_.bytes.resize(staging_bytes(max_tokens));
    staging_.tokens.reserve(static_cast<std::size_t>(max_tokens));
}

PleRowFeeder::~PleRowFeeder() {
    cancel();
    anchor_worker_.request_stop();
}

void PleRowFeeder::wait_pending() noexcept {
    if (pending_.valid()) { pending_.wait(); }
}

std::size_t PleRowFeeder::lane_index(std::int32_t lane) const {
    if (lane < 0 || static_cast<std::size_t>(lane) >= lanes_.size()) {
        throw std::out_of_range("PleRowFeeder: lane " + std::to_string(lane) + " is out of range");
    }
    return static_cast<std::size_t>(lane);
}

const PleRowFeeder::Lane& PleRowFeeder::active_lane(std::int32_t lane) const {
    const auto& current = lanes_[lane_index(lane)];
    if (!current.healthy) { throw std::logic_error("PleRowFeeder: lane requires reset or restore"); }
    return current;
}

std::int32_t PleRowFeeder::committed_conv_slot(std::int32_t lane) const {
    if (lane == pending_lane_ && forwarded_parts_ != 0) {
        throw std::logic_error("PleRowFeeder: the lane's in-place forward is unresolved");
    }
    const auto& current = active_lane(lane);
    return lane * conv_slots_per_lane_ + current.conv_cursor;
}

bool PleRowFeeder::proposal_uses(std::int32_t lane) const {
    return std::ranges::any_of(std::span(proposals_).first(proposal_count_),
                               [lane](const auto& row) { return row.lane == lane; });
}

void PleRowFeeder::reset(std::int32_t lane) {
    const auto index = lane_index(lane);
    if (pending_lane_ == lane) { cancel(); }
    finish_anchors();
    anchors_[index].ready = false;
    lanes_[index] = Lane{};
    for (auto& row : std::span(proposals_).first(proposal_count_)) {
        if (row.lane == lane) { row.lane = -1; }
    }
}

void PleRowFeeder::restore_history(std::int32_t lane, std::span<const std::int32_t> prefix) {
    reset(lane);
    auto& restored = lanes_[lane_index(lane)].hash;
    if (!prefix.empty()) { restored.tokens[1] = prefix.back(); }
    if (prefix.size() >= 2) { restored.tokens[0] = prefix[prefix.size() - 2]; }
}

void PleRowFeeder::cancel() noexcept {
    if (pending_lane_ < 0) { return; }
    prefill_stop_.request_stop();
    wait_pending();
    if (forwarded_parts_ != 0) { lanes_[static_cast<std::size_t>(pending_lane_)].healthy = false; }
    pending_ = {};
    pending_lane_ = -1;
}

bool PleRowFeeder::pending_matches(std::int32_t lane,
                                   std::span<const std::int32_t> tokens) const noexcept {
    return pending_lane_ == lane && pending_lane_ >= 0 && next_part_ == 0 &&
           std::ranges::equal(staging_.tokens, tokens);
}

void PleRowFeeder::begin(std::int32_t lane, std::span<const std::int32_t> tokens,
                         std::int32_t part_tokens) {
    if (pending_lane_ >= 0 || proposal_uses(lane)) {
        throw std::logic_error("PleRowFeeder: unresolved prefill or proposal");
    }
    const auto initial = active_lane(lane).hash;
    if (tokens.empty() || tokens.size() > static_cast<std::size_t>(max_tokens_) || part_tokens < 1 ||
        std::ranges::any_of(tokens, [](std::int32_t id) { return id < 0 || id >= kVocabRows; })) {
        throw std::invalid_argument("PleRowFeeder: bad prefill tokens or part size");
    }
    finish_anchors();
    auto& staging = staging_;
    staging.tokens.assign(tokens.begin(), tokens.end());
    staging.part_tokens = part_tokens;
    const auto width = static_cast<std::size_t>(part_tokens);
    staging.parts.clear();
    staging.parts.resize(1 + (tokens.size() - 1) / width);
    staging.ready.clear();
    for (auto& part : staging.parts) { staging.ready.push_back(part.get_future().share()); }
    next_part_ = 0;
    forwarded_parts_ = 0;
    prefill_stop_ = std::stop_source{};
    pending_ = std::async(std::launch::async,
                          [this, history = initial, width, stop = prefill_stop_.get_token()]() mutable {
        auto& frame = staging_;
        std::size_t part = 0;
        try {
            for (; part < frame.parts.size() && !stop.stop_requested(); ++part) {
                const auto first = part * width;
                const auto count = std::min(width, frame.tokens.size() - first);
                if (!table_.gather(std::span(frame.tokens).subspan(first, count), history,
                                   std::span(frame.bytes).subspan(first * kNgramTokenBytes,
                                                                 count * kNgramTokenBytes),
                                   RowReplay::Immediate, stop)) { return; }
                frame.parts[part].set_value();
            }
        } catch (...) {
            for (; part < frame.parts.size(); ++part) {
                frame.parts[part].set_exception(std::current_exception());
            }
        }
    });
    pending_lane_ = lane;
}

std::span<const std::uint8_t> PleRowFeeder::part_rows(std::int32_t part) {
    if (pending_lane_ < 0 || part != next_part_ ||
        static_cast<std::size_t>(part) >= staging_.ready.size()) {
        throw std::logic_error("PleRowFeeder: no pending part at the requested index");
    }
    const auto index = static_cast<std::size_t>(part);
    try {
        staging_.ready[index].get();
    } catch (...) {
        cancel();
        throw;
    }
    const auto width = static_cast<std::size_t>(staging_.part_tokens);
    const auto first = index * width;
    const auto count = std::min(width, staging_.tokens.size() - first);
    return std::span(staging_.bytes).subspan(first * kNgramTokenBytes, count * kNgramTokenBytes);
}

void PleRowFeeder::consume_part(std::int32_t part) {
    static_cast<void>(part_rows(part));
    ++next_part_;
}

std::int32_t PleRowFeeder::begin_part_forward(std::int32_t part) {
    if (pending_lane_ < 0 || part != forwarded_parts_ || part >= next_part_) {
        throw std::logic_error("PleRowFeeder: part must be consumed before its in-place forward");
    }
    const auto& lane = active_lane(pending_lane_);
    ++forwarded_parts_;
    return pending_lane_ * conv_slots_per_lane_ + lane.conv_cursor;
}

void PleRowFeeder::commit_prefill() {
    if (pending_lane_ < 0 || static_cast<std::size_t>(forwarded_parts_) != staging_.parts.size()) {
        throw std::logic_error("PleRowFeeder: prefill has not forwarded all parts");
    }
    pending_.get();
    auto& hash = lanes_[static_cast<std::size_t>(pending_lane_)].hash.tokens;
    const auto& tokens = staging_.tokens;
    hash = {tokens.size() > 1 ? tokens[tokens.size() - 2] : hash[1], tokens.back()};
    pending_lane_ = -1;
}

PleRowFeeder::ProposalBatch PleRowFeeder::gather_proposals(
    std::span<const std::int32_t> lanes, std::span<const std::int32_t> tokens, std::int32_t width,
    std::span<std::uint8_t> out, std::span<const std::int32_t> valid_columns) {
    if (proposal_count_ != 0) { throw std::logic_error("PleRowFeeder: unresolved proposal batch"); }
    if (width < 1 || width >= conv_slots_per_lane_ || lanes.empty() || lanes.size() > kMaxLanes ||
        tokens.size() != lanes.size() * static_cast<std::size_t>(width) ||
        (!valid_columns.empty() && valid_columns.size() != lanes.size()) ||
        out.size() != tokens.size() * kNgramTokenBytes) {
        throw std::invalid_argument("PleRowFeeder: invalid packed proposal dimensions");
    }
    ProposalBatch batch;
    std::array<NgramHistory, kMaxLanes> copies{};
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto lane = lanes[row];
        const auto earlier = lanes.first(row);
        const auto count = valid_columns.empty() ? width : valid_columns[row];
        if (std::ranges::find(earlier, lane) != earlier.end() || count < 0 || count > width) {
            throw std::invalid_argument("PleRowFeeder: duplicate lane or invalid proposal prefix");
        }
        if (lane == pending_lane_) {
            throw std::logic_error("PleRowFeeder: the proposal lane has a pending prefill");
        }
        const auto ids = tokens.subspan(row * static_cast<std::size_t>(width),
                                        static_cast<std::size_t>(count));
        if (std::ranges::any_of(ids, invalid_token)) {
            throw std::invalid_argument("PleRowFeeder: invalid proposal token");
        }
        copies[row] = active_lane(lane).hash;
        batch.initial_[row] = committed_conv_slot(lane);
        batch.valid_[row] = count;
        proposals_[row].lane = lane;
        proposals_[row].valid = count;
        std::ranges::copy(ids, proposals_[row].tokens.begin());
    }
    wait_pending();
    finish_anchors();
    std::array<std::int32_t, 8 * kMaxLanes> missing_tokens{};
    std::array<NgramHistory*, 8 * kMaxLanes> histories{};
    std::array<std::size_t, 8 * kMaxLanes> destinations{};
    std::size_t missing = 0;
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto first = row * static_cast<std::size_t>(width);
        const auto valid = batch.valid_[row];
        auto pad = out.subspan((first + static_cast<std::size_t>(valid)) * kNgramTokenBytes,
                               static_cast<std::size_t>(width - valid) * kNgramTokenBytes);
        std::ranges::fill(pad, std::uint8_t{0});
        if (valid == 0) { continue; }
        const auto& anchor = anchors_[lane_index(lanes[row])];
        const bool cached = anchor.ready && anchor.token == tokens[first] &&
                            anchor.history.tokens == copies[row].tokens;
        if (cached) {
            std::ranges::copy(anchor.bytes, out.data() + first * kNgramTokenBytes);
            copies[row].tokens = {copies[row].tokens[1], tokens[first]};
        }
        for (std::int32_t column = cached ? 1 : 0; column < valid; ++column) {
            const auto index = first + static_cast<std::size_t>(column);
            missing_tokens[missing] = tokens[index];
            histories[missing] = &copies[row];
            destinations[missing] = index;
            ++missing;
        }
    }
    if (missing != 0) {
        proposal_rows_.resize(missing * kNgramTokenBytes);
        table_.gather(std::span(missing_tokens).first(missing),
                      std::span<NgramHistory* const>(histories).first(missing), proposal_rows_,
                      RowReplay::Deferred);
        for (std::size_t i = 0; i < missing; ++i) {
            std::copy_n(proposal_rows_.data() + i * kNgramTokenBytes, kNgramTokenBytes,
                        out.data() + destinations[i] * kNgramTokenBytes);
        }
    }
    batch.owner_ = this;
    batch.id_ = ++proposal_id_;
    batch.rows_ = proposal_count_ = lanes.size();
    return batch;
}

void PleRowFeeder::resolve_proposals(ProposalBatch batch,
                                     std::span<const ProposalResolution> resolutions) {
    resolve(batch, resolutions, false);
}

void PleRowFeeder::resolve_decode(ProposalBatch batch,
                                  std::span<const ProposalResolution> resolutions) {
    resolve(batch, resolutions, true);
}

void PleRowFeeder::resolve(ProposalBatch batch, std::span<const ProposalResolution> resolutions,
                           bool in_place) {
    if (batch.owner_ != this || batch.id_ != proposal_id_ || proposal_count_ == 0) {
        throw std::logic_error("PleRowFeeder: stale or foreign proposal batch");
    }
    if (resolutions.size() != proposal_count_) {
        throw std::invalid_argument("PleRowFeeder: one resolution per gathered row required");
    }
    for (std::size_t row = 0; row < proposal_count_; ++row) {
        const auto [accepted, retire] = resolutions[row];
        const auto& staged = proposals_[row];
        const auto limit = retire || staged.lane < 0 ? 0 : staged.valid;
        if (accepted < 0 || accepted > limit || (in_place && staged.valid > 1)) {
            throw std::invalid_argument("PleRowFeeder: acceptance exceeds the gathered live prefix");
        }
    }
    for (std::size_t row = 0; row < proposal_count_; ++row) {
        const auto& staged = proposals_[row];
        if (staged.lane < 0) { continue; }
        auto& lane = lanes_[static_cast<std::size_t>(staged.lane)];
        const auto [accepted, retire] = resolutions[row];
        if (retire) { lane.healthy = false; }
        if (accepted == 0) { continue; }
        const auto last = static_cast<std::size_t>(accepted - 1);
        lane.hash.tokens = {last == 0 ? lane.hash.tokens[1] : staged.tokens[last - 1], staged.tokens[last]};
        if (!in_place) lane.conv_cursor = (lane.conv_cursor + accepted) % conv_slots_per_lane_;
    }
    proposal_count_ = 0;
}

void PleRowFeeder::settle() {
    wait_pending();
    finish_anchors();
    table_.settle();
}

void PleRowFeeder::finish_anchors() {
    std::unique_lock lock(anchor_mutex_);
    if (anchor_phase_ == AnchorPhase::Idle) { return; }
    anchor_changed_.wait(lock, [this] { return anchor_phase_ == AnchorPhase::Ready; });
    for (const auto& anchor : std::span(anchor_batch_).first(anchor_count_)) {
        anchors_[lane_index(anchor.lane)] = anchor;
    }
    anchor_phase_ = AnchorPhase::Idle;
}

void PleRowFeeder::prefetch_anchors(std::span<const std::int32_t> lanes,
                                    std::span<const std::int32_t> tokens) {
    if (lanes.empty() || lanes.size() > kMaxLanes || tokens.size() != lanes.size()) {
        throw std::invalid_argument("PleRowFeeder: an anchor fetch needs one token per lane");
    }
    for (std::size_t row = 0; row < lanes.size(); ++row) {
        const auto earlier = lanes.first(row);
        if (lanes[row] == pending_lane_ || invalid_token(tokens[row]) ||
            std::ranges::find(earlier, lanes[row]) != earlier.end()) {
            throw std::invalid_argument("PleRowFeeder: invalid anchor fetch membership or token");
        }
        static_cast<void>(active_lane(lanes[row]));
    }
    wait_pending();
    finish_anchors();
    {
        std::lock_guard lock(anchor_mutex_);
        anchor_count_ = lanes.size();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            auto& anchor = anchor_batch_[row];
            anchor.lane = lanes[row];
            anchor.token = tokens[row];
            anchor.history = active_lane(lanes[row]).hash;
            anchor.ready = false;
        }
        anchor_phase_ = AnchorPhase::Reading;
    }
    anchor_changed_.notify_all();
}

void PleRowFeeder::anchor_worker(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
        std::unique_lock lock(anchor_mutex_);
        if (!anchor_changed_.wait(lock, stop, [this] { return anchor_phase_ == AnchorPhase::Reading; })) {
            return;
        }
        lock.unlock();
        // The owner cannot replace the batch before Ready; canonical histories are owner-only.
        std::array<std::int32_t, kMaxLanes> ids{};
        std::array<NgramHistory, kMaxLanes> copies{};
        std::array<NgramHistory*, kMaxLanes> histories{};
        std::array<std::uint8_t, kMaxLanes * kNgramTokenBytes> bytes{};
        for (std::size_t row = 0; row < anchor_count_; ++row) {
            ids[row] = anchor_batch_[row].token;
            copies[row] = anchor_batch_[row].history;
            histories[row] = &copies[row];
        }
        try {
            table_.gather(std::span(ids).first(anchor_count_),
                          std::span<NgramHistory* const>(histories).first(anchor_count_),
                          std::span(bytes).first(anchor_count_ * kNgramTokenBytes), RowReplay::Immediate);
            for (std::size_t row = 0; row < anchor_count_; ++row) {
                std::copy_n(bytes.data() + row * kNgramTokenBytes, kNgramTokenBytes,
                            anchor_batch_[row].bytes.data());
                anchor_batch_[row].ready = true;
            }
        } catch (...) {
            // Best-effort only. All entries remain misses; demand reads report their own errors.
        }
        lock.lock();
        anchor_phase_ = AnchorPhase::Ready;
        lock.unlock();
        anchor_changed_.notify_all();
    }
}

} // namespace ninfer::targets::qwen4
