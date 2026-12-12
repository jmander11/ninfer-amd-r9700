#pragma once

#include "targets/qwen4/impl/config.h"
#include "targets/qwen4/impl/ngram_table.h"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <future>
#include <mutex>
#include <span>
#include <stop_token>
#include <thread>
#include <vector>

namespace ninfer::targets::qwen4 {

// The owner of the paired hash/conv frontier. Device storage is caller-owned, partitioned into
// consecutive lane banks of conv_slots_per_lane() slots. A lane's committed slot is read-only
// during verification; advancing its selector and hash is a single owner-thread transition.
// The caller orders device work on the forward stream and resolves only after checking forward
// completion/status, at the Program's transaction boundary. Reset/restore and reuse must be
// ordered after any earlier device work on that bank. The table must outlive the feeder.
class PleRowFeeder {
public:
    PleRowFeeder(NgramTable& table, std::int32_t max_tokens, std::int32_t lanes,
                 std::int32_t max_proposal_width);
    ~PleRowFeeder();

    PleRowFeeder(const PleRowFeeder&)            = delete;
    PleRowFeeder& operator=(const PleRowFeeder&) = delete;

    [[nodiscard]] std::int32_t conv_slots_per_lane() const noexcept { return conv_slots_per_lane_; }

    [[nodiscard]] std::int32_t committed_conv_slot(std::int32_t lane) const;

    // Resets the host frontier to the first slot in the lane's bank. The caller initializes or
    // restores its matching device history there before the lane can execute. Invalidates only
    // this lane's pending proposal row, if any.
    void reset(std::int32_t lane);
    void restore_history(std::int32_t lane, std::span<const std::int32_t> prefix);

    // Prefill: one pending chunk in parts, read ahead into ordinary RAM by a worker. Consuming
    // staged input does not publish anything. Before launching each part that may mutate conv
    // history in place, mark it (even if the launch might subsequently fail). Commit only once
    // the whole forward has succeeded. Cancel/read failure after marking retires just that lane
    // until reset or exact restore; before marking, the old frontier is still usable.
    void begin(std::int32_t lane, std::span<const std::int32_t> tokens, std::int32_t part_tokens);
    [[nodiscard]] bool pending_matches(std::int32_t lane,
                                       std::span<const std::int32_t> tokens) const noexcept;

    [[nodiscard]] std::int32_t pending_lane() const noexcept { return pending_lane_; }

    void cancel() noexcept;
    [[nodiscard]] std::span<const std::uint8_t> part_rows(std::int32_t part);
    void consume_part(std::int32_t part);
    [[nodiscard]] std::int32_t begin_part_forward(std::int32_t part);
    void commit_prefill();

    class ProposalBatch {
    public:
        [[nodiscard]] auto valid_columns() const { return std::span(valid_).first(rows_); }

        [[nodiscard]] auto initial_slots() const { return std::span(initial_).first(rows_); }

    private:
        friend class PleRowFeeder;
        const PleRowFeeder* owner_ = nullptr;
        std::uint64_t id_          = 0;
        std::size_t rows_          = 0;
        std::array<std::int32_t, kMaxLanes> valid_{}, initial_{};
    };

    struct ProposalResolution {
        std::int32_t accepted = 0;
        bool retire = false; // the Program cannot guarantee this lane's old frontier is safe
    };

    // Gather request-major chains into out (2080 bytes per packed token), without publication.
    // Width one also serves ordinary decode/K0. Padding is zero and is not hashed. One batch may
    // be pending; use its lanes' committed slots and the same valid lengths at verify ingress.
    [[nodiscard]] ProposalBatch gather_proposals(std::span<const std::int32_t> lanes,
                                                 std::span<const std::int32_t> tokens,
                                                 std::int32_t width, std::span<std::uint8_t> out,
                                                 std::span<const std::int32_t> valid_columns = {});
    // After verification and output acceptance, publish the accepted prefix of each row, using
    // exactly the tokens and lengths captured by gather_proposals(). Zero discards snapshots.
    // A retired or reset row can only accept zero; other rows can still commit their prefixes.
    void resolve_proposals(ProposalBatch batch, std::span<const ProposalResolution> resolutions);
    // Ordinary decode updates the existing slot in place; a failed submitted row must retire.
    void resolve_decode(ProposalBatch batch, std::span<const ProposalResolution> resolutions);

    // Best-effort lookahead from committed hashes. Matching successful entries can be reused;
    // failed prefetches are misses. Only a demand read can report an I/O failure to the owner.
    void prefetch_anchors(std::span<const std::int32_t> lanes,
                          std::span<const std::int32_t> tokens);
    // Applies deferred cache replay once the consumer has submitted device work.
    void settle();

private:
    struct Lane {
        NgramHistory hash;
        std::int32_t conv_cursor = 0;
        bool healthy             = true;
    };

    struct Staging {
        std::vector<std::uint8_t> bytes;
        std::vector<std::int32_t> tokens;
        std::int32_t part_tokens = 0;
        std::vector<std::promise<void>> parts;
        std::vector<std::shared_future<void>> ready;
    };

    struct ProposalRow {
        std::int32_t lane  = -1;
        std::int32_t valid = 0;
        std::array<std::int32_t, 8> tokens{};
    };

    struct AnchorRows {
        std::int32_t lane  = -1;
        std::int32_t token = -1;
        NgramHistory history;
        std::array<std::uint8_t, kNgramTokenBytes> bytes{};
        bool ready = false;
    };

    [[nodiscard]] std::size_t lane_index(std::int32_t lane) const;
    [[nodiscard]] const Lane& active_lane(std::int32_t lane) const;
    [[nodiscard]] bool proposal_uses(std::int32_t lane) const;
    void resolve(ProposalBatch batch, std::span<const ProposalResolution> resolutions,
                 bool in_place);
    void wait_pending() noexcept;
    void finish_anchors();
    void anchor_worker(const std::stop_token& stop);

    NgramTable& table_;
    std::int32_t max_tokens_;
    std::int32_t conv_slots_per_lane_;
    std::vector<Lane> lanes_;
    Staging staging_;
    std::int32_t next_part_       = 0;
    std::int32_t forwarded_parts_ = 0;
    std::int32_t pending_lane_    = -1;
    std::stop_source prefill_stop_;
    std::future<void> pending_;
    std::uint64_t proposal_id_  = 0;
    std::size_t proposal_count_ = 0;
    std::array<ProposalRow, kMaxLanes> proposals_{};
    std::vector<AnchorRows> anchors_;
    enum class AnchorPhase : std::uint8_t { Idle, Reading, Ready };
    std::mutex anchor_mutex_;
    std::condition_variable_any anchor_changed_;
    std::array<AnchorRows, kMaxLanes> anchor_batch_;
    std::size_t anchor_count_ = 0;
    AnchorPhase anchor_phase_ = AnchorPhase::Idle;
    // Last member: joined before the synchronization objects and staging it uses are destroyed.
    std::jthread anchor_worker_;
};

} // namespace ninfer::targets::qwen4
