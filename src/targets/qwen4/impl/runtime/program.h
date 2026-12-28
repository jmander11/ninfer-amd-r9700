#pragma once

#include "core/device.h"
#include "runtime/contract/types.h"
#include "targets/qwen4/impl/runtime/continuation.h"
#include "targets/qwen4/impl/runtime/forward.h"
#include "targets/qwen4/impl/runtime/resident_experts.h"

namespace ninfer::targets::qwen4 {

struct ProgramOptions {
    int context_tokens                           = 4096;
    int lanes                                    = 1;
    int prefill_chunk                            = kMaxPrefillChunk;
    KvCacheFormat codec                          = KvCacheFormat::Nvfp4;
    ops::QsaSelectBudget select_budget           = kQsaDefaultSelectBudget;
    ops::MoeActivationProfile prefill_activation = ops::MoeActivationProfile::A8;
    bool dense_prefill_a8 =
        false;                 // lossy FP8 inputs of the mixers' FP8 projections in wide prefill
    int draft_head_bits   = 0; // 4 or 2: low-bit proposal head with exact re-scoring (drafts only)
    bool block_score_bf16 = false; // lossy BF16 block-score products in wide prefill panels
    // GDN recurrent state stored BF16 instead of FP32 (lossy): the pool and every continuation
    // image hold 16-bit elements, rounded to nearest even where a kernel stores the state.
    bool gdn_state_bf16 = false;
    std::optional<int> kv_capacity_tokens;
    std::size_t headroom_bytes = 64U << 20;
    std::optional<std::size_t> diagnostic_expert_cap_bytes;
    std::uint64_t ngram_ram_bytes = 0;
    bool sampler_enabled          = true;
    std::optional<int> draft_tokens; // null: ordinary; zero: transactional DFlash K0
    // The checkpoint's MTP layer drafts instead of DFlash2 and adds one layer to the QSA pool.
    bool mtp = false;

    [[nodiscard]] int qsa_layers() const { return mtp ? kMaxQsaPoolLayers : kQsaLayers; }

    bool adaptive_draft       = false;
    bool measure_round_device = false; // private timing without a proposal-q readback
    std::optional<float> draft_temperature;
    std::filesystem::path speculation_log;
    std::filesystem::path expert_route_profile;
    bool retain_prefixes = false;
    // The two checkpoint images of each lane in pinned host memory instead of VRAM.
    bool host_checkpoints             = false;
    std::size_t reserve_kv_ram_bytes  = 0;
    std::uint32_t system_prompt_limit = 0;
    std::size_t disk_capacity         = 0;
    std::filesystem::path disk_location;
    KvDiskCompress disk_compress = KvDiskCompress::Off;
    std::chrono::seconds idle_timeout{};
    std::uint32_t idle_headroom_tokens = 200000;
};

struct StartupMemoryPlan {
    std::size_t sampler_bytes      = 0;
    std::size_t dflash_state_bytes = 0, dflash_workspace_bytes = 0;
    std::size_t ram_registration_bytes = 0, disk_staging_bytes = 0;
    std::size_t tier_host_bytes = 0;
    // Host-resident prefix checkpoints: the pinned bytes and their GPU mapping tables.
    std::size_t checkpoint_host_bytes = 0, checkpoint_registration_bytes = 0;
    std::size_t driver_allowance_bytes = 0;
    [[nodiscard]] std::size_t device_reservation_bytes() const;
};

class AutomaticCapacityError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct ProgramMemory {
    std::uint32_t pages     = 0;
    int context_tokens      = 0;
    int full_context_lanes  = 0;
    std::size_t state_bytes = 0, forward_bytes = 0, pool_bytes = 0;
    std::size_t free_before_graphs = 0, free_after_graphs = 0, free_at_ready = 0;
    std::size_t headroom_bytes = 0;
    StartupMemoryPlan startup;
    std::uint32_t first_over_pages    = 0; // zero if the complete envelope fit
    std::size_t resident_expert_bytes = 0, host_expert_bytes = 0;
    // Memory report only. `parts` are the regions of state_bytes and forward_bytes;
    // `pool_parts` split pool_bytes; `workspace_phases` are the phases whose maximum is the
    // forward workspace; `uncounted` are device buffers outside every figure above.
    // `pinned_host` are pinned host buffers that replace device ones (not VRAM).
    std::vector<LayoutPart> parts, pool_parts, workspace_phases, uncounted, pinned_host;
};

// Private target Program. The device and dense model outlive this single ordered-stream owner.
// A lane's reservation includes its committed frontier and all append rights. One prefill chunk
// or one compact decode is a scheduling unit; no mixed rounds.
class Program {
public:
    Program(DeviceContext& device, const ModelView& model, const ExpertRecordSource& experts,
            std::span<const std::uint32_t> expert_prior, const NgramHashConstants& ngram,
            const std::filesystem::path& ngram_path, ProgramOptions options,
            const artifact::LoadProgress* progress = nullptr);

    static constexpr bool prefill_mixable = false;
    void open(int lane, int reserve_tokens);
    void close(int lane);

    [[nodiscard]] int position(int lane) const { return state_.position(lane); }

    [[nodiscard]] bool healthy(int lane) const { return state_.healthy(lane); }

    [[nodiscard]] Tensor tail(int lane) const { return state_.tail(lane); }

    [[nodiscard]] const ProgramMemory& memory() const { return memory_; }

    [[nodiscard]] bool continuation_ready(int lane) const;
    [[nodiscard]] std::uint32_t entitlement(int lane) const;
    [[nodiscard]] std::uint32_t mapped_pages(int lane) const;
    void resize(int lane, int reserve_tokens, std::uint32_t minimum_pages = 0);

    [[nodiscard]] const ContinuationLayout& continuation_layout() const { return continuation_; }

    [[nodiscard]] ContinuationHeader continuation_header(int lane) const;
    [[nodiscard]] bool matches_continuation(const ContinuationHeader&, std::size_t payload_bytes,
                                            std::size_t ledger_tokens) const noexcept;
    void validate_continuation(const ContinuationHeader&, std::size_t payload_bytes,
                               std::size_t ledger_tokens) const;
    void pack_continuation(int lane, std::span<std::byte>, hipMemcpyKind, hipStream_t) const;
    [[nodiscard]] std::size_t page_image_bytes(std::uint32_t pages) const;
    void pack_pages(int lane, std::uint32_t pages, std::span<std::byte>, hipStream_t) const;
    void restore_resident(int lane, int reserve_tokens, std::span<const TokenId> ledger,
                          const ContinuationHeader&, std::span<const std::byte> image);
    void fork_resident(int to, int from, int reserve_tokens, std::span<const TokenId> ledger,
                       const ContinuationHeader&, std::span<const std::byte> checkpoint);
    void stage_ram_restore(int lane, int reserve_tokens, std::size_t ledger_tokens,
                           const ContinuationHeader&, std::span<const std::byte> image,
                           std::span<const std::byte> pages, const DeviceContext&,
                           std::uint32_t mapped_pages = 0);
    [[nodiscard]] const PagedKVPool& kv_pool() const;
    [[nodiscard]] PagedKVPool& kv_pool();
    [[nodiscard]] PagedKVAllocation& kv_allocation(int lane);

    [[nodiscard]] std::string ngram_content_identity() const { return table_.content_identity(); }

    void prepare_disk_restore(int lane, int reserve_tokens, std::uint32_t frontier);
    [[nodiscard]] bool disk_image_ready(std::span<const std::byte>,
                                        std::uint32_t frontier) const noexcept;
    [[nodiscard]] ContinuationHeader disk_image_header(std::span<const std::byte>,
                                                       std::uint32_t frontier) const;
    void unpack_disk_image(int lane, const ContinuationHeader&, std::span<const std::byte>,
                           hipStream_t);
    void publish_continuation(int lane, const ContinuationHeader&, std::span<const TokenId> ledger,
                              const runtime::AdaptiveDraftState& evidence = {});

    [[nodiscard]] const auto& draft_evidence(int lane) const { return draft_evidence_.at(lane); }

    // One of the lane's two fixed images: device memory, or pinned host memory when
    // checkpoints_on_host(). A host image is returned complete: this waits for a save of it
    // that is still crossing the bus. restore_resident and fork_resident take either kind.
    [[nodiscard]] std::span<std::byte> checkpoint_storage(int lane, int index);

    [[nodiscard]] bool checkpoints_on_host() const noexcept {
        return host_checkpoints_.has_value();
    }

    // Packs the lane's frontier on the compute stream, after every launch already enqueued
    // and before any later one, into the device image or into staging for the host image.
    void save_checkpoint(int lane, int index);
    // Image to or from a host buffer. A device image copies on `stream`, which the caller
    // has ordered after the compute stream; a host image is copied before returning.
    void read_checkpoint(int lane, int index, std::span<std::byte> dst, hipStream_t stream);
    void write_checkpoint(int lane, int index, std::span<const std::byte> src, hipStream_t stream);

    [[nodiscard]] int prefill_chunk_limit() const { return chunk_; }

    // Intermediate chunks can omit the head; the old tail then becomes unavailable.
    [[nodiscard]] Tensor prefill_chunk(int lane, std::span<const std::int32_t> tokens,
                                       bool retain_tail = true);
    [[nodiscard]] std::vector<float> score(int lane, std::span<const std::int32_t> tokens,
                                           const PrefillTrace* trace = nullptr,
                                           std::span<TokenId> argmax = {});
    [[nodiscard]] runtime::KvGpuPoolSnapshot pool_snapshot() const;
    [[nodiscard]] DecodeResult decode(std::span<const DecodeRow> rows,
                                      const DecodeEpilogue& epilogue = {});
    [[nodiscard]] DecodeResult decode_eager_diagnostic(std::span<const DecodeRow> rows);
    [[nodiscard]] SpecResult speculate(std::span<const SpecRow> rows,
                                       DraftCandidates* trace = nullptr);
    void resolve_speculation(
        std::span<const std::uint32_t> counts,
        runtime::AdaptiveTimingSample timing_sample = runtime::AdaptiveTimingSample::Clean,
        bool settle                                 = true);

private:
    friend class ProgramParityAccess;
    Program(DeviceContext& device, const ModelView& model, const ExpertRecordSource& experts,
            std::span<const std::uint32_t> expert_prior, const NgramHashConstants& ngram,
            const std::filesystem::path& ngram_path, ProgramOptions options,
            const artifact::LoadProgress* progress, StateLayout state_layout,
            ForwardLayout forward_layout);

    void report_memory(const ProgramOptions&, const StateLayout&, const ForwardLayout&);
    void unpack_continuation(int lane, const ContinuationHeader&, std::span<const std::byte>,
                             hipMemcpyKind, hipStream_t);
    void open_image(int lane, int reserve_tokens, std::uint32_t frontier,
                    std::uint32_t mapped_pages);
    // The lane's QSA ring entries of the unsealed block at `frontier`.
    [[nodiscard]] DeviceSpan open_block(int lane, std::uint32_t frontier) const;

    int chunk_;
    ProgramMemory memory_;
    ResidentExperts experts_;
    NgramTable table_;
    PleRowFeeder feeder_;
    State state_;
    Forward forward_; // destroyed before every captured operand
    const ContinuationLayout continuation_;
    const std::uint64_t continuation_binding_;
    // Two fixed images per lane, no second page allocation: on the device, or pinned on the
    // host behind the device staging slots of their saves.
    DeviceBuffer checkpoints_, checkpoint_staging_;
    std::optional<HostCheckpoints> host_checkpoints_;
    std::optional<DeviceEventTimer> round_timer_;
    const int draft_ceiling_;
    const bool adaptive_draft_;
    runtime::AdaptiveHopRates draft_rates_{};
    runtime::AdaptiveRoundTimeModel draft_time_{};
    std::array<runtime::AdaptiveDraftState, kMaxLanes> draft_evidence_{};

    struct PendingDraft {
        SpecResult packet;
        std::array<runtime::AdaptiveDraftState*, kMaxLanes> states;
        std::uint32_t context;
    };

    std::optional<PendingDraft> pending_draft_;
};

} // namespace ninfer::targets::qwen4
