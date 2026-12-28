#pragma once

#include "targets/qwen4/impl/runtime/layouts.h"

#include <optional>

namespace ninfer::targets::qwen4 {

// Persistent per-lane images plus a single shared, separately sized QSA pool.
class State {
public:
    State(int context, int lanes, hipStream_t stream, const StateLayout& layout);
    ~State() noexcept;

    [[nodiscard]] int position(int lane) const;
    [[nodiscard]] Tensor tail(int lane) const;
    [[nodiscard]] bool healthy(int lane) const;

private:
    friend class Program;
    friend class Forward;
    friend class ProgramParityAccess;
    void attach_pool(KvCacheFormat codec, std::uint32_t pages, int layers = kQsaLayers);
    void detach_pool();
    void open(int lane, int reserve_tokens, bool reset_state = true,
              std::uint32_t minimum_pages = 0);
    void close(int lane);
    void check_append(int lane, int count) const;
    void materialize_append(int lane, int count);
    [[nodiscard]] const QsaLane& active(int lane) const;
    [[nodiscard]] QsaLane& active(int lane);
    [[nodiscard]] std::size_t lane_index(int lane) const;

    const int context_, lanes_;
    const hipStream_t stream_;
    DeviceBuffer backing_;
    LinearAttentionStatePool gdn_;
    Tensor ple_history_, tail_logits_, mtp_hidden_;
    DeviceBuffer qsa_backing_;
    std::optional<QsaCache> qsa_;

    struct Lane {
        std::optional<QsaLane> qsa;
        int reserve_tokens = 0;
        int draft_pending  = 0; // committed taps not yet projected into the BF16 ring
        bool healthy       = false;
        bool tail_ready    = false;
    };

    std::array<Lane, kMaxLanes> members_;
};

} // namespace ninfer::targets::qwen4
