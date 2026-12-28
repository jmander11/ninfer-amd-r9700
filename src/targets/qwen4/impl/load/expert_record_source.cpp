#include "targets/qwen4/impl/load/expert_record_source.h"

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>

namespace ninfer::targets::qwen4 {
namespace {

constexpr std::size_t kReadSlots = 4;
constexpr std::size_t kAlignment = artifact::Reader::direct_io_alignment;
static_assert(kExpertRecordBytes % kAlignment == 0);

class ReadSlot {
public:
    explicit ReadSlot(std::size_t bytes)
        : data_(static_cast<std::byte*>(std::aligned_alloc(kAlignment, bytes)), std::free) {
        if (!data_) { throw std::bad_alloc(); }
    }

    void submit(std::uint64_t offset, std::size_t bytes) {
        {
            std::lock_guard lock(mutex_);
            offset_ = offset;
            bytes_  = bytes;
            state_  = State::Pending;
        }
        ready_.notify_all();
    }

    void run(std::stop_token stop, const artifact::Reader::DirectFile& file, std::size_t prefix) {
        std::unique_lock lock(mutex_);
        while (ready_.wait(lock, stop, [&] { return state_ == State::Pending; })) {
            if (stop.stop_requested()) { return; }
            const auto offset = offset_;
            const auto bytes  = bytes_;
            lock.unlock();
            std::exception_ptr error;
            try {
                const auto request = bytes + (prefix == 0 ? 0 : kAlignment);
                for (std::size_t read = 0; read < prefix + bytes;) {
                    const auto n =
                        file.read_direct(offset + read, {data_.get() + read, request - read});
                    read += n;
                    if (read >= prefix + bytes) { break; } // Suffix padding may be absent at EOF.
                    if (n == 0 || n % kAlignment != 0) {
                        throw artifact::ArtifactError("short routed-expert read at byte " +
                                                      std::to_string(offset + read));
                    }
                }
            } catch (...) { error = std::current_exception(); }
            lock.lock();
            error_ = error;
            state_ = State::Complete;
            ready_.notify_all();
        }
    }

    [[nodiscard]] std::span<const std::byte> get(std::size_t prefix) {
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [&] { return state_ == State::Complete; });
        if (error_) { std::rethrow_exception(error_); }
        return {data_.get() + prefix, bytes_};
    }

private:
    enum class State { Idle, Pending, Complete };
    std::unique_ptr<std::byte, decltype(&std::free)> data_;
    std::mutex mutex_;
    std::condition_variable_any ready_;
    State state_          = State::Idle;
    std::uint64_t offset_ = 0;
    std::size_t bytes_    = 0;
    std::exception_ptr error_;
};

} // namespace

ExpertRecordSource::ExpertRecordSource(const ExpertRecordRange& range) : range_(range) {
    if (range.record_count == 0 || range.record_count > kExpertRecordCount ||
        range.record_bytes != kExpertRecordBytes ||
        range.bytes != range.record_count * kExpertRecordBytes ||
        range.absolute_offset > std::numeric_limits<std::uint64_t>::max() - range.bytes) {
        throw artifact::ArtifactError("invalid routed-expert record range");
    }
    if (!range.used_bytes.empty()) {
        bool valid = range.used_bytes.size() == range.record_count;
        for (const auto used : range.used_bytes) {
            valid = valid && used != 0 && used <= kExpertRecordBytes && used % 256 == 0;
        }
        if (!valid) { throw artifact::ArtifactError("invalid routed-expert used sizes"); }
    }
}

void ExpertRecordSource::stream(const Sink& sink) const {
    const std::size_t count          = record_count();
    const std::size_t chunks         = (count + kExpertRecordsPerRead - 1) / kExpertRecordsPerRead;
    const std::size_t slot_count     = std::min(kReadSlots, chunks);
    const std::size_t prefix         = range_.absolute_offset % kAlignment;
    const std::uint64_t aligned_base = range_.absolute_offset - prefix;
    const std::size_t buffer_bytes   = std::min(count, kExpertRecordsPerRead) * kExpertRecordBytes +
                                       (prefix == 0 ? 0 : kAlignment);
    std::array<std::unique_ptr<ReadSlot>, kReadSlots> slots;
    // Join before destroying slots, including when a read or the sink throws.
    std::array<std::jthread, kReadSlots> workers;
    const auto submit = [&](ReadSlot& slot, std::size_t chunk) {
        const std::size_t first = chunk * kExpertRecordsPerRead;
        slot.submit(aligned_base + first * kExpertRecordBytes,
                    std::min(count - first, kExpertRecordsPerRead) * kExpertRecordBytes);
    };
    for (std::size_t i = 0; i < slot_count; ++i) {
        slots[i]   = std::make_unique<ReadSlot>(buffer_bytes);
        workers[i] = std::jthread(
            [&, i](std::stop_token stop) { slots[i]->run(stop, range_.file, prefix); });
        submit(*slots[i], i);
    }
    for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
        auto& slot = *slots[chunk % slot_count];
        sink(chunk * kExpertRecordsPerRead, slot.get(prefix));
        if (chunk + slot_count < chunks) { submit(slot, chunk + slot_count); }
    }
}

} // namespace ninfer::targets::qwen4
