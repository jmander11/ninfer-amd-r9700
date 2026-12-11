#include "targets/qwen4/impl/runtime/expert_residency.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::targets::qwen4 {
namespace {

constexpr auto kRecordsPerChunk = kMappedExpertRecordsPerChunk;
constexpr auto kAlignment = static_cast<std::size_t>(ops::kMoeRecordAlignment);

} // namespace

void MappedExpertTail::grow_to(std::size_t records) {
    if (records <= records_) { return; }
    chunks_.reserve((records + kRecordsPerChunk - 1) / kRecordsPerChunk);
    if (const auto partial = records_ % kRecordsPerChunk; partial != 0) {
        chunks_.pop_back();
        records_ -= partial;
    }
    while (records_ < records) {
        const auto count = std::min(records - records_, kRecordsPerChunk);
        PinnedHostBuffer storage(count * kExpertRecordBytes, kAlignment,
                                 hipHostMallocMapped | hipHostMallocCoherent);
        void* device = nullptr;
        const auto error = hipHostGetDevicePointer(&device, storage.data(), 0);
        if (error != hipSuccess) {
            throw std::runtime_error(std::string("Qwen4 expert tail hipHostGetDevicePointer: ") +
                                     hipGetErrorString(error));
        }
        const auto address = reinterpret_cast<std::uint64_t>(device);
        if (address == 0 || address % kAlignment != 0) {
            throw std::runtime_error("mapped expert tail is not 256-byte aligned");
        }
        chunks_.push_back(Chunk{std::move(storage), address});
        records_ += count;
    }
}

MappedExpertTail::Slot MappedExpertTail::slot(std::size_t rank) const {
    if (rank >= records_) {
        throw std::out_of_range("mapped expert tail slot is out of range");
    }
    const auto& chunk = chunks_[rank / kRecordsPerChunk];
    const auto offset = (rank % kRecordsPerChunk) * kExpertRecordBytes;
    return {static_cast<std::byte*>(chunk.storage.data()) + offset, chunk.device + offset};
}

} // namespace ninfer::targets::qwen4
