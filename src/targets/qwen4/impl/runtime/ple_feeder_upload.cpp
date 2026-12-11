#include "targets/qwen4/impl/runtime/ple_feeder_upload.h"

#include "core/device.h"
#include "ninfer/ops/ple.h"

#include <cstring>
#include <stdexcept>

namespace ninfer::targets::qwen4 {
namespace {

static_assert(kNgramHeads == ops::kPleHeads && kNgramRecordBytes == ops::kPleRecordBytes &&
              kPleChannels == ops::kPleChannels && kPleConvWidth == ops::kPleTaps &&
              kPleConvDilation == ops::kPleDilation);

std::size_t frame_bytes(std::int32_t tokens) {
    if (tokens < 1 || tokens > kMaxPrefillChunk) {
        throw std::invalid_argument("PleRowUploads: max part size is outside [1,16384]");
    }
    return static_cast<std::size_t>(tokens) * kNgramTokenBytes;
}

} // namespace

PleRowUploads::Frame::Frame(std::size_t capacity) : bytes(capacity) {
    HIP_CHECK(hipEventCreateWithFlags(&done, hipEventDisableTiming | hipEventBlockingSync));
}

PleRowUploads::Frame::~Frame() {
    (void)hipEventSynchronize(done);
    (void)hipEventDestroy(done);
}

PleRowUploads::PleRowUploads(std::int32_t max_part_tokens)
    : frames_{Frame(frame_bytes(max_part_tokens)), Frame(frame_bytes(max_part_tokens))} {}

void PleRowUploads::upload(PleRowFeeder& feeder, std::int32_t part, Tensor& rows, hipStream_t stream) {
    const auto src = feeder.part_rows(part);
    auto& frame = frames_[next_];
    if (!rows.data || rows.dtype != DType::U8 || !rows.is_contiguous() ||
        rows.bytes() != src.size() || src.size() > frame.bytes.size()) {
        throw std::invalid_argument("PleRowUploads: invalid device tensor or part exceeds capacity");
    }
    HIP_CHECK(hipEventSynchronize(frame.done));
    // Both host pointers are ready on this thread; no stream-ordered host callback is needed.
    std::memcpy(frame.bytes.data(), src.data(), src.size());
    HIP_CHECK(hipMemcpyAsync(rows.data, frame.bytes.data(), src.size(), hipMemcpyHostToDevice, stream));
    const auto status = hipEventRecord(frame.done, stream);
    if (status != hipSuccess) {
        (void)hipStreamSynchronize(stream); // No event owns the submitted copy on this path.
        HIP_CHECK(status);
    }
    next_ = 1 - next_;
    feeder.consume_part(part);
}

} // namespace ninfer::targets::qwen4
