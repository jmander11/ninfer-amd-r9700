#pragma once

namespace ninfer {

struct DeviceContext;

namespace test {

// The owning qualifier calls this on the selected device. The timing panel is a subset of
// the oracle panel and must only be run after the latter has passed.
void qwen4_dense_projection_panel(const DeviceContext& device, bool timing);

// Cold-weight timing at compact verify widths. No oracle.
void qwen4_dense_projection_a8(const DeviceContext& device); // the lossy FP8-input form
void qwen4_dense_projection_cold(const DeviceContext& device);

// Opt-in BF16 full-head address test with more than 4 GiB of output.
void qwen4_dense_projection_wide_head(const DeviceContext& device);

} // namespace test
} // namespace ninfer
