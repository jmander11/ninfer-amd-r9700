#pragma once

namespace ninfer {
struct DeviceContext;

namespace test {
// Checks sparse precision cases and an eager/graph width sweep against the FP64 oracle.
// A non-null check_before_timing enables width timing, with a device check after correctness.
void qwen4_hyper_connection_panel(const DeviceContext& device, bool full_chunk,
                                  void (*check_before_timing)());
} // namespace test
} // namespace ninfer
