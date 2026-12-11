#pragma once

namespace ninfer {
struct DeviceContext;

namespace test {
void qwen4_hyper_connection_panel(const DeviceContext& device, bool full_chunk, bool timing);
} // namespace test
} // namespace ninfer
