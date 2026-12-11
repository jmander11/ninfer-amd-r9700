#pragma once

namespace ninfer {
struct DeviceContext;

namespace test {
void qwen4_moe_panel(const DeviceContext& device, bool timing, bool full_chunk);
}
} // namespace ninfer
