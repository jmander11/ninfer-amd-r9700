#pragma once

#include <string_view>

namespace ninfer {
struct DeviceContext;

namespace test {
void qwen4_moe_panel(const DeviceContext& device, bool full_chunk,
                    void (*timing_guard)(std::string_view));
}
} // namespace ninfer
