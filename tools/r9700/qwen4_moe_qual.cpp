#include "qualification_device_guard.h"

#include "core/device.h"
#include "ops/qwen4_moe_oracle.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    try {
        bool timing               = false;
        bool full_chunk           = false;
        const char* artifact_path = nullptr;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--timing")
                timing = true;
            else if (arg == "--full-chunk")
                full_chunk = true;
            else if (arg == "--artifact" && i + 1 < argc)
                artifact_path = argv[++i];
            else
                throw std::invalid_argument("usage: ninfer_r9700_qwen4_moe_qual [--timing] "
                                            "[--full-chunk] [--artifact PATH]");
        }
        // DeviceGuard resolves PCI through HIP before DeviceContext can set this policy.
        if (::setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 1) != 0 ||
            ::setenv("HSA_USE_SVM", "1", 1) != 0)
            throw std::runtime_error("could not set the pinned-host HIP mapping policy");
        auto& guard = ninfer::r9700_qualification::device_guard();
        const ninfer::DeviceContext device{guard.select()};
        const auto timing_guard = +[](std::string_view phase) {
            ninfer::r9700_qualification::device_guard().check(phase);
        };
        ninfer::test::qwen4_moe_panel(device, full_chunk, artifact_path,
                                      timing ? timing_guard : nullptr);
        guard.check("after-qwen4-moe");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
