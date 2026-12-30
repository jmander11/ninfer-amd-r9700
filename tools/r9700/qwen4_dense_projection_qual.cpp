#include "qualification_device_guard.h"

#include "core/device.h"
#include "ops/qwen4_dense_projection_oracle.h"

#include <cerrno>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <system_error>

int main(int argc, char** argv) {
    try {
        constexpr auto usage = "usage: ninfer_r9700_qwen4_dense_projection_qual [--timing | --cold "
                               "| --a8 | --wide-head | --help]";
        if (argc > 2) throw std::invalid_argument(usage);
        const std::string_view mode = argc == 2 ? argv[1] : "";
        if (mode == "--help") {
            std::cout << usage << '\n'
                      << "  --timing     Run the standard oracle, then time the projection panel.\n"
                      << "  --cold       Time compact widths over a ring of weights larger than "
                         "the caches.\n"
                      << "  --a8         Run only the lossy FP8-input oracle (part of the standard "
                         "run).\n"
                      << "  --wide-head  Run only the T=8650 BF16 head oracle (>4 GiB logits).\n";
            return 0;
        }
        const bool timing    = mode == "--timing";
        const bool wide_head = mode == "--wide-head";
        const bool cold      = mode == "--cold";
        const bool a8        = mode == "--a8";
        if (argc == 2 && !timing && !cold && !wide_head && !a8) throw std::invalid_argument(usage);

        // DeviceGuard selects by PCI identity via HIP before DeviceContext is constructed.
        // Apply the same driver-backed memory policy before that first HIP call.
        if (::setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 1) != 0 ||
            ::setenv("HSA_USE_SVM", "1", 1) != 0) {
            throw std::system_error(errno, std::generic_category(),
                                    "configure R9700 host-memory policy");
        }
        auto& guard = ninfer::r9700_qualification::device_guard();
        const ninfer::DeviceContext device{guard.select()};
        if (cold) {
            ninfer::test::qwen4_dense_projection_cold(device);
            guard.check("after-dense-projection-cold");
            return 0;
        }
        if (wide_head) {
            ninfer::test::qwen4_dense_projection_wide_head(device);
            guard.check("after-dense-projection-wide-head");
            return 0;
        }
        ninfer::test::qwen4_dense_projection_a8(device);
        guard.check("after-dense-projection-a8");
        if (a8) return 0;
        ninfer::test::qwen4_dense_projection_panel(device, false);
        guard.check("after-dense-projection-oracle");
        if (timing) {
            ninfer::test::qwen4_dense_projection_panel(device, true);
            guard.check("after-dense-projection-timing");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
