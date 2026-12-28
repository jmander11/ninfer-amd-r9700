#include "qualification_device_guard.h"

#include "core/device.h"
#include "ops/qwen4_hyper_connection_oracle.h"

#include <cerrno>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <system_error>

int main(int argc, char** argv) {
    try {
        constexpr auto usage =
            "usage: ninfer_r9700_qwen4_hyper_connection_qual [--full-chunk] [--timing]";
        bool full_chunk = false, timing = false;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--help") {
                std::cout << usage << '\n'
                          << "  --full-chunk  Include the T=16384 FP64-oracle case.\n"
                          << "  --timing      Report warm HIP-event medians for the width sweep "
                             "after oracle checks.\n";
                return 0;
            }
            if (arg == "--full-chunk")
                full_chunk = true;
            else if (arg == "--timing")
                timing = true;
            else
                throw std::invalid_argument(usage);
        }

        if (::setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 1) != 0 ||
            ::setenv("HSA_USE_SVM", "1", 1) != 0) {
            throw std::system_error(errno, std::generic_category(),
                                    "configure R9700 host-memory policy");
        }
        auto& guard = ninfer::r9700_qualification::device_guard();
        const ninfer::DeviceContext device{guard.select()};
        const auto check_before_timing = [] {
            ninfer::r9700_qualification::device_guard().check("after-oracle-before-hc-timing");
        };
        ninfer::test::qwen4_hyper_connection_panel(device, full_chunk,
                                                   timing ? +check_before_timing : nullptr);
        guard.check(timing ? "after-hc-timing" : "after-hc-oracle");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
