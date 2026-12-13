#pragma once

#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer {

inline void reject_diagnostic_alias(const std::filesystem::path& destination,
                                    const std::filesystem::path& input, std::string_view option,
                                    std::string_view input_name) {
    if (destination.empty() || input.empty()) return;
    std::error_code error;
    const bool equivalent = std::filesystem::equivalent(destination, input, error);
    if (equivalent || std::filesystem::weakly_canonical(destination) ==
                          std::filesystem::weakly_canonical(input)) {
        throw std::invalid_argument(std::string(option) + " must not overwrite the " +
                                    std::string(input_name));
    }
}

} // namespace ninfer
