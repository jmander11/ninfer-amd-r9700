#pragma once

#include "artifact/reader.h"
#include "targets/qwen4/impl/ngram_table.h"

#include <bit>
#include <cstring>

namespace qwen4_ple_test {

inline void check(bool ok, const char* what) {
    if (!ok) { throw std::runtime_error(what); }
}

inline ninfer::targets::qwen4::NgramHashConstants artifact_constants(const char* path) {
    using ninfer::artifact::Reader;
    using ninfer::targets::qwen4::NgramHashConstants;
    const Reader reader(path);
    check(reader.identity().model_id == "qwen4-35b-a3b" &&
              reader.identity().weights_id == "nvfp4-fp8",
          "wrong Qwen4 PLE artifact");
    NgramHashConstants result;
    const auto read = [&](const char* name, auto& out) {
        const auto bytes = reader.payload(std::string("text/layers/1/ple/") + name).data;
        check(bytes.size() == sizeof(out), "wrong artifact hash constant size");
        static_assert(std::endian::native == std::endian::little);
        std::memcpy(out.data(), bytes.data(), bytes.size());
    };
    read("ngram_hash_multipliers", result.multipliers);
    read("ngram_head_offsets", result.head_offsets);
    read("ngram_head_sizes", result.head_sizes);
    return result;
}

} // namespace qwen4_ple_test
