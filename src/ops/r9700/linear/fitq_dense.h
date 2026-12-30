#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

// Dense matrices in FITQ 2.0. Their Weight keeps the FP8 descriptor and points at the packed matrix
// (Weight::fitq_dense). Its payload is an address range that is reserved but never mapped, so the
// operand checks work as for FP8 and a stray read faults.
namespace ninfer::ops::r9700::linear {

struct FitqBlock {                 // 128 output rows
    const unsigned* words;         // tile (kt, r) of the block at kt * stride + r * W
    const float* row_scale;        // unit included
    const std::uint8_t* out_signs; // null: the output is not rotated
    std::uint32_t stride;
    std::uint32_t row; // first row in the parent
};

static_assert(sizeof(FitqBlock) == 32);

struct FitqDense { // what the kernels take
    const FitqBlock* blocks;
    const unsigned* sign_in;
    unsigned columns, rows, words, unused;
};

struct FitqDenseScratch {
    std::int8_t* codes    = nullptr;
    float2* scales        = nullptr;
    std::uint8_t* weights = nullptr; // one expanded matrix; null when no batch is wide enough
    unsigned max_tokens   = 0;
};

struct FitqDenseMatrix {
    FitqDense packed{};
    const FitqDenseScratch* scratch = nullptr;
    std::int32_t rows = 0, columns = 0;
    const void* address = nullptr; // reserved, not mapped
};

// The matrices of one file. The loaded model owns it, and every Weight that points into it.
class FitqDenseFile {
public:
    // Reads the header and reserves the addresses; no device memory yet.
    explicit FitqDenseFile(std::string path);
    ~FitqDenseFile();
    FitqDenseFile(const FitqDenseFile&)            = delete;
    FitqDenseFile& operator=(const FitqDenseFile&) = delete;

    // Null when the file does not hold the matrix.
    [[nodiscard]] const FitqDenseMatrix* find(const std::string& name) const;
    void upload();

    [[nodiscard]] std::size_t device_bytes() const noexcept { return storage_.size(); }

    // The runtime owns the scratch of its projections, for up to `tokens` tokens each. An empty
    // span detaches it.
    [[nodiscard]] static std::size_t scratch_bytes(unsigned tokens);
    void bind_scratch(DeviceSpan storage, unsigned tokens);

private:
    void release() noexcept;

    std::string path_;
    std::map<std::string, FitqDenseMatrix> matrices_;
    DeviceBuffer storage_;
    FitqDenseScratch scratch_;
};

} // namespace ninfer::ops::r9700::linear
