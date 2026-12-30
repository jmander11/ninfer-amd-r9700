// The Qwen4 MTP stem kernels against FP64 references of the represented BF16 inputs: the
// hidden norm in both reduction forms with its one-column shift, the embedding norm, the
// stream-broadcast add, and the draft panels derived from a round's lane controls.
#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/qwen4_mtp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace ninfer;

namespace {
constexpr int H = 2048, S = 4;

double bf16(std::uint16_t x) {
    const std::uint32_t u = std::uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::uint16_t to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return std::uint16_t((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// One BF16 rounding of the FP64 value, with half an ulp of slack for the kernel's FP32 path.
void close(std::uint16_t got, double want, const char* what) {
    const double tolerance = std::abs(want) * std::ldexp(1.0, -8) * 1.02 + 1e-30;
    if (std::abs(bf16(got) - want) > tolerance) {
        std::fprintf(stderr, "%s: got %.9g want %.9g\n", what, bf16(got), want);
        throw std::runtime_error(what);
    }
}

struct Device {
    hipStream_t stream;

    template <class T>
    T* upload(const std::vector<T>& host) {
        void* p = nullptr;
        HIP_CHECK(hipMalloc(&p, host.size() * sizeof(T)));
        HIP_CHECK(hipMemcpy(p, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice));
        return static_cast<T*>(p);
    }

    template <class T>
    std::vector<T> download(const T* device, std::size_t count) {
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<T> host(count);
        HIP_CHECK(hipMemcpy(host.data(), device, count * sizeof(T), hipMemcpyDeviceToHost));
        return host;
    }
};
} // namespace

int main() try {
    Device d{};
    HIP_CHECK(hipStreamCreate(&d.stream));
    unsigned seed   = 0x2468ace;
    const auto next = [&] {
        seed = seed * 1664525U + 1013904223U;
        return seed >> 8;
    };
    const auto random = [&](std::size_t count, float span) {
        std::vector<std::uint16_t> v(count);
        for (auto& x : v) x = to_bf16((int(next() % 20001) - 10000) / 10000.0F * span);
        return v;
    };
    constexpr float eps = 1e-6F;
    constexpr int W = 5, B = 3, T = W * B, lead_rows = 6;
    // Streams of different magnitude: each one is reduced on its own.
    auto residual = random(std::size_t(H) * S * T, 1.0F);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < S; ++i)
            for (int n = 0; n < H; ++n) {
                auto& x = residual[(std::size_t(t) * S + i) * H + n];
                x       = to_bf16(float(bf16(x)) * float(1 << (2 * i)));
            }
    const auto lead   = random(std::size_t(H) * S * lead_rows, 3.0F);
    const auto weight = random(std::size_t(H) * S, 0.5F);
    const std::vector<std::int32_t> slots{4, 0, 5};
    auto* residual_d = d.upload(residual);
    auto* lead_d     = d.upload(lead);
    auto* weight_d   = d.upload(weight);
    auto* slots_d    = d.upload(slots);
    const Tensor residual_t(residual_d, DType::BF16, {H, S, T});
    const Tensor lead_t(lead_d, DType::BF16, {H, S, lead_rows});
    const Tensor weight_t(weight_d, DType::BF16, {H * S});
    const Tensor slots_t(slots_d, DType::I32, {B});
    for (const bool indexed : {true, false}) {
        constexpr int first = 3, count = T - first;
        std::vector<std::uint16_t> zero(std::size_t(H) * S * count);
        auto* out_d = d.upload(zero);
        Tensor out(out_d, DType::BF16, {H, S, count});
        ops::qwen4_mtp_hidden_norm(residual_t, lead_t, indexed ? &slots_t : nullptr, weight_t, W,
                                   first, eps, out, d.stream);
        const auto got = d.download(out_d, zero.size());
        for (int c = 0; c < count; ++c) {
            const int t = first + c, row = t / W;
            const auto* x = t % W == 0
                                ? lead.data() + std::size_t(indexed ? slots[row] : row) * S * H
                                : residual.data() + std::size_t(t - 1) * S * H;
            double sums[S]{};
            for (int i = 0; i < S; ++i)
                for (int n = 0; n < H; ++n) sums[i] += bf16(x[i * H + n]) * bf16(x[i * H + n]);
            for (int i = 0; i < S; ++i) {
                const double inverse = 1.0 / std::sqrt(sums[i] / H + eps);
                for (int n = 0; n < H; ++n) {
                    const int f = i * H + n;
                    close(got[std::size_t(c) * S * H + f],
                          bf16(x[f]) * inverse * (1.0 + bf16(weight[f])), "hidden norm");
                }
            }
        }
        HIP_CHECK(hipFree(out_d));
    }
    {
        constexpr int tokens = 7;
        const auto x         = random(std::size_t(H) * tokens, 2.0F);
        std::vector<std::uint16_t> zero(x.size());
        auto* x_d   = d.upload(x);
        auto* out_d = d.upload(zero);
        Tensor out(out_d, DType::BF16, {H, tokens});
        ops::qwen4_mtp_embedding_norm(Tensor(x_d, DType::BF16, {H, tokens}),
                                      Tensor(weight_d, DType::BF16, {H}), eps, out, d.stream);
        const auto got = d.download(out_d, zero.size());
        for (int t = 0; t < tokens; ++t) {
            double sum = 0;
            for (int n = 0; n < H; ++n) sum += bf16(x[t * H + n]) * bf16(x[t * H + n]);
            const double inverse = 1.0 / std::sqrt(sum / H + eps);
            for (int n = 0; n < H; ++n)
                close(got[t * H + n], bf16(x[t * H + n]) * inverse * (1.0 + bf16(weight[n])),
                      "embedding norm");
        }
        // The stream-broadcast add, in place.
        const auto e = random(std::size_t(H) * T, 1.0F);
        auto* e_d    = d.upload(e);
        Tensor sum(residual_d, DType::BF16, {H, S, T});
        ops::qwen4_mtp_stem_add(sum, Tensor(e_d, DType::BF16, {H, T}), sum, d.stream);
        const auto added = d.download(residual_d, residual.size());
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < S; ++i)
                for (int n = 0; n < H; ++n) {
                    const auto f = (std::size_t(t) * S + i) * H + n;
                    close(added[f], bf16(residual[f]) + bf16(e[std::size_t(t) * H + n]), "add");
                }
    }
    {
        constexpr int rows = 3, steps = 4;
        const std::vector<ops::QsaAppendLane> round{
            {7, 100, 5, 9, 11, 21}, {2, 4094, 2, 64, 12, 21}, {0, 50, 1, 1, 13, 21}};
        std::vector<std::int32_t> zero(rows * steps * 3);
        std::vector<ops::QsaAppendLane> none(rows * steps);
        auto* round_d = d.upload(round);
        auto* slots_o = d.upload(zero);
        auto* pos_o   = d.upload(zero);
        auto* lanes_o = d.upload(none);
        Tensor slots_out(slots_o, DType::I32, {rows, steps});
        Tensor positions_out(pos_o, DType::I32, {3 * rows, steps});
        ops::qwen4_mtp_draft_panels(round_d, rows, steps, slots_out, positions_out, lanes_o,
                                    d.stream);
        const auto got_slots = d.download(slots_o, rows * steps);
        const auto got_pos   = d.download(pos_o, rows * steps * 3);
        const auto got_lanes = d.download(lanes_o, rows * steps);
        for (int step = 0; step < steps; ++step)
            for (int row = 0; row < rows; ++row) {
                const auto& r    = round[row];
                const bool live  = std::uint32_t(step) + 1 < r.max_append;
                const int slot   = int(r.first_position) + step;
                const auto& lane = got_lanes[step * rows + row];
                require(got_slots[step * rows + row] == (live ? slot : -1), "draft slot");
                for (int axis = 0; axis < 3; ++axis)
                    require(got_pos[(step * 3 + axis) * rows + row] == slot, "draft position");
                require(lane.table_row == r.table_row &&
                            lane.first_position == r.first_position + std::uint32_t(step) &&
                            lane.max_append == (live ? 1U : 0U) &&
                            lane.mapped_pages == r.mapped_pages &&
                            lane.mapping_generation == r.mapping_generation &&
                            lane.round_id == r.round_id,
                        "draft lane control");
            }
    }
    std::puts("qwen4 mtp stem: ok");
    return 0;
} catch (const std::exception& error) {

    std::fprintf(stderr, "test_qwen4_mtp: %s\n", error.what());
    return 1;
}
