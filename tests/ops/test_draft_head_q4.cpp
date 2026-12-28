// The 4-bit and 2-bit proposal heads: re-scored rows equal the FP64 dot of the represented FP8
// weights and BF16 hidden states to FP32 accuracy; the other rows stay within an error bound.
#include "core/arena.h"
#include "core/device.h"
#include "ninfer/ops/draft_head_q4.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace ninfer;

namespace {
double e4m3(unsigned b) {
    const unsigned e = (b >> 3) & 15, m = b & 7;
    const double v = e == 0 ? m * std::ldexp(1.0, -9) : (8 + m) * std::ldexp(1.0, int(e) - 10);
    return (b & 128) ? -v : v;
}

double bf16(std::uint16_t x) {
    const std::uint32_t u = std::uint32_t(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::uint16_t to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return std::uint16_t((u + 0x8000U) >> 16);
}

void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
} // namespace

int main() try {
    constexpr int N = 40960, K = 2048, eligible = N - 37;
    hipStream_t stream;
    HIP_CHECK(hipStreamCreate(&stream));
    unsigned seed   = 0x1234567;
    const auto next = [&] {
        seed = seed * 1664525U + 1013904223U;
        return seed >> 8;
    };
    std::vector<std::uint8_t> codes(std::size_t(N) * K);
    std::vector<float> scales(N);
    for (auto& c : codes) {
        // Bell-shaped weights (a sum of four uniforms) rounded down to an E4M3 magnitude.
        const double g =
            (double(next() % 1024) + next() % 1024 + next() % 1024 + next() % 1024) / 2046.0 - 1.0;
        unsigned best = 0;
        for (unsigned m = 0; m < 127; ++m)
            if (e4m3(m) <= std::abs(g) * 4.0) best = m;
        c = std::uint8_t((g < 0 ? 128 : 0) | best);
    }
    for (int n = 0; n < N; ++n) scales[n] = 0.5F + (next() % 1000) / 1000.0F;
    for (int bits : {4, 2})
        for (int tokens : {1, 7, 16}) {
            std::vector<std::uint16_t> hidden(std::size_t(K) * tokens);
            for (auto& h : hidden)
                h = to_bf16(((int(next() % 2001) - 1000) / 1000.0F) * ((next() % 8) ? 1.0F : 6.0F));
            // A few rows aligned with a column so that every column has clear winners.
            for (int j = 0; j < tokens; ++j)
                for (int r = 0; r < 5; ++r) {
                    const int n = 1000 + 311 * j + 17 * r;
                    scales[n]   = 1.0F;
                    for (int k = 0; k < K; ++k) {
                        auto& c = codes[std::size_t(n) * K + k];
                        c = std::uint8_t((c & 127) |
                                         (bf16(hidden[std::size_t(j) * K + k]) < 0 ? 128 : 0));
                    }
                }
            DeviceBuffer dcodes(codes.size() + 256), dscales(N * sizeof(float)),
                dhidden(hidden.size() * 2);
            DeviceBuffer dlogits(std::size_t(N) * tokens * 2),
                scratch(ops::draft_head_q4_scratch_bytes());
            dcodes.copy_from_host(codes.data(), codes.size());
            dscales.copy_from_host(scales.data(), N * sizeof(float));
            dhidden.copy_from_host(hidden.data(), hidden.size() * 2);
            Weight head;
            head.qtype  = QType::F8E4M3_ROW_F32S;
            head.n      = N;
            head.k      = K;
            head.qdata  = dcodes.data();
            head.scales = dscales.data();
            DeviceBuffer storage(ops::draft_head_q4_storage_bytes(head, bits));
            ops::draft_head_q4_build(
                head, {storage.data(), ops::draft_head_q4_storage_bytes(head, bits)}, bits, stream);
            const Tensor x(dhidden.data(), DType::BF16, {K, tokens});
            Tensor out(dlogits.data(), DType::BF16, {N, tokens});
            const float margin =
                bits == 4 ? 100.0F : 300.0F; // aligned rows differ by a few per cent
            DeviceBuffer dids(tokens * sizeof(int));
            Tensor ids(dids.data(), DType::I32, {tokens});
            ops::draft_head_q4_argmax(
                x, head, {storage.data(), ops::draft_head_q4_storage_bytes(head, bits)}, bits,
                eligible, margin, out, ids, {scratch.data(), ops::draft_head_q4_scratch_bytes()},
                stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            std::vector<int> best(tokens);
            dids.copy_to_host(best.data(), tokens * sizeof(int));
            // The same columns again, sampled: one request a column, proposal at hop 1 of 3.
            const float temperature = 40.0F; // the fixture's leading logits are tens apart
            std::vector<ops::SamplingConfig> configs(tokens);
            std::vector<int> positions(tokens), sampled(tokens),
                sel_ids(std::size_t(tokens) * 3 * 16, -1);
            std::vector<float> sel_q(std::size_t(tokens) * 3 * 16, -1.0F);
            for (int j = 0; j < tokens; ++j)
                configs[j].temperature = temperature, configs[j].seed = 77 + j,
                positions[j] = 100 + j;
            DeviceBuffer dconfigs(tokens * sizeof(ops::SamplingConfig)),
                dpositions(tokens * sizeof(int));
            DeviceBuffer dsel_ids(sel_ids.size() * sizeof(int)),
                dsel_q(sel_q.size() * sizeof(float)), dlogits2(std::size_t(N) * tokens * 2);
            dconfigs.copy_from_host(configs.data(), tokens * sizeof(ops::SamplingConfig));
            dpositions.copy_from_host(positions.data(), tokens * sizeof(int));
            Tensor out2(dlogits2.data(), DType::BF16, {N, tokens});
            const Tensor pos(dpositions.data(), DType::I32, {tokens});
            ops::draft_head_q4_sample(
                x, head, {storage.data(), ops::draft_head_q4_storage_bytes(head, bits)}, bits,
                eligible, margin, out2, ids,
                static_cast<const ops::SamplingConfig*>(dconfigs.data()), pos, 1,
                static_cast<std::int32_t*>(dsel_ids.data()) + 16,
                static_cast<float*>(dsel_q.data()) + 16, 3 * 16,
                {scratch.data(), ops::draft_head_q4_scratch_bytes()}, stream);
            HIP_CHECK(hipStreamSynchronize(stream));
            dids.copy_to_host(sampled.data(), tokens * sizeof(int));
            dsel_ids.copy_to_host(sel_ids.data(), sel_ids.size() * sizeof(int));
            dsel_q.copy_to_host(sel_q.data(), sel_q.size() * sizeof(float));
            std::vector<std::uint16_t> got(std::size_t(N) * tokens);
            dlogits.copy_to_host(got.data(), got.size() * 2);
            for (int j = 0; j < tokens; ++j) {
                std::vector<double> exact(N);
                double top = -1e300, rms = 0;
                for (int n = 0; n < N; ++n) {
                    double sum = 0;
                    for (int k = 0; k < K; ++k)
                        sum += e4m3(codes[std::size_t(n) * K + k]) *
                               bf16(hidden[std::size_t(j) * K + k]);
                    exact[n] = scales[n] * sum;
                    rms += exact[n] * exact[n];
                    if (n < eligible) top = std::max(top, exact[n]);
                }
                rms          = std::sqrt(rms / N);
                int rescored = 0, winners = 0;
                double worst_exact = 0, worst_approx = 0, square = 0;
                for (int n = 0; n < N; ++n) {
                    const double error = std::abs(bf16(got[std::size_t(j) * N + n]) - exact[n]);
                    square += error * error;
                    const bool close = error <= std::abs(exact[n]) / 128 + rms * 1e-3;
                    if (n < eligible && exact[n] >= top - margin / 5) {
                        ++winners;
                        require(close, "a row near the top was not re-scored exactly");
                    }
                    if (close) {
                        ++rescored;
                        worst_exact = std::max(worst_exact, error);
                    } else
                        worst_approx = std::max(worst_approx, error / rms);
                }
                // The returned row is the largest logit of the column as written (lowest row on
                // ties).
                int expect = 0;
                for (int n = 1; n < eligible; ++n)
                    if (bf16(got[std::size_t(j) * N + n]) > bf16(got[std::size_t(j) * N + expect]))
                        expect = n;
                require(best[j] == expect, "argmax row differs from the column's largest logit");
                // A sampled pick: the proposal names the sixteen largest logits in order, sums to
                // one and follows the softmax at the request's temperature; the pick is one of
                // them.
                for (int c = 0; c < 16; ++c) {
                    const int row = sel_ids[(std::size_t(j) * 3 + 1) * 16 + c];
                    require(row >= 0 && row < eligible, "proposal row outside the domain");
                    for (int e = 0; e < c; ++e)
                        require(sel_ids[(std::size_t(j) * 3 + 1) * 16 + e] != row,
                                "proposal rows repeat");
                }
                double mass = 0, expect_mass = 0;
                const auto logit = [&](int c) {
                    return double(
                        bf16(got[std::size_t(j) * N + sel_ids[(std::size_t(j) * 3 + 1) * 16 + c]]));
                };
                for (int c = 0; c < 16; ++c) {
                    const double q = sel_q[(std::size_t(j) * 3 + 1) * 16 + c];
                    mass += q;
                    if (q > 0) expect_mass += std::exp((logit(c) - logit(0)) / temperature);
                    if (c > 0 && q > 0)
                        require(logit(c) <= logit(c - 1), "proposal rows are not in logit order");
                }
                require(sel_ids[(std::size_t(j) * 3 + 1) * 16] == expect,
                        "the proposal does not lead with the largest logit");
                require(std::abs(mass - 1.0) < 1e-4, "proposal probabilities do not sum to one");
                require(std::abs(sel_q[(std::size_t(j) * 3 + 1) * 16] - 1.0 / expect_mass) < 1e-3,
                        "proposal is not the softmax at the temperature");
                bool member = false;
                for (int c = 0; c < 16; ++c)
                    member |= sampled[j] == sel_ids[(std::size_t(j) * 3 + 1) * 16 + c] &&
                              sel_q[(std::size_t(j) * 3 + 1) * 16 + c] > 0;
                require(member, "the sampled row has no proposal mass");
                std::printf("bits=%d T=%d column %d: top %.2f rms %.2f, %d rows within BF16 of "
                            "exact (%d near the top), approximate error %.3f rms, worst %.3f\n",
                            bits, tokens, j, top, rms, rescored, winners,
                            std::sqrt(square / N) / rms, worst_approx);
                require(winners >= 1, "fixture has no clear winners");
                // 15 uniform levels of the row peak and 8-bit hidden states: a few per cent of the
                // logits' RMS, with a wide allowance for the worst row.
                // Four levels leave about a third to a half; codes read from a wrong place
                // give 1.4.
                require(worst_approx < (bits == 4 ? 1.0 : 4.0),
                        "approximate logits are outside the error bound");
                require(std::sqrt(square / N) < rms * (bits == 4 ? 0.5 : 0.9),
                        "approximate logits are too coarse");
            }
        }
    std::puts("draft head q4: re-scored rows exact, approximate rows within bound");
    return 0;
} catch (const std::exception& e) {

    std::fprintf(stderr, "FAILED: %s\n", e.what());
    return 1;
}
