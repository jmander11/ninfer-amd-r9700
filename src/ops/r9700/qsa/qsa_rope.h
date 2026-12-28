#pragma once

#include <hip/hip_runtime.h>

namespace ninfer::ops::qsa_detail {

// Qwen4's 16Q/2KV core uses upstream's FP32 angle profile. Fix the FP32
// inverse frequencies to rounded theta^(-pair/32); device powf approximation
// can shift the phase by an additional FP32 ULP at native context lengths.
namespace {
__device__ __constant__ float kCoreInvFrequency[32] = {
    1.000000000e+00F, 6.042963902e-01F, 3.651741273e-01F, 2.206734069e-01F, 1.333521432e-01F,
    8.058421878e-02F, 4.869675252e-02F, 2.942727176e-02F, 1.778279410e-02F, 1.074607828e-02F,
    6.493816316e-03F, 3.924189758e-03F, 2.371373706e-03F, 1.433012570e-03F, 8.659643234e-04F,
    5.232991147e-04F, 3.162277660e-04F, 1.910952975e-04F, 1.154781985e-04F, 6.978305849e-05F,
    4.216965034e-05F, 2.548296748e-05F, 1.539926526e-05F, 9.305720409e-06F, 5.623413252e-06F,
    3.398208329e-06F, 2.053525026e-06F, 1.240937761e-06F, 7.498942093e-07F, 4.531583638e-07F,
    2.738419634e-07F, 1.654817100e-07F,
};
} // namespace

// Use this same coefficient helper for selected-attention Q.
__device__ __forceinline__ void core_rope_coefficients(int position, int pair, float& sine,
                                                       float& cosine) {
    const float angle = static_cast<float>(position) * kCoreInvFrequency[pair];
    sincosf(angle, &sine, &cosine);
}

// FP64 constants and angle reduction for both sides of the indexer. Reduce before
// FP32 sin/cos so phase error does not grow with the native context length.
namespace {
__device__ __constant__ double kIndexInvFrequency[32] = {
    1.0,
    6.04296390238132863e-01,
    3.65174127254837722e-01,
    2.20673406908458991e-01,
    1.33352143216332403e-01,
    8.05842187761481865e-02,
    4.86967525165863113e-02,
    2.94272717620928173e-02,
    1.77827941003892293e-02,
    1.07460782832131743e-02,
    6.49381631576211298e-03,
    3.92418975848453627e-03,
    2.37137370566165538e-03,
    1.43301257023696268e-03,
    8.65964323360065387e-04,
    5.23299114681494734e-04,
    3.16227766016837939e-04,
    1.91095297497044048e-04,
    1.15478198468945822e-04,
    6.97830584859866353e-05,
    4.21696503428582224e-05,
    2.54829674797934641e-05,
    1.53992652605949185e-05,
    9.30572040929699043e-06,
    5.62341325190349121e-06,
    3.39820832894255927e-06,
    2.05352502645714607e-06,
    1.24093776075171953e-06,
    7.49894209332455848e-07,
    4.53158363760081793e-07,
    2.73841963426436139e-07,
    1.65481709994318135e-07,
};
} // namespace

__device__ __forceinline__ void index_rope_coefficients(int position, int pair, float& sine,
                                                        float& cosine) {
    constexpr double kTwoPi = 6.28318530717958648;
    const double angle      = static_cast<double>(position) * kIndexInvFrequency[pair];
    sincosf(static_cast<float>(angle - nearbyint(angle * (1.0 / kTwoPi)) * kTwoPi), &sine, &cosine);
}

} // namespace ninfer::ops::qsa_detail
