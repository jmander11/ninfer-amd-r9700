#pragma once

#include "targets/qwen4_35b_a3b/impl/geometry.h"

#include <array>
#include <cstdint>

namespace ninfer::targets::qwen4 {

using qwen4_35b_a3b::Geometry;
inline constexpr auto kHyperConnection        = Geometry::hyper_connection;
inline constexpr auto kMoe                    = Geometry::moe;
inline constexpr std::int32_t kMoeExperts     = kMoe.experts;
inline constexpr std::int32_t kMoeControlRows = kMoe.control_rows;
inline constexpr std::int32_t kHidden         = kHyperConnection.hidden;
inline constexpr std::int32_t kLayers         = Geometry::layers;
inline constexpr std::int32_t kVocabRows      = Geometry::vocab_rows;
inline constexpr std::int32_t kTokenDomain    = Geometry::token_domain;
inline constexpr std::int32_t kMaxLanes       = 16;
// The compact verify kernels take at most this many packed columns (rows x width) a round.
inline constexpr std::int32_t kVerifyMaxColumns = 96;
inline constexpr std::int32_t kMaxPrefillChunk  = 16384;
inline constexpr std::int32_t kMaxContext       = 1048576;
inline constexpr float kRmsEpsilon              = 1.0e-6F;

// Every fourth layer is QSA; the others are Gated DeltaNet.
inline constexpr std::int32_t kAttentionInterval = 4;
inline constexpr std::int32_t kQsaLayers         = kLayers / kAttentionInterval;
inline constexpr std::int32_t kGdnLayers         = kLayers - kQsaLayers;
// With the MTP companion its one attention layer is one more layer of the QSA page group, after
// the trunk's. Entry s of that layer pairs the token at slot s with the hidden state at s - 1.
inline constexpr std::int32_t kMtpQsaLayer      = kQsaLayers;
inline constexpr std::int32_t kMaxQsaPoolLayers = kQsaLayers + 1;

[[nodiscard]] constexpr bool is_qsa_layer(std::int32_t layer) {
    return layer % kAttentionInterval == kAttentionInterval - 1;
}

[[nodiscard]] constexpr std::int32_t qsa_index(std::int32_t layer) {
    return layer / kAttentionInterval;
}

[[nodiscard]] constexpr std::int32_t gdn_index(std::int32_t layer) {
    return layer - (layer + 1) / kAttentionInterval;
}

static_assert(kLayers % kAttentionInterval == 0 && gdn_index(4) == 3 &&
              gdn_index(kLayers - 2) == kGdnLayers - 1 && qsa_index(kLayers - 1) == kQsaLayers - 1);

inline constexpr std::int32_t kGdnHeadDim        = 128;
inline constexpr std::int32_t kGdnKeyHeads       = 16;
inline constexpr std::int32_t kGdnValueHeads     = Geometry::gdn_value_heads;
inline constexpr std::int32_t kGdnKeyDim         = kGdnHeadDim * kGdnKeyHeads;
inline constexpr std::int32_t kGdnValueDim       = kGdnHeadDim * kGdnValueHeads;
inline constexpr std::int32_t kGdnConvChannels   = 2 * kGdnKeyDim + kGdnValueDim;
inline constexpr std::int32_t kGdnProjectionRows = kGdnConvChannels + kGdnValueDim;
inline constexpr std::int32_t kGdnConvKernel     = 4;
inline constexpr std::int32_t kGdnGateRows       = 2 * kGdnValueHeads;

inline constexpr std::int32_t kQsaHeadDim         = 256;
inline constexpr std::int32_t kQsaKvHeads         = 2;
inline constexpr std::int32_t kQsaQueryDim        = Geometry::qsa_query_heads * kQsaHeadDim;
inline constexpr std::int32_t kQsaKvDim           = kQsaKvHeads * kQsaHeadDim;
inline constexpr std::int32_t kQsaProjectionRows  = 2 * (kQsaQueryDim + kQsaKvDim);
inline constexpr std::int32_t kQsaIndexHeadDim    = 128;
inline constexpr std::int32_t kQsaIndexQueryDim   = 4 * kQsaIndexHeadDim;
inline constexpr std::int32_t kRotaryDim          = 64;
inline constexpr float kRopeTheta                 = Geometry::rope_theta;
inline constexpr std::int32_t kMixerOutputColumns = kGdnValueDim;
static_assert(kMixerOutputColumns == kQsaQueryDim && kMoe.hidden == kHidden);

// PLE is injected before layer 1's mixer read. Each token takes eight bigram and eight trigram
// rows; the decoded embedding width equals hidden. The convolution runs on all four streams.
inline constexpr std::int32_t kPleLayer        = 1;
inline constexpr std::int32_t kNgramHeads      = 16;
inline constexpr std::int32_t kNgramRowWidth   = 128;
inline constexpr std::int32_t kNgramEosToken   = Geometry::ngram_eos_token;
inline constexpr std::int32_t kPleChannels     = kHyperConnection.flat();
inline constexpr std::int32_t kPleKeyRows      = kPleChannels;
inline constexpr std::int32_t kPleValueRows    = kHidden;
inline constexpr std::int32_t kPleConvWidth    = 4;
inline constexpr std::int32_t kPleConvDilation = 3;
static_assert(kNgramHeads * kNgramRowWidth == kHidden);

struct NgramHashConstants {
    std::array<std::uint64_t, 3> multipliers{};
    std::array<std::int64_t, kNgramHeads> head_offsets{};
    std::array<std::int64_t, kNgramHeads> head_sizes{};
};

// DFlash2: causal sliding window and next-mixer-read features. The draft block includes the root.
inline constexpr auto kDflashFeatureLayers        = Geometry::dflash_feature_layers;
inline constexpr std::int32_t kDflashLayers       = kDflashFeatureLayers.size();
inline constexpr std::int32_t kDflashFeatures     = kDflashLayers * kHidden;
inline constexpr std::int32_t kDflashWindow       = 2048;
inline constexpr std::int32_t kDflashWidth        = 8;
inline constexpr std::int32_t kDflashMaxK         = kDflashWidth - 1;
inline constexpr std::uint32_t kMtpMaxK           = 5; // product::kMaximumMtpDraftTokens
inline constexpr std::int32_t kDflashHeadDim      = 128;
inline constexpr std::int32_t kDflashQueryHeads   = 16;
inline constexpr std::int32_t kDflashKvHeads      = 2;
inline constexpr std::int32_t kDflashQueryDim     = kDflashQueryHeads * kDflashHeadDim;
inline constexpr std::int32_t kDflashKvDim        = kDflashKvHeads * kDflashHeadDim;
inline constexpr std::int32_t kDflashIntermediate = Geometry::dflash_intermediate;
inline constexpr float kDflashRopeTheta           = Geometry::dflash_rope_theta;
inline constexpr std::int32_t kDflashMaskToken    = Geometry::dflash_mask_token;
static_assert(kDflashFeatureLayers.back() + 1 < kLayers && kDflashMaskToken < kVocabRows);

} // namespace ninfer::targets::qwen4
