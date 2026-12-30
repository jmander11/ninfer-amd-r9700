#pragma once

#include "ninfer/ops/hyper_connection.h"
#include "ninfer/ops/moe_expert_record.h"

#include <array>
#include <cstdint>

namespace ninfer::targets::qwen4_35b_a3b {

// Fixed checkpoint geometry. Model composition over these axes is in qwen4/impl/config.h.
struct Geometry {
    static constexpr auto hyper_connection             = ops::kQwen4HyperConnection;
    static constexpr auto moe                          = ops::kQwen4Moe;
    static constexpr std::int32_t layers               = 40;
    static constexpr std::int32_t vocab_rows           = 248320;
    static constexpr std::int32_t token_domain         = 248077;
    static constexpr std::int32_t gdn_value_heads      = 32;
    static constexpr std::int32_t qsa_query_heads      = 16;
    static constexpr std::int32_t ngram_eos_token      = 248044;
    static constexpr std::int64_t ngram_table_rows     = 160003584;
    static constexpr std::int64_t ngram_addressed_rows = 160003086;
    static constexpr float rope_theta                  = 1.0e7F;

    static constexpr std::int32_t dflash_intermediate = 6144;
    static constexpr float dflash_rope_theta          = 1.0e7F;
    // Next mixer reads: the activation at the layer following each listed source layer.
    static constexpr std::array<std::int32_t, 5> dflash_feature_layers{19, 23, 27, 31, 35};
    static constexpr std::int32_t dflash_mask_token = token_domain;
};

} // namespace ninfer::targets::qwen4_35b_a3b
