# Persistent tensor numeric formats

The artifact registry contains direct, grouped-integer, row-scaled E4M3, grouped codebook,
routed expert, and block-scaled NVFP4 formats. A format defines represented values; a storage layout defines byte
order and padding.

## Direct formats

- `BF16`: exact IEEE bfloat16 word, two bytes.
- `FP32`: exact IEEE binary32 word, four bytes.
- `I32`: exact signed two's-complement 32-bit word, four bytes.

Direct encoders require the matching source dtype and do not cast implicitly.

## Grouped integer formats

| Format | bits | group | code interval | scale |
|---|---:|---:|---:|---|
| `Q4G64_F16S` | 4 | 64 | -8..7 | one FP16 multiplier |
| `Q5G64_F16S` | 5 | 64 | -16..15 | one FP16 multiplier |
| `Q6G64_F16S` | 6 | 64 | -32..31 | one FP16 multiplier |
| `W8G32_F16S` | 8 | 32 | -127..127 | one FP16 multiplier |

For a represented element `q` in a group with stored scale `s`, the logical value is `float(q) * float(s)`. W8 excludes -128 so symmetric nearest-even quantization has one unambiguous magnitude bound. Source conversion rejects nonfinite values, chooses the group scale from the selected recipe, rounds ties to even, clamps to the registered code interval, and stores the final FP16 scale that the oracle uses for reconstruction.

The current provisional R9700 recipe uses W8G32 for matrices and preserves direct BF16, FP32, and I32 tensors. This is a candidate implementation profile, not a final numerical promise. Each HIP Op is checked against an independent oracle that decodes the signed code with the exact stored FP16 scale. Final recipe selection requires paired real-source PPL, exact greedy-token, and performance evidence.

## Row-scaled E4M3

`F8E4M3_ROW_F32S`: one OCP E4M3FN code per element and one finite, nonnegative FP32 multiplier per row; the logical value is `decode_e4m3fn(code) * row_scale`. The Qwen4 AMD RTN recipe derives the row scale by BF16
rounding before exact FP32 widening. That is a target encoder/binder restriction, not a new
BF16-scale format or a change to Qwen3.8-27B row scales.

## Routed experts: `E2M1G16_E4M3FN`

One E2M1 sign-magnitude nibble per element. The three low bits index magnitudes
`[0, 0.5, 1, 1.5, 2, 3, 4, 6]`; bit 3 is the sign, including for zero. One E4M3FN scale
word covers each group of 16 consecutive columns in a matrix row. Valid scales are words
`0x00..0x7e` (positive zero or positive finite, including subnormals). The group-scaled
value is `decode_e2m1(code) * decode_e4m3fn(scale)`. Qwen4 stores an additional FP32
multiplier per matrix in a separate object; multiply the group-scaled value by that
multiplier. This format has no per-group integer zero point, codebook, or in-record matrix
multiplier. Its storage layout is [`moe-expert-tiles-v1`](storage-layouts.md#moe-expert-tiles-v1).

## Block-scaled `NVFP4`

The Qwen4 DFlash2 companion uses the same E2M1 code words and valid G16 E4M3FN scale words as
above, but stores one finite, strictly positive FP32 **divisor** `d` in each matrix payload.
The represented value is `decode_e2m1(code) * decode_e4m3fn(scale) / d`. Zero group scale is
legal; the matrix divisor cannot be zero. The storage layout is
[`blockscale-k16-m128x4-v1`](storage-layouts.md#blockscale-k16-m128x4-v1).

## Grouped codebook: `LQ4`

Four-bit sign-magnitude codes (bit 3 sign, bits 0..2 magnitude index `j`), one group code byte per 32 columns and one finite, nonnegative FP32 multiplier `R` per row. Group code `b` selects `E = (b >> 3) - 26` and `m = b & 7`; its eight magnitudes are the E4M3FN round-to-nearest-even (saturating at 448) of `n_j * (8 + m) * 2^(E - 7)` with the fixed base `n = {0, 13, 27, 41, 56, 74, 94, 120}` (sixteenths: a zero level plus a Lloyd fit of group-normalized weights). The logical value is `+-magnitude(b, j) * R`. Every decoded magnitude is an exact E4M3 value, so the Linear folds each group's scale into the FP8 weight operand and applies only `R` and the per-token activation scale after the K sum.

Source conversion (`tools/convert/qwen3_8_27b_r9700/lq4_codec.py`) sets `R = max|row| / 120` and, for every group, chooses `(E, m)` among `E` in `{e0 - 1, e0, e0 + 1}` (e0 from the group maximum) and all eight `m` by minimum decoded squared error, each element taking its nearest magnitude. On the Qwen3.8 BF16 weights this has 0.82x the relative L2 error of Q4G64 absmax at the same 4.25 bits per weight. Given a projection's input second moments it instead rounds column-sequentially with GPTQ error compensation (the group code searched on the error-updated weights, weighted by the inverse-Hessian Cholesky diagonal); the stored format is unchanged. LQ4 Linears consume per-token E4M3 activation images (codes, FP32 token scales, one status word per token; a flagged token's outputs are the canonical BF16 NaN).

Growing KV and QSA index sidecars are runtime state, not artifact tensor formats. See
[paged KV](paged-kv-cache.md) for the runtime NVFP4, TQ-K4-V3 and Qwen3.8-27B-only FP8-K/INT4-V
codecs. In particular the runtime NVFP4 cache has no per-matrix divisor.
