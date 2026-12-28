# Qwen4-35B-A3B artifact contract

This document defines the AMD base artifact's identity, inventory, row order, source transforms,
quantization and validation. It is not byte-compatible with upstream's same-named artifact:
every dense FP8 multiplier uses the existing R9700 FP32 row-scale layout, but represents exactly
the same value as upstream's BF16 multiplier. The routed expert bytes use the upstream tile
layout. Both the base artifact and the complete DFlash2 bundle are registered with the Engine
under the same identity.

Common framing is defined in [`artifact-container.md`](artifact-container.md), numeric semantics
in [`tensor-formats.md`](tensor-formats.md), and byte layouts in
[`storage-layouts.md`](storage-layouts.md). See the [model reference](qwen4-35b-a3b-model.md)
for execution semantics and the [qualification summary](../performance.md#qwen4-35b-a3b-admission)
for measured quality and capacity.

## 1. Identity

```text
filename   = qwen4-35b-a3b-nvfp4-fp8.ninfer
model_id   = qwen4-35b-a3b
weights_id = nvfp4-fp8
target_key = qwen4_35b_a3b
```

The artifact contains the Text model only: six frontend resources, the token embedding, 40
decoder layers, the final hyper-connection, the output head, and the routed experts. Vision and
MTP tensors are not stored. The [external n-gram table](qwen4-35b-a3b-ngram-table.md) stays out
of the artifact; Section 5.2 stores the hash constants the reader must match against the table
header. The base artifact has no `dflash/` objects. The optional appended DFlash2 artifact is a
separate conversion stage.

## 2. Fixed target facts

All matrix shapes are logical `[N,K] = [output rows, input columns]`; quantization groups run
along `K`.

| Fact | Value |
|---|---:|
| hidden width | 2048 |
| layers | 40: GDN, except QSA layers `3, 7, ..., 39` (every fourth) |
| vocabulary rows (embedding and head, untied) / tokenizer token domain | 248320 / 248077 |
| hyper-connection streams / rank | 4 / 256 (flat width 8192) |
| GDN key heads x width / value heads x width | 16 x 128 / 32 x 128 |
| GDN convolution channels / taps | 8192 / 4 |
| QSA query heads / KV heads / head width | 16 / 2 / 256 |
| QSA indexer query heads x width / key width | 4 x 128 / 128 |
| routed experts per layer / per token | 256 / 8 |
| expert and shared-expert intermediate width | 512 |
| PLE layer | 1 (zero-based; the checkpoint's `ple_layer_ids` is `[2]`) |
| n-gram heads / row width / rows | 16 / 128 / 160,003,584 |

Layer numbers in object names are unpadded zero-based decimal integers.

## 3. Numeric formats and row order

### 3.1 Format assignment

| Role | Format | Layout |
|---|---|---|
| GDN input `query_key_value_z` `[12288,2048]` | `F8E4M3_ROW_F32S` | `row-scaled-k128-v1` |
| GDN output `[2048,4096]` | `F8E4M3_ROW_F32S` | `row-scaled-k128-v1` |
| attention input `query_key_gate_value` `[9216,2048]` | `F8E4M3_ROW_F32S` | `row-scaled-k128-v1` |
| attention output `[2048,4096]` | `F8E4M3_ROW_F32S` | `row-scaled-k128-v1` |
| output head `[248320,2048]` | `F8E4M3_ROW_F32S` | `row-scaled-k128-v1` |
| hyper-connection down `[256,8192]` and up `[8192,256]` | `F8E4M3_ROW_F32S` | `row-scaled-k128-v1` |
| shared-expert gate and up `[512,2048]`, down `[2048,512]` | `F8E4M3_ROW_F32S` | `row-scaled-k128-v1` |
| routed-expert records | `E2M1G16_E4M3FN` `[10240,2048,512]` | `moe-expert-tiles-v1` |
| routed-expert matrix multipliers | `FP32` `[40,256,3]` | `contiguous-le-v1` |
| n-gram hash constants | `I32` | `contiguous-le-v1` |
| GDN `a_log`, `dt_bias` | `FP32` (exact widening of the BF16 source) | `contiguous-le-v1` |
| token embedding and every other tensor | `BF16` (exact source words) | `contiguous-le-v1` |

The BF16 tensors are the token embedding, the hyper-connection norms and write projections, the
PLE projections, norms and convolution, the GDN convolution, a|b projection and output norm, the
QSA query/key norms, indexer projections and indexer norms, and the MoE control matrix (router
and shared-expert gate). Norm weights keep their stored values: every norm is zero-centered
(`1 + w`) except the GDN output norm, a plain gamma; the consumers apply the offset.

### 3.2 Dense FP8 RTN payloads

Each logical row holds E4M3FN codes and one little-endian FP32 multiplier. For a checkpoint
BF16 row widened exactly to FP32 `x`, compute:

```text
multiplier[r] = FP32(BF16_rne(FP32(max_k |x[r,k]|) / 448))         (FP32 division)
s             = multiplier[r] if multiplier[r] > 0 else FP32(1e-30)
code[r,k]     = E4M3FN_rne(clamp(FP32(x[r,k] / s), -448, 448))     (FP32 division)
value[r,k]    = E4M3FN(code[r,k]) * multiplier[r]
```

The stored FP32 word is the exact widening (low 16 bits zero), **not** the unrounded FP32
quotient. An all-zero row stores multiplier `+0.0`. Signed zero in the codes is preserved, both
for a negative-zero input and for a negative input rounded to zero. E4M3FN rounding breaks ties
toward the even code, and clamping excludes both NaN words. The FP8 layout and padding follow
[`row-scaled-k128-v1`](storage-layouts.md#row-scaled-k128-v1), with no additional tensor-global
scale. All base FP8 matrices have `K` divisible by 128 and aligned ends of the code planes.

### 3.3 Fused row order

- GDN `query_key_value_z`: `[query 2048, key 2048, value 4096, z 4096]` = `in_proj_qkv` rows then
  `in_proj_z` rows. Value heads stay in the checkpoint's grouped order (value head `h` uses
  query/key head `h / 2`), the order `gated_delta_net` expects.
- GDN `a_b_projection`: `[a 32, b 32]`, the input of `gdn_gating_packed`.
- attention `query_key_gate_value`: `[query 4096, key 512, gate 4096, value 512]`. Each of the 16
  heads of the source `q_proj` stores `[query 256, gate 256]`; query row `256 h + d` is `q_proj`
  row `512 h + d` and gate row `256 h + d` is `q_proj` row `512 h + 256 + d`. Row multipliers move
  with their rows.
- indexer: `index_query` is `index_qk_proj` rows `[0,512)` (four heads of 128), `index_key` rows
  `[512,640)`.
- MoE `control` `[288,2048]`: router rows `0..255`, `shared_expert_gate` as row 256, positive-zero
  rows `257..287` (the `moe_route` contract).
- GDN convolution: tap-major `[4,8192]` (`causal_conv1d_silu` reads `weight[tap * C + c]`).
- PLE convolution: taps fastest `[8192,4]` (`ple_inject` reads `conv[c * 4 + tap]`).

### 3.4 Stored-scale MSE NVFP4 experts

The converter encodes each routed expert from the checkpoint's `mlp.experts.gate_up_proj`
`[256,1024,2048]` (gate rows `[0,512)`, then up) and `mlp.experts.down_proj` `[256,2048,512]`
with upstream ninfer's stored-scale MSE search (`stored_scale_mse`,
`tools/convert/qwen4_35b_a3b/rtn.py`). A matrix is one expert's fused gate|up, so gate and up
share one multiplier, or its down. For a matrix with FP32 values `x` and `amax = max |x|`:

```text
d          = FP32_rne(FP64(2688) / FP64(amax))        (1 for an all-zero matrix)
multiplier = FP32_rne(FP64(1) / FP64(d))              (stored in matrix_scales)
```

For each group of 16 consecutive columns, `t_j = |x_j * d|` in FP64 (exact). An all-zero group
stores scale word 0 and codes 0. Otherwise, for every E4M3FN word `w` in `1..126` with value `s`,
each `t_j` takes the nearest E2M1 magnitude `m(c_j)` of `t_j / s`, decided by exact FP64
comparison of `t_j` with the midpoints between magnitudes times `s`, ties to the even code; the
error is `sum_j (t_j - m(c_j) * s)^2` in FP64, accumulated in column order `j = 0..15`. The group
stores the word with the smallest error, the smallest word on ties, and codes `c_j | 8` when
`x_j` has its sign bit set. A decoded value is `E2M1(code) * E4M3FN(word) * multiplier`.
For the same BF16 source, routed expert words must match the upstream Qwen4 RTN converter,
which also sums in column order. Upstream's separate generic
`tools/convert/quantization/stored_scale.py` sums the 16 errors in another order, so that
implementation can differ when two scale words have nonzero errors equal up to summation rounding.

The CPU implementation caches the squared errors per represented BF16 magnitude in each matrix,
but evaluates all 126 scales and accumulates the FP64 errors in the specified order.

## 4. Object order and frontend resources

Objects are written in this order:

1. the six frontend resources: `frontend/tokenizer.json`, `frontend/tokenizer_config.json`,
   `frontend/chat_template.jinja`, `frontend/generation_config.json`,
   `frontend/preprocessor_config.json`, `frontend/video_preprocessor_config.json` (raw source
   bytes). The first three come from the checkpoint's `tokenizer-compat/` directory (the
   Hugging Face tokenizer files and Jinja template); the remaining three come from the
   checkpoint root. The token domain is `[0,248077)`; extra embedding/head rows are not in
   the sampling domain;
2. `text/token_embedding`;
3. layers `0..39` (Section 5);
4. `text/final_hyper_connection/{norm,down,up}`;
5. `text/output_head`;
6. the routed-expert objects (Section 6).

Readers bind by name. Object names contain no format spelling.

## 5. Layer inventory

Every layer `l` emits, in order: on layer 1 only the PLE objects (5.2); the mixer
hyper-connection (5.1, prefix `mixer_hyper_connection`); the GDN (5.3) or QSA (5.4) objects; the
MoE hyper-connection (5.1, prefix `moe_hyper_connection`); the MoE objects (5.5).

### 5.1 Hyper-connection

| Object `text/layers/{l}/{prefix}/...` | Shape | Format | Source `model.language_model.layers.{l}.{attn,mlp}_hyper_connection.` |
|---|---|---|---|
| `norm` | `[8192]` | `BF16` | `hc_norm.weight` |
| `down` | `[256,8192]` | `F8E4M3_ROW_F32S` | `input_mix_weight_down.weight` |
| `up` | `[8192,256]` | `F8E4M3_ROW_F32S` | `input_mix_weight_up.weight` |
| `write` | `[4,8192]` | `BF16` | `block_inject_weight.weight` |

`text/final_hyper_connection/{norm,down,up}` come from `model.language_model.hyper_connection_mixer` and have no `write`.

### 5.2 PLE (layer 1)

| Object `text/layers/1/ple/...` | Shape | Format | Source `...layers.1.ple.` |
|---|---|---|---|
| `key_projection` | `[8192,2048]` | `BF16` | `key_proj.weight` |
| `value_projection` | `[2048,2048]` | `BF16` | `value_proj.weight` |
| `key_norm` | `[8192]` | `BF16` | `norm_key.weight` |
| `query_norm` | `[8192]` | `BF16` | `norm_query.weight` |
| `conv_norm` | `[8192]` | `BF16` | `norm_conv.weight` |
| `convolution` | `[8192,4]` | `BF16` | `conv1d.weight` `[8192,1,4]` |
| `ngram_hash_multipliers` | `[3,2]` | `I32` | `ple_embedding.layer_multipliers` (int64 `[3]`) |
| `ngram_head_offsets` | `[16,2]` | `I32` | `ple_embedding.ngram_heads_offsets` (int64 `[16]`) |
| `ngram_head_sizes` | `[16,2]` | `I32` | `ple_embedding.ngram_heads_vocab_sizes` (int64 `[16]`) |

Each int64 constant is stored as its exact little-endian word pair: element `[i,0]` is the low and
`[i,1]` the high 32 bits, so the payload is byte-identical to the source int64 array.

### 5.3 GDN layer

| Object `text/layers/{l}/gdn/...` | Shape | Format | Source `...layers.{l}.linear_attn.` |
|---|---|---|---|
| `query_key_value_z` | `[12288,2048]` | FP8 | `in_proj_qkv.weight`, `in_proj_z.weight` |
| `convolution` | `[4,8192]` | `BF16` | `conv1d.weight` |
| `a_b_projection` | `[64,2048]` | `BF16` | `in_proj_a.weight`, `in_proj_b.weight` |
| `a_log` | `[32]` | `FP32` | `A_log` |
| `dt_bias` | `[32]` | `FP32` | `dt_bias` |
| `norm` | `[128]` | `BF16` | `norm.weight` |
| `output` | `[2048,4096]` | FP8 | `out_proj.weight` |

### 5.4 QSA layer

| Object `text/layers/{l}/attention/...` | Shape | Format | Source `...layers.{l}.self_attn.` |
|---|---|---|---|
| `query_key_gate_value` | `[9216,2048]` | FP8 | `q_proj.weight`, `k_proj.weight`, `v_proj.weight` |
| `query_norm` | `[256]` | `BF16` | `q_norm.weight` |
| `key_norm` | `[256]` | `BF16` | `k_norm.weight` |
| `index_query` | `[512,2048]` | `BF16` | `indexer.index_qk_proj.weight` |
| `index_key` | `[128,2048]` | `BF16` | `indexer.index_qk_proj.weight` |
| `index_query_norm` | `[128]` | `BF16` | `indexer.q_layernorm.weight` |
| `index_key_norm` | `[128]` | `BF16` | `indexer.k_layernorm.weight` |
| `output` | `[2048,4096]` | FP8 | `o_proj.weight` |

### 5.5 MoE

| Object `text/layers/{l}/moe/...` | Shape | Format | Source `...layers.{l}.mlp.` |
|---|---|---|---|
| `control` | `[288,2048]` | `BF16` | `gate.weight`, `shared_expert_gate.weight` |
| `shared_gate` | `[512,2048]` | FP8 | `shared_expert.gate_proj.weight` |
| `shared_up` | `[512,2048]` | FP8 | `shared_expert.up_proj.weight` |
| `shared_down` | `[2048,512]` | FP8 | `shared_expert.down_proj.weight` |

The shared expert row multipliers carry the whole scale. The consumer uses `[1,1,1]` for its
additional matrix multipliers; the artifact does not store that triple.

## 6. Routed experts

| Object | Shape | Format |
|---|---|---|
| `text/routed_experts/records` | `[10240,2048,512]` | `E2M1G16_E4M3FN` / `moe-expert-tiles-v1` |
| `text/routed_experts/matrix_scales` | `[40,256,3]` | `FP32` |

- Record `256 l + e` is expert `e` of layer `l`, 1,769,472 bytes in the
  [`moe-expert-tiles-v1`](storage-layouts.md#moe-expert-tiles-v1) byte order. Each record has
  512 gate|up chunks and 256 down chunks. There is no codec map; every record uses E2M1 G16.
- `matrix_scales[l,e,m]` is the contiguous little-endian FP32 multiplier of matrix `m`
  (0 gate, 1 up, 2 down) of expert `(l,e)` from Section 3.4. Gate and up must have identical
  words, and all three entries must be finite and strictly positive. A layer's `[256,3]` view
  starts at a multiple of 3,072 bytes relative to this tensor's start.
- The routed-record tensor has 18,119,393,280 bytes. A binder should retain the file range,
  not materialize this tensor as a dense allocation; records have no load-time conversion.

## 7. Inventory summary

| Component | Objects |
|---|---:|
| frontend resources | 6 |
| embedding and head | 2 |
| hyper-connections (`2 x 40 x 4 + 3`) | 323 |
| PLE | 9 |
| GDN layers (`30 x 7`) | 210 |
| QSA layers (`10 x 8`) | 80 |
| MoE control and shared expert (`40 x 4`) | 160 |
| routed experts | 2 |
| total | 792 (786 tensors, 6 resources) |

## 8. Conversion and validation

Use the local original BF16 checkpoint (qualified snapshot `c93e56b88723044caa5fb44d752795e41f7a0cc8`)
and explicit artifact paths. `--quant rtn` is the supported AMD recipe; upstream's GPTQ study
input mode and private calibration data are not part of conversion. The local Qwen4 Python 3.11
environment uses CPU PyTorch 2.15, NumPy and safetensors; reference tools use Transformers
5.27.1 with `qwen4_moe`. From the repository root:

```bash
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY=/ssdpool2nvme/local_llm/.venv-qwen4-py311/bin/python
MODELS=/ssdpool2nvme/local_llm/models
MODEL=$MODELS/qwen4-35b-a3b-bf16
OUT=$MODELS/qwen4-35b-a3b-r9700/qwen4-35b-a3b-nvfp4-fp8.ninfer
mkdir -p "$(dirname "$OUT")"
"$PY" -m tools.convert.qwen4_35b_a3b.convert --quant rtn --model "$MODEL" --out "$OUT"
"$PY" -m tools.convert.qwen4_35b_a3b.convert --quant rtn --model "$MODEL" --out "$OUT" --validate-only
```

The CPU-only converter checks the fixed text config, tokenizer domain, source tensor presence and
dtypes, and routed bank shapes. It writes in directory order and quantizes one routed layer at a
time. The output must not exist. The common writer stages the file and publishes it atomically
without replacing an existing artifact. A final artifact is published before it is re-read;
require a passing conversion receipt, not only the presence of the file.

Both the post-write check and `--validate-only` require the complete ordered directory and re-read
all 792 objects:

- Resources and direct BF16/FP32/I32 tensors must match the source bytes or the specified exact
  transforms, with partitions and transposes checked by explicit index formulas.
- All FP8 rows must match an independent NumPy round-to-nearest oracle, including the exact
  FP32 multiplier words and the row ordering in Section 3.3. Three sampled rows per FP8 matrix
  are decoded in FP64 and their relative error against the source is reported.
- Every routed record is decoded using its byte address formulas and checked for invalid scale
  words. Every matrix multiplier must match an independent FP64-division oracle; one
  deterministic row of each gate, up and down matrix must match the exhaustive NumPy search over
  all scales and all E2M1 magnitudes, word for word. The report includes relative error against
  the BF16 source for that panel. This is not an exhaustive comparison of every routed code.

`<out>.conversion.json` records the RTN recipe, source path and safetensors-index SHA-256,
converter environment, inventory and byte summaries, timings, peak RSS and validation result.
`--validate-only` writes `<out>.validation.json` without rewriting the artifact.

## 9. Binding requirements

The C++ binder requires the exact model and weights IDs and closes the inventory by name,
format, layout and shape before device allocation. It requires the Qwen4 template SHA-256
`33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0` and an exact tokenizer
ID domain of `[0,248077)`. Dense FP8 uses the existing FP32-scale view, requires exact widenings
of nonnegative finite BF16 scale words, and rejects both E4M3FN NaN codes (`0x7f`, `0xff`).

The BF16 embedding, including the DFlash mask row, is held in device-mapped pinned host memory
owned by the loaded model. The remaining dense weights and routed multiplier table are device
tensors. The routed bank is a streamable range on a retained direct-I/O descriptor to the
original file, independent of later pathname changes. Binding checks the range geometry and
separate multipliers without reading the routed records. The n-gram hash constants are host
words for comparison with the external table header. No runtime repack is permitted.

The `ninfer_qwen4_bind_real_test` CTest binds both artifacts. Set `NINFER_QWEN4_35B_A3B_WEIGHTS`
to the base path and `NINFER_QWEN4_35B_A3B_DFLASH_WEIGHTS` to the companion bundle path, and
run under the shared GPU lock. The `ninfer_qwen4_bind_host_test` CTest checks partial companion
rejection without a GPU or external artifacts.

The Program streams each routed record into a fixed startup slot through bounded aligned
ordinary-RAM staging. Automatic KV capacity keeps every expert in VRAM and reserves headroom
beside the full runtime and graphs; if one complete context cannot fit it fails explicitly.
An explicit pool may require a fixed, mapped pinned-host tail. The
[placement-prior generator](../../tools/convert/qwen4_35b_a3b/generate_expert_placement_prior.py)
produces the C++ route-count ranking: choose the coldest records first, breaking ties by record
order. Its output is placement policy, not part of the artifact. There is no full host mirror,
expert eviction or per-round refill. Mapped allocations share the driver's GTT budget with the
embedding, transfer staging and KV RAM; startup does not silently shrink these allocations.
The external [n-gram table](qwen4-35b-a3b-ngram-table.md) is required for execution and checked
against the bound hash geometry. Its optional ordinary-RAM subset is not part of expert or KV
placement. Keep the artifact and table immutable for the lifetime of the Engine.

## 10. Optional causal DFlash2 companion

`qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer` retains the base identity `qwen4-35b-a3b/nvfp4-fp8`.
It holds all 792 base objects in order with byte-identical payloads, followed by 66 tensors
in the `dflash/` namespace (32 NVFP4 matrices and 34 BF16 tensors), for 858 objects total.
The target embedding and full FP8 head are shared; neither is duplicated. The companion is
all-or-nothing at binding, including validation of E4M3FN scale words and strictly positive,
finite FP32 matrix divisors before materialization. Validation is required even with speculation
off; drafter device weights and fixed state are loaded only when enabled. CLI and server use a
companion sentinel to choose the default, not as proof of a valid namespace.

The drafter has five causal sliding-attention layers, width 2048, MLP width 6144,
16 query and two KV heads of width 128, a 2048-token window, full-head NeoX RoPE with theta `1e7`,
and plain RMSNorm weights with epsilon `1e-6`. Its block width is eight and mask token ID is
248077. In source layer order `[19, 23, 27, 31, 35]` (zero-based), take the **next** layer's
mixer hyper-connection read, before its mixer, and concatenate the five features. The grouped
dynamic convolutions have two taps, two phases and groups of 16 channels. The selector uses
rank 256, top-16 and BF16 predecessor and successor codebooks.

The table gives directory order: the two non-layer entries first, then the layer entries in
order for `i = 0..4`, then the final norm and selector. NVFP4 matrices use
[`blockscale-k16-m128x4-v1`](storage-layouts.md#blockscale-k16-m128x4-v1); BF16 uses
`contiguous-le-v1`.

| Object under `dflash/` | Shape and stored order | Format |
|---|---|---|
| `feature_projection` | `[2048,10240]` | NVFP4 |
| `context_norm` | `[2048]` | BF16 |
| `layers/i/input_norm` | `[2048]` | BF16 |
| `layers/i/attention/query_key_value` | `[2560,2048]`: query 2048, key 256, value 256 rows | NVFP4 |
| `layers/i/attention/query_norm`, `key_norm` | `[128]` each | BF16 |
| `layers/i/attention/output` | `[2048,2048]` | NVFP4 |
| `layers/i/attention_conv/base_kernel` | `[2048,2,2]`; checkpoint `[2,2,2048]` bytes, channel fastest | BF16 |
| `layers/i/attention_conv/kernel_projection` | `[512,2048]` | NVFP4 |
| `layers/i/post_attention_norm` | `[2048]` | BF16 |
| `layers/i/mlp/gate_up` | `[12288,2048]`: gate then up | NVFP4 |
| `layers/i/mlp/down` | `[2048,6144]` | NVFP4 |
| `layers/i/mlp_conv/base_kernel` | `[2048,2,2]`; checkpoint `[2,2,2048]` bytes, channel fastest | BF16 |
| `layers/i/mlp_conv/kernel_projection` | `[512,2048]` | NVFP4 |
| `final_norm` | `[2048]` | BF16 |
| `selector/hidden_projection` | `[256,2048]` | NVFP4 |
| `selector/predecessor_codebook`, `selector/successor_codebook` | `[256,248320]` each; checkpoint `[248320,256]` bytes, rank fastest | BF16 |

The companion encoder is `DFLASH2_NVFP4_MAXABS_TWOLEVEL_V2`, not the routed-expert MSE recipe.
It widens BF16 to FP32 and quantizes each fused matrix as a whole. The divisor is 1 for a zero
matrix; otherwise it uses PyTorch CPU's FP32 `2688.0 / amax` scalar-tensor operation (rounded
reciprocal then multiply, clamped below by FP32's smallest positive normal). Each G16 scale is
`E4M3FN_rne(clamp(group_amax * divisor / 6, 0, 448))`, with FP32 math. Codes take the nearest
E2M1 magnitude of `x * divisor / decoded_scale` (denominator 1 when the scale is zero), ties
to the smaller magnitude, and sign set for a negative normalized value. The represented weight
is `E2M1(code) * E4M3FN(scale) / divisor`. There is no activation divisor in the artifact.
Direct BF16 objects preserve their source words in source byte order, not a transpose.

Run from the repository root with the CPU Python environment in Section 8:

```bash
"$PY" -m tools.convert.qwen4_35b_a3b.dflash \
  --base-artifact "$OUT" \
  --dflash-model "$MODELS/qwen4-35b-a3b-dflash2" \
  --out "$MODELS/qwen4-35b-a3b-r9700/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer"
```

The converter checks the canonical AMD base directory, the drafter config and all 81 source
names, shapes and dtypes before writing. It stages `<out>.conversion.json` before conversion,
then publishes the bundle followed by the receipt. Each publication is atomic and refuses to
replace an existing path, including a symlink. If receipt publication fails after the bundle is
published, resolve the receipt-path problem and rerun the command with `--receipt-only`. This
checks the existing bundle against both inputs and publishes only the missing receipt.

Use `--validate-only` with the same paths for a read-only check, whether or not a receipt exists.
It checks the ordered companion directory and compares every base and companion payload byte
against the base artifact and an independent mapping and encoding of the drafter checkpoint.

## 11. Optional MTP companion

The checkpoint's `mtp.*` tensors (31, one attention layer with its own experts) can be appended to
a base or DFlash artifact as 29 objects in the `mtp/` namespace, 508,546,560 payload bytes. The
identity and every existing object and payload byte stay as they are. The companion is
all-or-nothing at binding and is validated even when unused; device weights are loaded only with
`--spec mtp`.

| Objects under `mtp/` | Shape | Format |
|---|---|---|
| `hidden_norm` | `[8192]` | BF16 |
| `embedding_norm` | `[2048]` | BF16 |
| `hidden_projection`, `embedding_projection` | `[2048,2048]` | FP8 rows |
| `layer/mixer_hyper_connection/*`, `layer/moe_hyper_connection/*` | as a trunk layer | as a trunk layer |
| `layer/attention/*` | as a trunk QSA layer | as a trunk QSA layer |
| `layer/moe/{control,shared_gate,shared_up,shared_down}` | as a trunk layer | as a trunk layer |
| `final_hyper_connection/{norm,down,up}` | as the trunk's final mixer | as the trunk's final mixer |
| `routed_experts/records` | `[256,2048,512]` | NVFP4 expert tiles |
| `routed_experts/matrix_scales` | `[1,256,3]` | FP32 |

The encodings are the trunk's: FP8 row RTN for projections, stored-scale MSE NVFP4 for the routed
experts, exact BF16 words for norms and controls. The layer has no per-layer embedding.

```bash
"$PY" -m tools.convert.qwen4_35b_a3b.mtp \
  --base-artifact "$MODELS/qwen4-35b-a3b-r9700/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer" \
  --mtp-model "$MODELS/qwen4-35b-a3b-bf16" \
  --out "$MODELS/qwen4-35b-a3b-r9700/qwen4-35b-a3b-nvfp4-fp8-dflash-mtp.ninfer"
```

`--mtp-model` is a checkpoint directory with `model.safetensors.index.json`, or one safetensors
file that holds the `mtp.*` tensors. The converter checks names, shapes and dtypes first, writes
to a new path and re-reads the result: base payloads against the base, MTP payloads against what
it encoded.
