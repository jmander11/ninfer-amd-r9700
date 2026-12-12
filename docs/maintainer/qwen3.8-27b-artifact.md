# Qwen3.8-27B R9700 artifact

The Qwen3.8-27B target owns 1,124 ordered objects: six exact frontend resources and 1,118 tensors. During migration it admits explicit base evaluation identities under target key `qwen3_8_27b_r9700`: the all-W8 `r9700-int-candidate`, all-Q4 `r9700-q4g64-n16k16-eval`, and mixed `r9700-q4-w8-n16k16-eval`. The same-format `r9700-q4-w8-mse-n16k16-eval` retains that mixed plan and changes only its source-derived scale objective. `r9700-w8-bf16-embed-eval` retains all-W8 matrices except for a direct source-BF16 token embedding, and `r9700-w8-bf16-attn-vo-eval`, which restores the complete full-attention gate/value and output Q5 role family. None is a final recipe selection. `r9700-w8-bf16-attn-qk-eval` restores query/key in all 16 full-attention layers, while `r9700-w8-bf16-gdn-qk-eval` restores GDN query/key in all 48 GDN layers. The same-size `r9700-w8g32-mse-eval` retains the all-W8 layout and runtime while selecting each stored FP16 group scale by a deterministic source-only decoded-weight SSE objective. The four-role FP8 base and registered DFlash companions are described below.

Fixed Q4/FP8-capped base evaluation identities use the target-owned shared `src/targets/qwen3_8_27b/impl/load/fp8_capped_selection.inc` inventory:

| `r9700-q4-fp8-…-n16k16-eval` suffix | FP8 projections | Count |
|---|---|---:|
| `early-attention` | attention QK/GV at layers3,7,11,15,19,23 | 12 |
| `all-attention` | all attention QK/GV | 32 |
| `attention-gdn` | all attention QK/GV and all GDN QK | 80 |
| `selective-cap` | selective's15 BF16 plus11 FP8 protections, all capped at FP8 | 26 |
| `default-protected` | early-attention plus attention output3/7 and GDN output4; default NVIDIA large-projection protection locations | 15 |
| `output-only` | attention output3/7 and GDN output4 | 3 |
| `selective-no-late-mlp` | selective-cap minus gate/up and down62/63 | 22 |

All other matrices retain the all-Q4 inventory, including embedding/output head, Vision, MTP, and draft shortlist. Existing direct norm/control/state tensors are unchanged; the cap is not a change to persistent state semantics. There is no DFlash payload in these base identities; selective-cap's separately registered companion is described below. Binding requires the exact per-identity format inventory, not arbitrary format overrides. FP8 GDN output uses an explicit layer-indexed prepared Linear slot, like other selected projections.

`python3.11 -m tools.convert.qwen3_8_27b_r9700.convert_fp8_capped` accepts explicit `--recipe`, `--base`, `--four-role`, `--selective`, `--model`, and create-only `--out`. It copies represented bytes from validated Q4/FP8 donor inventories; the three SelectiveCap output matrices absent from FP8 donors are encoded from original BF16 source with the existing row-scaled codec. The adjacent conversion receipt records every payload hash and origin. `--validate PATH` checks the complete identity, inventory, and readback hashes. Registration is evaluation support, not promotion. For a protection subset already represented in an existing capped artifact, use `--capped-donor PATH` instead of `--four-role`, `--selective`, and `--model`. Every selected FP8 payload copies exactly from that validated donor; every other object copies exactly from `--base`. No source encoding or dependency installation is needed.

Endpoint ablations are six explicit evaluation identities in `fp8_endpoint_selection.inc`: `r9700-q4-fp8-{selective-cap|selective-no-late-mlp}-{embed|head|endpoints}-w8-n16k16-eval`. They retain the matching 26/22-projection FP8 base and replace only embedding, output head, or both with W8G32/FP16-scale payloads. Embedding uses `row-split-k128-v1`; head uses `r9700-w8g32-n16-k16-v1`. Each replacement adds 675,430,400 bytes. No DFlash is attached. `python3.11 -m tools.convert.qwen3_8_27b_r9700.compose_fp8_endpoints --recipe ID --base BASE --donor DONOR --out NEW` requires the matching capped base and the registered selective-protected tiled-head DFlash donor. It copies represented payloads exactly, validates inventories, and reads back the complete output against its conversion receipt. `--validate PATH` repeats that check when needed. These identities do not promote a recipe.

### Token embedding placement

Every profile binds `text/token_embedding` with `TensorPlacement::MappedHost`: the binder plans it into one pinned host backing (not the device arena), and the materializer fills it from the same direct-I/O staging slots as device tensors and requires its device address to equal its host address. The load summary reports it as `mapped_host_bytes` (CLI `weight pinned host`, `server_start.artifact.mapped_host_bytes`); the freed VRAM (675,430,400 bytes for the Q4G64 table, 1,350,860,800 for W8G32) goes to the automatic KV pool. `text/output_head` and all other tensors stay in VRAM. A quantized table is stored `row-split-k128-v1`, so one row is a contiguous run of codes (2,560 bytes for Q4G64) and of FP16 scales (160 bytes); there is no runtime repacking. `convert_lq4` writes the embedding in that layout (an exact permutation of the base's N16K16 table), and `transcode_embedding_rows.py` revises an existing artifact.

The table is only row-gathered, through two routes with bit-identical results (`hip_bfloat16(code * fp16 scale)`, or the stored BF16 value):

- Generated tokens (ordinary decode, DFlash/MTP verify, the DFlash drafter block, MTP draft and bridge steps, and the final MTP prefill column that holds the sampled token) have device-only ids inside captured Device Graphs, so `ops::embedding` reads their rows in place through the table's fixed unified address. At most a few dozen rows are read per round.
- Prompt tokens are known on the host. Reading rows in place over PCIe cost 1.0% of C1 8K prefill when the table was N16K16-tiled (one 8-byte word per 128-byte line). Instead the Program-owned `PromptEmbeddingStaging` gathers a prefill window's distinct rows on the host (`ops::stage_embedding_rows`, into a compact table of the same format plus one I32 slot per token), copies that image on the load stream into a fixed device region sized for `min(prefill_chunk, max_context) + 1` ids, and `ops::embedding` gathers the chunk and the shifted MTP window from it. After a chunk is enqueued, and while it runs, the host stages the next window of the same prompt and starts its copy behind the chunk's reads (an event recorded after the last staged read), so only a prompt's first chunk stages synchronously. A chunk reuses the staged image only if its window is a prefix of the staged ids.

### Selected local compact deployment

The admitted production deployment is the LQ4 Text recipe `r9700-lq4` (below, GPTQ conversion), installed under `/path/to/models/qwen3.8-27b-r9700-lq4/` and named by `.env.example`/`compose.yaml`. Its conversion base, the Q4 selective-cap DFlash2 companion `r9700-q4-fp8-selective-cap-n16k16-dflash2-q4-eval` (17,002,543,616 bytes), remains installed under `/path/to/models/qwen3.8-27b-r9700-q4-fp8-selective-cap/`, with exact identity as filename stem after `qwen3.8-27b-`; the companion-free selective-cap base and the donors below were deleted as superseded (2026-09-28) and are recreated only with the commands below. The adjacent README records executable creation/build/run commands; conversion receipts retain source paths and every payload origin/hash. Selection changes no stored bytes, and does not rename the provisional identities or waive BF16-source gates.

Creation uses `convert_fp8_capped --recipe r9700-q4-fp8-selective-cap-n16k16-eval` with `out/qwen3.8-27b-r9700-q4g64-n16k16-eval.ninfer` as base, `out/qwen3.8-27b-r9700-q4g64-f8e4m3-four-role-n16k16-eval.ninfer` as four-role donor, `out/qwen3.8-27b-r9700-q4-selective-protected-n16k16-eval.ninfer` as selective donor, and `/path/to/models/qwen3.8-27b-bf16` as source. The companion uses `compose_fp8_capped_dflash` with that base and the installed selective-protected tiled-head Q4 DFlash donor described below. Outputs are create-only; do not reconvert on installation.

Execution is uniform Q4 A8 (`NINFER_R9700_Q4_PREFILL_A4_FAMILIES=0`) for every Q4 call, including large prefill, ordinary decode and small speculative verify. Protected FP8 projections remain FP8. This is a compile-time execution policy, not an artifact recipe or a runtime flag; the nonzero mixed prefill A4 families remain evaluators. The current build/run configuration is G16, dense, chunk2048, W8 activation bits8; see `docs/performance.md` for quality tradeoffs and delivery evidence.

### LQ4 Text recipe

`r9700-lq4` (profile `R9700Lq4`, 16,752,796,160 bytes; admitted 2026-09-27, output head added 2026-09-28, protections reduced to 21 on 2026-09-30, see `docs/performance.md`) is the selective-cap DFlash2 companion with every Text-layer projection outside its 21 FP8 protections, and the target output head (248320 x 5120), re-encoded from the original BF16 checkpoint as `LQ4` in `r9700-lq4-n16k64-v1` (see `tensor-formats.md`), including GDN value_z.

The protections are the `R9700Lq4` entries of `fp8_capped_selection.inc`, read by both the binder and the converter: the 5090 NVFP4 reference's BF16 set (attention query/key and gate/value at layers 3, 7, 11, 15, 19 and 23, attention output 3 and 7, GDN output 4) plus attention query/key and gate/value at layers 27, 31 and 51, kept as FP8 pairs so each layer's input projections share one route. They, the embedding, draft head, MTP, DFlash2 companion, Vision and resources are copied byte-exact from the base; the base's other five FP8 matrices (attention output 11, MLP gate/up and down at layers 62 and 63) are re-encoded like every other projection.

MLP gate/up rows are stored gate/up interleaved in 16-row tiles (stored row `16 b + i` is gate feature `8 b + i` for `i < 8`, else up feature `8 b + i - 8`) so the projection publishes the SiLU-gated activation directly; no other object is permuted. The head runs through the `ops::linear` LQ4 route at every width.

The LQ4 words except attention query/key are GPTQ-rounded: the BF16 reference (`tools/reference/qwen3_8_27b_bf16`) evaluates 128 calibration sequences of 2048 tokens layer-major, in lock-step with the object order, and each projection is rounded column-sequentially against its inputs' second moments (`lq4_codec.Calibration`; mean-diagonal damping 0.3 for MLP down, 0.1 otherwise, chosen on held-out calibration sequences); the output head is rounded the same way against the second moment of the final-RMSNorm output (damping 0.1). Attention gate/value and output joined on 2026-09-28; attention query/key keeps independent rounding: GPTQ there failed 8K multikey NIAH (5/10 sampled runs). The calibration set (`calibration_corpus.py`) is 64 windows of rendered opencode sessions, 20 of OpenWebUI conversations, 28 of llama.cpp sources and 16 of news text; no window shares a 32-token span with the PPL corpora, and its manifest records every input file. Conversion needs the GPU (~45 min), is create-only, and validates its readback; the installed file is `/path/to/models/qwen3.8-27b-r9700-lq4/qwen3.8-27b-r9700-lq4.ninfer`.

```bash
python3.11 -m tools.convert.qwen3_8_27b_r9700.convert_lq4 \
  --base <qwen3.8-27b-r9700-q4-fp8-selective-cap-n16k16-dflash2-q4-eval.ninfer> \
  --model /path/to/models/qwen3.8-27b-bf16 \
  --calibration /path/to/models/qwen3.8-27b-calibration/calibration-usage-128x2048.ids \
  --out <new.ninfer>
```

`--reuse-layers <existing r9700-lq4.ninfer>` copies each Text-layer object byte-exact from an artifact of the same calibration and damping whose receipt records the same rounding (GPTQ or independent) for it (digests checked against that receipt); the calibration pass, the head and any object whose rounding changed are encoded afresh.

LQ4 Linears run per-token E4M3 activations: prefill a 256-token x 128-row FP8 WMMA GEMM with the group scale folded into the decoded weight bytes, verification widths a small-T WMMA kernel, one token an FP8 dot4 GEMV. Quality and speed evidence are in `docs/performance.md`.

`r9700-lq4-vision-bf16` is the accurate Vision recipe on the admitted LQ4 Text weights. It preserves every object outside the 111 Vision matrices byte-exact from an explicit `r9700-lq4` artifact, including Text's 21 FP8 protections, MTP, DFlash2 and frontend resources. The 111 Vision matrices contain exact original BF16 source words; the 222 direct Vision controls remain unchanged. Select this artifact explicitly for image/video inference. There is no runtime dtype selector or weight repacking.

```bash
python3.11 -m tools.convert.qwen3_8_27b_r9700.convert_vision_bf16 \
  --base /explicit/r9700-lq4.ninfer \
  --model /path/to/models/qwen3.8-27b-bf16 \
  --out /explicit/fresh-r9700-lq4-vision-bf16.ninfer
```

Conversion is CPU-only and create-only. It validates the full 18-shard BF16 source and the base signatures, then verifies the output directory, digests and every preserved payload. The adjacent `.conversion.json` records the selected source/base and copied/re-encoded objects. Tensor payload grows by 640.30 MiB versus Q4 Vision. Vision-disabled materialization plans remain identical: no Vision matrices are placed on the GPU. With Vision enabled, this consumes the additional weight memory but eliminates the Q4 activation workspace; other Vision buffers are unchanged. Automatic KV sizing uses the remaining budget, so Vision-enabled cache capacity decreases with the larger fixed weight allocation.

The seven Vision Linear shapes use cooperatively staged BF16 operands, one WMMA contraction per K16 and FP32 accumulation, with one final BF16 output cast. A measured fixed-shape/width dispatch selects 32x32/K64 or 64x64/K64 tiles. Other BF16 shapes and two-byte-offset dense views retain the ordinary route. The independent FP64 oracle evaluates the complete dot from represented BF16 operands; no staging casts are copied. The public qualifier covers all seven shapes, token/row/K tails, both tile families, graph replay, NaN propagation and legal unaligned views. Device memory, initialization and race checks pass.

R9700/ROCm 10 qualification on 2026-10-18 uses direct native/source comparisons, exact source-weight checks, all local Op oracles, the chart/natural-image/short-video/multi-image/temporal-video fixtures, and HTTP answer checks. Final embeddings must satisfy relative L2 at most 5% and cosine at least 0.999. CPU attention references now evaluate the complete FP64 formula before the schedule's explicit BF16 boundary; local attention checks retain FP64 output. Comparing two BF16 SDPA implementations had incorrectly flagged a low-activity feature despite the native result passing the mathematical oracle. No numerical criterion was relaxed.

All 2,826 boundaries across six media items pass. Final native embedding errors are:

| Fixture | Source mathematical schedule L2 | Direct Hugging Face BF16 L2 |
|---|---:|---:|
| chart | 1.76% | 2.34% |
| natural image | 2.53% | 4.10% |
| short video | 1.99% | 1.66% |
| comparison image 1 | 3.46% | 4.07% |
| comparison image 2 | 1.87% | 3.11% |
| temporal video, 4400 patches | 1.90% | 3.87% |

Every final cosine exceeds 0.999 for both comparisons. The mathematical schedule uses source weights, explicit BF16 Op boundaries and FP64 attention; the direct Hugging Face result independently checks its library arithmetic. The stable artifact's 1,190 payloads are byte-identical to the evaluated artifact, and final native chart captures agree byte-exact after registering the stable identity.

Full BF16 was selected over the W8 prototype and a 28-BF16/83-W8 mixed recipe. W8 failed source-weight column and natural-image final gates. The mixed recipe reduces additional storage to 350.73 MiB but takes about 67 ms per chart/natural Vision encode versus BF16's 35–36 ms, with greater source drift. Losing prototype registrations, converters and kernel challengers were removed. On balanced ABBA measurements with driver `auto`, chart Vision encode is 31.49 ms for Q4 and 35.50 ms for BF16. Paired HTTP first-token medians are chart 303.64 → 308.63 ms and natural image 297.59 → 301.10 ms (C1, 8192 context/KV, chunk 128, greedy, no speculation/graphs/prefix reuse). Default DFlash, Device Graph and prefix-reuse serving also passes chart, natural-image, temporal and multi-image answer facts. The ABBA Text-only controls agree exactly. These are bounded fixture results, not a broad visual-task accuracy guarantee or a proof of global optimality. Evidence is retained under `profiles/vision-optimal-20261018/`.

`r9700-q4-selective-protected-n16k16-eval` is a separate source-derived evaluation base, not a production selection. It starts from the exact all-Q4 N16K16 artifact and replaces 28 physical objects: W8G32 token embedding/output head; BF16 attention query_key and gate_value at layers 3,7,11,15,19,23, attention output at 3,7, and GDN output at 4; row-scaled FP8 attention output at 11, query_key/gate_value at 27,31,51, and MLP gate_up/down at 62,63. All other objects, including draft-head shortlist/map, MTP and Vision, are copied byte-exact. Its file is 17,678,295,040 bytes; the tensor arena is 17,665,277,440 bytes, excluding runtime workspace and caches. Conversion is CPU-only and create-only:

```bash
python3 -m tools.convert.qwen3_8_27b_r9700.convert_selective_protected \
  --base out/qwen3.8-27b-r9700-q4g64-n16k16-eval.ninfer \
  --model /path/to/models/qwen3.8-27b-bf16 \
  --out out/qwen3.8-27b-r9700-q4-selective-protected-n16k16-eval.ninfer
```

`--validate-only` checks source metadata and projected inventory without writing. The adjacent `.conversion.json` records source/base provenance and copied/re-encoded object payloads; the converter's `validate(path, base, model)` reopens the completed output and verifies unchanged payloads against the base. Matched dense/G16 PPL evidence lives under `profiles/ppl/r9700-selective-protected-comparison-20260921`.

The current DFlash integration target is its canonical-Q4 companion, `r9700-q4-selective-protected-n16k16-dflash2-q4-eval`. It preserves 1,123 base object payloads byte-exact, losslessly permutes the output head's W8 codes and FP16 scales into `r9700-w8g32-n16-k16-v1`, and appends the existing 66-object DFlash plan: 32 Q4G64 matrices and 34 direct BF16 objects, including both model-specified selector codebooks. The projected tensor arena is 18,874,746,880 bytes. Only `canonical-q4g64` is admitted for this base; source-MSE companion recipes await acceptance evidence. The converter binds the selective base's conversion receipt to its exact artifact hash and never replaces the base.

```bash
python3.11 -m tools.convert.qwen3_8_27b_r9700.convert_dflash2_q4 \
  --base out/qwen3.8-27b-r9700-q4-selective-protected-n16k16-eval.ninfer \
  --dflash-model /path/to/models/qwen3.8-27b-dflash2 --preflight-only
```

Materialization uses the same arguments plus an explicit fresh `--out` and `--device cpu`. Registration is not a numerical, acceptance, graph, or performance qualification.

The output-head layout revision keeps that recipe identity and every represented weight value unchanged. The current binder requires the tiled head under this companion identity; it does not accept the superseded row-split head as a fallback. The selective base and unrelated evaluator identities are unchanged. An existing companion is migrated offline into a fresh path, never replaced:

```bash
python3.11 -m tools.convert.qwen3_8_27b_r9700.transcode_w8_head \
  --source /explicit/original-companion.ninfer --preflight-only
python3.11 -m tools.convert.qwen3_8_27b_r9700.transcode_w8_head \
  --source /explicit/original-companion.ninfer --output /explicit/fresh-tiled-companion.ninfer
```

This CPU-only transform needs NumPy but no source checkpoint or GPU. It copies all 1,189 non-head payloads unchanged, permutes only code bytes and exact scale words, and verifies every unchanged payload plus inverse-permuted head bytes. The adjacent create-only `.head-layout.json` records both artifact hashes and verification. The original artifact remains the input for retained old-build controls. One tiled head serves ordinary decoding, speculative verification, prefill and scoring; no second resident head or runtime repacking is permitted. Layout registration alone does not admit its execution paths or establish a whole-inference speed win.

The provisional tensor counts are 582 BF16, 96 FP32, one I32, and 439 W8G32. Conversion starts only from the complete official BF16 source. It uses the target-owned inventory and source recipe under `tools/convert/qwen3_8_27b_r9700`, validates checkpoint dimensions, all source tensors and shards, six exact frontend resource hashes, draft-head shortlist provenance, and every planned object before opening the output.

The optimized shortlist is not recipe-dependent: every registered identity stores `text/draft_head` as `Q4G64_F16S[131072,5120]` in `r9700-q4g64-n16-k16-v1`, with packed signed codes followed by FP16 G64 scales. Startup validates that exact object even when speculation is disabled and materializes it only for optimized MTP/DFlash. Materialization exposes the resident artifact planes directly to Linear; it does not repack weights. The execution-side activation boundary is compile-time A8G64 over represented BF16 input, not a second artifact format or runtime selector.

```bash
python3 -m tools.convert.qwen3_8_27b_r9700.build_draft_ranking \
  --corpus tools/ppl/corpus.ids \
  --out out/qwen3_8_27b_draft_ranking.i64

python3 -m tools.convert.qwen3_8_27b_r9700.convert \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3_8_27b_r9700_candidate.ninfer \
  --device cpu

python3 -m tools.convert.qwen3_8_27b_r9700.convert_w8_mse \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3.8-27b-r9700-w8g32-mse-eval.ninfer \
  --device cpu

python3 -m tools.convert.qwen3_8_27b_r9700.convert_q4 \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3_8_27b_r9700_q4_eval.ninfer \
  --device cpu

python3 -m tools.convert.qwen3_8_27b_r9700.convert_q4_w8 \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3_8_27b_r9700_q4_w8_eval.ninfer \
  --device cpu

python3 -m tools.convert.qwen3_8_27b_r9700.convert_q4_w8_mse \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3_8_27b_r9700_q4_w8_mse_eval.ninfer \
  --device cpu

python3 -m tools.convert.qwen3_8_27b_r9700.convert_w8_bf16_embedding \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3_8_27b_r9700_w8_bf16_embedding_eval.ninfer \
  --device cpu

python3 -m tools.convert.qwen3_8_27b_r9700.convert_w8_bf16_attention_qk \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3_8_27b_r9700_w8_bf16_attention_qk_eval.ninfer \
  --device cpu

python3 -m tools.convert.qwen3_8_27b_r9700.convert_w8_bf16_attention_vo \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3_8_27b_r9700_w8_bf16_attention_vo_eval.ninfer \
  --device cpu

python3 -m tools.convert.qwen3_8_27b_r9700.convert_w8_bf16_gdn_qk \
  --model /path/to/complete/Qwen3.8-27B-BF16 \
  --draft-ranking out/qwen3_8_27b_draft_ranking.i64 \
  --out out/qwen3_8_27b_r9700_w8_bf16_gdn_qk_eval.ninfer \
  --device cpu
```

The eight additional commands are registered evaluation-only lanes. `r9700-w8g32-mse-eval` uses the same 439 W8G32 tensor plan, 30,260,413,792 tensor bytes, 30,260,425,984-byte device arena, and projected 30,273,439,488-byte artifact as the baseline all-W8 identity. It refines only source-derived group scales and does not change runtime dispatch.

`r9700-q4g64-n16k16-eval` stores all 439 non-direct matrices as Q4G64: 15,159,801,760 tensor bytes, a 15,159,815,680-byte device arena, and a projected 15,172,829,184-byte complete artifact with the hash-qualified frontend resources. `r9700-q4-w8-n16k16-eval` keeps the 183 source-Q4 roles at Q4G64 and promotes all remaining 256 matrix roles to W8G32: 22,868,177,312 tensor bytes, a 22,868,191,232-byte device arena, and a projected 22,881,204,736-byte complete artifact.

`r9700-q4-w8-mse-n16k16-eval` has those exact formats, counts, layouts, and byte totals; both its Q4G64 and W8G32 groups use deterministic source-only MSE scale selection. That scale objective consumes no activation, draft-ranking/corpus-token, PPL, argmax, or GPU measurement input; the ordinary artifact-wide draft-head ranking preflight remains required.

The 439-W8G32 candidate occupies 30,260,413,792 tensor bytes. The W8/BF16-embedding evaluator stores 438 W8G32 matrices and the represented source-BF16 `text/token_embedding`: 31,452,349,792 tensor bytes, a 31,452,361,984-byte device arena, and a projected 31,465,375,488-byte complete artifact.

The attention query/key evaluator has 16 BF16 and 423 W8 matrices: 30,810,916,192 tensor bytes, a 30,810,928,384-byte device arena, and a projected 30,823,941,888-byte complete artifact; 2,475,068,160 bytes remain after default headroom. The attention value/output evaluator has 32 BF16 and 407 W8 matrices: 31,282,775,392 tensor bytes, a 31,282,787,584-byte device arena, and a projected 31,295,801,088-byte complete artifact. It leaves 2,003,208,960 bytes after the default 1 GiB sizing headroom on a 32 GiB R9700. The GDN-QK evaluator has 48 BF16 and 391 W8 matrices: 31,204,132,192 tensor bytes, a 31,204,144,384-byte device arena, and a projected 31,217,157,888-byte complete artifact; 2,081,852,160 bytes remain after default headroom. Q5/Q6 are reserved as fallbacks if native Q4 and W8 cannot satisfy quality and capacity together; they are not primary candidate formats. These are representation sizes, not speed, quality, or selection claims.

The first measured 8K comparison rejects all-Q4: its mean NLL increases by 0.1355 and 800 greedy positions flip relative to the BF16 scorer. All-W8 is much closer at +0.002053 mean NLL but still flips 90 greedy positions, and the short mixed-Q4/W8 result is already poor. A measured BF16 output head did not help: +0.002425 mean NLL and 92 flips, so that identity is rejected and no longer registered. The remaining source-Q6 role is the token embedding; unlike the final projection, it feeds every input through all 64 residual layers. The active BF16-embedding evaluator isolates that role while leaving `text/output_head` and all internal matrices W8. Restoring both vocabulary matrices would add another 1,191,936,000 resident bytes and leave only 641,698,560 bytes after the default 1 GiB sizing headroom on a 32 GiB R9700. That is smaller than the main 32K G32 cache payload alone (838,860,800 bytes), before MTP KV, fixed state, graphs, or workspace.

The attention value/output evaluator is independently runnable. It promotes all 16 full-attention gate/value and output pairs—the complete source-Q5 value/output family—rather than choosing layers without sensitivity evidence; query/key, every GDN/MLP matrix, vocabulary, MTP, and Vision remain W8.

The full-attention query/key evaluator independently promotes that complete fused projection in all 16 full-attention layers without splitting the value/output family after observing its result. Gate/value, attention output, every GDN/MLP matrix, vocabulary, MTP, and Vision remain W8.

The GDN fallback similarly promotes the complete GDN query/key family across all 48 GDN layers instead of choosing individual layers. GDN value/z and output, every attention/MLP matrix, vocabulary, MTP, and Vision remain W8.

The completed matched 8K G16 evidence retains BF16-greedy differences as diagnostics. Token embedding produces +0.001624 mean NLL / 80 flips, full-attention value/output +0.001098 / 84, GDN query/key +0.001375 / 98, and full-attention query/key +0.001996 / 81. All-W8 is +0.002053 / 90.

With A4 activations, all-Q4 and mixed Q4/W8 fail the accuracy tier at +0.135526 / 800 and +0.046148 / 420. The matched A8 route improves all-Q4 to +0.039509 / 450 (PPL 6.720524) and mixed Q4/W8 to +0.013815 / 237 (PPL 6.550048). The same-format source-MSE mixed artifact with adaptive-A8 W8 execution is the Q4-containing leader at +0.012077 / 234 (PPL 6.538677); its represented-BF16 W8 control remains retained at +0.013005 / 234 (PPL 6.544746). Its three new NLL-at-least-10 positions are within the five-position 8K budget, so it is quality-eligible. The all-Q4+A8 row meets the capacity-speed tier at +0.039509 mean NLL and nine new severe positions. Both A8 profiles retain their quality evidence.

Under the former C=1..4 product cap, both recipes and both G16/G32 cache groups remained capacity candidates. The earlier mixed-recipe C7/C8 startup failures were then retained as out-of-scope stress evidence and no longer excluded it. Fresh exact C=1..4 capacity and whole-inference evidence was required for that selection; the earlier C=1..8 manifests are historical rather than current product evidence. Their historical mixed C=1..4 rows resolved G16 to 262,144/314,112/301,888/289,664 tokens and G32 to 262,144/326,656/313,984/301,248 tokens; these are retained facts, not reusable admission manifests.

The C++ binder consumes Q4G64/W8G32 planes directly according to each explicit identity. Q4G64 matrices use the Q4-only `r9700-q4g64-n16-k16-v1` persistent order and the Q4G64 token embedding uses `row-split-k128-v1`; W8G32 remains row-split except the explicitly tiled selective-companion output head described above. The converter and explicit offline `transcode_q4_n16k16.py`/`transcode_embedding_rows.py`/`transcode_w8_head.py` tools write these layouts; runtime binding never repacks. The runtime quantizes represented BF16 activations into caller-owned, compile-selected A4G64 or A8G64 evaluation scratch and launches the qualified native signed-INT4 WMMA route without hidden allocation or runtime weight repacking. All-W8 keeps its previously qualified workspace-free dispatch. The BF16 token table goes directly through the existing BF16 embedding gather, and BF16 attention projections use the existing BF16 Linear path; neither route repacks or copies weights to a private allocation. The family schedule reserves the maximum candidate scratch for Text, MTP, scoring, DFlash-head, and Vision call sites.

The three legacy evaluation artifacts can be migrated without source shards and without modifying them. The transcoder has a closed identity map: all-Q4, mixed source-MSE Q4/W8, and four-role FP8/Q4 map only to their corresponding `-n16k16-eval` identities. Inspect exact identity, inventory, offsets, formats, layouts, sizes, and projected identity without reading payload bytes or creating an output with:

```bash
python3 -m tools.convert.qwen3_8_27b_r9700.transcode_q4_n16k16 \
  --source out/qwen3.8-27b-r9700-q4g64-eval.ninfer --preflight-only
python3 -m tools.convert.qwen3_8_27b_r9700.transcode_q4_n16k16 \
  --source out/qwen3.8-27b-r9700-q4-w8-mse-eval.ninfer --preflight-only
python3 -m tools.convert.qwen3_8_27b_r9700.transcode_q4_n16k16 \
  --source out/qwen3.8-27b-r9700-q4g64-f8e4m3-four-role-eval.ninfer --preflight-only
```

An actual migration additionally requires a distinct nonexistent output path, for example:

```bash
python3 -m tools.convert.qwen3_8_27b_r9700.transcode_q4_n16k16 \
  --source out/qwen3.8-27b-r9700-q4g64-f8e4m3-four-role-eval.ninfer \
  --output out/qwen3.8-27b-r9700-q4g64-f8e4m3-four-role-n16k16-eval.ninfer
```

The staging tool copies every non-Q4 payload exactly, transposes only Q4 code/scale storage, verifies exact logical code and scale hashes plus non-Q4 payload hashes before create-only publication, then verifies the published whole-file hash and inode. It refuses to replace either input or an existing destination. The all-Q4 and mixed conversions use the same command shape with outputs `qwen3.8-27b-r9700-q4g64-n16k16-eval.ninfer` and `qwen3.8-27b-r9700-q4-w8-mse-n16k16-eval.ninfer`, respectively.

Every selectable N16/K16 artifact requires an adjacent create-only migration receipt. The retained four-role receipt remains the authority published by the transcoder. The all-Q4 and mixed receipts have also been published with the common producer and are immutable create-only authorities; do not rerun receipt publication or replace any of the three adjacent receipt paths.

Receipt validation reopens the exact legacy source and its conversion receipt, the frozen transcoder, and the migrated artifact directory. It requires the registered source and N16 object plans, exact artifact hashes and sizes, and the logical-Q4/non-Q4 verification recorded by the publisher. Benchmark, selection, Pareto, and DFlash authorities carry the same normalized receipt identity; no recipe may borrow another recipe's migration receipt.

The retained all-Q4 receipt is adjacent to `out/qwen3.8-27b-r9700-q4g64-n16k16-eval.ninfer`, SHA-256 `a8567a6b25176aac1f2106bcac3131b74d887e1a5be2c98da23c38a3a7870e54`; it binds source plan `d77d47a8cc0e005c50a6488fdde7b539365a81443b59993113c023a8dcabf25c` to N16 plan `bff624cbfda357d7c8b355530824682b1625c68c1f909ddb8b4241c2b3d21ec6` across 1,124 objects, including 439 Q4 objects. The retained mixed receipt is adjacent to `out/qwen3.8-27b-r9700-q4-w8-mse-n16k16-eval.ninfer`, SHA-256 `1298ba51b2e80c225663814771a706afcbbe014e03f0bdefd4aa7dbf1cc8551c`; it binds source plan `c9392556ae633dde553ed74d328c4f04cc6a1cde8e17c166f271ead192b6884c` to N16 plan `14b80eb8a8200112169ef34bda4520d8b50233935bc9aa1c79f02b674ef36fb3` across 1,124 objects, including 183 Q4 objects. Both receipts bind transcoder SHA-256 `e988d0ecc7d20a12728aa8313a71221eeea9c30dfff5d998020a826baab52801` and common receipt producer SHA-256 `3fb4f58e376e5c8dbd333f06ef146796410eb7829de4130c408d8adc5a615d64`. The earlier occupied prepared screen/finalist roots are not upgraded in place. Any subsequent receipt-bound preparation uses fresh names ending in `-receipt-bound-n16k16-20260905` and creates a fresh campaign, pipeline, and selection authority after the prefill practical-ceiling gate.

The retained migrated artifact is `out/qwen3.8-27b-r9700-q4g64-f8e4m3-four-role-n16k16-eval.ninfer`, identity `qwen3.8-27b/r9700-q4g64-f8e4m3-four-role-n16k16-eval`, 21,553,549,312 bytes, SHA-256 `040c6e7ed29c856718a638c00181975710d987b7d5f49f4cafbdf68911f7e7d2`. Its immutable legacy source is 21,553,545,216 bytes with SHA-256 `1dfe9626fd6412592f87480a2f6934e8494a4b267693a25831dff490959542ce`. A production-parser reopen confirmed the exact ordered 1,124-object selected inventory and 295 Q4 descriptors; exact logical Q4 code/scale hashes and every non-Q4 payload hash matched the source, which remained unchanged.

The compact selective-cap companion identity is `r9700-q4-fp8-selective-cap-n16k16-dflash2-q4-eval`. It preserves all1,124 base objects byte-for-byte, including26 FP8 projections and Q4 embedding/output head, and appends the66 canonical-Q4/BF16 DFlash objects from the qualified selective-protected tiled-head donor. `tools.convert.qwen3_8_27b_r9700.compose_fp8_capped_dflash --base BASE --donor DONOR --out NEW` performs create-only composition and exact payload readback; it does not copy the donor's base or W8 head and needs no requantization. Both selector codebooks and private state stay BF16. The combined17,002,543,616-byte local artifact has its own conversion receipt and fixed binder; base PPL selection is unchanged, and runtime token/speed admission is recorded in performance docs.

In addition to the selective-protected canonical-Q4 companion above, the three older canonical-Q4 DFlash2 evaluation identities are `qwen3.8-27b/r9700-q4g64-n16k16-dflash2-q4-eval` and `qwen3.8-27b/r9700-q4-w8-mse-n16k16-dflash2-q4-eval`, plus `qwen3.8-27b/r9700-q4g64-f8e4m3-four-role-n16k16-dflash2-q4-eval`. They extend their named base inventories with the complete 66-object DFlash plan: 32 Q4G64-FP16-scale matrices plus 34 BF16 objects, including both BF16 selector codebooks. Base objects retain their identity-owned Q4G64/W8G32 or selected four-role rowwise-FP8 formats.

DFlash Q4 calls use the same compile-selected adaptive A8G64 execution intermediate and caller-owned workspace as base Q4 calls; K=25600 determines the enlarged workspace maximum. The binder requires the complete DFlash inventory for the explicit companion identities and admits no DFlash objects under base-only registered evaluation identities, preventing a byte-compatible base artifact from being silently reinterpreted as a DFlash package. DFlash grouped-convolution and selector child projections in these evaluator identities use the profile-derived Q4 type and the same caller-owned workspace; neither child may invoke the workspace-free Linear overload.

Each base also has explicit `-dflash2-q4-mse-eval` and `-dflash2-w8-mse-eval` identities in place of the canonical `-dflash2-q4-eval` suffix, for nine older evaluation companions, plus the canonical-only selective-protected companion. Source-MSE Q4 retains the same Q4 layout; source-MSE W8 binds the 32 matrices as W8G32 row-split and derives child projection types from that identity.

All 34 BF16 objects and every base payload, including the optimized 131072-row head and token map, are preserved. W8 workspace takes the maximum of the unchanged base and companion K25600 requirements, retaining hybrid FP8 and target verification storage. W8 execution keeps existing shape-specific exact/A8 dispatch; registration alone makes no numerical or performance admission.

The four-role N16 canonical-Q4 control is materialized at `out/qwen3.8-27b-r9700-q4g64-f8e4m3-four-role-n16k16-dflash2-q4-eval.ninfer`, identity `qwen3.8-27b/r9700-q4g64-f8e4m3-four-role-n16k16-dflash2-q4-eval`, 22,763,026,944 bytes, SHA-256 `d8fc77c36cf17c92e96d67b9a6b5a1826a1ade4f59d59c003b2368fe981fc512`. Its sibling conversion report has SHA-256 `fb657164b9a9dc2987542ca4578b2bf75d79092a3efa8b7b1776520b4959f61f` and binds base SHA-256 `040c6e7ed29c856718a638c00181975710d987b7d5f49f4cafbdf68911f7e7d2` and BF16 DFlash source SHA-256 `67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c`. The artifact reopens as the exact 1,124-object base plus 32 canonical-Q4 matrices and 34 preserved BF16 selector/private objects, for 1,190 objects total. This is an evaluation control only; it neither selects the production DFlash matrix recipe nor authorizes production routing.

These fixed canonical-Q4 companions are converter, binder, and historical evaluator controls; they do not select the production DFlash matrix recipe. After the base-artifact decision, a recipe-aware converter can append matrices derived directly from the real BF16 DFlash2 checkpoint. `convert_dflash2_q4 --matrix-recipe` selects `canonical-q4g64` (default), `source-mse-q4g64`, or `source-mse-w8g32` consistently for preflight, conversion, and `--finalize-report`; recovery rejects recipe mismatches. Real companion binding and graph/state qualification, generated quality, acceptance, capacity, and matched speed remain selection gates. Row-scaled E4M3 FP8 is conditional on exact-shape R9700 timing and DFlash-quality evidence and also requires DFlash-owned prepared Linear execution before it is runnable. Direct BF16 remains the mathematical/control representation, not the intended persistent production matrix recipe. Every candidate preserves both selector codebooks and all private persistent DFlash state as model-specified BF16 and performs no runtime repack.

The matrix payload sizes derived from the exact 32-matrix inventory are 954,654,720 bytes for Q4, 1,909,309,440 for W8G32, 1,798,093,824 for row-scaled E4M3, and 3,593,994,240 for direct BF16. The unchanged 34 BF16 objects add 254,814,720 bytes to each companion. Recipe selection therefore accounts for quality, physical small-width speed, and capacity rather than inferring a winner from format peak throughput.

The production DFlash K/W is not encoded in an evaluation artifact and cannot be chosen from a filename or old shortlist rank. Active R9700 selection is restricted to K4/W5 and K5/W6, both one-block chains. The prior fixed-Q4 K1..11 preparation and schema-v3 assembler are superseded. The recipe-aware preparation requires the base schema-v7 `terminal_production_selection` and receipt-bound chunk selection, and produces three independent CPU conversion commands. Its schema-v4 assembler records the primary C1 evaluation winner and per-concurrency frontiers after capacity, parity, determinism, acceptance, generated-quality, and matched whole/decode-speed gates. Capacity excludes only individual recipe/K/W/concurrency cells; missing declared measurements fail closed. The report is evaluation-only, not dynamic recipe switching or final admission of one production companion across every concurrency.

The ranking is exactly one 248,320-column little-endian I64 total-frequency row. The builder accepts explicit `.ids` paths, discovers each sibling manifest, and validates Qwen3.8 tokenizer identity, decimal token IDs in `0..248076`, token count, and payload SHA-256 before summing each independent corpus once. It emits a JSON provenance sidecar with every input and output hash. Converter preflight requires the sibling sidecar, revalidates every named corpus and its manifest, and byte-compares a freshly derived row before opening artifact output. The non-tiled PPL corpus is the only currently valid repository input. The benchmark corpus is tiled throughput padding and is rejected because counting its repetitions would bias the shortlist. The builder does not force special IDs; that remains the converter's tokenizer-owned step. Retired-model counts remain invalid provenance. The artifact output is never overwritten and, after its atomic close, receives a conversion report containing the output path/size/SHA-256, source/checkpoint, exact ranking path/size/SHA-256, recipe, object, environment, and timing provenance. The candidate identity is usable only for the real comparison gates. It must be renamed and made final only after BF16-reference operator/model parity, paired 8K and 32K quality guardrails, same-candidate eager/Device-Graph parity, resolved capacity, and whole-inference performance establish the non-dominated weight recipes and fixed cache layout.

Cache group and plane order are compile-time runtime-state profiles, not tensor descriptors or artifact identity fields. Separate G16/G32 evaluator builds may consume this same candidate artifact when the weight recipe is held constant.

`r9700-integer-artifact-candidate.md` defines the live candidate details and outstanding external gate. `artifact-container.md`, `tensor-formats.md`, and `storage-layouts.md` define generic framing and representation.
