# Qwen4 kernel experiments on the R9700

What was tried on the Qwen4-35B-A3B kernels, including what failed and why. Read it before changing one of them, and add a row
after every experiment, kept or not. All measurements: one Radeon AI PRO R9700 at 210 W, NVFP4 experts, FP8 dense layers,
`--expert-prefill-activation a8`, `--prefill-chunk 16384`.

## Lessons

- Measure three shapes: a short append (about 94 tokens) to a cached 64K conversation, a cold 8K prompt and a cold 64K prompt.
  A kernel that gains at 8K can lose at both other shapes.
- Reading ahead helps a kernel that waits for memory and holds few registers. It hurts one whose many resident waves already hide
  each other's waits.
- Check VGPR count, spills and scratch of the linked kernel before timing it. Arrays over 64 bytes that are indexed in a loop
  can land in scratch.
- A rounding change at decode widths moves the greedy text of the parity panels to other positions. It needs a gain that justifies
  requalification.
- At this power cap the card is bound by power, not by idle time: one stream of matrix instructions runs 26% faster on all-zero
  operands than on varied ones, and 9% faster with half of one operand's rows zero. A change that removes work (a conversion done
  once instead of four times, an input read by fewer blocks) gains. A change that only fills waiting time (reading ahead, more
  resident blocks, using the idle half of a matrix instruction) gains little or nothing.
- In a kernel that waits for memory, a compute unit keeps about 64 KB / (shared memory of a block) blocks resident: 20 waves at
  12 KB a 4-wave block, 16 at 16 KB, 8 at 32 KB, 4 at 49 KB. Registers cost little up to about 130 a wave, 37% of the waves at 197
  and half at 255. Because of the previous point this rarely decides a prefill kernel here.

## Failed or dropped

| Date | Tried | Result | Cause and consequence |
|---|---|---|---|
| 2026-12-24 | Hyper-connection gates with the device `exp2` and reciprocal | under 1% faster; `verify-parity` failed with a packed KL of 0.47 at one position (bound 0.40; the unpacked reference paths differed by 0.42 on that panel), top-1 210/210 | rounding changed at every width. Reverted; `__expf` and `__frcp_rn` stay |
| 2026-12-24 | `prefill_gemm` (experts) reading the next K chunk during the products | gate/up +29%, down +41% kernel time; cold 8K 1.01 -> 1.08 s | up to 227 VGPRs, so probably fewer resident waves (not measured) |
| 2026-12-24 | Attention that unpacks each selected block once per 16 neighbouring queries, from width 64 | cold 8K faster; cold 64K unchanged; 94-token append 54 -> 59 ms | deep in a context neighbours select fewer common blocks, and narrow panels do not fill the device. Now only for widths from 1,024 with at most 16,384 visible tokens |
| 2026-12-24 | The same with groups of 4 queries | 10.8 -> 8.4 ms at width 4,096, with register spills | replaced by groups of 16 with 32-token tiles: 3.5 ms |
| 2026-12-24 | The same with a softmax reference that lags one tile | error against the FP64 oracle about 20% larger (rms 0.00213 against 0.00176) | the maximum is followed exactly: rms 0.00174 at the same speed |
| 2026-12-24 | Wide hyper-connection down product reading the next slice ahead | 1.111 against 1.109 ms | no gain, not kept |
| 2026-12-24 | Deferred GDN fold merged into the following round | 0.3 ms a round faster at 8 rows, 0.14 ms slower at 1 row | far below the expected 1.6 ms, dropped |
| 2026-12-25 | Expert jobs of 32 tokens at wide widths | experts at T=16384: 15.6 against 13.6 ms | weights decoded twice as often; 64 tokens stay |
| 2026-12-25 | Expert down results stored in schedule order, gathered by the merge | 13.68 against 13.57 ms | the scattered 32-byte stores were not the cost |
| 2026-12-25 | Sixteen waves a block in the expert products | 14.5 against 13.6 ms | eight waves are kept (13.2 ms) |
| 2026-12-25 | Hyper-connection slices of 1,024 tokens instead of 2,048 | cold 64K 8.39 against 8.40 s | no cache effect at either size |
| 2026-12-25 | Per-query attention reading the next tile of keys and values ahead | cold 64K 8.41 against 8.40 s; 203 VGPRs, 11 spilled | see the lesson on power |
| 2026-12-25 | Shared attention with query rows read from the cache in batches, which removes its 25 spills | 3.64 against 3.52 ms at width 4,096 | 248 VGPRs either way; not kept |
| 2026-12-25 | Shared attention of 16 queries at every depth, measured again | cold 64K 8.53 against 8.40 s | deep in a 64K context the union of 16 neighbours' lists is 3 to 4.4 times one list |
| 2026-12-25 | Attention for pairs of neighbouring queries over a merged list, the second query in the idle rows | width 4,096 at 4K to 8K context: 7.1 ms against 10.9 ms per query; deep in 64K: 10.0 against 10.9 ms; cold 64K 8.10 against 8.16 s | a pair's union is 1.2 to 1.7 times one list, and a pair's tile costs 28% more. 300 lines for 0.7%: not kept |
| 2026-12-25 | A16 block of 256 rows by 256 tokens with 32-column slices | T=8192: 3,647 against 3,615 us | 256 rows by 128 tokens stays |
| 2026-12-25 | A16 blocks of 256 rows on small matrices | 64-row matrix at T=8192: 78 against 48 us | 256 rows only from 2,048 rows and 2,048 tokens |
| 2026-12-25 | 4-bit draft head for one column with 4-way byte dot products instead of the matrix instruction, which leaves 15 of 16 columns unused there | 458 us a call either way | the head reads 254 MB of codes in about 430 us, 590 GB/s: it runs at the card's memory speed. Loads issued 4 to 32 groups ahead, workgroups of 128 to 4,096 rows and the hidden state in registers changed nothing either. Only fewer bytes would help |
| 2026-12-25 | MTP drafts for p-less requests drawn at a calibrated or fixed 0.4 draft temperature | 3.19 to 3.40 tokens a round against 3.34 to 3.50 with the argmax (one stream, 8 prompts, temperature 0.6 and 1.0) | the p-less law is peaked; the argmax stays the default there |
| 2026-12-25 | MTP with five drafts under top-k/top-p sampling at temperature 1.0 | 3.52 tokens a round at 17.1 ms against 3.24 at 15.7 ms: 206 tok/s both | a draft step and its verification column cost what the extra tokens bring; the default stays 3, 4 was used in the measurements |
| 2026-12-25 | FITQ experts: one coalesced load of a tile and words moved between lanes, instead of three loads a lane | 8 streams, gate_up 356 against 344 us | the lane shuffles cost what the loads did |
| 2026-12-25 | FITQ experts: next tile's words requested one tile ahead | equal at unroll 2 and at unroll 8 | the compiler already issues an unrolled group's reads first; see the kept row |
| 2026-12-25 | FITQ experts: two or four blocks of 128 columns read together | gate_up at 40 columns 316 and 366 against 311 us | registers; one block of 8 tiles stays |
| 2026-12-25 | FITQ experts: 2 or 4 sets of waves sharing a job's columns at narrow widths | no gain at 1 to 10 columns once the tile loop was unrolled; down slower | dropped |
| 2026-12-25 | FITQ experts: workgroups of 2 or 4 sets of 128 output rows | down at 40 columns 229 and 212 against 183 us | 8 waves a workgroup stay |
| 2026-12-25 | FITQ experts: jobs of 128 assignments at wide widths | gate_up at 8,192 tokens 4.82 against 4.14 ms | 64 stay, as for NVFP4 |
| 2026-12-25 | FITQ experts: the epilogue's reads (row scales, signs, route weights) issued before the tile loop | equal | not kept |
| 2026-12-25 | FITQ experts: gate_up workgroups of 16 waves (gate rows and their up rows) that also finish the down input, without the intermediate buffer and the second rotate kernel | 40 columns 584 against 572 us; 2,048 tokens 2.55 against 2.43 ms; 8,192 tokens 7.59 against 7.69 ms | the long epilogue with seven barriers in a 16-wave workgroup costs what the kernel and buffer did |
| 2026-12-25 | FITQ rotate with four blocks a workgroup | 954 against 900 us at 8,192 tokens | it is bound by the reads of the intermediate, not by dispatch |
| 2026-12-26 | MTP draft count at 12 streams with TQ KV (2, 3, 5 against 4) | 923, 975 and 927 against 1,004 tok/s; at one stream 198, 227, 253 against 220 to 259 | four stay for 12 streams |
| 2026-12-26 | Looked for launch fusions at 12 streams (TQ KV, MTP K4, FITQ experts) | the card is busy 87% of a decode span; the rest is about 4.5 us between each of 1,300 launches a round. Experts 31% of the busy time and at memory speed, hyper-connection chain 9%, GDN fold 7% | one launch less a layer is worth about 0.9% of a round: not attempted |
| 2026-12-26 | MTP layer that selects only from a recent window of the context (test switch, storage unchanged), to drop its eleventh KV layer | 8K prompts, 12 streams: 905 (2,048 tokens) and 845 (512) against 1,020 tok/s; 32K prompts, 8 streams: 716 (8,192) and 670 (2,048) against 780 | the layer's drafts need the whole context: 8 to 14% of decode speed for 10% of the KV pool; the eleventh layer stays |

## Kept

| Date | Change | Gain | Scope |
|---|---|---|---|
| 2026-12-24 | A16 projections: read-ahead and four result tiles a wave (`paneled`) | cold 64K 10.6-11.0 -> 9.6-10.0 s | widths from 256, same products in the same order |
| 2026-12-24 | One product per hyper-connection fragment | cold 64K 11.3-11.6 -> 10.6-11.0 s | widths above 96, qualified against the oracle |
| 2026-12-24 | Block scoring in 64-query x 128-key tiles | selection 28% faster at 64K | same FP32 arithmetic and order |
| 2026-12-24 | Injection and the next read's RMS and write dots in one pass | 8% of inject + read, about 34 ms per 16K tokens | widths above 96, bitwise equal |
| 2026-12-24 | `--dense-prefill-activation a8` | cold 64K 8.94 -> 8.39 s | lossy, off by default. Perplexity on three texts (87K tokens): +0.42%, +0.39%, +0.19%. Agent tasks not measured |
| 2026-12-25 | Hyper-connection up and down products that read in bulk (`up_panel`, `down_panel`) | inject + read at T=4096 1,262 -> 839 us; cold 64K 8.9 -> 8.4 s | widths above 96, bitwise equal to the kernels they replace |
| 2026-12-25 | A16 blocks of 256 rows | T=8192: 3,951 -> 3,615 us (12,288 rows), 1,311 -> 1,176 us (2,048 rows); cold 64K 8.40 -> 8.24 s | from 2,048 tokens and 2,048 rows, same products in the same order |
| 2026-12-25 | Eight waves a block in the expert products | experts at T=16384 13.6 -> 13.2 ms; cold 64K 8.24 -> 8.16 s | 64-token jobs, same work per wave |
| 2026-12-25 | 256-row blocks with `--dense-prefill-activation a8` | T=8192: 2,759 -> 2,395 us; cold 64K with the option 7.61 s | same rule as the A16 blocks |
| 2026-12-25 | `--prefill-block-score bf16`: block scores from 16-bit matrix products (`score_panel_bf16`) | cold 64K 8.15 -> 7.91 s; with `--dense-prefill-activation a8` 7.34 s | lossy, off by default: queries and block keys are rounded to BF16, so blocks near the cutoff may swap. Prefill panels wider than eight tokens only. Perplexity on three texts (32K tokens each, paired with FP32 scoring): +0.08% (+-0.18), +0.30% (+-0.13), +0.03% (+-0.07); same top token on 94.1%, 96.7%, 98.0% of positions. Agent tasks not measured |
| 2026-12-25 | Block selection in one launch a query at decode and verification widths (`select_local`, 1,024 threads reading the score row in place; was 11 launches over score tiles) | one stream, round at K5 15.25 -> 14.85 ms, K6 15.69 -> 15.28 ms; 8 streams unchanged | same selection. A launch costs 2.7 us on this card and a one-stream round has about 920 of them |
| 2026-12-25 | `--draft-head q4`: DFlash proposes from a 4-bit copy of the output head (integer matrix products on 8-bit hidden states), then re-scores exactly the rows within 6 of each column's largest logit | proposal head 825 -> 440 + 96 us; one stream, 12 greedy requests: 201.1 -> 208.7 tok/s, 2.98 -> 3.04 tokens a round | off by default, 255 MiB more VRAM, drafts only (verification still reads the full head). Rounds of at most 16 draft columns, so one or two streams. Codes are stored tile-major so that a wave reads 512 consecutive bytes: with row-major codes the same kernel took 690 us |
| 2026-12-25 | `--spec mtp`: drafts from the checkpoint's MTP layer, kept as an eleventh layer of the QSA page pool; requests up to 16 without DFlash | greedy, one stream, 8 prompts: K4 3.41 tokens a round, 209.7 tok/s with `--draft-head q4` (DFlash 210.8). Temperature 0.6, 8K prompts: 237 / 528 / 760 / 965 tok/s at 1 / 4 / 8 / 12 streams (DFlash 265 / 489 / 715 / 864); 1,125 tok/s at 16 | off by default, needs the `mtp/` companion (485 MiB), KV about a tenth larger per token. A draft step costs about 0.65 ms beside verification; K5 accepts 3.75 tokens a round but is no faster than K4 on one stream. The two hidden-norm readings (per stream, joined) accept the same |
| 2026-12-25 | The 4-bit head returns the leading row itself (`draft_head_q4_argmax`) | one stream, MTP K4, greedy: round 16.28 -> 15.60 ms, 209.6 -> 218.8 tok/s | removes a 170 us scan of the vocabulary in every draft step; same drafts |
| 2026-12-25 | MTP drafts drawn from the 4-bit head's 16 leading rows at the request's temperature, proposal recorded for acceptance (`draft_head_q4_sample`) | one stream, top-k 20, top-p 0.95: temperature 1.0 2.96 -> 3.34 tokens a round, 189 -> 213 tok/s (DFlash 2.92, 201); temperature 0.6 3.12 -> 3.45, 199 -> 220 | with `--draft-head q4` and top-k/top-p sampling only. 900 short completions: token distributions as far from a run without drafts as two such runs are from each other (mean total variation 0.126 against 0.132) |
| 2026-12-25 | FITQ 2.0 routed experts, opt-in by `NINFER_FITQ_EXPERTS` (`qwen4-fitq2-experts.md`) | same NLL from 3.61 instead of 4.5 bits a weight; expert time a layer 84 against 86 us (one stream) and 270 against 283 us (8 streams); 8K prefill chunk 9.1 against 7.1 ms | experimental; prefill 9% slower. Fixed-size records saved no VRAM at this point, the packed resident records below do |
| 2026-12-25 | FITQ experts: a block's 8 tiles in one unrolled group, so their reads are issued together | gate_up at 40 columns 377 -> 314 us, at 5 columns 96 -> 69 us, 2,048 tokens 1.72 -> 1.29 ms | unroll 2: 359, unroll 4: 334 |
| 2026-12-25 | FITQ experts: one 16- or 32-byte store of a lane's eight results, one barrier for all panels | 8K chunk in the engine: gate_up 4.87 -> 4.21 ms, down 3.82 -> 2.81 ms | the BF16 results were stored one by one |
| 2026-12-25 | FITQ experts: the shared expert's jobs in the last grid rows of the same launches | two launches a layer less | same shared-expert code and results |
| 2026-12-25 | FITQ experts: resident records packed to the bytes the kernels read (`ExpertRecordRange::used_bytes`) | free VRAM after the weights 11.81 -> 15.16 GiB, automatic KV pool at 16 sessions 668,032 -> 1,004,032 tokens; NLL and decode speed unchanged | the file and the mapped tail keep fixed slots |
| 2026-12-26 | TQ-K4-V3 KV: the selected-attention kernels of NVFP4 (`attention<true, Split>`, `attention_joined<true>`) in place of the generic one: packed tiles in LDS, quad reads, joined prefill groups, exact levels with the token scales on logits and probabilities | attention a launch: one stream 74 -> 16 us, 8 streams 612 -> 156 us, 8K prefill chunk 76 -> 5.3 ms (+1.1 ms join); NVFP4: 18 us, 173 us, 4.6 ms. 16 sessions at 8K: 902 -> 1,078 tok/s (NVFP4 1,082); cold 8K 1.6 -> 0.98 s | TQ holds 14% more tokens in the same pool at NVFP4's speed; `ninfer_r9700_qwen4_qsa_attention_qual` passes for both codecs |
| 2026-12-26 | Precision of the attention routes and codecs, mean NLL over 191 files of up to 60,000 characters (1,128,955 tokens, `POST /v1/score`, FITQ experts unless noted) | NVFP4 KV 0.7515 joined, 0.7516 separate; TQ KV 0.7529 joined, 0.7532 separate; TQ against NVFP4 paired +0.0014 +- 0.0003 a token; NVFP4 experts under TQ KV 0.7544 (A8 prefill) and 0.7542 (A16) | the joined groups cost no precision; TQ's 14% more tokens cost 0.14% of perplexity; the FITQ experts score better than the RTN NVFP4 records |
| 2026-12-26 | QSA pages without per-token raw index keys and positions: only the open block's are kept, in a ring per lane, and travel in the continuation image (the layout Radiance uses) | TQ payload 8,520 -> 5,840 bytes a token; pool at 16 lanes x 143K 1,145,408 -> 1,670,976 tokens; sealed keys, NLL per file and a greedy MTP reply are bit-identical; speed unchanged | image version 2: older KV disk stores are refused |
| 2026-12-26 | Sealed block keys stored in BF16 instead of FP32 | 5,840 -> 5,200 bytes a token, pool 1,876,608 tokens; NLL on 1.13M tokens 0.7530 against 0.7529 (+0.00012 +- 0.00014 a token) | lossy by construction (blocks at the cutoff may swap), not measurable; image version 3 |
