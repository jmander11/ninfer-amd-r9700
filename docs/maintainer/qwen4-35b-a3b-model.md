# Qwen4-35B-A3B model and runtime

This is the Text composition and state contract for `qwen4_35b_a3b`. For exact stored words,
object names, and source transforms see the [AMD artifact contract](qwen4-35b-a3b-artifact.md).
[Concurrent inference](concurrent-inference-architecture.md) owns scheduling and publication;
[paged KV](paged-kv-cache.md#qwen4-qsa-append-index-selection-and-selected-attention) owns the
physical QSA and continuation contracts. Shapes below are logical; matrix shapes are `[N,K]`.

## Composition and ownership

| Axis | Value |
|---|---|
| hidden / residual streams / HC rank | 2048 / 4 / 256 |
| target layers | 40, of which 30 Gated DeltaNet and 10 QSA (`3, 7, …, 39`, zero-based) |
| embedding / output vocabulary | 248,320 rows each, untied; logits, sampling and scoring use IDs `[0,248077)` |
| PLE | before layer 1's mixer read; eight bigram and eight trigram heads of width 128 |
| QSA / indexer | 16 Q and 2 KV heads of width 256; 4 index Q heads and 1 key of width 128 |
| GDN | 16 Q/K and 32 V heads of width 128; 8192 convolution channels |
| MoE | 256 routed experts, top 8, one shared expert; intermediate width 512 |
| native position ceiling / lanes | 1,048,576 tokens including output / 1–12 on all routes |

The `src/targets/qwen4_35b_a3b` leaf owns checkpoint geometry and placement-prior data, the
registered package, artifact binding and `LoadedModel`, and construction and validation of the
family Program. `src/targets/qwen4` owns the fixed forward, prefill/score and decode/verify
schedules, semantic model views, state, workspaces, graphs, companion, PLE feeder, resident
expert streaming, and Engine adapter. All semantic Ops (including target-shaped or fused
kernels) are in `src/ops`. The registrant is one of two typed alternatives, dispatched at the
Engine boundary, not at every token or layer. The shared frontend is in `src/targets/qwen3`:
Qwen4 uses a distinct exact template digest with native turns, segmented literal encoding and
FunctionTags tool framing, not an alias of the 27B template. Omitted thinking effort renders
native `high`; public `low` and `xhigh` are the only explicit on-efforts. The executor owns
stops, recovery budgets, preview and publication; the family owns the continuation that makes
recovery or suffix execution legal. No Vision, MTP, or public checkpoint ladder/capture.

## Text forward

Broadcast the BF16 embedding to four residual streams. At layer 1 inject PLE into those streams
before the first read. Each layer applies **HC read → mixer → HC inject → HC read → MoE → HC
inject**. After layer 39 a final HC read has no write and feeds the full FP8 head. Prefill scores
causally by teacher forcing; decode and verify batch compact rows with the same represented
weights. The target runs whole prefill chunks, never a mixed prefill/verify forward. BF16 source,
represented-weight and represented-KV comparisons are numerical; no requirement that distinct
projection or selection schedules associate reductions identically.

### Hyper-connection (HC)

Normalize each stream `r_i` by offset RMSNorm (`gamma = 1 + w`, epsilon `1e-6`) to obtain
`z_i`. Let `z` be the stream-major concatenation; `u = SiLU(down·z/4)` and `g = sigmoid(up·u)`
reshaped to four streams. Read `BF16(sum_i(g_i ⊙ z_i)/4)`. For a block with a write matrix, the
four FP32 scales are `2 sigmoid(write·z/4)`; one BF16 rounding of each residual update follows
`r_i + scale_i * block_output`. There is no write at the final read. Down/up are row-scaled FP8;
write is BF16. The [HC Op](../../include/ninfer/ops/hyper_connection.h) owns the precise views and
independent oracle boundary, not the forward schedule.

### Gated DeltaNet (GDN)

The FP8 parent projects Q/K/V/Z with widths 2048/2048/4096/4096. Four causal taps followed by
SiLU mix the first 8192 channels with three prior represented BF16 inputs. A separate BF16
matrix projects 32 `a` and 32 `b` control rows. Per V head `h`, use the Q/K head `h/2`, L2
normalize each Q/K row (`sqrt(sum(x²)+1e-6)`), and compute:

```text
alpha = exp(-exp(a_log[h]) * softplus(a[h] + dt_bias[h]))
beta  = sigmoid(b[h])
S     = alpha * S + outer(beta * (v - alpha * S * k), k)
y     = S * q / sqrt(128)
```

Persistent `S` is FP32, 128×128 per value head (key feature fastest). The output RMSNorm uses
plain gamma and a **sigmoid** Z gate before the FP8 output map `[2048,4096]`. The convolution
history is BF16. Verify records stage candidate inputs; resolve folds only the accepted prefix
into the committed recurrence and installs the corresponding convolution history. A zero
commit leaves both unchanged. See [GDN gating](../../include/ninfer/ops/gdn_gating.h) and
[recurrence and replay](../../include/ninfer/ops/gated_delta_net.h).

### Qwen sparse attention (QSA)

The FP8 parent projects Q/K/gate/V in row order 4096/512/4096/512. Core Q/K use offset RMSNorm
and interleaved MRoPE on the first 64 features (theta `1e7`; equal text positions on all three
axes). The separate BF16 indexer produces four 128-feature queries and one raw 128-feature key
per token. It pools each complete block of four raw keys in slot order, casts the pool to BF16,
then normalizes and rotates it at the first slot. Compare normalized/rotated index queries with
`sum_h max(dot(q_h,k_block),0)/sqrt(128)`. Select 512 blocks by default (1024 or 2048 optional),
break exact ranking ties by earlier block, emit the selected token IDs in ascending order and
append the unfinished causal tail. The core softmax reads only those tokens via GQA (8 Q heads
per KV head), scales logits by `1/sqrt(256)`, applies the sigmoid gate to the BF16 ungated output
and projects back to hidden width. TQ rotates only core Q after RoPE and inverse-rotates the
reduced FP32 V output before the gate. The indexer is not quantized or Hadamard-rotated.

Only the accepted frontier makes a provisional sealed key visible. An unfinished block may
share a mapped page with rejected bytes; selection consults the causal complete-block count,
and overwriting the block's fourth slot re-seals it from the current raw keys. The bounded
selector, typed page reads, separate core/index arithmetic profiles and failure rules are in
the [QSA page/Op contract](paged-kv-cache.md#qwen4-qsa-append-index-selection-and-selected-attention).

### Per-layer embedding (PLE)

Hash the current and two previous raw IDs to the 16 rows of the [external table](qwen4-35b-a3b-ngram-table.md).
Decode each represented signed INT8 row with its FP16 scale and concatenate BF16 results into
2048 features. BF16 matrices produce FP32 key (`[8192,2048]`) and value (`[2048,2048]`)
projection results. In each stream, offset RMSNorm the key and residual separately, form
`s = dot(norm_key, norm_residual)/sqrt(2048)` and gate the value by
`sigmoid(sign(s) * sqrt(max(abs(s),1e-6)))`. Offset RMSNorm of that gated value rounds to BF16
as the depthwise convolution input. Four taps at dilation three use the previous nine
positions; inject the gated value plus `SiLU(conv)` into the residual with a BF16 result.
Candidate snapshots and token history do not advance the committed state until the prefix is
resolved. See [PLE Op](../../include/ninfer/ops/ple.h).

### Mixture of experts

Rank the first 256 router rows (lower ID wins exact ties), normalize the eight selected logits
by a softmax over those logits alone, and use `sigmoid(logit[256])` for the shared expert. The
remaining control rows are padding. Each expert computes `down·BF16(SiLU(gate·x) ⊙ (up·x))`;
combine in fixed route-slot order with FP32 route weights, add the gated shared expert and
store BF16. The [MoE Op](../../include/ninfer/ops/moe_experts.h) defines represented inputs and
arithmetic profiles, including the A8 row codec at gate/up and down inputs. A8 is opt-in
prefill only, not a lower-precision decode or verify mode. All expert slots are immutable;
no per-round movement, refill, helper, or runtime codebook conversion.

## Causal DFlash2 and settled state

The optional companion has five causal sliding-attention layers, width 2048, MLP 6144, 16 Q
and 2 KV heads of width 128, a 2048-token window, full NeoX RoPE (`theta=1e7`), grouped dynamic
convolutions (16-channel groups, two phases/taps), and block width 8. Its mask token is 248077,
the first extra embedding row and outside the sampling domain. It projects the concatenated
**next** mixer reads at layers `[20,24,28,32,36]` before those mixers (following source layers
`[19,23,27,31,35]`); an average of the residual streams is not this tap. The drafter consumes
its private BF16 committed ring and only the causal, visible columns of the current block, not
a symmetric block mask. It uses the full shared FP8 head and rank-256 BF16 predecessor and
successor codebooks in the top-16 path selector. Sampled and p-less verification use the
recorded proposal law; p-less draft temperature can be calibrated online or pinned, without
changing the target verification law.

One compact round selects one physical K; width is K+1, including the previously sampled root.
K0 runs the same commit protocol without proposing drafts. Each row can license fewer columns
than the physical width; a raw one-shot mask licenses only the root, whereas an output session
can walk speculative hypotheses. Resolution advances only a licensed contiguous prefix of
QSA, GDN, PLE/history, tail logits and pending taps. The Engine publishes after resolution.
The next proposal appends only the committed pending taps to its ring. Mask truncation, stops
and cancellation do not turn provisional state into a reusable frontier. The picker uses
request-local and law-conditioned acceptance evidence and measured device time, not 5090
fixed tables. See [batched speculation](concurrent-inference-architecture.md#10-speculative-decoding).

Exact retained reuse requires a matching full committed token frontier or an exact supported
rewrite/rollback image. A strict suffix recomputes the tail; an exact hit may sample retained
tail logits using the new request's policy. A new turn does not inherit request-local picker
or sampling evidence. Live RAM suspension retains them because it resumes the same logical
request. Persisted QSA images include both growing core KV and index sidecars; separate fixed
continuation state captures GDN, PLE, logits, and optional DFlash ring/taps. No arbitrary
longest-common-prefix checkpoint or page-boundary reuse is licensed. See
[continuation images](paged-kv-cache.md#qwen4-continuation-images).
