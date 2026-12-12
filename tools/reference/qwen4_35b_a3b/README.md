# Qwen4-35B-A3B checkpoint-direct CPU reference

This is a separate numerical baseline for the R9700 port, not an Engine backend. By default it uses only the
original BF16 safetensors and trusted local Qwen4 tokenizer, not `.ninfer`, HIP, quantized KV,
the PLE row-store conversion, or the private upstream study harness. The tools are ported from
`upstream/experimental` at `c0d8ca63ed14b36343ea062534c986fbfbb51a35`; see the
[upstream dispositions](../../../docs/maintainer/upstream-sync.md#qwen4-35b-a3b-partial-port)
and [AMD model reference](../../../docs/maintainer/qwen4-35b-a3b-model.md).

`hf_forward` streams one Hugging Face `Qwen4MoeTextDecoderLayer` at a time. It runs each
unpadded, zero-based text sequence through that layer before releasing its weights. Hugging
Face owns the operator formulas; the reference schedules independent sequences layer-major,
gathers original BF16 n-gram rows on demand, and uses the original final HC read and untied head.
Diagnostic sequences use HF eager/no-cache. The 8K/32K sequences keep GDN, PLE and MoE as
HF operators, but schedule each complete QSA layer in 512-query tiles with a transient HF
per-layer cache of K/V and compressed-index state. This bounds eager scratch to tile × context
rather than context² without changing the causal selection law. Absolute positions and the
complete-block budget are unchanged. HF top-k ties and BF16 reductions are profile-specific;
chunked and one-shot execution are not claimed bitwise identical. `--dtype bfloat16` is HF's native BF16 path including residual streams;
`--dtype float32` widens source weights and activations. Neither profile forces product
reduction or rounding. Head logits are widened to FP32 before statistics, over token IDs
`[0, 248077)`, excluding padding and the drafter mask token. QSA defaults to 512 complete
four-token blocks plus the unfinished causal tail (HF config units: 2048 tokens).

For a represented-weights control, add `--artifact BASE.ninfer --ngram-table ngram_table.int8.bin`
with a **validated** RTN artifact and matching table/checkpoint. This decodes every dense FP8 and
routed expert matrix from stored words and multipliers into the requested HF dtype, reversing the
fused projection row ordering. Unquantized parameters still come from the source checkpoint. PLE
looks up the converted INT8 rows. Use a different `--out` from the original teacher. By default
core K/V remain at HF precision, so the change from the source teacher measures static parameter
quantization. Optionally add `--nvfp4-kv` to round-trip only core K/V at the eager attention input
through the fork's G16 representation. This is a CPU reference, not a product cache setting.
Pairwise KLs between these controls and the runtime do not add; for net contributions compare the
change in KL **from the same teacher** with each substitution, at the same frozen positions.

## Run from the repository root

Use the designated Python 3.11 environment with CPU torch 2.15 and Transformers 5.27.1. Panel
generation also requires `tiktoken`; `test_reference.py` requires `pytest`.

```bash
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=8
PY=/ssdpool2nvme/local_llm/.venv-qwen4-py311/bin/python
CKPT=/ssdpool2nvme/local_llm/models/qwen4-35b-a3b-bf16
DRAFT=/ssdpool2nvme/local_llm/models/qwen4-35b-a3b-dflash2
OUT=profiles/qwen4/reference
REV=f8904571d8edc35860ca36fbdbf6b46a6fa021f5
MOD=tools.reference.qwen4_35b_a3b
free -g
"$PY" -m "$MOD.make_kl_panel" --checkpoint "$CKPT" --revision "$REV" --out "$OUT/panel"
"$PY" -m "$MOD.hf_forward" --checkpoint "$CKPT" --panel "$OUT/panel/panel.json" \
  --dtype bfloat16 --qsa-blocks 512 --threads 8 --out "$OUT/target"
"$PY" -m "$MOD.dflash2" --checkpoint "$CKPT" --drafter "$DRAFT" --target-dump "$OUT/target" \
  --depth 7 --threads 8 --out "$OUT/draft"
"$PY" -m "$MOD.route_profile" --out-dir "$OUT/routes" \
  --panel prose "$OUT/target/prose/routing_counts.npy" \
  --panel code "$OUT/target/code/routing_counts.npy" \
  --panel chat "$OUT/target/chat/routing_counts.npy" \
  --panel qsa-deep "$OUT/target/qsa-deep/routing_counts.npy"
```

## Evidence layout

`panel/panel.json` (`ninfer.qwen4.teacher-panel.v1`) names the immutable source revision,
checkpoint snapshot, token vectors, and draft frontiers. Prose is the first 512 tokens of the
paged-KV authority, code the first 512 tokens of the fork's FP8/INT4 KV HIP source, and
`qsa-deep` the first 4096 tokens of the concurrency authority. Chat is 500 tokens encoded
through the snapshot's native segmented Qwen4 template, with thinking disabled and a
generation prompt. `chat.messages.json` and `chat.rendered.txt` are for inspection; do not
re-tokenize the rendered text to reproduce chat IDs. Always compare the frozen token arrays.
The exact-KL head rows are fixed before inference: `floor(i*(T-1)/N)` for `0 <= i < N`,
`N=256` per prose/code/chat and `N=512` for `qsa-deep` (1,280 rows total). No final unlabeled
head row and no sampling based on logits or errors.

`qsa-32k` is the first 32,768 tokens of the ordered repository Markdown documents recorded
in its `source` list, joined with blank lines and tokenized together from `source_commit`.
This is natural technical prose (with its original examples), not random or repeated tokens.
Its `nll` mode keeps only tokens, per-position NLL, and the top-64 with normalizer. It scores
32,767 next tokens and exercises QSA well past the complete-block budget. The four `needle`
cells are raw single-token-answer retrieval prompts of exactly 8,192 or 32,768 tokens with
a digit assignment inserted at 25% or 75% of the prompt. They use the same frozen document
stream as distractors. The manifest records the zero-based insertion offset, needle text,
and known answer token. The stored greedy answer is the **unconstrained** top-1 over the
full domain from the last prompt row, with lower ID on ties. One token is the fixed answer
budget: no EOS, decode suffix, answer forcing, or sampling. Both the known-answer check and
the BF16 agreement check are meaningful and reported separately.

`target/run.json` (`ninfer.qwen4.teacher-dump.v1`) binds the profile, snapshot, commands,
sequence names, timings, peak RSS, and per-sequence PPL. Each named subdirectory holds
little-endian, C-order NumPy arrays (no pickle):

| File | Type, shape, coordinates |
| --- | --- |
| `tokens.npy` | I32 `[T]`, exactly the unpadded input, positions `0..T-1`. |
| `positions.npy` | I32 `[R]`, union of first eight positions, multiples of 64, and `T-1`. |
| `residual_l{L}.npy` | F32 `[R,4,2048]` at `positions`, after both HC writes of zero-based decoder layer `L=0,1,2,3,7,19,39`. |
| `hc_before_ple_l1.npy`, `ple_inject_l1.npy`, `hc_after_ple_l1.npy` | F32 `[8,4,2048]` at the first eight positions: carry from layer 0, full PLE delta including the short convolution, and the represented sum before the layer-1 attention HC read. |
| `hc_mixer_read_l1.npy` | F32 `[8,2048]` read before the layer-1 GDN mixer. |
| `qsa_selected_l{L}.npy` | I32 `[R,4*budget+3]`, layer `L=3,7,...,39`: ascending logical token IDs then `-1` padding. Selection math and tie behavior are HF's; order/padding are normalized to the HIP selector layout. |
| `topk_ids.npy`, `topk_logits.npy` | I32 and F32 `[T,64]` respectively, unnormalized logits ranked high to low then lower token ID on ties. Includes position `T-1`. |
| `logsumexp.npy` | F32 `[T]`, normalizers over the whole token domain, not just the shortlist. |
| `nll.npy` | F32 `[T-1]`, natural-log NLL at head row `p` for token `p+1`. No label at `T-1`. Paired PPL is `exp(mean(nll))` on the same scored rows. |
| `draft_positions.npy`, `draft_taps.bf16.npy` | I32 `[D]` absolute positions, U16 BF16 bit patterns `[D,5,2048]`. The five columns are the next-layer attention HC **reads** at layers `[20,24,28,32,36]`, not means of the previous layer's residual streams. Only positions needed by designated draft contexts are saved. |
| `routing_counts.npy` | I64 `[40,256]`, selected expert counts over all `T` positions. `route_profile` emits the version-1 resident-route JSON and cold-rank skew. |
| `full_logits.npz` | ZIP/DEFLATE with non-pickle NPY members `positions` (I32 `[N]`, sorted absolute head rows) and `logits` (`[N,248077]`, token-ID order, unnormalized). U16 is the exact little-endian BF16 word (widen as `uint32(word) << 16`, then view as F32); the optional FP32 run stores F16 instead. Each sequence is independently compressed. |
| `greedy_answer_ids.npy` | Needle cells only, I32 `[1]`; saved alongside `tokens.npy`. No residual, per-position score, or dense logits for needle prompts. |

`draft/run.json` (`ninfer.qwen4.dflash2-proposals.v1`) records snapshots, depth `K`, and one
row per anchor. Frontier `f` is the absolute anchor position, with committed taps on
`[max(0,f-2047), f)`. Each query column sees its own causal 2048-token window, including
visible block columns. This deliberately differs from upstream `tools/reference/.../dflash2.py`:
its context starts at `max(0,f+K-2047)` for **all** columns. This is the last column's lower
bound and drops up to `K` still-visible committed tokens from earlier queries (including the
anchor); masking afterward cannot restore them. This reference retains from `max(0,f-2047)`
and masks each query/key pair with `0 <= query_pos - key_pos < 2048`, so all five layers see the
causal SWA window specified by `is_causal: true`, `use_sliding_window: true`,
`sliding_window: 2048`, and `max_window_layers: 5` in the drafter config. The difference only
matters when the context reaches the window edge. Inputs and represented intermediates come
from the BF16 checkpoints;
matmul, normalization, convolution math and attention score/softmax/PV use FP32 with BF16
rounding at the projection, norm, convolution, and residual boundaries. Head and Markov
scores are FP32. Each named NPZ contains `hidden` F32 `[K,2048]`, `head_top_ids` I32 and
`head_top_logits` F32 `[K,16]`, `selector_scores` F32 `[K,16]` in that same candidate order
(conditioned on the preceding greedy proposal or anchor), and `draft_ids` I32 `[K]`. Proposal
IDs on teacher-forced contexts are not a measured greedy acceptance rate.

## Comparison

Run `python -m tools.reference.qwen4_35b_a3b.compare --reference "$OUT/target" --candidate
CANDIDATE` for a second compact dump. Or pass `--parity PARITY_ROOT`, with one subdirectory per
sequence containing the exact input as raw little-endian `tokens.i32`, `residual_s0_l{L}.bf16`
(raw U16 BF16 `[T,4,2048]`) and `logprobs.npy` (the parity `--logits all` layout, F16
`[1,T-1,248320]`). The latter is re-normalized over the token domain and compared only on
scored rows. `--sequence NAME` selects a subset and `--json PATH` writes a report.

The report gives relative L2 and max residual errors, top-1 agreement and mismatches, and paired
NLL. For `qsa-32k`, a candidate can supply only its frozen input IDs and `nll.npy` (F32
`[32767]`); no dense candidate scores or residuals are needed. With fork scorer `.nllf32`, read
little-endian FP32 and use `skip_tokens` in the scorer metadata to check head-row alignment:
this gate requires all head rows `0..T-2`. Needle candidates supply their frozen input IDs and
`greedy_answer_ids.npy` (I32 `[1]`); run with greedy sampling/no modifiers and one generated token.

For diagnostics, compare accepts either the raw parity dense log-probs or a `full_logits.npz`
sidecar with exactly the frozen positions and compact top-k/logsumexp/NLL arrays for the
remaining rows. `full_kl` uses FP64 log-softmax and KL(reference || candidate) over all
248,077 entries of each selected row. It is exact vocabulary coverage **at stored precision**,
not a reconstruction of FP32 or a claim about unobserved positions. Reports include mean,
linear p50/p90/p95/p99, max, absolute head rows, and per-row KL. `pooled_full_kl` weights each
observed row equally across the selected sequences. For the rest, singleton buckets are matching
top-k IDs for compact pairs, or all reference top-k IDs with dense parity; everything else forms
one bucket. Bucketed KL is a lower bound up to rounding and is not the admission number.
If the candidate omits full-vocabulary data, exact KL is explicitly unavailable, not estimated
from the buckets. Use numerical tolerances and paired behavior across arithmetic profiles.
