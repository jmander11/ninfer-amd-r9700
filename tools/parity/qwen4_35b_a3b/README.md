# Qwen4 private Program qualification

## 40-layer prefill and score parity

Use the BF16 checkpoint evidence under `profiles/qwen4/reference/target/` from
[`tools/reference/qwen4_35b_a3b`](../../reference/qwen4_35b_a3b/). The private driver runs the AMD
RTN artifact and the external INT8 n-gram table through the same full Forward lane as ordinary
prefill. `dump` runs one-shot and split scoring. `score` uses 4096-token chunks and reads back the
head without storing residuals (for the 32K panel). `bench` times normal prefill including PLE
I/O, QSA publication and the final head, not teacher forcing or diagnostic readback.

From the repository root on the qualification host:

```bash
set -euo pipefail
MODELS=/ssdpool2nvme/local_llm/models/qwen4-35b-a3b-r9700
PY=/ssdpool2nvme/local_llm/.venv-qwen4-py311/bin/python
TOOL=tools/parity/qwen4_35b_a3b/compare_prefill.py
REF=profiles/qwen4/reference/target
OUT=profiles/qwen4/s8a-full
DUMPER=build-r9700/src/targets/qwen4/ninfer_qwen4_prefill_dump
LOCKS=/tmp/claude-1000/s/688591521399/scratchpad
GPU=$LOCKS/gpu_run.sh
MODEL=("$MODELS/qwen4-35b-a3b-nvfp4-fp8.ninfer" "$MODELS/ngram/ngram_table.int8.bin")
flock "$LOCKS/build.lock" cmake --build build-r9700 -j 8 --target ninfer_qwen4_prefill_dump
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for name in prose code chat qsa-32k; do
  "$PY" "$TOOL" prepare "$REF/$name" "$OUT/input/$name.i32"
done
"$PY" "$TOOL" prepare "$REF/qsa-deep" "$OUT/input/qsa-deep.i32" --extend
"$PY" -c 'import numpy as np, sys; np.tile(np.load(sys.argv[1]), 4).astype("<i4").tofile(sys.argv[2])' \
  "$REF/qsa-deep/tokens.npy" "$OUT/input/bench.i32"

free -g
"$GPU" "$DUMPER" dump "${MODEL[@]}" \
  "$OUT/input/prose.i32" "$OUT/prose" "$OUT/input/code.i32" "$OUT/code" \
  "$OUT/input/chat.i32" "$OUT/chat"
free -g
"$GPU" "$DUMPER" dump "${MODEL[@]}" "$OUT/input/qsa-deep.i32" "$OUT/qsa-deep"
free -g
"$GPU" "$DUMPER" score "${MODEL[@]}" "$OUT/input/qsa-32k.i32" "$OUT/qsa-32k"
free -g
"$GPU" "$DUMPER" bench "${MODEL[@]}" "$OUT/input/bench.i32"

export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
for name in prose code chat qsa-deep; do
  "$PY" "$TOOL" compare "$REF/$name" "$OUT/$name" > "$OUT/$name.json"
done
"$PY" "$TOOL" compare "$REF/qsa-32k" "$OUT/qsa-32k" --head-only > "$OUT/qsa-32k.json"
```

A16 experts and NVFP4 KV are the diagnostic defaults. Optional `--a8` and `--tq` (in that order
if combined) change the activation profile and cache codec. Residual limits are calibrated on
NVFP4 (prose, code, chat and deep for A16; prose for A8). TQ metrics are diagnostic only.

- `dump` writes little-endian BF16 `[position, stream, hidden]` after layers 0, 1, 2, 3, 7, 19,
  and 39 and after layer 1's PLE addition. The comparison checks relative L2 and cosine for
  each saved tap, each interval between saved taps, and the PLE increment. For one-shot vs.
  split it checks all positions and the adjacent pair at each interior boundary. The reference
  4096-token panel is extended to 4098: both 4096 and 4097 must be actual boundaries with
  positions on either side. The extra tokens are excluded from BF16-source comparisons.
- The driver writes BF16 head rows and FP32 NLL from the device scorer. The comparator writes
  domain-only top-64 IDs and logits and FP64 logsumexp plus NLL as NPY, and checks scorer NLL
  against FP64 normalization of the same BF16 logits. The final input has a head row but no
  NLL. Raw head size is `2 × 248320 × T` bytes per schedule; only one head group is staged at a
  time. The 32K score run needs about 15.2 GiB of evidence space.
- The report includes top-1 agreement, paired NLL/PPL, and mean/p99/max KL. Exact KL uses the
  domain-wide logits at positions saved in `full_logits.npz`; other positions use each
  reference top-64 ID as a singleton plus one bucket for the complement. The paired R9700
  schedule comparison uses exact KL at every position. No BF16-source quality gates are set
  on KL, PPL, or top-1 agreement. Chunking is not bitwise invariant.

## Ordinary decode, graph replay, and sizing

`ninfer_qwen4_decode_qual` is private qualification, not an Engine backend. It exercises one
whole prefill chunk at a time and then compact decode with one token per lane. All `B=1..C`
HIP graphs are uploaded at startup. Graph and eager diagnostics must agree on logits bitwise.
Compact also injects two pre-launch H2D failures and checks the retained continuations. It
runs distinct histories through B4 → B1 → B3 → B4, crosses a page boundary and recycles a lane.
It compares idle and active GDN, PLE, committed QSA bytes and tails, then continues a healthy
peer after a bad QSA row. B=1 vs. compact and teacher-forced comparisons are numerical:
FP/BF16 profiles can disagree on close MoE routes. KL is `KL(reference || graph)` over the text domain.

Using the `MODEL`, `LOCKS`, `GPU`, `PY`, and token panels above:

```bash
source .ninfer-local.env
flock "$LOCKS/build.lock" cmake --build build-r9700 -j 8 --target ninfer_qwen4_decode_qual
QUAL=build-r9700/src/targets/qwen4/ninfer_qwen4_decode_qual
RESULT=profiles/qwen4/s8b-fix
mkdir -p "$RESULT"
# The repeated 4K benchmark input is not itself a cold suffix source.
{ head -c 2048 "$OUT/input/code.i32"; head -c 448 "$OUT/input/chat.i32"; } > "$RESULT/held-out.i32"
for mode in teacher teacher-tq compact; do
  free -g
  "$GPU" timeout 100s "$QUAL" "$mode" "${MODEL[@]}" "$OUT/input/prose.i32" "$RESULT/$mode"
  HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= "$PY" tools/parity/qwen4_35b_a3b/compare_decode.py \
    "${mode%-tq}" "$RESULT/$mode"
done
free -g
"$GPU" timeout 100s "$QUAL" generate "${MODEL[@]}"
for c in 1 4 8 12; do
  free -g
  "$GPU" timeout 150s "$QUAL" bench "${MODEL[@]}" "$OUT/input/bench.i32" "$RESULT/held-out.i32" "$c"
done
free -g
"$GPU" timeout 100s "$QUAL" size "${MODEL[@]}" 262144 12 256
free -g
"$GPU" timeout 100s "$QUAL" size "${MODEL[@]}" 4096 4 256 16384 17100
free -g
"$GPU" timeout 100s "$QUAL" size "${MODEL[@]}" 1 1 1
free -g
# Pass only on the specific capacity rejection. Timeout, signal, and other errors fail.
rc=0
"$GPU" timeout 100s "$QUAL" size-required "${MODEL[@]}" 262144 12 256 11264 \
  > "$RESULT/size-required.log" 2>&1 || rc=$?
test "$rc" -eq 3 && grep -F \
  'Qwen4 automatic KV capacity cannot fit one complete 262144-token context' "$RESULT/size-required.log"
```

The 4K benchmark times 48 settled compact rounds after four warmup rounds for both warm-PLE
forced decode (prefix IDs) and cold-demand forced decode (held-out code/chat IDs). It reports
row-cache/RAM hits, physical 4 KiB O_DIRECT page requests and host gather time. The wall rate
includes lookup, projection and publication, not sampling, prefill or Engine scheduling. C1
also prints one settled eager round's HIP event intervals; the instrumentation and eager
launch overhead make this attribution diagnostic, not a decomposition of graph wall time.

Sizing reports availability around graph upload, expert placement, and first use. Auto keeps
all routed experts in VRAM and probes the adjacent physical page boundary. Explicit capacity
can place a fixed cold expert tail in mapped host memory only if the requested pool, the tail,
record staging and optional resident n-gram table fit together. The external reserve is never
used for the sampler, driver residency, or tier and companion reservations. `size-plan` on the
companion artifact takes `CONTEXT LANES CHUNK RAM_MiB NGRAM_MiB`, uploads the fixed K7 graph
inventory and runs a clipped verification round. It reserves the selected tier budgets without
executing KV tier I/O.

### Fixed and adaptive DFlash verification

Use the explicit companion artifact and its external n-gram table for every run (including
ordinary controls), with the R9700 lock held. `ninfer_qwen4_engine_real_test ARTIFACT TABLE S8A_DIR
--fixed-greedy C K` emits raw greedy tokens and ordinary top-2 margins for short prose/code/chat
panels, plus a masked JSON case. Use C1 and C4, K=-1 (ordinary) and K=0..7, saving stdout to
`exact-c${C}-k${K}.log`. `--fixed-perf C K` uses 128-token prefixes from the same three input
panels, p-less 1.5/seed 1729, and a 128-output cohort; it reports aggregate settled decode rate
and committed tokens per row-round (including the target token) at the achieved compact width.
`--mask-overlap-perf C K` pairs an unmasked cohort with the same chat cohort with one ASCII
regex-constrained row. It reports the same settled throughput and reports charged mask H2D
bytes (including prefill's root mask, excluding ordinary sampling controls). Run at C1/C12,
K3/K7 to measure the matcher overlap without mixing different workloads.

`ninfer_qwen4_decode_qual tap-gate ARTIFACT TABLE S8A_DIR/input` compares next-mixer reads with
the stream-mean control using the same causal K7 verifier, weights and target-generated anchors.
`fold-dflash ARTIFACT TABLE PROSE.i32 EVIDENCE/fold` checks zero-commit retry and writes the
strictly partial accepted-prefix state. `fold-eager` with the same arguments follows that run and
consumes its forced-input fixture. Run `check_dflash.py EVIDENCE` with Python 3.11 to compare
state and exact greedy records. K0 must match all tokens; positive K compares through the
ordinary route's first top-2 gap at or below 0.25 logit units and compares all masked tokens.
This avoids treating BF16 width-dependent near ties as a state or acceptance-law failure.

`ring-wrap ARTIFACT TABLE S8A_DIR/input` compares positive-extent IDs and selector probabilities
from two distinct, permuted lanes after unequal partial commits past the 2,048-token ring wrap.
The actual lanes go directly from the unequal K7 commit into K0, then back to K7. The mirror
appends both the unequal prefix and the subsequent K0 root directly from saved verify columns.
Only the mirror runs the stale-ring sensitivity control before K0.
`verify-packed ARTIFACT TABLE S8A_DIR/input EVIDENCE/verify W` dumps every target column of
three distinct two-row batches. Then `verify-floor` with the same arguments forces those exact
input chains through ordinary serial decode, wider compact decode and A16 block prefill. Run
both modes for W2–8, then `check_dflash.py EVIDENCE --verify-floor` to check every column's
full-domain KL against the measured same-history numerical floor.

The Engine test's `--dflash-acceptance` mode reproduces upstream's three thinking-on math
prompts at greedy C1/K7 with native chat framing, model stops and a 1,024-output budget. It
checks pooled `1 + accepted drafts / speculative rounds` against the 5.5 tap-regression floor.
`--retry-dflash TRACE.jsonl` drives two cold retries with DFlash and reconciles the resulting
acceptance and round counters with the settled work across all attempts.

For adaptive greedy parity, run `--adaptive-greedy C` at C1 and C4, saving to
`exact-c${C}-kadaptive.log`, then run `check_dflash.py EVIDENCE --adaptive-exact` against the
same ordinary logs. It applies the positive-K numerical qualification and compares the
complete masked JSON token sequence.

For throughput, the Engine test's `--lanes-bench C ARM [SEED]` compares ordinary (`ARM=-1`),
fixed K0–K7, and `ARM=adaptive` in fresh Engines. Each arm prefills a 256-token warmup with
no decode, then runs greedy and p-less T1.5 cohorts on the prose/code/chat panels. Rows take
256-token windows at offsets `16 * row` and generate 256 tokens without model stops, using
`SEED + row` for p-less. Throughput is total published decode tokens divided by accumulated
Engine decode time including the drain, excluding prefill. The histogram counts publishing
rows by launched K. Rotate adaptive among the fixed arms across repeats. Compare the median
adaptive rate with the best fixed-arm median and report their spread. Different widths and
samplers can follow different token trajectories, even in greedy near ties.

For diagnosis only, append a trace path after `SEED` to log measured device replay time,
arm estimates and output token IDs. Do not enable the trace in throughput runs.

### Retained SSD and idle qualification

With the same locked `ninfer_qwen4_engine_real_test ARTIFACT TABLE S8A_DIR` invocation:

- `--disk-tiers CODEC ordinary|adaptive raw|zstd|oversize DIR` verifies restart, the exact
  rollback head and whole-page-only branch sharing, cancelled restore, and cold fallback after
  a state read or restore-event allocation fails. Use `CODEC=nvfp4` or `tq`; `oversize` uses a RAM budget smaller than one
  state and requires durability before releasing the retained lane.
- `--disk-identity nvfp4 adaptive raw DIR` checks codec, select budget, prefill activation,
  companion/backend and template mismatch, leaving index and temporary sentinel unchanged.
- `--idle-tiers CODEC` checks high-end extent alignment, fragmentation, deadline wake,
  disposable release, newest exemption and event-gated unmapping.
- `--disk-overlap nvfp4 ordinary oversize DIR` holds a direct copy while a separate lane decodes.
  `--disk-live CODEC ordinary|adaptive DIR` puts real live requests under memory pressure with
  disk enabled and checks that only optional retained images can join its index.
- `--disk-safety CODEC ordinary|adaptive raw|oversize|credit DIR` checks ordinary and idle RAM
  write-behind plus RAM-only anchor reclaim (`raw`), idle re-spill after SSD eviction and a
  foreground fork's refreshed deadline (`oversize`), or disk bookkeeping after credit reclaim
  (`credit`). The smaller `ninfer_kv_disk_cache_test --qwen4-transport` (also GPU-locked) checks
  a claim across commit sync, per-head restart readiness, origin refusal and interrupted first
  fingerprint publication without loading weights.
- `--disk-ttft CODEC ordinary|adaptive raw DIR` reports cold, retained RAM, and retained SSD
  TTFT after restart for a prompt with 16,384 system tokens. The SSD hit is the whole retained
  conversation, not a system anchor promoted to disk. Startup time is not part of TTFT.

Use a fresh `DIR` under `profiles/qwen4/` per invocation. The test removes its own store on
exit; after a forced kill use `ninfer_qwen4_engine_real_test --clean-tier DIR`.
