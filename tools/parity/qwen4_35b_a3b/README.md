# Qwen4 parity and qualification

## Public Engine lanes benchmark

Build `ninfer-qwen4-parity` and run under the GPU lock with explicit local inputs:

```bash
build-r9700/apps/ninfer-qwen4-parity lanes-bench \
  --artifact "$QWEN4_ARTIFACT" --ngram-table "$QWEN4_NGRAM_TABLE" \
  --tokens profiles/qwen4/s8a-full/input/bench.i32 --prompt-tokens 128 \
  --decode-tokens 74 --lanes 1,2 --kv-cache nvfp4 --spec auto \
  --out profiles/qwen4/lanes-c1-c2
```

Each lane takes its own consecutive slice of little-endian I32 token IDs. The tool disables
prefix reuse and model stop tokens. Greedy is the default; `--sampler p-less --temperature T
--seed N` selects sampled measurement (default sampled temperature 1.5). An explicit pool
sets lane context by dividing rounded pages across C and rounding up to a page, unless
`--max-context` is supplied; the resulting context must hold the test lifetime. Each `cN/`
gets `tokens.i32` (lane-major), `run.json` and, with `--speculation-log`, `speculation.jsonl`.
`lanes_bench.json` summarizes all C cells. Whole-run rate includes submission, prefill and decode,
not startup. The post-prefill interval records committed tokens, rounds and sampled row-rounds.
Mean occupancy is exact over the whole run, using the settled counters. The whole-run count of
missing rows bounds how many interval rounds could be partial even if the initial sample races
publication. This lower bound on full-width rounds distinguishes `c-wide` from
`overlap-and-drain`, `pressure-or-drain` and `empty`. A run that cannot prove any full-width
work fails qualification unless `--allow-drain` expressly requests a pressure diagnostic.
The reported post-prefill rate is not a steady full-C rate unless the interval is `c-wide`.
Match activation, chunks, pool/codec, QSA budget and sampling for comparisons. For performance
admission, set `NINFER_R9700_PCI_BUS_ID` to the intended R9700 (`domain:bus:device.function`).
The tool checks `auto` power before startup and verifies the Engine's actual HIP device against
that PCI address before and after timing. This is a check, not a device selector. Use a separate
run without a graph observer or `--speculation-log` for wall throughput.

`python -m tools.parity.qwen4_35b_a3b.serve_smoke` starts a temporary localhost server and
checks representative complete Chat, Responses and Anthropic JSON/SSE transcripts. Pass
`--serve-bin`, `--artifact` (base or bundle), `--ngram-table`, `--kv-cache`, `--expect-spec
none|dflash`, an unused `--port`, and a fresh `--out`. `--niah-fixture FILE` first runs an exact
8192-token needle gate against a fresh server log. Use the Qwen4 Python interpreter under the
GPU lock. Transcripts and server logs stay in the named evidence directory.

## Expert routes and DFlash traces

`--expert-route-profile STEM` (CLI/serve) creates `STEM.<session>/routes.jsonl`. Startup,
periodic (every 128 completed compute rounds or at the next round after 15 seconds), and
shutdown v1 records carry cumulative `[40][256]` counts, VRAM hit / mapped-tail miss counts,
and mapped-tail logical record bytes. Startup also lists the mapped expert IDs by layer.
Each `round` gives the distinct expert IDs per layer,
compact lanes/width and jobs/placement totals; padded columns introduce no additional jobs.
The profile counts evaluated target decode/verify forwards, not just accepted tokens. Prefill
and the shared expert are excluded. Bytes are jobs times packed record bytes, not PCIe traffic.
No collection, readback or extra graph nodes are present when disabled.

`--speculation-log FILE` appends AMD v1 sessions to a new or existing v1 log (`session_start` / `session_end`); the session
identifier separates process runs even when request and batch IDs restart. One `timing` record per
batch includes compact concurrency, physical K, prior append width, maximum context, device verify
milliseconds and host decode/commit milliseconds, copy overlap, exploration, and adaptive candidates
`[K, expected published tokens, predicted ms, optimistic ms, source]`. A `row` carries Engine
request ID (not the HTTP handler's ID), batch ID, funded `extent`, raw verifier acceptance, actual
accepted drafts and published tokens, sampler name (`greedy`, `p-less`, `sampled`), selected draft
temperature, full-walk status, and pre-round local hazard exposure/failures. `top1_q` has K entries;
columns past `extent` are diagnostic only and cannot be accepted. `request_outcome` describes
actual terminal publication; `drops` counts dropped batches/outcomes. The diagnostic reader
refuses incomplete sessions, dropped records or mismatched membership:

```bash
"$PY" -m tools.parity.qwen4_35b_a3b.speculation_diagnostics "$TRACE"
```

`python -m tools.parity.qwen4_35b_a3b.serve_panel speed|tap|memory|fixed` runs the matching AMD
server diagnostics. Supply `--serve-bin`, `--artifact` (bundle), `--ngram-table`, first unused `--port` (one per cell),
new `--out`, and a named `--prompts` JSON array for generation. Panels partition the AMD trace
by request wave, preserving acceptance/device/host timings, HTTP outputs, and before/after AMD
metrics. `fixed --fixed-k 0 3 7` defaults to C1 and C4; `speed` defaults to adaptive. `tap` observes
native next-mixer taps at fixed K3 with thinking on by default; use the private `tap-gate` below for the stream-mean negative
control. `memory` can run without prompts to sample idle resident usage. No CUDA schedules,
helper clocks or platform memory cutoffs are inferred.

## 40-layer prefill and score parity

Use the BF16 checkpoint evidence under `profiles/qwen4/reference/target/` from
[`tools/reference/qwen4_35b_a3b`](../../reference/qwen4_35b_a3b/). The private driver runs the AMD
RTN artifact and the external INT8 n-gram table through the same full Forward lane as ordinary
prefill. `dump` runs one-shot and split scoring. `panel` scores the exact input IDs with the
product's default 2048-token chunks and writes the same residual and head files directly to each
output directory. `needle` uses those same chunks and writes `tokens.i32` and the unconstrained
`greedy_answer.i32` from the final head, without a teacher-forced answer. `score` uses 4096-token
chunks and reads back the head without storing residuals. `bench` times normal prefill including
PLE I/O, QSA publication and the final head, not teacher forcing or diagnostic readback. Pass a
trailing `CHUNK` to `bench` for a warmup and a measured pass at just that chunk width.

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
  schedule comparison uses exact KL at every position. This diagnostic comparator reports
  BF16-source KL, PPL and top-1; admission applies separately predeclared margins. Chunking
  is not bitwise invariant.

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

`bench` uses a 4K prompt. `bench-sweep ARTIFACT TABLE PREFIX.i32 HELD_OUT.i32 LANES LENGTHS_CSV`
uses the requested prefix lengths and a separate suffix of 52 IDs per lane and length. Both time
48 settled compact rounds after four warmup rounds: matched warm-PLE graph/eager runs, and a
separate cold-demand graph run. Reports include prefill time, wall decode, host gather time,
row-cache/RAM hits, physical 4 KiB O_DIRECT pages, and eager HIP event attribution. Instrumented
eager events are not a decomposition of graph time. `compact` also interleaves actual prefill
quanta of a different request with B2 decode and checks the committed state against an isolated
prefill with the same chunk cuts.

Additional commands on the same private `ninfer_qwen4_decode_qual` driver:

- `retrieval ARTIFACT TABLE TOKENS.i32 OUT PREFILL_TOKENS`: prefill the named prefix through the
  requested context (up to the native limit if it physically fits), force the answer's prefix,
  and record target/argmax IDs and FP64-normalized logprobs at every answer position.
- `decode-forced ARTIFACT TABLE TOKENS.i32 OUT SEQUENCES`: split the named stream into equal rows,
  prefill the first token then force each prefix through ordinary decode. Write full-domain
  FP32 log-softmax rows `logprobs.f32` and JSON shape/expected/argmax metadata. The existing
  `teacher` mode remains the faster focused graph/eager/prefill correctness comparison.
- `lanes-trace ARTIFACT TABLE TOKENS.i32 STEM C PROMPT ROUNDS RESIDENT_EXPERT_MiB`: force the
  cold tail via a private residency cap and record ordinary target routes through the same
  profiler. Inputs are C consecutive prompts, then C consecutive forced-anchor runs.
- `lanes-time BUNDLE TABLE TOKENS.i32 OUT C PROMPT ROUNDS WARMUP K fixed|published TEMPERATURE SEED`:
  run settled fixed-K batches with one commit and teacher-forced anchors (`fixed`) or publish
  every licensed token and continue from its output (`published`). Inputs are C consecutive
  prompts plus the C forced-anchor runs in fixed mode. Report wall/verify milliseconds per round,
  PLE attribution, steady publication and FNV-1a digests over defined packet slots/lengths and
  each device token-count column. Validate those columns against actual publication.

Sizing reports availability around graph upload, expert placement, and first use. Auto keeps
all routed experts in VRAM and probes the adjacent physical page boundary. Explicit capacity
can place a fixed cold expert tail in mapped host memory only if the requested pool, the tail,
record staging and optional resident n-gram table fit together. The external reserve is never
used for the sampler, driver residency, or tier and companion reservations. `size-plan` on the
companion artifact takes `CONTEXT LANES CHUNK RAM_MiB NGRAM_MiB`, uploads the fixed K7 graph
inventory and runs a clipped verification round. It reserves the selected tier budgets without
executing KV tier I/O.

### Registered real-Engine and Program tests

Set `NINFER_QWEN4_35B_A3B_WEIGHTS` to the converted base artifact, `NINFER_QWEN4_35B_A3B_DFLASH_WEIGHTS` to the converted artifact with the appended DFlash2 companion, and `NINFER_QWEN4_35B_A3B_NGRAM_TABLE` to their matching table. CTest skips a cell (77) if its artifact or table is not configured. A configured but invalid input fails. No reference dumps are required.

Run `ctest --test-dir build-r9700 --output-on-failure -L '^qwen4-real$'` under the shared GPU lock, or filter individual cells with `-R '^ninfer_qwen4_<mode>_<codec>_real_test$'`. Codecs are `nvfp4` and `tq-k4-v3`. Modes are `program-parity`, `reuse-parity`, `verify-parity`, `resident-tail`, `automatic-pool`, `dflash-program`, `dflash-engine`, `dflash-acceptance`, `dflash-retained`, `dflash-ram-tiers`, `dflash-disk-tiers`, `dflash-live-tiers`, and `cancel-reuse`. Verify, the automatic pool, DFlash, and cancellation use the companion; the ordinary Program, reuse, and tail modes use the base artifact. Disk cells create and clean their own scratch store under `profiles/qwen4/`.

For focused device checks, use the [gfx1201 checker procedure](../../../docs/maintainer/code-quality.md#device-checks) with the `ninfer_r9700_qwen4_qsa_append_qual` (both codecs), `ninfer_qwen4_disk_transport_test` (short staged disk transfers), and the `dflash-program` and `dflash-live-tiers` cells (ring/tap graphs and tier ownership).

### Fixed and adaptive DFlash diagnostics

Use the explicit companion artifact and its external n-gram table for every run (including
ordinary controls), with the R9700 lock held. `ninfer_qwen4_engine_real_test ARTIFACT TABLE S8A_DIR
--fixed-greedy C K` emits raw greedy tokens and ordinary top-2 margins for short prose/code/chat
panels, plus a masked JSON case. Append `tq` to `--fixed-greedy C K` or `--adaptive-greedy C`
to select TQ; otherwise they use NVFP4. Use C1 and C4, K=-1 (ordinary) and K=0..7, saving stdout to
`exact-c${C}-k${K}.log`. `--mask-overlap-perf C K` pairs an unmasked cohort with the same chat cohort with one ASCII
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

The registered `dflash-acceptance` mode uses three thinking-on math prompts at greedy C1/K7 with native chat framing, model stops, and a 1,024-output budget. It checks pooled `1 + accepted drafts / speculative rounds` against the AMD NVFP4 tap-regression floor of 5.5 (S10b measured 5.895, margin 0.395). TQ reports the same metric and checks valid DFlash output without borrowing the NVFP4 floor.
`--retry-dflash TRACE.jsonl` drives two cold retries with DFlash and reconciles the resulting
acceptance and round counters with the settled work across all attempts.

For adaptive greedy parity, run `--adaptive-greedy C` at C1 and C4, saving to
`exact-c${C}-kadaptive.log`, then run `check_dflash.py EVIDENCE --adaptive-exact` against the
same ordinary logs. It applies the positive-K numerical qualification and compares the
complete masked JSON token sequence.

For throughput and adaptive telemetry use the Engine-backed `ninfer-qwen4-parity lanes-bench` tool above, not the real test. Enable its speculation log only for diagnostics, not throughput runs.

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
