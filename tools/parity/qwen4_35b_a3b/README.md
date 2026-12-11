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
companion artifact takes `CONTEXT LANES CHUNK RAM_MiB NGRAM_MiB` and exercises the DFlash, RAM
registration, disk stage and resident-table budgets; it does not execute DFlash or KV tier I/O.
