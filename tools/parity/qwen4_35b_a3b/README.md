# Qwen4 40-layer prefill and score parity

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
