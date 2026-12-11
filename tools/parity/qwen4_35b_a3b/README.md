# Qwen4 prefill parity (layers 0–2)

Use the native BF16 checkpoint panels under `profiles/qwen4/reference/target/` from
[`tools/reference/qwen4_35b_a3b`](../../reference/qwen4_35b_a3b/). The dumper uses the real AMD
RTN artifact and external INT8 n-gram table. It uses the same Forward layer enqueue as full
prefill, but stops after layer 2 and never publishes a full-model continuation. QSA index
selection is wired into full Forward, but these taps precede the first QSA layer. Selected
attention, end-to-end logits and teacher-forced log-probabilities are outside this interim gate.

From the repo root on the R9700 host, set `NINFER_BUILD_LOCK` to the shared build lock path:

```bash
set -euo pipefail
source .ninfer-local.env
MODELS=/ssdpool2nvme/local_llm/models/qwen4-35b-a3b-r9700
PY=/ssdpool2nvme/local_llm/.venv-qwen4-py311/bin/python
TOOL=tools/parity/qwen4_35b_a3b/compare_prefill.py
REF=profiles/qwen4/reference/target
OUT=profiles/qwen4/s8a-fix
DUMPER=build-r9700/src/targets/qwen4/ninfer_qwen4_prefill_dump
MODEL=("$MODELS/qwen4-35b-a3b-nvfp4-fp8.ninfer" "$MODELS/ngram/ngram_table.int8.bin")
flock --exclusive "${NINFER_BUILD_LOCK:?set the shared build lock path}" \
  cmake --build build-r9700 -j 8 --target ninfer_qwen4_prefill_dump
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
for name in prose code chat; do
  "$PY" "$TOOL" prepare "$REF/$name" "$OUT/input/$name.i32"
done
"$PY" "$TOOL" prepare "$REF/qsa-deep" "$OUT/input/qsa-deep.i32" --extend
flock --exclusive "$NINFER_GPU_LOCK" "$DUMPER" "${MODEL[@]}" \
  "$OUT/input/prose.i32" "$OUT/dump/prose" "$OUT/input/code.i32" "$OUT/dump/code" \
  "$OUT/input/chat.i32" "$OUT/dump/chat" "$OUT/input/qsa-deep.i32" "$OUT/dump/qsa-deep"
for name in prose code chat; do
  "$PY" "$TOOL" compare "$REF/$name" "$OUT/dump/$name" --activation a16 --splits 1 64
done
"$PY" "$TOOL" compare "$REF/qsa-deep" "$OUT/dump/qsa-deep" --activation a16 --splits 1 64 4096

# A8 is the opt-in expert activation profile; the calibration panel is prose.
flock --exclusive "$NINFER_GPU_LOCK" "$DUMPER" --a8 "${MODEL[@]}" \
  "$OUT/input/prose.i32" "$OUT/dump/a8-prose"
"$PY" "$TOOL" compare "$REF/prose" "$OUT/dump/a8-prose" --activation a8 --splits 1 64

# Max-width smoke: repeat the original 4K token panel four times (no BF16-source compare).
"$PY" -c 'import numpy as np, sys; np.tile(np.load(sys.argv[1]), 4).astype("<i4").tofile(sys.argv[2])' \
  "$REF/qsa-deep/tokens.npy" "$OUT/input/max-width.i32"
flock --exclusive "$NINFER_GPU_LOCK" "$DUMPER" "${MODEL[@]}" \
  "$OUT/input/max-width.i32" "$OUT/dump/max-width"
"$PY" "$TOOL" smoke "$OUT/dump/max-width" --tokens 16384 --splits 1 64 4096
```

Dumps are little-endian BF16 `[token, stream, hidden]` after each layer and immediately after
layer 1's PLE addition. The BF16-source gate checks per-tap relative L2 and cosine, including
both `L_n - L_(n-1)` updates and the PLE increment (post-inject minus pre-inject, including
BF16 add rounding). Its A16 and A8 limits are calibrated separately from observed AMD RTN
quantization differences at the sampled reference positions. The same-artifact split gate
checks all columns and each boundary's adjacent pair independently. It allows rounding
differences between chunk shapes, e.g. BF16 expert contributions at wide widths versus FP32 in
the compact route. The comparator requires the declared chunk endpoints in the dump and a token
on each side of every split. In particular, the deep panel needs the extra 4097th token; a
4096-token dump cannot pass with `--splits 1 64 4096`.
