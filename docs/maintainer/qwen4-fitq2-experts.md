# FITQ 2.0 weights for Qwen4-35B-A3B (experimental)

An opt-in replacement of the routed NVFP4 expert records by the trellis-coded experts of a FITQ 2.0 checkpoint
(format: `FORMAT.md` of github.com/Morrowmake/fitq, container version 2). The published checkpoint
`Morrowmake/Qwen4-35B-A3B-FITQ2-3.75bpw` stores the routed experts at 3.61 bits per weight on average (codes fq2p5 to fq5,
chosen per matrix) against 4.5 for the NVFP4 records. With `PREFIX.dense` the attention and GDN projections and the output head are FITQ too, with
`PREFIX.mtp.*` the experts of the MTP layer. The rest comes from the `.ninfer` artifact: the shared experts, the hyper-connections, the MTP layer's
own projections, and any matrix that the checkpoint does not pack.

Result so far (one R9700 at 210 W, MTP drafts, build of 2026-12-25):

| | NVFP4 records | FITQ 2.0 experts |
|---|---|---|
| Mean NLL, 23 source and documentation files, 34,713 tokens (`POST /v1/score`) | 1.1477 | 1.1473 |
| Expert time a layer, one stream (5 columns) | 86 us | 84 us |
| Expert time a layer, 8 streams (40 columns) | 283 us | 270 us |
| Expert time a layer, 8K prefill chunk | 7.1 ms | 9.1 ms |
| Decode, 1 / 8 / 12 / 16 streams, tok/s | 228 / 755 / 970 / 1,142 | 244 / 788 / 994 / 1,112 |
| Cold 8K prompt | 0.89 s | 0.97 s |
| Expert bytes in VRAM, all resident | 16.9 GiB | 13.5 GiB of records + 0.13 GiB side file |
| Free VRAM after the weights | 11.98 GiB | 15.16 GiB |
| Automatic KV pool, 16 sessions | 706,688 tokens | 1,004,032 tokens |

Same quality and the same decode speed from 20% fewer expert bits, 3.2 GiB more VRAM for the KV pool; prefill is 9% slower.
One-stream decode varies by a few percent between runs of the default sampler; read those two columns as equal.

## Make the files

`tools/convert/qwen4_35b_a3b/fitq2_experts.py` copies bytes out of the checkpoint's shards (no arithmetic, no numpy):

```sh
python3 tools/convert/qwen4_35b_a3b/fitq2_experts.py side CHECKPOINT_DIR PREFIX.side
python3 tools/convert/qwen4_35b_a3b/fitq2_experts.py records CHECKPOINT_DIR PREFIX.records
python3 -m tools.convert.qwen4_35b_a3b.fitq2_dense CHECKPOINT_DIR PREFIX.dense   # optional, needs numpy
python3 -m tools.convert.qwen4_35b_a3b.fitq2_base MODEL.ninfer PREFIX SMALL.ninfer   # optional
```

`fitq2_base` writes the model file without the objects that the FITQ files replace and without the DFlash drafter: 1.8 GB instead of 22.5. It
runs only together with the FITQ files.

It needs `fitq_manifest.json` and the shards that hold the routed experts. Supported: `packed` tensors
`model.language_model.layers.N.mlp.experts.E.{gate_up,down}` with `tile_order: input_major`, codes fq1p75, fq2, fq2p5, fq3, fq3p5, fq4,
fq4p5 or fq5, `rot_in = rot_out = 128`, the gate_up input signs shared by a layer.

A layer whose shards are missing keeps the artifact's own records: pass the artifact and the absolute offset of
`text/routed_experts/records` (payload offset plus the object's offset from `python3 -m tools.artifact.inspect --objects`) after
`PREFIX.records`. The side file's header marks the FITQ layers, so the two codecs can be compared layer by layer in one run.

## Run

```sh
NINFER_FITQ_EXPERTS=PREFIX ninfer-serve qwen4-35b-a3b-nvfp4-fp8.ninfer ...
```

There is no flag yet. The variable also enlarges the expert workspace. Without it nothing changes.

## Files

- `PREFIX.records`: 10,240 records back to back; the side file gives their sizes. A file with every record in a slot of 1,769,472 bytes, the
  stride of the NVFP4 records, works too. A record holds the gate_up streams, then the down streams, as stored in the checkpoint: tile
  `(kt, rt)` of `W` 32-bit words at `(kt * rows / 16 + rt) * W`. Fifteen experts of the published checkpoint (fq5, or fq4p5
  with fq5) do not fit into a slot; their down streams go to the side file.
- `PREFIX.side`: a 256-byte header, 40 layer blocks of 3,268,864 bytes and the overflow streams. A layer block holds, per expert,
  32 bytes (codes, units, where the down streams are), the FP32 row scales of both matrices, their output sign bits and the
  down input sign bits, plus the layer's gate_up input signs. The exact layout is at the top of the converter and of
  `src/ops/r9700/moe/moe_fitq.h`. It is loaded into VRAM as one buffer.

- `PREFIX.mtp.records` and `PREFIX.mtp.side`, optional: the MTP layer's 256 experts. One code for all gate_up matrices and one for all down
  matrices, so the records lie back to back without slots; the side file is one layer block without header or overflow streams. When they exist,
  the artifact's NVFP4 MTP records are only validated, not uploaded. At 3 bits they take 291 MiB of VRAM instead of 432.

- `PREFIX.dense`, optional: the packed attention and GDN projections and the output head (`tools/convert/qwen4_35b_a3b/fitq2_dense.py`, layout at
  its top). The artifact's FP8 rows of these matrices are then not uploaded. A `Weight` keeps the FP8 descriptor with a reserved, unmapped address
  and points at the packed matrix (`src/ops/r9700/linear/fitq_dense.h`). The loaded model owns the packed weights, the runtime owns the scratch
  of the projections; both go with their owner. For the published checkpoint: 70 matrices, 1,156 MiB instead of 1,607, plus
  about 60 MiB of scratch at 8K prefill chunks. The output head must be fq6 for `--draft-head`.

## Memory

The mapped host tail keeps fixed slots; VRAM and the file do not. The binder derives from the side file how many leading bytes of each record the
kernels read (gate_up streams, plus the down streams unless they are in the side file) and passes them as
`ExpertRecordRange::used_bytes`. The resident bank then holds each record's used bytes back to back (sizes are multiples of
256 bytes), 13.5 GiB instead of 16.9 for the published checkpoint, and the placement planner counts those sizes: a record
moved to the mapped host tail frees its used bytes and keeps a whole slot in host memory, so the tail's layout is the one of NVFP4
records. The reader threads spread the records of a packed file into slots after each direct-I/O read. Without `used_bytes` (every other source) nothing changes.

Checked: the same NLL (1.1473) with all experts resident and with an explicit 1.3M-token KV pool that leaves 3.68 GiB of
experts in the mapped tail; the decode sweep is unchanged (230 / 816 / 982 / 1,091 tok/s; one-stream and 8-stream numbers vary a few percent
between runs); placement cases in
`ninfer_qwen4_resident_plan_test`.

## Arithmetic

A FITQ matrix is `W = diag(s_out) Had W~ Had diag(s_in)` with `Had` = blocks of `H_128 / sqrt(128)` and
`W~[r,k] = (q[r,k] - centre) * unit * s_row[r]`, `q` a byte decoded from the trellis stream. The engine never forms `W`:

1. `fitq_rotate<false>`: a token's input times the input signs, Hadamard per block of 128, then int8 per block with its own
   scale (`a = clamp(rne(x * 127 / amax))`, `amax` floored at 1e-8), and `scale * sum(a)` per block for the centre term.
2. `fitq_experts<true>`: per job (up to 16, 32 or 64 assignments of one expert) the integer products `q * a` per block with the
   8-bit matrix instruction, `z[r] = s_row[r] * unit * (sum_b scale[b] * acc[r,b] - centre * sum_b scale[b] * sum_a[b])`,
   the output Hadamard over 128 rows inside the workgroup, output signs.
3. `fitq_rotate<true>`: `SiLU(gate) * up` of a route, the expert's down input signs, Hadamard and int8 as in step 1.
4. `fitq_experts<false>`: the same product for down, times the route weight.
5. The shared expert's FP8 jobs ride in the last grid rows of both `fitq_experts` launches; `merge` is unchanged.

A wave decodes 16 rows of a tile: lane `16 * kh + n` takes trellis steps `4 n + 2 kh` and the next (row `n`, eight columns)
and feeds them to the matrix instruction as they are. The 8-bit activations follow the format's block-128 contract; against
exact FP64 weights they cost 1.0 to 1.1% relative error of a route's contribution, the same on all codes.

## Checks

- `tools/r9700/fitq_experts_check.hip` runs the kernels outside the engine against vectors from the converter's `vector`
  command (it needs numpy and the format's reference decoder): the emulated 8-bit path must agree to about 1e-4 (a few
  rounding flips), the exact weights to about 1%. Covered: all eight codes, experts with overflow streams, jobs of 16, 32 and 64.
- In the engine: the NLL comparison above (`POST /v1/score`, which runs the prefill path), a greedy reply, the decode sweep.
- The 16 engine tests cover the default path only (the dense layers were checked against FP8 rows of the same values and by NLL). Their parity panels hold NVFP4 expectations.

## Limits

- Decode is bound by reads at about 80% of memory speed and by the card's power, so 20% fewer bytes gave 2 to 5% of the
  expert time, not 20%.
- Prefill decodes every tile once per 64 assignments on top of the same matrix products, and writes one more intermediate.
- A tail record still takes a whole slot of host memory.
- No flag, no artifact payload, no Op test with an independent oracle yet. `--expert-prefill-activation` is ignored on FITQ
  layers: they always use the 8-bit path above.

What was tried on these kernels is in `qwen4-kernel-experiments.md`.
