# Qwen4-35B-A3B n-gram (PLE) table

The table is an external `int8_row` file, separate from the `.ninfer` weights. It is laid out for
4 KiB-aligned reads from local NVMe storage. All multibyte fields in records are little-endian.

- **Header (bytes `[0, 4096)`):** UTF-8 JSON followed by zero bytes. Fields are
  `format: "int8_row"`, `rows: 160003584`, `dim: 128`, `row_bytes: 130`, `rows_per_page: 31`,
  `page_bytes: 4096`, `body_offset: 4096`, and `source_dtype: "BF16"`. The arrays
  `layer_multipliers`, `ngram_heads_offsets`, and `ngram_heads_vocab_sizes` copy the checkpoint's
  signed int64 values exactly: three multipliers, then the offsets and sizes for 16 contiguous
  head ranges (eight bigram, eight trigram). The ranges cover `[0, 160003086)`; the last 498
  checkpoint rows are stored but are not addressed by the hash.
- **Body:** 5,161,406 pages of 4096 bytes. Row `r` starts at file byte
  `4096 + 4096 * (r // 31) + 130 * (r % 31)`. Each record is an FP16 scale followed by 128 signed
  INT8 codes. Bytes `[4030, 4096)` within each page and unused slots on the last page are zero.
  The exact file size is **21,141,123,072 bytes**.

Rows are concatenated in numeric shard order from
`model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`,
each BF16 `[1250028, 128]`. Quantization uses FP32 division throughout:

```text
scale = FP16_rne(max(abs(x)) / 127)
s = FP32(scale) if scale != 0 else 1.0
code[k] = clamp(round_half_even(FP32(x[k]) / s), -127, 127)
decoded[k] = code[k] * FP32(scale)
```

From the repo root, with the Qwen4 CPU Python 3.11 environment:

```bash
export HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= OMP_NUM_THREADS=8
MODELS=/ssdpool2nvme/local_llm/models
/ssdpool2nvme/local_llm/.venv-qwen4-py311/bin/python -m tools.convert.qwen4_35b_a3b.ngram_table \
  --model "$MODELS/qwen4-35b-a3b-bf16" \
  --out "$MODELS/qwen4-35b-a3b-r9700/ngram/ngram_table.int8.bin" --threads 8
```

The builder writes and syncs `<out>.partial`, publishes it atomically without replacing `<out>`,
then verifies the header and all body bytes against an independent PyTorch re-encoding of the
checkpoint. Append `--verify-only` to check an existing file without rebuilding. Both forms write
`<out>.receipt.json` after successful verification.
