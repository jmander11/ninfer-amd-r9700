# Persistent storage layouts

NInfer v2 registers eight tensor layouts and one resource encoding. Payload offsets are relative to the container payload and tensor starts are 256-byte aligned.

## `contiguous-le-v1`

This layout accepts `BF16`, `FP32`, and `I32`, rank 0 through 16, with positive dimensions. Logical row-major elements are stored as their exact little-endian words without padding inside the object. The encoded byte count is `product(shape) * word_bytes`.

## `row-split-k128-v1`

This layout accepts rank-two grouped signed-integer matrices `[N,K]` in `Q4G64_F16S`, `Q5G64_F16S`, `Q6G64_F16S`, or `W8G32_F16S`. It pads K upward to 128 and stores three planes:

1. low code plane at offset zero;
2. optional high-bit plane at the next 256-byte boundary;
3. little-endian FP16 scale plane at the next 256-byte boundary after the aligned high plane.

For each row and group, low nibbles pack consecutive signed two's-complement codes with the even element in bits 0..3. Q5/Q6 high bits are bit-packed in logical element order. W8 stores one signed byte per element. Each group has one finite, nonnegative FP16 multiplier. Padding codes are zero and their groups retain a valid scale.

The registered group and plane widths are:

| Format | group | low bytes/group | high bytes/group | scale bytes/group |
|---|---:|---:|---:|---:|
| `Q4G64_F16S` | 64 | 32 | 0 | 2 |
| `Q5G64_F16S` | 64 | 32 | 8 | 2 |
| `Q6G64_F16S` | 64 | 32 | 16 | 2 |
| `W8G32_F16S` | 32 | 32 | 0 | 2 |

The logical reconstruction is `float(code) * float(fp16_scale)` at each element. On the R9700, `Q4G64_F16S` uses this layout only for the row-gathered token embedding; W8G32 objects other than the tiled companion head use it.

## `r9700-q4g64-n16-k16-v1`

This Q4-only rank-two layout requires `N` divisible by 16 and pads K upward to 128. It preserves the exact signed-Q4 codes, FP16 group scales, plane sizes, and reconstruction semantics while ordering each code plane as `[N/16][Kpad/64][4 K16 pairs][16 rows][8 bytes]` and the scale plane as `[N/16][Kpad/64][16 rows]`. Thus code pair `(row, group, pair)` is the little-endian u64 at `((((row/16)*groups+group)*4+pair)*16+(row%16))`; its scale is the u16 at `(((row/16)*groups+group)*16+(row%16))`. The code plane starts at zero and the scale plane begins at the next 256-byte boundary; plane sizes and offsets equal row-split Q4. This is the persistent layout of every `Q4G64_F16S` Linear matrix (the token embedding is row-split). Conversion or the explicit offline transcoders write this order once, and loading performs no repack.

## `r9700-w8g32-n16-k16-v1`

This W8-only rank-two layout requires N divisible by 16 and pads K upward to 128. It preserves each signed W8 code and each exact FP16 G32 scale word. Codes are ordered `[N/16][Kpad/32][2 K16 blocks][16 rows][16 bytes]`; scales are `[N/16][Kpad/32][16 rows]`. The code byte at logical `(row,k)` has offset `(((((row/16)*groups+k/32)*2+(k%32)/16)*16+row%16)*16+k%16)`. Its scale word is at `((row/16)*groups+k/32)*16+row%16` in the scale plane. The code plane starts at zero, the scale plane at the next 256-byte boundary; plane sizes and total encoded bytes equal row-split W8. This is a storage-only permutation, not a numerical-format or quantization-recipe change.

The selective-protected canonical-Q4 DFlash companion requires this layout for `text/output_head` only. All its consumers use the same resident head; no loader repack, duplicate weight, or runtime layout selector is permitted. Other W8 objects and evaluation profiles retain their separately specified row-split layout.

## `row-scaled-k128-v1`

This layout accepts rank-two `F8E4M3_ROW_F32S` matrices `[N,K]`. It pads K upward to 128 and stores the row-major E4M3FN code plane `[N][Kpad]` at offset zero (padding codes zero), then the little-endian FP32 row multipliers `[N]` at the next 256-byte boundary. The inter-plane padding is zero, and the payload ends after the last multiplier.

For Qwen4 dense matrices the layout is unchanged: the FP32 row words are exact widenings of
BF16-rounded source scales, not an alternate BF16 plane. See the
[Qwen4 dense RTN recipe](qwen4-35b-a3b-artifact.md#32-dense-fp8-rtn-payloads).

## `r9700-lq4-n16k64-v1`

This layout accepts rank-two `LQ4` matrices `[N,K]` with `N` divisible by 16 and pads K upward to 128. The code and group planes are ordered in N16 x K64 tiles: tile index `(r / 16) * (Kpad / 64) + k / 64`, and within a tile slot `16 * ((k % 64) / 32) + r % 16`.

1. Code plane at offset zero: 512 bytes per tile, 16 bytes per slot holding the 32 four-bit codes of that row's 32-column group, low nibble for the even column.
2. Group plane at the next 256-byte boundary: 32 bytes per tile, one group code byte per slot.
3. FP32 row multipliers `[N]` at the next 256-byte boundary.

A wave of the small-T kernel reads one contiguous 512-byte code tile per 64-column step; the prefill kernel stages 4 KiB of contiguous tiles per 128-row slab. Plane sizes equal a row-major layout; the tiling is a storage permutation only.

## `moe-expert-tiles-v1`

This layout accepts `E2M1G16_E4M3FN` with shape `[E,H,I]`, where `E` is the
record count and `H` and `I` are positive multiples of 128. A record stores gate and up matrices
`[I,H]` and down `[H,I]`. Object starts and record strides are aligned to 256 bytes.

- Gate|up chunks come first, ordered by `row_tile * (H/128) + k_chunk`. Each holds 16 gate
  rows followed by the same 16 up rows, across the same 128 consecutive K columns. Local rows
  `0..15` are gate and `16..31` are up.
- Down chunks follow in `row_tile * (I/128) + k_chunk` order, each covering 32 rows and 128 K.
- A chunk is 2,304 bytes: 256 scale bytes followed by 2,048 code bytes. For local row `rho` and
  local column `kappa`, let `g = rho % 8`, `k = rho // 8`, `c = kappa // 32`, `i = kappa % 32`,
  and `L = 4*g + c`. Offsets are relative to the start of the chunk:

  ```text
  scale_byte = 8*L + 2*k + i//16
  code_byte  = 256 + 16*(32*(i//8) + L) + 4*k + (i%8)//2
  code_shift = 4*(i%2)                  # low nibble for the even column
  ```

- The record stride is `align_up(2304 * ((I/16)*(H/128) + (H/32)*(I/128)), 256)`.
  Record padding, if any, is zero; there is no header or matrix multiplier inside a record.
  The payload is exactly `E * record_stride` bytes.

For the closed Qwen4 inventory, the multipliers and layer/expert order are specified in the
[Qwen4 artifact contract](qwen4-35b-a3b-artifact.md#6-routed-experts).

## `blockscale-k16-m128x4-v1`

This layout accepts only `NVFP4` rank-two `[N,K]` matrices, with `N` a positive
multiple of 128 and `K` a positive multiple of 64. The row-major E2M1 code plane is `N*K/2` bytes;
the even column is the low nibble. The E4M3FN scale plane starts at the next 256-byte boundary
(which is already the end of the code plane for these shapes) and occupies `N*K/16` bytes.
The final four bytes are the little-endian FP32 weight divisor.

For logical row `r` and group `g = k//16`, the scale byte offset relative to its plane is:

```text
((r//128)*(K//64) + g//4)*512 + (r%32)*16 + ((r%128)//32)*4 + g%4
```

The layout preserves the code and scale words and the divisor exactly. See the
[Qwen4 companion contract](qwen4-35b-a3b-artifact.md#10-optional-causal-dflash2-companion).

## `raw-bytes-v1`

Resources are exact nonempty byte strings with alignment one. Target inventories use this encoding
for the six frontend tokenizer/template/preprocessor resources, which are retained on the host.
Tensor placement is target-owned. For example, the [Qwen4 binding contract](qwen4-35b-a3b-artifact.md#9-binding-requirements)
keeps the BF16 embedding in mapped host memory and streams the routed expert bank from the
original open file rather than materializing it in the dense device arena.
