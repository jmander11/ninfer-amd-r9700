"""FITQ 2.0 dense matrices for NInfer (Qwen4-35B-A3B): python3 -m tools.convert.qwen4_35b_a3b.fitq2_dense CHECKPOINT_DIR PREFIX.dense

Takes the attention and GDN projections and the output head that the checkpoint stores `packed` (codes fq4p5 to fq6,
rot_in 128, rot_out 1 or 128, input_major tiles) under their names in the model file. Copies bytes; the only arithmetic is
row scale times unit. See docs/maintainer/qwen4-fitq2-experts.md.

File: "NIFITQ2D", u32 version 1, u32 matrices, u64 file bytes, 40 bytes 0. Per matrix 128 bytes: name[72], u32 columns, rows,
W (32-bit words a tile), blocks, u64 offsets of the input sign bits and of the block table, 24 bytes 0. A block is 128 output
rows, 32 bytes: u64 offsets of its first tile row's words, of its FP32 row scales and of its output sign bits (0: the output is
not rotated), u32 words from one column tile to the next, u32 first row in the matrix.
"""

import struct
import sys

import numpy as np

from tools.convert.qwen4_35b_a3b.fitq2_experts import Model
from tools.convert.qwen4_35b_a3b.inventory import QSA_LAYERS

WORDS = {"fq4p5": 36, "fq5": 40, "fq5p5": 44, "fq6": 48}
BLOCK = struct.Struct("<QQQII")


def matrices():
    """Name in the model file and the checkpoint tensors it is made of."""
    for layer in range(40):
        source, name = f"model.language_model.layers.{layer}.", f"text/layers/{layer}/"
        if layer in QSA_LAYERS:
            yield (
                name + "attention/query_key_gate_value",
                [source + f"self_attn.{k}_proj.weight" for k in "qkv"],
            )
            yield name + "attention/output", [source + "self_attn.o_proj.weight"]
        else:
            yield (
                name + "gdn/query_key_value_z",
                [
                    source + "linear_attn.in_proj_qkv.weight",
                    source + "linear_attn.in_proj_z.weight",
                ],
            )
            yield name + "gdn/output", [source + "linear_attn.out_proj.weight"]
    yield "text/output_head", ["lm_head.weight"]


def first_row(name, tensor, block):
    """Row of the model file's matrix where a 128-row block of a source tensor starts."""
    row = 128 * block
    if "attention/query" not in name:
        return row + (8192 if tensor == 1 else 0)
    if (
        tensor == 0
    ):  # q_proj holds 16 x [query 256, gate 256]; the matrix holds query 4096 | key 512 | gate 4096 | value 512
        head, rest = divmod(row, 512)
        return 256 * head + rest if rest < 256 else 4096 + 512 + 256 * head + rest - 256
    return row + (4096 if tensor == 1 else 4096 + 512 + 4096)


def write(model, path):
    tensors = model.tensors
    packed = [(n, s) for n, s in matrices() if all(tensors[x]["kind"] == "packed" for x in s)]
    heads = []
    with open(path, "wb") as out:
        out.write(bytes(64 + 128 * len(packed)))

        def put(data):
            out.write(bytes(-out.tell() % 256))
            at = out.tell()
            out.write(data)
            return at

        for name, sources in packed:
            codes = {tensors[x]["code"] for x in sources}
            signs = {tensors[x]["sign_in"] for x in sources}
            if len(codes) != 1 or len(signs) != 1:
                raise SystemExit(f"{name}: its tensors differ in code or input signs")
            words, columns = WORDS[codes.pop()], tensors[sources[0]]["shape"][1]
            sign_in, blocks = put(model.part(signs.pop(), "bits")), []
            for i, source in enumerate(sources):
                t = tensors[source]
                rows = t["shape"][0]
                if (
                    t["shape"][1] != columns
                    or t["rot_in"] != 128
                    or t["rot_out"] not in (1, 128)
                    or t["tile_order"] != "input_major"
                ):
                    raise SystemExit(f"{source}: unsupported shape, rotation or tile order")
                streams = put(model.part(source, "streams"))
                scale = np.frombuffer(model.part(source, "s_row"), "<f4") * np.float32(t["unit"])
                scales = put(scale.astype("<f4").tobytes())
                sign_out = put(model.part(source, "out_signs")) if t["rot_out"] == 128 else None
                for b in range(rows // 128):
                    blocks.append(
                        (
                            streams + 8 * b * words * 4,
                            scales + 512 * b,
                            0 if sign_out is None else sign_out + 16 * b,
                            rows // 16 * words,
                            first_row(name, i, b),
                        )
                    )
            blocks.sort(key=lambda b: b[4])
            if [b[4] for b in blocks] != list(range(0, 128 * len(blocks), 128)):
                raise SystemExit(f"{name}: its blocks do not cover the matrix")
            table = put(b"".join(BLOCK.pack(*b) for b in blocks))
            heads.append(
                struct.pack(
                    "<72sIIIIQQ24x",
                    name.encode(),
                    columns,
                    128 * len(blocks),
                    words,
                    len(blocks),
                    sign_in,
                    table,
                )
            )
        size = put(b"")
        out.truncate(size)
        out.seek(0)
        out.write(struct.pack("<8sIIQ40x", b"NIFITQ2D", 1, len(packed), size) + b"".join(heads))
    print(len(packed), "matrices,", size, "bytes")


if __name__ == "__main__":
    write(Model(sys.argv[1]), sys.argv[2])
