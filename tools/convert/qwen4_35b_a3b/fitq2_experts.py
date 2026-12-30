"""FITQ 2.0 routed experts for NInfer (Qwen4-35B-A3B): expert records, side file and test vectors.
Input: a FITQ 2.0 checkpoint folder (fitq_manifest.json and its safetensors shards) whose routed experts are
`packed` trellis tensors of codes fq2p5 .. fq5 with rot_in = rot_out = 128 (docs/maintainer/qwen4-fitq2-experts.md).

  records DIR OUT [ARTIFACT OFFSET]   10240 fixed records of 1,769,472 bytes: gate_up streams, then down streams
                                      (file bytes, as is)
  side DIR OUT                        per-layer side blocks (codes, units, row scales, signs) and the down streams
                                      that do not fit
A layer whose shards are missing keeps the artifact's own 4-bit records (ARTIFACT = the .ninfer file, OFFSET = absolute
offset of text/routed_experts/records: payload_offset + the object's offset from tools/artifact/inspect.py --objects);
the side file's header marks the layers that are FITQ.
  vector DIR OUT L T SEED  one layer's check: T tokens, records of the experts used, expected routed contributions

`records` and `side` copy bytes only (no numpy), so they can run on the machine that holds the shards.
`vector` needs numpy and the format's reference decoder (the reader2 folder of the FITQ repository), path in FITQ_READER2;
tools/r9700/fitq_experts_check.hip compares the kernels with it.

Side file: 256-byte header ("NIFITQ2S", u32 version 1, layers, experts, 0, u64 layer block bytes, blob offset, blob bytes,
record bytes, FITQ layer mask), 40 layer blocks, then a blob. Layer block:
  [256] x 32 bytes   u8 code_gate_up, u8 code_down, u8 down_in_blob, u8 0, f32 unit_gate_up, f32 unit_down,
                     u32 down_offset (in the record, or from the start of the side file), 16 bytes 0
  256 bytes          gate_up input signs of the layer (bit i of little-endian u32 words; 1 = negate)
  [256][1024] f32    gate_up s_row         [256][2048] f32   down s_row
  [256] x 128 bytes  gate_up output signs  [256] x 256 bytes down output signs   [256] x 64 bytes down input signs
"""

import json
import os
import struct
import sys
from pathlib import Path

LAYERS, EXPERTS, H, INTER = 40, 256, 2048, 512
RECORD = 1769472
CODES = {
    "fq2p5": (0, 20),
    "fq3": (1, 24),
    "fq3p5": (2, 28),
    "fq4": (3, 32),
    "fq4p5": (4, 36),
    "fq5": (5, 40),
    "fq2": (6, 16),
    "fq1p75": (7, 14),
}
GU_TILES, DN_TILES = (2 * INTER // 16) * (H // 16), (H // 16) * (INTER // 16)
OFF_SIGN_IN = EXPERTS * 32
OFF_SROW_GU = OFF_SIGN_IN + H // 8
OFF_SROW_DN = OFF_SROW_GU + EXPERTS * 2 * INTER * 4
OFF_OSIGN_GU = OFF_SROW_DN + EXPERTS * H * 4
OFF_OSIGN_DN = OFF_OSIGN_GU + EXPERTS * (2 * INTER // 8)
OFF_ISIGN_DN = OFF_OSIGN_DN + EXPERTS * (H // 8)
LAYER_BLOCK = OFF_ISIGN_DN + EXPERTS * (INTER // 8)
SIDE_HEADER = 256
assert LAYER_BLOCK % 256 == 0


class Model:
    def __init__(self, folder):
        self.manifest = json.loads(Path(folder, "fitq_manifest.json").read_text())
        self.tensors = self.manifest["tensors"]
        self.where, self.fds = {}, {}
        for name in sorted(os.listdir(folder)):
            if not (name.startswith("model-") and name.endswith(".safetensors")):
                continue
            path = os.path.join(folder, name)
            size = os.path.getsize(path)
            with open(path, "rb") as f:
                first = f.read(8)
                n = struct.unpack("<Q", first)[0] if len(first) == 8 else size
                if 8 + n > size:  # still being downloaded
                    continue
                header = json.loads(f.read(n))
            for key, value in header.items():
                if key != "__metadata__":
                    b, e = value["data_offsets"]
                    if (
                        8 + n + e <= size
                    ):  # a shard still being downloaded counts up to its present end
                        self.where[key] = (path, 8 + n + b, e - b)

    def part(self, tensor, part):
        path, offset, size = self.where[self.tensors[tensor]["parts"][part]]
        fd = self.fds.get(path)
        if fd is None:
            fd = self.fds[path] = os.open(path, os.O_RDONLY)
        data = os.pread(fd, size, offset)
        assert len(data) == size
        return data

    def expert(self, layer, expert):
        base = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
        gu, dn = self.tensors[base + "gate_up"], self.tensors[base + "down"]
        for rec, shape in ((gu, [2 * INTER, H]), (dn, [H, INTER])):
            assert (
                rec["kind"] == "packed"
                and rec["shape"] == shape
                and rec["rot_in"] == 128
                and rec["rot_out"] == 128
            )
            assert rec["tile_order"] == "input_major" and rec["code"] in CODES
        assert gu["sign_in"] == f"L{layer}.in.mlp.experts.gate_up"
        return base + "gate_up", base + "down", gu, dn


def has_layer(model, layer):
    for expert in range(EXPERTS):
        base = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
        for name in (base + "gate_up", base + "down", model.tensors[base + "down"]["sign_in"]):
            if any(part not in model.where for part in model.tensors[name]["parts"].values()):
                return False
    return all(
        part in model.where
        for part in model.tensors[f"L{layer}.in.mlp.experts.gate_up"]["parts"].values()
    )


def record_bytes(model, layer, expert):
    """(record, down streams if they go to the blob else None)"""
    gname, dname, gu, dn = model.expert(layer, expert)
    g, d = model.part(gname, "streams"), model.part(dname, "streams")
    assert (
        len(g) == GU_TILES * 4 * CODES[gu["code"]][1]
        and len(d) == DN_TILES * 4 * CODES[dn["code"]][1]
    )
    if len(g) + len(d) <= RECORD:
        return g + d + bytes(RECORD - len(g) - len(d)), None
    return g + bytes(RECORD - len(g)), d


def layer_block(model, layer, blob, blob_base):
    head, srow_gu, srow_dn, osign_gu, osign_dn, isign_dn = [], [], [], [], [], []
    for expert in range(EXPERTS):
        gname, dname, gu, dn = model.expert(layer, expert)
        glen = GU_TILES * 4 * CODES[gu["code"]][1]
        dlen = DN_TILES * 4 * CODES[dn["code"]][1]
        in_blob, offset = 0, glen
        if glen + dlen > RECORD:
            in_blob, offset = 1, blob_base + len(blob)
            blob += model.part(dname, "streams")
            blob += bytes(-len(blob) % 256)
        head.append(
            struct.pack(
                "<BBBBffI16x",
                CODES[gu["code"]][0],
                CODES[dn["code"]][0],
                in_blob,
                0,
                gu["unit"],
                dn["unit"],
                offset,
            )
        )
        srow_gu.append(model.part(gname, "s_row"))
        srow_dn.append(model.part(dname, "s_row"))
        osign_gu.append(model.part(gname, "out_signs"))
        osign_dn.append(model.part(dname, "out_signs"))
        isign_dn.append(model.part(dn["sign_in"], "bits"))
        assert (
            len(srow_gu[-1]),
            len(srow_dn[-1]),
            len(osign_gu[-1]),
            len(osign_dn[-1]),
            len(isign_dn[-1]),
        ) == (2 * INTER * 4, H * 4, 2 * INTER // 8, H // 8, INTER // 8)
    sign_in = model.part(f"L{layer}.in.mlp.experts.gate_up", "bits")
    assert len(sign_in) == H // 8
    block = (
        b"".join(head)
        + sign_in
        + b"".join(srow_gu)
        + b"".join(srow_dn)
        + b"".join(osign_gu)
        + b"".join(osign_dn)
        + b"".join(isign_dn)
    )
    assert len(block) == LAYER_BLOCK
    return block


def write_side(model, out):
    blob = bytearray()
    blob_base = SIDE_HEADER + LAYERS * LAYER_BLOCK
    mask = 0
    with open(out, "wb") as f:
        f.seek(SIDE_HEADER)
        for layer in range(LAYERS):
            if has_layer(model, layer):
                mask |= 1 << layer
                f.write(layer_block(model, layer, blob, blob_base))
            else:
                f.write(bytes(LAYER_BLOCK))
        f.write(blob)
        f.seek(0)
        f.write(
            struct.pack(
                "<8sIIIIQQQQQ",
                b"NIFITQ2S",
                1,
                LAYERS,
                EXPERTS,
                0,
                LAYER_BLOCK,
                blob_base,
                len(blob),
                RECORD,
                mask,
            )
        )
    print(
        f"side: {blob_base + len(blob)} bytes, blob {len(blob)} bytes, FITQ layers {mask.bit_count()} (mask {mask:#x})"
    )


def write_records(model, out, artifact=None, offset=0):
    fd = os.open(artifact, os.O_RDONLY) if artifact else None
    with open(out, "wb") as f:
        for layer in range(LAYERS):
            fitq = has_layer(model, layer)
            if fitq:
                for expert in range(EXPERTS):  # no padding: the side file gives the sizes
                    gname, dname, _, _ = model.expert(layer, expert)
                    g, d = model.part(gname, "streams"), model.part(dname, "streams")
                    f.write(g if len(g) + len(d) > RECORD else g + d)
            else:
                assert fd is not None, f"layer {layer} is missing and no artifact was given"
                for expert in range(EXPERTS):
                    data = os.pread(fd, RECORD, offset + (layer * EXPERTS + expert) * RECORD)
                    assert len(data) == RECORD
                    f.write(data)
            print(f"layer {layer} {'fitq' if fitq else 'artifact'}", flush=True)


def write_vector(model, out, layer, tokens, seed):
    import numpy as np

    sys.path.insert(0, os.environ["FITQ_READER2"])
    import fitq_codec as fc

    F32 = np.float32
    rng = np.random.default_rng(seed)
    codes = [
        (model.expert(layer, e)[2]["code"], model.expert(layer, e)[3]["code"])
        for e in range(EXPERTS)
    ]
    in_blob = [
        e
        for e in range(EXPERTS)
        if GU_TILES * 4 * CODES[codes[e][0]][1] + DN_TILES * 4 * CODES[codes[e][1]][1] > RECORD
    ]
    # one expert per code pair present in the layer (those kept in the blob first), then random ones up to 12
    chosen, seen = [], set()
    for e in in_blob + list(range(EXPERTS)):
        if codes[e] not in seen and e not in chosen:
            seen.add(codes[e])
            chosen.append(e)
    chosen = chosen[:24]
    while len(chosen) < 12:
        e = int(rng.integers(EXPERTS))
        if e not in chosen:
            chosen.append(e)
    ids = np.stack([rng.choice(chosen, 8, replace=False) for _ in range(tokens)]).astype(np.int32)
    weights = rng.random((tokens, 8), dtype=F32) * F32(0.3) + F32(0.02)
    x = (
        rng.standard_normal((tokens, H))
        * rng.choice([0.2, 1.0, 5.0], (tokens, 1))
        * np.exp(rng.standard_normal((tokens, H)) * 0.5)
    ).astype(F32)
    x = (x.view(np.uint32) + np.uint32(0x8000) & np.uint32(0xFFFF0000)).view(F32)  # BF16 values
    xbits = (x.view(np.uint32) >> 16).astype(np.uint16)

    def signs(raw, n):
        return (1.0 - 2.0 * fc.sign_bits(np.frombuffer(raw, np.uint8), n)).astype(F32)

    def fwht(v):  # float32 butterflies in the kernel's order, last axis in blocks of 128
        shape = v.shape
        v = v.reshape(-1, 128).copy()
        h = 1
        while h < 128:
            y = v.reshape(-1, 128 // (2 * h), 2, h)
            v = np.stack((y[:, :, 0] + y[:, :, 1], y[:, :, 0] - y[:, :, 1]), axis=2).reshape(
                -1, 128
            )
            h *= 2
        return (v * F32(0.08838834764831845)).reshape(shape)

    def a8(v):
        b = v.reshape(v.shape[0], -1, 128)
        amax = np.maximum(np.abs(b).max(axis=2), F32(1e-8))
        a = np.clip(np.rint(b * (F32(127.0) / amax)[:, :, None]), -127, 127).astype(np.int64)
        scale = amax / F32(127.0)
        return a, scale, scale * a.sum(axis=2).astype(F32)

    def matrix(name, rec):
        ct = fc.CODE_TYPES_V2[rec["code"]]
        rows, cols = rec["shape"]
        w = (
            np.frombuffer(model.part(name, "streams"), "<u4")
            .reshape(cols // 16, rows // 16, ct.W)
            .transpose(1, 0, 2)
        )
        q = fc.tiles_to_matrix(
            fc.decode_rings(np.ascontiguousarray(w).reshape(-1, ct.W), 256, ct), rows, cols
        )
        srow = np.frombuffer(model.part(name, "s_row"), "<f4")
        sig_out = fc.sign_bits(np.frombuffer(model.part(name, "out_signs"), np.uint8), rows)
        sig_in = fc.sign_bits(np.frombuffer(model.part(rec["sign_in"], "bits"), np.uint8), cols)
        exact = fc.unrotate(
            fc.q_to_weight(q, ct, rec["unit"], srow), sig_in, 128, sig_out, 128
        ).astype(np.float64)
        return (
            q.astype(np.int64),
            ct,
            srow,
            F32(rec["unit"]),
            (1.0 - 2.0 * sig_in).astype(F32),
            (1.0 - 2.0 * sig_out).astype(F32),
            exact,
        )

    def product(
        m, a, scale, ps
    ):  # a [n, blocks, 128] -> [n, rows], the kernel's epilogue then output rotation
        q, ct, srow, unit, _, sig_out, _ = m
        acc = np.einsum("rbk,nbk->nrb", q.reshape(q.shape[0], -1, 128), a)
        f = np.zeros(acc.shape[:2], F32)
        cs = np.zeros(acc.shape[0], F32)
        for b in range(acc.shape[2]):
            f += scale[:, b, None] * acc[:, :, b].astype(F32)
            cs += ps[:, b]
        z = (srow * unit)[None, :] * (f - F32(ct.centre) * cs[:, None])
        return fwht(z) * sig_out[None, :]

    mats = {
        int(e): (
            matrix(model.expert(layer, e)[0], model.expert(layer, e)[2]),
            matrix(model.expert(layer, e)[1], model.expert(layer, e)[3]),
        )
        for e in np.unique(ids)
    }
    sign_in = signs(model.part(f"L{layer}.in.mlp.experts.gate_up", "bits"), H)
    ax, sx, px = a8(fwht(x * sign_in[None, :]))
    gu = np.zeros((tokens * 8, 2 * INTER), F32)
    emulated = np.zeros((tokens * 8, H), F32)
    exact = np.zeros((tokens * 8, H), F32)
    for t in range(tokens):
        for j in range(8):
            g, d = mats[int(ids[t, j])]
            s = 8 * t + j
            gu[s] = product(g, ax[t : t + 1], sx[t : t + 1], px[t : t + 1])[0]
            gated = (gu[s, :INTER] / (F32(1.0) + np.exp(-gu[s, :INTER]))) * gu[s, INTER:]
            ag, sg, pg = a8(fwht(gated * d[4])[None, :])
            emulated[s] = product(d, ag, sg, pg)[0] * weights[t, j]
            ge = g[6] @ x[t].astype(np.float64)
            exact[s] = (d[6] @ ((ge[:INTER] / (1.0 + np.exp(-ge[:INTER]))) * ge[INTER:])) * weights[
                t, j
            ]
    used = [int(e) for e in np.unique(ids)]
    with open(out, "wb") as f:
        f.write(struct.pack("<8sIIII", b"NIFITQ2V", layer, tokens, len(used), 0))
        f.write(np.array(used, np.int32).tobytes())
        for e in used:
            f.write(record_bytes(model, layer, e)[0])
        f.writelines(a.tobytes() for a in (xbits, ids, weights, gu, emulated, exact))
    err = np.linalg.norm(emulated - exact) / np.linalg.norm(exact)
    print(f"vector: layer {layer}, {tokens} tokens, experts {used}")
    print("codes:", sorted({codes[e] for e in used}), "in blob:", [e for e in used if e in in_blob])
    print(f"8-bit activation path against exact weights: relative error {err:.5f}")


def main():
    cmd, folder, out = sys.argv[1:4]
    model = Model(folder)
    if cmd == "records":
        write_records(model, out, *(sys.argv[4], int(sys.argv[5])) if len(sys.argv) > 5 else ())
    elif cmd == "side":
        write_side(model, out)
    elif cmd == "vector":
        write_vector(model, out, int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
