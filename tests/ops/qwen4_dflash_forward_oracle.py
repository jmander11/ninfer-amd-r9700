"""Audit the two-frame Qwen4 DFlash graph against the S15-REF CPU drafter.

Run from the repo root with PYTHONPATH=.; requires the in-tree S15-REF
`Drafter.context(features, positions)`, `hidden(cache, positions, anchor, frontier,
K)`, `stable_topk` and `selector_walk` interfaces, not upstream's standalone
script. The generated taps stress append/replay; they cannot verify tap provenance.
S10b: feed the real Forward next-mixer reads [20,24,28,32,36] and real anchors
into the same complete-K7 gate, and compare to the stream-mean negative control.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tools.artifact.container import Artifact
from tools.artifact.layouts import decode_fp8_row_scaled_words, decode_nvfp4_words
from tools.convert.qwen4_35b_a3b.dflash import inventory
from tools.reference.qwen4_35b_a3b import dflash2 as ref

BATCH, SLOTS, APPEND, DEPTH, VOCAB = 2, 3, 32, 7, 248320
# Each row is (anchor, frontier after append, accepted append count, physical lane).
FRAMES = (((1516, 32, 32, 0), (198, 17, 17, 2)), ((271, 2051, 8, 2), (785, 37, 5, 0)))
RING_SHAPE = (SLOTS, ref.KVH, ref.WINDOW, ref.HD)


def read(path, dtype, shape):
    return np.fromfile(path, dtype=dtype).reshape(shape)


def as_bf16(words):
    return torch.from_numpy(words).view(torch.bfloat16)


def write_bf16(path, values):
    torch.from_numpy(values.astype("<f4")).bfloat16().view(torch.uint16).numpy().tofile(path)


def represented(drafter, path):
    with Artifact.open(path) as artifact:
        levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
        for item in inventory():
            spec = item.spec
            if spec.format == "BF16":
                (name,), (shape,) = item.sources, item.source_shapes
                drafter.w[name] = as_bf16(
                    np.frombuffer(artifact.payload(spec.name), "<u2").copy().reshape(shape)
                )
                continue
            assert spec.format == "NVFP4", spec.format
            codes, scales, divisor = decode_nvfp4_words(artifact.payload(spec.name), spec.shape)
            scale = scales.contiguous().view(torch.float8_e4m3fn).float()
            weights = torch.empty(spec.shape)
            for lo in range(0, len(weights), 128):
                tile = codes[lo : lo + 128].long()
                by_byte = torch.stack((levels[tile & 15], levels[tile >> 4]), -1)
                weights[lo : lo + 128] = (
                    by_byte.reshape(len(tile), -1, 16)
                    * (scale[lo : lo + 128] / divisor)[:, :, None]
                ).flatten(1)
            start = 0
            for name, shape in zip(item.sources, item.source_shapes, strict=True):
                drafter.w[name] = weights[start : start + shape[0]]
                start += shape[0]
        drafter.embed = as_bf16(
            np.frombuffer(artifact.payload("text/token_embedding"), "<u2")
            .copy()
            .reshape(VOCAB, ref.HIDDEN)
        )
        codes, scale = decode_fp8_row_scaled_words(
            artifact.payload("text/output_head"), (VOCAB, ref.HIDDEN)
        )
        drafter.head = torch.empty((ref.DOMAIN, ref.HIDDEN))
        for lo in range(0, ref.DOMAIN, 2048):
            hi = min(lo + 2048, ref.DOMAIN)
            drafter.head[lo:hi] = (
                codes[lo:hi].contiguous().view(torch.float8_e4m3fn).float() * scale[lo:hi, None]
            )


def layer_from_residual(w, layer, x, cache, context_pos, frontier):
    """Teacher-forced diagnosis only: the gate never uses these substituted residuals."""
    p, a = f"layers.{layer}.", f"layers.{layer}.self_attn."
    pos = frontier + torch.arange(DEPTH + 1)
    visible = ref.causal_window(pos, torch.cat((context_pos, pos)), ref.WINDOW)
    z, dyn = ref.prepare(ref.norm(x, w[p + "input_layernorm.weight"]), w, p + "attention_conv")
    q = ref.rope(
        ref.norm(
            ref.linear(z, w[a + "q_proj.weight"]).reshape(-1, ref.QH, ref.HD),
            w[a + "q_norm.weight"],
        ),
        pos,
    ).transpose(0, 1)
    k = ref.rope(
        ref.norm(
            ref.linear(z, w[a + "k_proj.weight"]).reshape(-1, ref.KVH, ref.HD),
            w[a + "k_norm.weight"],
        ),
        pos,
    )
    v = ref.linear(z, w[a + "v_proj.weight"]).reshape(-1, ref.KVH, ref.HD)
    ck, cv = cache
    k = torch.cat((ck, k)).transpose(0, 1).repeat_interleave(ref.QH // ref.KVH, 0)
    v = torch.cat((cv, v)).transpose(0, 1).repeat_interleave(ref.QH // ref.KVH, 0)
    scores = ((q @ k.transpose(1, 2)) / ref.HD**0.5).masked_fill(~visible, -torch.inf)
    att = ref.bf((scores.softmax(-1) @ v).transpose(0, 1).reshape(-1, ref.HIDDEN))
    x = ref.bf(
        x
        + ref.conv(
            ref.linear(att, w[a + "o_proj.weight"]), w[p + "attention_conv.base_kernel"], dyn, 1
        )
    )
    z, dyn = ref.prepare(ref.norm(x, w[p + "post_attention_layernorm.weight"]), w, p + "mlp_conv")
    gu = ref.bf(
        F.silu(ref.linear(z, w[p + "mlp.gate_proj.weight"]))
        * ref.linear(z, w[p + "mlp.up_proj.weight"])
    )
    return ref.bf(
        x
        + ref.conv(
            ref.linear(gu, w[p + "mlp.down_proj.weight"]), w[p + "mlp_conv.base_kernel"], dyn, 1
        )
    )


def rel(actual, expected):
    return (actual - expected).norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-12)


def gate_k7(drafter, h, anchor, gpu_h, gpu_logits, ids, path, q):
    """Gate every hop; a first near-tie does not excuse the rest of the walk."""
    weight = drafter.w["candidate_selector.hidden_projection.weight"]
    pred = drafter.w["candidate_selector.predecessor_codebook"]
    succ = drafter.w["candidate_selector.successor_codebook"]
    values, top = ref.stable_topk(gpu_logits, ref.TOPK)
    gpu_proj = ref.linear(gpu_h, weight)
    assert np.array_equal(ids, top.numpy()), "full-domain top16/tie order"
    walk = ref.selector_walk(top, values, gpu_proj, pred, succ, anchor)
    assert np.array_equal(path, walk["draft_ids"]), "greedy walk on represented device inputs"
    assert np.array_equal(q, (ids == path[:, None]).astype(np.float32)), "greedy one-hot q"

    ref_logits = ref.bf(h @ drafter.head.T)
    expected_values, expected_ids = ref.stable_topk(ref_logits, ref.TOPK)
    projected = ref.linear(h, weight)
    expected = ref.selector_walk(expected_ids, expected_values, projected, pred, succ, anchor)
    cosine = F.cosine_similarity(gpu_h, h)
    error = rel(gpu_logits, ref_logits)
    print(
        f"  complete K7 cosine={cosine.tolist()}, logit relL2={error.tolist()}, "
        f"free-running exact={np.count_nonzero(path == expected['draft_ids'])}/{DEPTH}"
    )
    violations = []
    prev = anchor
    for j, token in enumerate(path):
        # Absolute allowance on competitive logits, in logit units. Logits on
        # both shortlists must satisfy it; every displaced top-16 entry must
        # be within 2*allowance of the cutoff. Test the Markov margin using the
        # actual predecessor, including at hops after a permitted near-tie.
        union = torch.unique(torch.cat((expected_ids[j], top[j])))
        unary_error = (gpu_logits[j, union] - ref_logits[j, union]).abs().max().item()
        floor = float(expected_values[j, -1])
        spread = floor - ref_logits[j, top[j]].min().item()
        cond = pred[prev].float() * projected[j]
        ids_j = expected_ids[j]
        scores = expected_values[j] + succ[ids_j].float() @ cond
        chosen = ref_logits[j, token] + succ[token].float() @ cond
        regret = max(0.0, float(scores.max() - chosen))
        term_error = (
            (succ[union].float() @ (pred[prev].float() * (gpu_proj[j] - projected[j])))
            .abs()
            .max()
            .item()
        )
        print(
            f"    hop{j + 1} unary={unary_error:.4f} cutoff={spread:.4f} "
            f"markov={term_error:.4f} greedy_regret={regret:.4f}"
        )
        # With unchanged support, a winner's score may lose by no more than
        # twice the measured score perturbation. Also cap the absolute regret
        # independently of the observed perturbation (including changed support).
        if (
            unary_error > 1.0
            or spread > 1.0
            or term_error > 0.65
            or regret > 1.0
            or (
                regret > 2 * (unary_error + term_error) + 1e-5
                and int(ids_j[scores.argmax()]) in ids[j]
            )
        ):
            violations.append(j + 1)
        prev = token
    assert cosine.min() > 0.99 and error.max() < 0.16, "free-running hidden/logit drift at K7"
    assert not violations, f"free-running shortlist/Markov margins at hops {violations}"


def compare_frame(drafter, directory, rows, oracle_ring, previous):
    w = drafter.w
    taps = as_bf16(read(directory / "taps.bf16", "<u2", (BATCH, APPEND, 5 * ref.HIDDEN)))
    hidden = as_bf16(read(directory / "hidden.bf16", "<u2", (BATCH, DEPTH, ref.HIDDEN))).float()
    logits = as_bf16(read(directory / "logits.bf16", "<u2", (BATCH, DEPTH, VOCAB))).float()[
        ..., : ref.DOMAIN
    ]
    layers = as_bf16(
        read(directory / "layers.bf16", "<u2", (ref.LAYERS, BATCH, DEPTH + 1, ref.HIDDEN))
    ).float()
    ids = read(directory / "top.i32", "<i4", (BATCH, DEPTH, ref.TOPK))
    path = read(directory / "path.i32", "<i4", (BATCH, DEPTH))
    q = read(directory / "q.f32", "<f4", (BATCH, DEPTH, ref.TOPK))
    values = read(directory / "append-v.bf16", "<u2", (ref.LAYERS, BATCH, APPEND, ref.KVH, ref.HD))
    gpu_ring = [
        [read(directory / f"ring-{key}-{i}.bf16", "<u2", RING_SHAPE) for key in ("k", "v")]
        for i in range(ref.LAYERS)
    ]
    touched = np.zeros((SLOTS, ref.WINDOW), dtype=bool)
    for row, (anchor, frontier, count, lane) in enumerate(rows):
        positions = torch.arange(frontier - count, frontier)
        physical = positions.numpy() % ref.WINDOW
        assert not touched[lane, physical].any()
        touched[lane, physical] = True
        new = drafter.context(taps[row, :count], positions)
        context_pos = torch.arange(max(0, frontier - ref.WINDOW), frontier)
        slots = context_pos.numpy() % ref.WINDOW
        cache = []
        for i, (new_k, new_v) in enumerate(new):
            ok, ov = oracle_ring[i]
            gk, gv = gpu_ring[i]
            for plane, observed, expected in ((ok, gk, new_k), (ov, gv, new_v)):
                plane[lane, :, physical, :] = expected.bfloat16().view(torch.uint16).numpy()
                assert (
                    rel(as_bf16(observed[lane, :, physical, :]).float(), expected).max() < 0.012
                ), "append K/V math"
            assert np.array_equal(gv[lane, :, physical, :], values[i, row, :count]), (
                "exact appended V"
            )
            cache.append(tuple(as_bf16(plane[lane, :, slots, :]).float() for plane in (ok, ov)))
        print(f"{directory.name} row={row} lane={lane} frontier={frontier} appended={count}")
        x = drafter.embed[torch.tensor([anchor] + [ref.MASK] * DEPTH)].float()
        local_error = []
        for i in range(ref.LAYERS):
            local = layer_from_residual(w, i, x, cache[i], context_pos, frontier)
            local_error.append(float(rel(layers[i, row], local).max()))
            x = layers[i, row]
        final = ref.norm(x[1:], w["norm.weight"])
        head_error = float(rel(logits[row], ref.bf(hidden[row] @ drafter.head.T)).max())
        print(f"  teacher-forced layer relL2={local_error}, head={head_error:.6f}")
        assert max(local_error) < 0.045, "teacher-forced layer drift"
        assert rel(hidden[row], final).max() < 0.004, "final RMS drift"
        assert head_error < 0.004, "full FP8 head drift"
        h = drafter.hidden(cache, context_pos, anchor, frontier, DEPTH)
        gate_k7(drafter, h, anchor, hidden[row], logits[row], ids[row], path[row], q[row])
    for actual, before in zip(gpu_ring, previous, strict=True):
        for plane, old in zip(actual, before, strict=True):
            assert np.array_equal(
                plane.transpose(0, 2, 1, 3)[~touched], old.transpose(0, 2, 1, 3)[~touched]
            ), "untouched ring planes"
    return gpu_ring


@torch.inference_mode()
def compare(args):
    drafter = ref.Drafter(args.drafter, args.checkpoint)
    represented(drafter, args.artifact)
    initial = [read(args.capture / f"initial-{key}.bf16", "<u2", RING_SHAPE) for key in ("k", "v")]
    previous = [initial for _ in range(ref.LAYERS)]
    ring = [[plane.copy() for plane in initial] for _ in range(ref.LAYERS)]
    for frame, rows in enumerate(FRAMES):
        previous = compare_frame(drafter, args.capture / f"frame{frame}", rows, ring, previous)
    print("Qwen4 DFlash represented-artifact K7 and two-frame ring replay PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--drafter", type=Path)
    parser.add_argument("--artifact", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    if args.generate:
        rng = np.random.default_rng(52024283236)
        args.capture.mkdir(parents=True, exist_ok=True)
        for key in ("k", "v"):
            write_bf16(args.capture / f"initial-{key}.bf16", rng.normal(0, 0.2, RING_SHAPE))
        for frame in range(len(FRAMES)):
            directory = args.capture / f"frame{frame}"
            directory.mkdir(exist_ok=True)
            taps = rng.normal(0, 0.2, (BATCH, APPEND, 5, ref.HIDDEN))
            write_bf16(directory / "taps.bf16", taps)
    else:
        if not (args.checkpoint and args.drafter and args.artifact):
            parser.error("comparison requires --checkpoint, --drafter and --artifact")
        compare(args)


if __name__ == "__main__":
    main()
