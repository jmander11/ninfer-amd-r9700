"""Independent CPU oracle of the Qwen4-35B-A3B causal DFlash2 drafter and greedy proposals.

The drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, `DFlash2DraftModel`) is evaluated from its BF16
checkpoint with the target's BF16 embedding and output-head weights. Internal projections,
norms and residuals round to BF16; head and Markov scores stay FP32. Semantics, from upstream
ninfer `cb6b94f05`/`edee54290`
and the checkpoint config:

- Context. For committed positions p, the five target taps (zero-based layers
  [19,23,27,31,35]) are concatenated into a [10240] feature, projected by `fc`, normalized by
  `hidden_norm`, and projected independently into every layer's K (k_norm, NeoX RoPE over the
  whole 128-wide head, theta 1e7) and V. The context is not run through the draft layers.
- Block. Column 0 holds the anchor (the token at the frontier position f), columns 1..K the mask
  token 248077, at positions f..f+K. Each of the five layers is
  `x += conv1(o_proj(attn(conv0(norm(x)))))` then `x += conv1(down(silu(gate) * up)(conv0(norm(x))))`
  with the grouped dynamic convolution (group 16, two taps: current and previous block column,
  phase 0 before the projection, phase 1 on its output). Attention is causal sliding-window GQA
  (16 query / 2 KV heads): a query at p_i sees a key at p_j iff 0 <= p_i - p_j < 2048, context
  and block columns 0..i alike.
- Proposal. The final norm of columns 1..K feeds the head; the candidate selector takes the
  top-16 logits over the token domain [0, 248077) and scores
  `logit + <predecessor[prev] * hidden_projection(h), successor[candidate]>`, greedily walking
  from the anchor (ties to the lowest token id).

Target features come from the target reference's saved next-layer mixer reads (at layers
[20,24,28,32,36]). Context starts at the earliest retained absolute position, not at zero.
"""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .panel import DOMAIN, DUMP_SCHEMA, TAP_LAYERS, snapshot_id, stable_topk, write_json

BF = torch.bfloat16
HIDDEN, LAYERS = 2048, 5
QH, KVH, HD, WINDOW, GROUP = 16, 2, 128, 2048, 16
THETA, EPS, MASK, TOPK, RANK = 1.0e7, 1e-6, 248077, 16, 256
DRAFT_SCHEMA = "ninfer.qwen4.dflash2-proposals.v1"


def bf(x):
    return x.to(BF).float()


def norm(x, w, eps=EPS):
    x = x.float()
    return bf(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.float())


def linear(x, w):
    return bf(x.float() @ w.float().t())


def rope(x, pos):
    """NeoX rotation over the whole head; x [..., T, H, 128], pos [T]."""
    inv = THETA ** (-torch.arange(0, HD, 2, dtype=torch.float64) / HD)
    angle = pos.double()[:, None] * inv
    co = angle.cos().float()[:, None, :]
    si = angle.sin().float()[:, None, :]
    a, b = x.float().chunk(2, -1)
    return bf(torch.cat((a * co - b * si, b * co + a * si), -1))


def load_drafter(drafter_dir):
    with safe_open(drafter_dir / "model.safetensors", framework="pt", device="cpu") as f:
        return {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118 -- safe_open is not a dict


def load_target(checkpoint_dir, names):
    index = json.loads((checkpoint_dir / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for name in names:
        with safe_open(checkpoint_dir / index[name], framework="pt", device="cpu") as f:
            out[name] = f.get_tensor(name)
    return out


def check_config(drafter_dir):
    c = json.loads((drafter_dir / "config.json").read_text())
    d = c["dflash_config"]
    assert c["is_causal"] and c["hidden_size"] == HIDDEN and c["num_hidden_layers"] == LAYERS
    assert (c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]) == (QH, KVH, HD)
    assert c["use_sliding_window"] and (c["sliding_window"], c["max_window_layers"]) == (
        WINDOW,
        LAYERS,
    )
    assert c["rope_theta"] == THETA and c["rms_norm_eps"] == EPS
    assert c["rope_parameters"]["partial_rotary_factor"] == 1.0 and c["is_neox_style"]
    assert tuple(i + 1 for i in d["target_layer_ids"]) == TAP_LAYERS and d["mask_token_id"] == MASK
    assert (d["conv_kernel_size"], d["conv_group_size"]) == (2, GROUP)
    assert (d["selector_rank"], d["selector_top_k"]) == (RANK, TOPK)
    assert d["output_multiplier"] == 1.0 and d["final_logit_softcapping"] is None
    assert not d["attention_sink_bias"] and d["attention_value_scale"] is None


def conv(x, base, dynamic, phase):
    """Grouped dynamic convolution over block columns: tap 0 current, tap 1 previous column."""
    dyn = dynamic.float().repeat_interleave(GROUP, -1)
    prev = F.pad(x[:-1].float(), (0, 0, 1, 0))
    return bf(
        (base[phase, 0].float() + dyn[:, 0]) * x.float()
        + (base[phase, 1].float() + dyn[:, 1]) * prev
    )


def prepare(x, w, prefix):
    dynamic = linear(x, w[prefix + ".kernel_projection.weight"]).reshape(
        x.shape[0], 2, 2, HIDDEN // GROUP
    )
    return conv(x, w[prefix + ".base_kernel"], dynamic[:, 0], 0), dynamic[:, 1]


class Drafter:
    def __init__(self, drafter_dir, checkpoint_dir):
        check_config(drafter_dir)
        self.w = load_drafter(drafter_dir)
        t = load_target(
            checkpoint_dir, ["model.language_model.embed_tokens.weight", "lm_head.weight"]
        )
        self.embed = t["model.language_model.embed_tokens.weight"]
        self.head = t["lm_head.weight"][:DOMAIN].float()

    def context(self, features, pos):
        """BF16 features [T,10240] and absolute positions -> per-layer (K, V) [T,2,128]."""
        w, T = self.w, features.shape[0]
        h = norm(linear(features, w["fc.weight"]), w["hidden_norm.weight"])
        out = []
        for layer in range(LAYERS):
            a = f"layers.{layer}.self_attn."
            k = rope(
                norm(linear(h, w[a + "k_proj.weight"]).view(T, KVH, HD), w[a + "k_norm.weight"]),
                pos,
            )
            v = linear(h, w[a + "v_proj.weight"]).view(T, KVH, HD)
            out.append((k, v))
        return out

    def hidden(self, cache, context_positions, anchor, f, K):
        """Draft hidden [K,2048] (after the final norm) for the anchor at frontier position f."""
        w, W = self.w, K + 1
        ids = torch.full((W,), MASK, dtype=torch.long)
        ids[0] = anchor
        x = bf(self.embed[ids].float())
        pos = f + torch.arange(W)
        kpos = torch.cat((context_positions, pos))
        visible = causal_window(pos, kpos, WINDOW)
        for layer in range(LAYERS):
            p, a = f"layers.{layer}.", f"layers.{layer}.self_attn."
            z, dyn = prepare(norm(x, w[p + "input_layernorm.weight"]), w, p + "attention_conv")
            q = rope(
                norm(linear(z, w[a + "q_proj.weight"]).view(W, QH, HD), w[a + "q_norm.weight"]), pos
            )
            k = rope(
                norm(linear(z, w[a + "k_proj.weight"]).view(W, KVH, HD), w[a + "k_norm.weight"]),
                pos,
            )
            v = linear(z, w[a + "v_proj.weight"]).view(W, KVH, HD)
            ck, cv = cache[layer]
            keys = torch.cat((ck, k), 0)
            values = torch.cat((cv, v), 0)
            qh = q.permute(1, 0, 2)  # [16,W,128]
            kh = keys.permute(1, 0, 2).repeat_interleave(QH // KVH, 0)
            vh = values.permute(1, 0, 2).repeat_interleave(QH // KVH, 0)
            scores = (qh @ kh.transpose(1, 2)) / HD**0.5
            scores = scores.masked_fill(~visible[None], float("-inf"))
            att = bf((scores.softmax(-1) @ vh).permute(1, 0, 2).reshape(W, QH * HD))
            delta = linear(att, w[a + "o_proj.weight"])
            x = bf(x + conv(delta, w[p + "attention_conv.base_kernel"], dyn, 1))
            z, dyn = prepare(norm(x, w[p + "post_attention_layernorm.weight"]), w, p + "mlp_conv")
            gate = linear(z, w[p + "mlp.gate_proj.weight"])
            up = linear(z, w[p + "mlp.up_proj.weight"])
            delta = linear(bf(F.silu(gate) * up), w[p + "mlp.down_proj.weight"])
            x = bf(x + conv(delta, w[p + "mlp_conv.base_kernel"], dyn, 1))
        return norm(x[1:], w["norm.weight"])

    def propose(self, h, anchor):
        """Greedy selector walk; also save shortlist logits and conditional Markov scores."""
        w = self.w
        logits = h @ self.head.t()
        values, ids = stable_topk(logits, TOPK)
        projected = linear(h, w["candidate_selector.hidden_projection.weight"])
        pred, succ = (
            w["candidate_selector.predecessor_codebook"],
            w["candidate_selector.successor_codebook"],
        )
        return selector_walk(ids, values, projected, pred, succ, anchor)


def causal_window(qpos, kpos, window):
    distance = qpos[:, None] - kpos[None, :]
    return (distance >= 0) & (distance < window)


def selector_walk(ids, values, projected, pred, succ, anchor):
    prev = anchor
    drafts, scores = [], []
    for j in range(ids.shape[0]):
        score = values[j] + (succ[ids[j]].float() @ (pred[prev].float() * projected[j]))
        prev = int(ids[j][score == score.max()].min())
        drafts.append(prev)
        scores.append(score)
    return {
        "draft_ids": np.asarray(drafts, dtype="<i4"),
        "head_top_ids": ids.numpy().astype("<i4"),
        "head_top_logits": values.numpy(),
        "selector_scores": torch.stack(scores).numpy(),
    }


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    target = json.loads((args.target_dump / "run.json").read_text())
    target_snapshot = snapshot_id(args.checkpoint, "config.json")
    if (
        target["schema"] != DUMP_SCHEMA
        or target["target_snapshot"] != target_snapshot
        or tuple(target["tap_read_layers"]) != TAP_LAYERS
    ):
        raise ValueError("target dump does not match the checkpoint and next-mixer tap schema")
    drafter = Drafter(args.drafter, args.checkpoint)
    args.out.mkdir(parents=True, exist_ok=True)
    contexts = []
    for seq in target["sequences"]:
        if not seq["draft_frontiers"]:
            continue
        src = args.target_dump / seq["name"]
        tokens = np.load(src / "tokens.npy")
        positions = np.load(src / "draft_positions.npy")
        words = np.load(src / "draft_taps.bf16.npy", mmap_mode="r")
        if words.shape != (len(positions), len(TAP_LAYERS), HIDDEN) or words.dtype != "<u2":
            raise ValueError(f"{src}: incompatible tap tensor")
        for f in seq["draft_frontiers"]:
            first = max(0, f - WINDOW + 1)
            pos = np.arange(first, f)
            rows = np.searchsorted(positions, pos)
            if (rows == len(positions)).any() or not np.array_equal(pos, positions[rows]):
                raise ValueError(f"{src}: missing causal-window taps at frontier {f}")
            features = (
                torch.from_numpy(words[rows]).view(BF).reshape(len(pos), HIDDEN * len(TAP_LAYERS))
            )
            pos_tensor = torch.from_numpy(pos)
            anchor = int(tokens[f])
            cache = drafter.context(features, pos_tensor)
            h = drafter.hidden(cache, pos_tensor, anchor, f, args.depth)
            proposal = drafter.propose(h, anchor)
            if not torch.isfinite(h).all() or not np.isfinite(proposal["selector_scores"]).all():
                raise ValueError(f"{src}: nonfinite draft at frontier {f}")
            file = f"{seq['name']}-f{f}.npz"
            np.savez(args.out / file, hidden=h.numpy(), **proposal)
            contexts.append(
                {
                    "sequence": seq["name"],
                    "frontier": f,
                    "anchor": anchor,
                    "context_first": first,
                    "context_rows": len(pos),
                    "file": file,
                    "draft_ids": proposal["draft_ids"].tolist(),
                }
            )
    write_json(
        args.out / "run.json",
        {
            "schema": DRAFT_SCHEMA,
            "source": "BF16 checkpoints; FP32 math with BF16 boundaries",
            "target_snapshot": target_snapshot,
            "drafter_snapshot": snapshot_id(args.drafter, "model.safetensors"),
            "target_dtype": target["dtype"],
            "tap_read_layers": TAP_LAYERS,
            "window": WINDOW,
            "depth": args.depth,
            "threads": args.threads,
            "torch": torch.__version__,
            "contexts": contexts,
            "seconds": time.monotonic() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "argv": [sys.executable, "-m", __spec__.name, *sys.argv[1:]],
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--drafter", type=Path, required=True)
    ap.add_argument("--target-dump", type=Path, required=True)
    ap.add_argument("--depth", type=int, choices=range(1, 8), default=7)
    ap.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()
