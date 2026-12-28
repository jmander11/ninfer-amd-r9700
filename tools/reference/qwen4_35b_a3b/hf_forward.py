"""Stream BF16-source Hugging Face Qwen4 text layers on CPU and write bounded evidence."""

import argparse
import json
import resource
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from .panel import (
    DOMAIN,
    DUMP_SCHEMA,
    LAYERS,
    TAP_LAYERS,
    TOPK,
    checkpoint_positions,
    load_panel,
    ordered_qsa_ids,
    snapshot_id,
    stable_topk,
    write_json,
)

QSA_CHUNK = 512
PREFIX = "model.language_model."
NGRAM = ".ple.ple_embedding.ngram_embedding."


class Checkpoint:
    """Tensor access by name through the safetensors index; payloads are read on demand."""

    def __init__(self, root: Path):
        self.root = root
        index = json.loads((root / "model.safetensors.index.json").read_text())
        self.weight_map: dict[str, str] = index["weight_map"]

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.weight_map if n.startswith(prefix))

    def read(self, name: str) -> torch.Tensor:
        with safe_open(self.root / self.weight_map[name], framework="pt", device="cpu") as fh:
            return fh.get_tensor(name)

    def memmap(self, name: str) -> np.memmap:
        """Read-only BF16 bit-pattern view of one stored tensor."""
        path = self.root / self.weight_map[name]
        with open(path, "rb") as fh:
            header_bytes = struct.unpack("<Q", fh.read(8))[0]
            info = json.loads(fh.read(header_bytes))[name]
        if info["dtype"] != "BF16":
            raise ValueError(f"{name}: expected BF16, got {info['dtype']}")
        begin, _ = info["data_offsets"]
        return np.memmap(
            path,
            dtype=np.uint16,
            mode="r",
            offset=8 + header_bytes + begin,
            shape=tuple(info["shape"]),
        )


class ShardedNgramRows(nn.Module):
    """Row-gathering stand-in for the n-gram `nn.Embedding` over the checkpoint's row shards.

    HF reads `ngram_embedding.weight.device` to place the ids, so an empty `weight` buffer
    carries the device and the run dtype; it is not part of the state dict.
    """

    def __init__(self, ckpt: Checkpoint, layer: int, dtype: torch.dtype):
        super().__init__()
        prefix = f"{PREFIX}layers.{layer}{NGRAM}shard_"
        names = sorted(ckpt.names(prefix), key=lambda n: int(n[len(prefix) :].split(".")[0]))
        self.shards = [ckpt.memmap(n) for n in names]
        self.rows_per_shard, self.width = self.shards[0].shape
        if any(s.shape != self.shards[0].shape for s in self.shards):
            raise ValueError("n-gram shards differ in shape")
        self.register_buffer("weight", torch.empty(0, dtype=dtype), persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).numpy()
        if flat.min() < 0 or flat.max() >= self.rows_per_shard * len(self.shards):
            raise IndexError("n-gram row id outside the table")
        shard, local = np.divmod(flat, self.rows_per_shard)
        out = np.empty((flat.size, self.width), dtype=np.uint16)
        for s in np.unique(shard):
            sel = shard == s
            out[sel] = self.shards[int(s)][local[sel]]
        rows = torch.from_numpy(out).view(torch.bfloat16).to(self.weight.dtype)
        return rows.reshape(*ids.shape, self.width)


def load_module(module: nn.Module, ckpt: Checkpoint, prefix: str, dtype: torch.dtype) -> None:
    """Assign CPU source tensors directly; do not allocate another layer for a copy."""
    state = {}
    for name in ckpt.names(prefix):
        if NGRAM + "shard_" in name:
            continue
        tensor = ckpt.read(name)
        state[name[len(prefix) :]] = tensor.to(dtype) if tensor.is_floating_point() else tensor
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise ValueError(f"{prefix}: missing {missing}, unexpected {unexpected}")


def check_ngram_constants(layer: nn.Module) -> None:
    """The checkpoint's n-gram hash constants must equal the ones HF derives from the config."""
    emb = layer.ple.ple_embedding
    derived = hf._build_layer_multipliers(
        emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed
    )
    if not torch.equal(emb.layer_multipliers, derived):
        raise ValueError("checkpoint layer_multipliers differ from the HF derivation")
    if emb.ngram_heads_vocab_sizes.tolist() != emb.head_vocab_sizes:
        raise ValueError("checkpoint ngram_heads_vocab_sizes differ from the HF derivation")
    if emb.ngram_heads_offsets.tolist() != emb.head_offsets:
        raise ValueError("checkpoint ngram_heads_offsets differ from the HF derivation")


def score_rows(logits, next_ids, k):
    """Unnormalized top-k and normalizer for all rows; NLL only where next_ids exists."""
    values, indices = stable_topk(logits, k)
    lse = logits.logsumexp(-1)
    n = next_ids.numel()
    nll = lse[:n] - logits[:n].gather(1, next_ids[:, None]).squeeze(1)
    return {
        "topk_logits": values.numpy(),
        "topk_ids": indices.numpy().astype("<i4"),
        "logsumexp": lse.numpy(),
        "nll": nll.numpy(),
    }


def chunked_qsa_layer(layer, x, rope, config, chunk=QSA_CHUNK):
    """HF eager QSA with a transient per-layer cache, bounding dense scratch to C x T.

    Chunk boundaries align with the four-token index pools. GDN and PLE are not tiled.
    """
    cache = hf.DynamicCache(config=config)
    index = layer.self_attn.layer_idx
    out = torch.empty_like(x)
    for start in range(0, x.shape[1], chunk):
        end = min(start + chunk, x.shape[1])
        mask = hf.create_compression_mask(
            config=config,
            inputs_embeds=x[:, start:end],
            attention_mask=None,
            cache=cache,
            layer_idx=index,
        )
        out[:, start:end] = layer(
            x[:, start:end],
            position_embeddings=tuple(p[:, start:end] for p in rope),
            attention_mask=mask,
            conv_mask=None,
            cache=cache,
        )
    return out


class Sequence:
    def __init__(self, out, spec, tokens, model):
        self.out = out / spec["name"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.ids = torch.from_numpy(tokens).long()[None]
        self.config = model.config
        self.mode = spec["mode"]
        self.kl_rows = np.asarray(spec.get("kl_positions", []), dtype="<i4")
        self.rows = checkpoint_positions(len(tokens))
        self.first = np.arange(min(len(tokens), 8))
        self.route_counts = np.zeros((len(model.layers), model.config.num_experts), dtype="<i8")
        self.tap_rows = (
            np.unique(
                np.concatenate([np.arange(max(0, f - 2047), f) for f in spec["draft_frontiers"]])
            )
            if spec["draft_frontiers"]
            else np.empty(0, dtype=np.int64)
        )
        self.taps = np.empty(
            (len(self.tap_rows), len(TAP_LAYERS), model.config.hidden_size), dtype="<u2"
        )
        self.meta = {
            "name": spec["name"],
            "length": len(tokens),
            "mode": self.mode,
            "draft_frontiers": spec["draft_frontiers"],
        }
        np.save(self.out / "tokens.npy", tokens)
        if self.mode == "diagnostic":
            np.save(self.out / "positions.npy", self.rows)
            np.save(self.out / "draft_positions.npy", self.tap_rows.astype("<i4"))
        elif self.mode == "needle":
            self.meta.update(
                {k: spec[k] for k in ("needle_start", "needle_depth_percent", "expected_ids")}
            )
        # Same no-cache, unpadded text setup as Qwen4MoeTextModel.forward.
        self.x = model.embed_tokens(self.ids)
        self.qsa_mask = hf.create_compression_mask(
            config=model.config, inputs_embeds=self.x, attention_mask=None, cache=None
        )
        pos = torch.arange(len(tokens)).view(1, 1, -1).expand(3, 1, -1)
        self.rope = model.rotary_emb(self.x, pos)
        self.x = self.x.repeat(1, 1, model.config.hc_count)

    def layer(self, index, layer):
        if self.mode != "diagnostic":
            if hasattr(layer, "self_attn"):
                self.x = chunked_qsa_layer(layer, self.x, self.rope, self.config)
            else:
                self.x = layer(
                    self.x,
                    position_embeddings=self.rope,
                    attention_mask=self.qsa_mask,
                    conv_mask=None,
                    cache=None,
                    ple_input_ids=self.ids,
                )
            return

        def save(name, x, rows):
            array = x[0, rows].float().reshape(len(rows), 4, 2048).numpy()
            np.save(self.out / f"{name}.npy", array)

        def hc_read(_module, args, output):
            if index == 1:
                save("hc_after_ple_l1", args[0], self.first)
                np.save(self.out / "hc_mixer_read_l1.npy", output[0][0, self.first].float().numpy())
            if index in TAP_LAYERS:
                self.taps[:, TAP_LAYERS.index(index)] = (
                    output[0][0, self.tap_rows].to(torch.bfloat16).view(torch.uint16).numpy()
                )

        def indexer(_module, _args, output):
            ids = ordered_qsa_ids(output[0, self.rows].numpy())
            np.save(self.out / f"qsa_selected_l{index}.npy", ids)

        def route(_module, _args, output):
            self.route_counts[index] = torch.bincount(
                output[2].flatten(), minlength=self.route_counts.shape[1]
            ).numpy()

        hooks = [layer.mlp.gate.register_forward_hook(route)]
        if index == 1 or index in TAP_LAYERS:
            hooks.append(layer.attn_hyper_connection.register_forward_hook(hc_read))
        if layer.ple is not None:

            def ple(_module, args, output):
                save("hc_before_ple_l1", args[0], self.first)
                save("ple_inject_l1", output, self.first)

            hooks.append(layer.ple.register_forward_hook(ple))
        if hasattr(layer, "self_attn"):
            hooks.append(layer.self_attn.indexer.register_forward_hook(indexer))
        try:
            self.x = layer(
                self.x,
                position_embeddings=self.rope,
                attention_mask=self.qsa_mask,
                conv_mask=None,
                cache=None,
                ple_input_ids=self.ids,
            )
        finally:
            for hook in hooks:
                hook.remove()
        if index in LAYERS:
            save(f"residual_l{index}", self.x, self.rows)

    def finish(self, mixer, head):
        if self.mode == "needle":
            logits = nn.functional.linear(mixer(self.x[:, -1:])[0], head).float()
            if not torch.isfinite(logits).all():
                raise ValueError(f"nonfinite final logits: {self.out}")
            greedy = logits.argmax(-1).numpy().astype("<i4")
            np.save(self.out / "greedy_answer_ids.npy", greedy)
            self.meta.update(
                greedy_answer_ids=greedy.tolist(),
                matches_expected=greedy.tolist() == self.meta["expected_ids"],
            )
            self.x = None
            return
        h = mixer(self.x)[0]
        self.x = None
        if len(self.kl_rows):
            bf16 = head.dtype == torch.bfloat16
            words = np.empty((len(self.kl_rows), DOMAIN), dtype="<u2" if bf16 else "<f2")
        chunks = []
        for start in range(0, len(h), 32):
            end = min(start + 32, len(h))
            represented = nn.functional.linear(h[start:end], head)
            logits = represented.float()
            lo, hi = self.kl_rows.searchsorted([start, end])
            if lo < hi:
                rows = represented[self.kl_rows[lo:hi] - start]
                words[lo:hi] = (rows.view(torch.uint16) if bf16 else rows.half()).numpy()
            if not torch.isfinite(logits).all():
                raise ValueError(f"nonfinite logits: {self.out}, row {start}")
            chunks.append(score_rows(logits, self.ids[0, start + 1 : end + 1], TOPK))
        for name in chunks[0]:
            np.save(self.out / f"{name}.npy", np.concatenate([chunk[name] for chunk in chunks]))
        if len(self.kl_rows):
            np.savez_compressed(self.out / "full_logits.npz", positions=self.kl_rows, logits=words)
            self.meta["full_kl_positions"] = len(self.kl_rows)
        if self.mode == "diagnostic":
            np.save(self.out / "draft_taps.bf16.npy", self.taps)
            np.save(self.out / "routing_counts.npy", self.route_counts)
        nll = np.load(self.out / "nll.npy")
        self.meta.update(
            mean_nll=float(nll.mean(dtype=np.float64)),
            ppl=float(np.exp(nll.mean(dtype=np.float64))),
        )


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    ckpt = Checkpoint(args.checkpoint)
    snapshot = snapshot_id(args.checkpoint, "config.json")
    if json.loads(args.panel.read_text())["target_snapshot"] != snapshot:
        raise ValueError("checkpoint snapshot differs from the frozen panel")
    dtype = getattr(torch, args.dtype)
    if args.artifact:
        from .represented import Represented, TableRows, use_nvfp4_attention

        ckpt = Represented(ckpt, args.artifact, dtype)
    config = Qwen4MoeTextConfig(
        **json.loads((args.checkpoint / "config.json").read_text())["text_config"]
    )
    config.indexer_budget = args.qsa_blocks * config.indexer_compress_ratio
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = hf.Qwen4MoeTextModel(config).to(dtype).eval()
    model.rotary_emb = hf.Qwen4MoeTextRotaryEmbedding(config)
    load_module(model.embed_tokens, ckpt, PREFIX + "embed_tokens.", dtype)
    inputs = [
        (spec, ids)
        for spec, ids in load_panel(args.panel)
        if not args.sequence or spec["name"] in args.sequence
    ]
    if not inputs or (args.sequence and {s["name"] for s, _ in inputs} != set(args.sequence)):
        raise ValueError("unknown or empty sequence selection")
    seqs = [Sequence(args.out, spec, ids, model) for spec, ids in inputs]
    model.embed_tokens.to_empty(device="meta")
    for i, layer in enumerate(model.layers):
        now = time.monotonic()
        if args.nvfp4_kv and hasattr(layer, "self_attn"):
            use_nvfp4_attention(layer)
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = (
                TableRows(args.ngram_table, args.checkpoint, dtype)
                if args.artifact
                else ShardedNgramRows(ckpt, i, dtype)
            )
        load_module(layer, ckpt, f"{PREFIX}layers.{i}.", dtype)
        if layer.ple is not None:
            check_ngram_constants(layer)
        for seq in seqs:
            seq.layer(i, layer)
        layer.to_empty(device="meta")
        print(f"layer {i:02d}: {time.monotonic() - now:.2f}s", flush=True)

    load_module(model.hyper_connection_mixer, ckpt, PREFIX + "hyper_connection_mixer.", dtype)
    head = ckpt.read("lm_head.weight")[:DOMAIN].to(dtype)
    if args.artifact:
        if ckpt.pending:
            raise ValueError(f"unused represented tensors: {list(ckpt.pending)}")
        ckpt.file.close()
    for seq in seqs:
        seq.finish(model.hyper_connection_mixer, head)
    write_json(
        args.out / "run.json",
        {
            "schema": DUMP_SCHEMA,
            "source": "HF Qwen4Moe text layers, eager, unpadded",
            "artifact": str(args.artifact) if args.artifact else None,
            "ngram_table": str(args.ngram_table) if args.ngram_table else None,
            "nvfp4_kv": args.nvfp4_kv,
            "long_qsa_chunk": QSA_CHUNK,
            "panel": str(args.panel),
            "target_snapshot": snapshot,
            "python": sys.version.split()[0],
            "transformers": __import__("transformers").__version__,
            "torch": torch.__version__,
            "dtype": args.dtype,
            "threads": args.threads,
            "qsa_blocks": args.qsa_blocks,
            "domain": DOMAIN,
            "topk": TOPK,
            "residual_layers": LAYERS,
            "tap_read_layers": TAP_LAYERS,
            "sequences": [seq.meta for seq in seqs],
            "seconds": time.monotonic() - start,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "argv": [sys.executable, "-m", __spec__.name, *sys.argv[1:]],
        },
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--panel", type=Path, required=True, help="frozen panel.json")
    ap.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    ap.add_argument("--qsa-blocks", type=int, choices=(512, 1024, 2048), default=512)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sequence", action="append", help="limit this run to named panel sequences")
    ap.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    ap.add_argument("--artifact", type=Path, help="decode represented RTN dense/expert matrices")
    ap.add_argument("--ngram-table", type=Path, help="represented SSD PLE table for --artifact")
    ap.add_argument(
        "--nvfp4-kv", action="store_true", help="round-trip HF core K/V through NVFP4 G16"
    )
    args = ap.parse_args()
    if args.nvfp4_kv and not args.artifact:
        ap.error("--nvfp4-kv requires --artifact")
    if bool(args.artifact) != bool(args.ngram_table):
        ap.error("--artifact and --ngram-table must be supplied together")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    run(args)


if __name__ == "__main__":
    main()
