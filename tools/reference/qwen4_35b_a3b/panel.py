"""Shared Qwen4 teacher-forced panel and compact dump contract."""

import json

import numpy as np

PANEL_SCHEMA = "ninfer.qwen4.teacher-panel.v1"
DUMP_SCHEMA = "ninfer.qwen4.teacher-dump.v1"
DOMAIN = 248077
LAYERS = (0, 1, 2, 3, 7, 19, 39)
TAP_LAYERS = (20, 24, 28, 32, 36)
TOPK = 64


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def snapshot_id(checkpoint, file):
    metadata = checkpoint / ".cache" / "huggingface" / "download" / (file + ".metadata")
    return metadata.read_text().splitlines()[0] if metadata.is_file() else None


def checkpoint_positions(length):
    rows = np.r_[np.arange(min(length, 8)), np.arange(0, length, 64), length - 1]
    return np.unique(rows).astype("<i4")


def ordered_qsa_ids(ids):
    """Increasing logical token IDs followed by -1 padding, as in the HIP selector."""
    sentinel = np.iinfo(np.int32).max
    ordered = np.sort(np.where(ids < 0, sentinel, ids).astype("<i4"), axis=-1)
    ordered[ordered == sentinel] = -1
    return ordered


def load_panel(path):
    panel = json.loads(path.read_text())
    if panel["schema"] != PANEL_SCHEMA:
        raise ValueError(f"unsupported panel schema: {panel['schema']}")
    for seq in panel["sequences"]:
        mode = seq["mode"]
        if mode not in ("diagnostic", "nll", "needle"):
            raise ValueError(f"{seq['name']}: unsupported evidence mode {mode}")
        tokens = np.load(path.parent / seq["tokens"], allow_pickle=False)
        if (
            tokens.dtype != np.dtype("<i4")
            or tokens.shape != (seq["length"],)
            or len(tokens) < 2
            or tokens.min() < 0
            or tokens.max() >= DOMAIN
        ):
            raise ValueError(f"{seq['name']}: expected domain-valid little-endian I32 token vector")
        frontiers = seq["draft_frontiers"]
        if (frontiers and mode != "diagnostic") or any(not 0 <= f < len(tokens) for f in frontiers):
            raise ValueError(f"{seq['name']}: invalid draft frontier")
        if mode == "diagnostic":
            rows = seq["kl_positions"]
            if not rows or rows != sorted(set(rows)) or rows[0] < 0 or rows[-1] >= len(tokens) - 1:
                raise ValueError(
                    f"{seq['name']}: KL positions must be sorted unique scored head rows"
                )
        if mode == "needle" and (
            len(seq["expected_ids"]) != 1 or not 0 <= seq["expected_ids"][0] < DOMAIN
        ):
            raise ValueError(f"{seq['name']}: expected one in-domain answer token")
        yield seq, tokens


def stable_topk(values, k):
    """Torch CPU rows; descending score, ascending token id on exact ties (including cutoff)."""
    import torch

    scores, ids = values.topk(k, dim=-1, sorted=True)
    # topk can arbitrarily drop a tied token at the cutoff. Repair the boundary first.
    cutoff = scores[:, -1:]
    tied = values == cutoff
    for row in torch.where(tied.sum(-1) > (scores == cutoff).sum(-1))[0].tolist():
        n = int((scores[row] > cutoff[row]).sum())
        ids[row, n:] = torch.where(tied[row])[0][: k - n]
    by_id = ids.argsort(dim=-1)
    ids = ids.gather(-1, by_id)
    scores = values.gather(-1, ids)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    return scores.gather(-1, order), ids.gather(-1, order)
