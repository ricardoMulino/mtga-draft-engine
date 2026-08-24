"""Shared data loading, splits, and batch construction."""
import json
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).parent / "data"
STEPS, MAX_PACK, N_CARDS = 42, 14, 339
GOOD_WR, GOOD_GAMES = 0.60, 100   # "diamond": what we actually mean by it
TEST_DAYS = 5                      # final N days held out for time-based eval


def load():
    z = np.load(DATA / "draft.npz")
    d = {k: torch.from_numpy(z[k].astype(np.int64 if z[k].dtype == np.int16 else
                                         np.float32 if z[k].dtype == np.float16 else z[k].dtype))
         for k in ("picks", "packs", "label", "day", "user_wr", "n_games", "wins", "losses", "rank")}
    d["valid"] = torch.from_numpy(z["valid"])
    d["names"] = json.loads((DATA / "cards.json").read_text(encoding="utf-8"))
    return d


def splits(d, seed=0):
    """Train / val (random drafts) / test (last TEST_DAYS days)."""
    day = d["day"]
    is_test = day >= (day.max() - TEST_DAYS + 1)
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(len(day), generator=g)
    return (~is_test) & (r >= 0.05), (~is_test) & (r < 0.05), is_test


def step_index(d, draft_mask, good_only=False, drop_forced=True):
    """Flat (draft, step) pairs for the given drafts -> [M, 2] int64."""
    keep = d["valid"] & draft_mask[:, None]
    if drop_forced:                      # last pick of each pack: pack of 1, no choice
        t = torch.arange(STEPS)
        keep = keep & ((t % 14) != 13)[None, :]
    if good_only:
        keep = keep & ((d["user_wr"] >= GOOD_WR) & (d["n_games"] >= GOOD_GAMES))[:, None]
    return torch.nonzero(keep)


def make_batch(d, idx):
    """idx: [B,2] (draft, step) -> pool counts, pool seq, pack ids, mask, label, ctx."""
    di, ti = idx[:, 0], idx[:, 1]
    seq = d["picks"][di]                                   # [B, 42]
    before = torch.arange(STEPS)[None, :] < ti[:, None]    # everything picked so far
    pool = torch.zeros(len(idx), N_CARDS)
    pool.scatter_add_(1, seq.clamp(min=0), before.float())
    pack_ids = d["packs"][di, ti]                          # [B, 14], -1 padded
    pack_mask = pack_ids >= 0
    return {
        "pool": pool,
        "pool_seq": torch.where(before, seq, torch.full_like(seq, -1)),
        "pack_ids": pack_ids,
        "pack_mask": pack_mask,
        "label": d["label"][di, ti],                       # index into the pack row
        "pack_num": ti // 14,
        "pick_num": ti % 14,
    }


def evaluate(model, d, idx, bs=8192):
    """Top-1 hit/miss for every step in idx."""
    model.eval()
    hit = torch.zeros(len(idx), dtype=torch.bool)
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            b = make_batch(d, idx[i:i + bs])
            hit[i:i + bs] = model(b).argmax(1) == b["label"]
    model.train()
    return hit
