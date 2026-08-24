"""Loading, splits, and batch construction.

Everything set-specific (card count, packs, picks per pack) comes out of the
prepared data rather than being a constant, so a second set is just another
directory under data/.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(os.environ.get("MTG_DATA_DIR", Path(__file__).parent / "data"))
GOOD_WR = float(os.environ.get("MTG_GOOD_WR", 0.60))      # what counts as a good drafter
GOOD_GAMES = int(os.environ.get("MTG_GOOD_GAMES", 100))   # over at least this many games
TEST_DAYS = int(os.environ.get("MTG_TEST_DAYS", 5))       # final N days held out


def available_sets():
    if not DATA_DIR.exists():
        return []
    return sorted(p.name for p in DATA_DIR.iterdir() if (p / "draft.npz").exists())


def resolve_set(set_code=None):
    if set_code:
        return set_code.upper()
    if os.environ.get("MTG_SET"):
        return os.environ["MTG_SET"].upper()
    found = available_sets()
    if len(found) == 1:
        return found[0]
    if not found:
        raise SystemExit(f"No prepared data in {DATA_DIR}. Run prep_data.py first.")
    raise SystemExit(f"Several sets prepared ({', '.join(found)}). "
                     "Pick one with --set or MTG_SET.")


def load(set_code=None):
    set_code = resolve_set(set_code)
    path = DATA_DIR / set_code
    z = np.load(path / "draft.npz")

    d = {}
    for k in ("picks", "packs", "label", "day", "user_wr", "n_games", "wins", "losses", "rank"):
        arr = z[k]
        if arr.dtype == np.int16:
            arr = arr.astype(np.int64)
        elif arr.dtype == np.float16:
            arr = arr.astype(np.float32)
        d[k] = torch.from_numpy(arr)
    d["valid"] = torch.from_numpy(z["valid"])
    d["names"] = json.loads((path / "cards.json").read_text(encoding="utf-8"))

    d["set"] = set_code
    d["n_cards"] = len(d["names"])
    d["n_packs"] = int(z["n_packs"])
    d["picks_per_pack"] = int(z["picks_per_pack"])
    d["max_pack"] = int(z["max_pack"])
    d["steps"] = d["n_packs"] * d["picks_per_pack"]
    return d


def meta(d):
    """The shape of the format, which is what the models need to size themselves."""
    return {k: d[k] for k in ("n_cards", "n_packs", "picks_per_pack", "max_pack")}


def splits(d, seed=0):
    """Train / val (random drafts) / test (the last TEST_DAYS days)."""
    day = d["day"]
    is_test = day >= (day.max() - TEST_DAYS + 1)
    g = torch.Generator().manual_seed(seed)
    r = torch.rand(len(day), generator=g)
    return (~is_test) & (r >= 0.05), (~is_test) & (r < 0.05), is_test


def step_index(d, draft_mask, good_only=False, drop_forced=True):
    """Flat (draft, step) pairs for the given drafts -> [M, 2] int64."""
    keep = d["valid"] & draft_mask[:, None]
    if drop_forced:                      # last pick of a pack: one card left, no decision
        t = torch.arange(d["steps"])
        keep = keep & ((t % d["picks_per_pack"]) != d["picks_per_pack"] - 1)[None, :]
    if good_only:
        keep = keep & ((d["user_wr"] >= GOOD_WR) & (d["n_games"] >= GOOD_GAMES))[:, None]
    return torch.nonzero(keep)


def make_batch(d, idx):
    """idx: [B,2] (draft, step) -> pool counts, pool sequence, pack, label, context."""
    di, ti = idx[:, 0], idx[:, 1]
    seq = d["picks"][di]                                        # [B, steps]
    before = torch.arange(d["steps"])[None, :] < ti[:, None]    # everything picked so far
    pool = torch.zeros(len(idx), d["n_cards"])
    pool.scatter_add_(1, seq.clamp(min=0), before.float())
    pack_ids = d["packs"][di, ti]
    return {
        "pool": pool,
        "pool_seq": torch.where(before, seq, torch.full_like(seq, -1)),
        "pack_ids": pack_ids,
        "pack_mask": pack_ids >= 0,
        "label": d["label"][di, ti],                            # index into the pack row
        "pack_num": ti // d["picks_per_pack"],
        "pick_num": ti % d["picks_per_pack"],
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


def load_meta(set_code=None):
    """Just the format shape and card names, without unpacking the whole dataset."""
    set_code = resolve_set(set_code)
    path = DATA_DIR / set_code
    z = np.load(path / "draft.npz")
    names = json.loads((path / "cards.json").read_text(encoding="utf-8"))
    n_packs, picks_per_pack = int(z["n_packs"]), int(z["picks_per_pack"])
    return {"set": set_code, "names": names, "n_cards": len(names),
            "n_packs": n_packs, "picks_per_pack": picks_per_pack,
            "max_pack": int(z["max_pack"]), "steps": n_packs * picks_per_pack}
