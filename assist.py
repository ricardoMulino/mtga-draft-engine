"""Draft-time pick advisor.

  python assist.py --model tf_good.pt

Paste the pack (card names separated by ';' or newlines, blank line to submit).
Names are fuzzy-matched. After each pick the pool updates automatically.
"""
import argparse
import difflib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from common import DATA, N_CARDS, STEPS
from models import load_model

MAX_POOL = 41


def build_batch(pool_ids, pack_ids, pack_num, pick_num):
    pool = torch.full((1, STEPS), -1, dtype=torch.long)
    if pool_ids:
        pool[0, :len(pool_ids)] = torch.tensor(pool_ids)
    pack = torch.full((1, 14), -1, dtype=torch.long)
    pack[0, :len(pack_ids)] = torch.tensor(pack_ids)
    counts = torch.zeros(1, N_CARDS)
    for c in pool_ids:
        counts[0, c] += 1
    return {"pool": counts, "pool_seq": pool, "pack_ids": pack, "pack_mask": pack >= 0,
            "pack_num": torch.tensor([pack_num]), "pick_num": torch.tensor([pick_num])}


class Matcher:
    def __init__(self, names):
        self.names = names
        self.lower = {n.lower(): i for i, n in enumerate(names)}

    def __call__(self, s):
        s = s.strip().lower()
        if not s:
            return None
        if s in self.lower:
            return self.lower[s]
        pre = [n for n in self.lower if n.startswith(s)]
        if len(pre) == 1:
            return self.lower[pre[0]]
        sub = [n for n in self.lower if s in n]
        if len(sub) == 1:
            return self.lower[sub[0]]
        near = difflib.get_close_matches(s, self.lower, n=1, cutoff=0.6)
        if near:
            return self.lower[near[0]]
        print(f"  ? no match for {s!r}" + (f" (did you mean: {', '.join(pre[:3])}?)" if pre else ""))
        return None


def read_pack(match):
    print("\npack (';' or one per line, blank line to submit, 'q' to quit):")
    raw = []
    while True:
        line = input("> ").strip()
        if line.lower() in ("q", "quit"):
            return None
        if not line:
            if raw:
                break
            continue
        raw.extend(x for x in line.split(";")) if ";" in line else raw.append(line)
    ids = [i for i in (match(x) for x in raw) if i is not None]
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp_good.pt,tf_good2.pt",
                    help="comma-separated checkpoints; averaged if more than one")
    ap.add_argument("--arch", default="mlp,cross", help="comma-separated, matching --model")
    a = ap.parse_args()

    names = json.loads((DATA / "cards.json").read_text(encoding="utf-8"))
    match = Matcher(names)
    paths, archs = a.model.split(","), a.arch.split(",")
    models = [load_model(p_, k) for p_, k in zip(paths, archs)]
    print(f"loaded {len(models)} model(s): {a.model} - {len(names)} cards")

    pool, step = [], 0
    while step < STEPS:
        pack_num, pick_num = step // 14, step % 14
        print(f"\n=== pack {pack_num+1} pick {pick_num+1}  (pool: {len(pool)}) ===")
        pack = read_pack(match)
        if pack is None:
            break
        if not pack:
            continue
        batch = build_batch(pool, pack, pack_num, pick_num)
        with torch.no_grad():   # geometric mean of the models' distributions
            lp = torch.stack([F.log_softmax(m(batch)[0, :len(pack)], 0) for m in models])
        p = F.softmax(lp.mean(0), 0)
        order = p.argsort(descending=True)
        for r, j in enumerate(order.tolist()):
            bar = "#" * int(p[j] * 30)
            print(f"  {'>' if r == 0 else ' '} {p[j]*100:5.1f}%  {names[pack[j]]:42s} {bar}")

        sel = input("took (blank = top pick): ").strip()
        cid = match(sel) if sel else pack[order[0].item()]
        if cid is None:
            cid = pack[order[0].item()]
        pool.append(cid)
        print(f"  + {names[cid]}")
        step += 1

    print("\nfinal pool:")
    from collections import Counter
    for cid, n in Counter(pool).most_common():
        print(f"  {n}x {names[cid]}")


if __name__ == "__main__":
    main()
