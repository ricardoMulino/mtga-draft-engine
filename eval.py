"""Full evaluation of a trained pick model on the time-based high-skill holdout."""
import argparse
from collections import Counter

import torch
import torch.nn.functional as F

import common
from models import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="tf_good.pt")
    ap.add_argument("--arch", default="cross", choices=["cross", "full", "mlp"])
    ap.add_argument("--set", default=None, help="set code, defaults to MTG_SET")
    a = ap.parse_args()

    d = common.load(a.set)
    tr, va, te = common.splits(d)
    i_te = common.step_index(d, te, good_only=True)
    model = load_model(a.model, a.arch, common.meta(d))
    names = d["names"]

    top1 = torch.zeros(len(i_te), dtype=torch.bool)
    top3 = torch.zeros(len(i_te), dtype=torch.bool)
    conf = torch.zeros(len(i_te))
    choice = torch.zeros(len(i_te), dtype=torch.long)
    truth = torch.zeros(len(i_te), dtype=torch.long)
    bs = 4096
    with torch.no_grad():
        for i in range(0, len(i_te), bs):
            idx = i_te[i:i + bs]
            b = common.make_batch(d, idx)
            s = model(b)
            p = F.softmax(s, 1)
            k = min(3, s.shape[1])
            tk = s.topk(k, 1).indices
            lab = b["label"]
            top1[i:i + bs] = tk[:, 0] == lab
            top3[i:i + bs] = (tk == lab[:, None]).any(1)
            conf[i:i + bs] = p.max(1).values
            choice[i:i + bs] = b["pack_ids"].gather(1, tk[:, :1]).squeeze(1)
            truth[i:i + bs] = b["pack_ids"].gather(1, lab[:, None]).squeeze(1)

    print(f"model {a.model} ({a.arch}) on {d['set']}   n = {len(i_te):,} high-skill picks, last 5 days")
    print(f"  top-1 {top1.float().mean():.4f}    top-3 {top3.float().mean():.4f}")

    pn = i_te[:, 1] % 14
    print("  by pick: " + " ".join(f"p{k}:{top1[pn==k].float().mean():.2f}"
                                  for k in range(d["picks_per_pack"] - 1)))
    print("  by pack: " + " ".join(f"pack{k+1}:{top1[(i_te[:,1]//14)==k].float().mean():.3f}"
                                   for k in range(d["n_packs"])))

    print("\ncalibration (does confidence mean anything?)")
    edges = [0, .3, .5, .7, .85, .95, 1.01]
    for lo, hi in zip(edges, edges[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.sum():
            print(f"  conf {lo:.2f}-{hi:.2f}: {m.sum():6d} picks, "
                  f"predicted {conf[m].mean():.3f}, actual {top1[m].float().mean():.3f}")

    print("\nmost common disagreements (model pick <- human pick)")
    dis = Counter((names[c], names[t]) for c, t in
                  zip(choice[~top1].tolist(), truth[~top1].tolist()))
    for (c, t), n in dis.most_common(12):
        print(f"  {n:4d}x  model:{c[:34]:36s} human:{t[:34]}")


if __name__ == "__main__":
    main()
