"""Context-blind baselines: how much does the pool actually matter?"""
import torch
import common
from common import N_CARDS

d = common.load()
tr, va, te = common.splits(d)
i_tr = common.step_index(d, tr, good_only=True)
i_te = common.step_index(d, te, good_only=True)


def counts(idx):
    packs = d["packs"][idx[:, 0], idx[:, 1]]
    picks = d["picks"][idx[:, 0], idx[:, 1]]
    offered = torch.bincount(packs[packs >= 0].flatten(), minlength=N_CARDS).float()
    taken = torch.bincount(picks, minlength=N_CARDS).float()
    return offered, taken


offered, taken = counts(i_tr)                       # fit on TRAIN only
rate = (taken + 1) / (offered + 2)                  # laplace-smoothed pick priority

packs_te = d["packs"][i_te[:, 0], i_te[:, 1]]
lab_te = d["label"][i_te[:, 0], i_te[:, 1]]
score = torch.where(packs_te >= 0, rate[packs_te.clamp(min=0)], torch.tensor(-1.0))
acc = (score.argmax(1) == lab_te).float().mean()
print(f"static pick-priority rating (no pool context): {acc:.4f}  on {len(i_te):,} high-skill picks")

pn = i_te[:, 1] % 14
hit = score.argmax(1) == lab_te
print("  by pick number: " + " ".join(f"p{k}:{hit[pn==k].float().mean():.2f}" for k in range(13)))

top = rate.argsort(descending=True)[:12]
print("\ntop 12 by pick priority among high-skill drafters:")
for i in top.tolist():
    print(f"  {rate[i]*100:5.1f}%  ({int(offered[i]):5d} seen)  {d['names'][i]}")
