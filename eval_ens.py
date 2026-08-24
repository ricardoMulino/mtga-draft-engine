"""Does averaging the MLP and transformer beat either alone?"""
import torch, torch.nn.functional as F
import common
from models import load_model

d = common.load(); tr, va, te = common.splits(d)
i_te = common.step_index(d, te, good_only=True)
mlp = load_model("mlp_good.pt", "mlp")
tfm = load_model("tf_good2.pt", "cross")

hits = {k: torch.zeros(len(i_te), dtype=torch.bool) for k in ("mlp", "tf", "ens", "ens_gm")}
with torch.no_grad():
    for i in range(0, len(i_te), 4096):
        b = common.make_batch(d, i_te[i:i + 4096]); lab = b["label"]
        pm, pt = F.softmax(mlp(b), 1), F.softmax(tfm(b), 1)
        for k, p in (("mlp", pm), ("tf", pt), ("ens", (pm + pt) / 2),
                     ("ens_gm", (pm.clamp_min(1e-9).log() + pt.clamp_min(1e-9).log()) / 2)):
            hits[k][i:i + 4096] = p.argmax(1) == lab

for k, h in hits.items():
    print(f"  {k:8s} {h.float().mean():.4f}")
agree = hits["mlp"] == hits["tf"]
print(f"\n  models agree on outcome for {agree.float().mean()*100:.1f}% of picks")
print(f"  mlp right / tf wrong: {(hits['mlp'] & ~hits['tf']).sum()}   "
      f"tf right / mlp wrong: {(hits['tf'] & ~hits['mlp']).sum()}")
