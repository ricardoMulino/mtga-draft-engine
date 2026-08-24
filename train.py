"""Train a pick model.

    python train.py --arch mlp   --epochs 8                        --out mlp_all.pt
    python train.py --arch mlp   --good --init mlp_all.pt --epochs 2 --lr 4e-4 --out mlp_good.pt

Pretrain on everybody, then fine-tune on the high-win-rate cohort. The bulk data
teaches card identity, the fine-tune teaches whose judgement to copy.
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import common
from models import ARCH

torch.set_num_threads(16)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="mlp", choices=list(ARCH))
    p.add_argument("--set", default=None, help="set code, defaults to MTG_SET")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--bs", type=int, default=4096)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--good", action="store_true", help="train on the high-win-rate cohort only")
    p.add_argument("--init", default=None, help="checkpoint to start from")
    p.add_argument("--limit", type=int, default=0, help="cap training steps per run")
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--out", default="model.pt")
    return p.parse_args()


def main():
    a = parse_args()
    d = common.load(a.set)
    tr, va, te = common.splits(d)

    i_tr = common.step_index(d, tr, good_only=a.good)
    if a.limit:
        i_tr = i_tr[torch.randperm(len(i_tr))[:a.limit]]
    i_va = common.step_index(d, va, good_only=True)
    i_te = common.step_index(d, te, good_only=True)
    print(f"[{d['set']}] train {len(i_tr):,}  val {len(i_va):,}  test {len(i_te):,}")

    kw = {"hidden": a.hidden} if a.arch == "mlp" else {"d": a.d, "layers": a.layers}
    model = ARCH[a.arch](common.meta(d), **kw)
    if a.init:
        model.load_state_dict(torch.load(a.init))
        print(f"init from {a.init}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr,
                            weight_decay=1e-4 if a.arch == "mlp" else 1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, a.lr, total_steps=a.epochs * (len(i_tr) // a.bs + 1), pct_start=0.1)

    for ep in range(a.epochs):
        t0, tot, n = time.time(), 0.0, 0
        perm = torch.randperm(len(i_tr))
        for i in range(0, len(i_tr) - a.bs + 1, a.bs):
            b = common.make_batch(d, i_tr[perm[i:i + a.bs]])
            loss = F.cross_entropy(model(b), b["label"])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            n += 1
        va_acc = common.evaluate(model, d, i_va).float().mean()
        te_acc = common.evaluate(model, d, i_te).float().mean()
        print(f"ep{ep+1}  loss {tot/n:.4f}  val {va_acc:.4f}  test {te_acc:.4f}"
              f"  {time.time()-t0:.0f}s", flush=True)
        torch.save(model.state_dict(), a.out)

    hit = common.evaluate(model, d, i_te)
    pn = i_te[:, 1] % 14
    last = d["picks_per_pack"] - 1        # the forced pick is not in the index
    print("accuracy by pick: " + " ".join(f"p{k}:{hit[pn==k].float().mean():.2f}"
                                          for k in range(last)))
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
