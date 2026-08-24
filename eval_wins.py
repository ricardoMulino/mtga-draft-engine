"""Does agreeing with the model actually correlate with winning matches?

The model never saw a game result. event_match_wins is untouched by training,
so it is a genuine holdout signal.
"""
import torch, torch.nn.functional as F
import common
from models import load_model

d = common.load(); tr, va, te = common.splits(d)
mlp, tfm = load_model("mlp_good.pt", "mlp"), load_model("tf_good2.pt", "cross")

# completed runs only: a Premier event ends at 7 wins or 3 losses
done = (d["losses"] == 3) | (d["wins"] == 7)
mask = te & done
idx = common.step_index(d, mask)
print(f"{int(mask.sum()):,} completed held-out drafts, {len(idx):,} picks")

hit = torch.zeros(len(idx), dtype=torch.bool)
with torch.no_grad():
    for i in range(0, len(idx), 4096):
        b = common.make_batch(d, idx[i:i + 4096])
        lp = F.log_softmax(mlp(b), 1) + F.log_softmax(tfm(b), 1)
        hit[i:i + 4096] = lp.argmax(1) == b["label"]

# per-draft agreement rate
D = len(d["wins"])
agree_sum = torch.zeros(D).index_add_(0, idx[:, 0], hit.float())
agree_n = torch.zeros(D).index_add_(0, idx[:, 0], torch.ones(len(idx)))
keep = agree_n > 0
agree = (agree_sum[keep] / agree_n[keep])
wins = d["wins"][keep].float()
uwr = d["user_wr"][keep]

def report(name, a, w):
    q = torch.quantile(a, torch.linspace(0, 1, 6))
    print(f"\n{name}  (n={len(a):,})")
    for lo, hi in zip(q[:-1], q[1:]):
        m = (a >= lo) & (a <= hi)
        print(f"  agreement {lo:.2f}-{hi:.2f}: {int(m.sum()):5d} drafts, "
              f"mean wins {w[m].mean():.3f}")
    c = torch.corrcoef(torch.stack([a, w]))[0, 1]
    print(f"  correlation(agreement, match wins) = {c:+.4f}")

report("ALL held-out drafters", agree, wins)
# control: within the high-skill cohort only, so skill can't drive both
hi = (uwr >= 0.60)
report("HIGH-SKILL COHORT ONLY (skill held roughly constant)", agree[hi], wins[hi])
lo_ = (uwr > 0) & (uwr < 0.55)
report("WEAKER DRAFTERS ONLY", agree[lo_], wins[lo_])
