"""Pick models. All of them score the cards in a pack and softmax over that pack.

Two are used: PickMLP (fast, surprisingly hard to beat) and PickCross. PickFull
is kept because it is the baseline the cross-attention design is justified
against -- see the note in PickCross.
"""
import torch
import torch.nn as nn

from common import N_CARDS

MAX_POOL = 41


class PickMLP(nn.Module):
    """Pool as a bag of counts, pack as an indicator vector."""

    def __init__(self, hidden=512, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(N_CARDS * 2 + 3 + 14, hidden), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(hidden, N_CARDS),
        )

    def forward(self, b):
        import torch.nn.functional as F
        ids = b["pack_ids"].clamp(min=0)
        pack_ind = torch.zeros(len(ids), N_CARDS).scatter_(1, ids, b["pack_mask"].float())
        x = torch.cat([
            torch.log1p(b["pool"]), pack_ind,
            F.one_hot(b["pack_num"], 3).float(), F.one_hot(b["pick_num"], 14).float(),
        ], 1)
        scores = self.net(x).gather(1, ids)
        return scores.masked_fill(~b["pack_mask"], -1e9)


class Block(nn.Module):
    def __init__(self, d, heads, ff, drop):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ca = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mem, x_pad, mem_pad):
        h = self.n1(x)
        x = x + self.drop(self.sa(h, h, h, key_padding_mask=x_pad, need_weights=False)[0])
        h = self.n2(x)
        x = x + self.drop(self.ca(h, mem, mem, key_padding_mask=mem_pad, need_weights=False)[0])
        return x + self.drop(self.ff(self.n3(x)))


class PickCross(nn.Module):
    """Pack cards self-attend, then cross-attend to the pool.

    The obvious design is one encoder over pool+pack tokens (PickFull below).
    That costs 28 min per 1M examples on CPU against 8.3 here, because the FFN
    is linear in sequence length and 41 of those 55 tokens are pool cards that
    only ever need to be attended to, never transformed.
    """

    def __init__(self, d=128, layers=3, heads=4, ff=256, drop=0.1):
        super().__init__()
        self.card = nn.Embedding(N_CARDS + 1, d, padding_idx=N_CARDS)
        self.ctx = nn.Embedding(3 * 14, d)
        self.null = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads, ff, drop) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, b):
        pool, pack = b["pool_seq"][:, :MAX_POOL], b["pack_ids"]
        pool_m, pack_m = pool >= 0, b["pack_mask"]
        ctx = self.ctx((b["pack_num"] * 14 + b["pick_num"])[:, None])
        # the null memory token keeps attention defined when the pool is empty (P1P1)
        mem = torch.cat([self.null.expand(len(pack), -1, -1),
                         self.card(pool.clamp(min=0).masked_fill(~pool_m, N_CARDS))], 1)
        mem_pad = torch.cat([torch.zeros(len(pack), 1, dtype=torch.bool), ~pool_m], 1)
        x = self.card(pack.clamp(min=0).masked_fill(~pack_m, N_CARDS)) + ctx
        for blk in self.blocks:
            x = blk(x, mem, ~pack_m, mem_pad)
        return self.head(self.norm(x)).squeeze(-1).masked_fill(~pack_m, -1e9)


class PickFull(nn.Module):
    """One encoder over [pool ... pack]. Too slow on CPU; kept for the comparison."""

    def __init__(self, d=128, layers=3, heads=4, ff=256, drop=0.1):
        super().__init__()
        self.card = nn.Embedding(N_CARDS + 1, d, padding_idx=N_CARDS)
        self.seg = nn.Embedding(2, d)
        self.ctx = nn.Embedding(3 * 14, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, b):
        pool, pack = b["pool_seq"][:, :MAX_POOL], b["pack_ids"]
        pool_m, pack_m = pool >= 0, b["pack_mask"]
        P = pack.shape[1]
        ids = torch.cat([pool.clamp(min=0).masked_fill(~pool_m, N_CARDS),
                         pack.clamp(min=0).masked_fill(~pack_m, N_CARDS)], 1)
        seg = torch.cat([torch.zeros_like(pool), torch.ones_like(pack)], 1)
        x = self.card(ids) + self.seg(seg) + self.ctx((b["pack_num"] * 14 + b["pick_num"])[:, None])
        h = self.enc(x, src_key_padding_mask=~torch.cat([pool_m, pack_m], 1))
        return self.head(self.norm(h[:, -P:])).squeeze(-1).masked_fill(~pack_m, -1e9)


ARCH = {"mlp": PickMLP, "cross": PickCross, "full": PickFull}


def load_model(path, arch, **kw):
    m = ARCH[arch](**kw)
    m.load_state_dict(torch.load(path))
    m.eval()
    return m
