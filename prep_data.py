"""Stream the 17lands draft CSV into compact .npy arrays.

Stores each draft as a sequence, so the pool at step t is just picks[d, :t].
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(r"C:/Users/ricar/Downloads/draft_data_public.MSH.PremierDraft.csv.gz")
OUT = Path(__file__).parent / "data"
STEPS = 42          # 3 packs x 14 picks
MAX_PACK = 14       # unique cards offered at pick 0
MAX_DRAFTS = 80_000
RANKS = ["bronze", "silver", "gold", "platinum", "diamond", "mythic"]

META_COLS = [
    "draft_id", "draft_time", "rank", "event_match_wins", "event_match_losses",
    "pack_number", "pick_number", "pick", "pick_maindeck_rate",
    "user_n_games_bucket", "user_game_win_rate_bucket",
]


def main():
    header = pd.read_csv(SRC, nrows=0).columns.tolist()
    names = [c[len("pack_card_"):] for c in header if c.startswith("pack_card_")]
    card_idx = {n: i for i, n in enumerate(names)}
    pack_cols = [c for c in header if c.startswith("pack_card_")]
    n_cards = len(names)
    print(f"{n_cards} cards")

    picks = np.full((MAX_DRAFTS, STEPS), -1, np.int16)
    packs = np.full((MAX_DRAFTS, STEPS, MAX_PACK), -1, np.int16)
    valid = np.zeros((MAX_DRAFTS, STEPS), bool)
    maindeck = np.zeros((MAX_DRAFTS, STEPS), np.float16)
    # draft-level: wins, losses, rank, n_games, user_wr, day
    d_wins = np.zeros(MAX_DRAFTS, np.int8)
    d_loss = np.zeros(MAX_DRAFTS, np.int8)
    d_rank = np.full(MAX_DRAFTS, -1, np.int8)
    d_games = np.zeros(MAX_DRAFTS, np.int16)
    d_uwr = np.zeros(MAX_DRAFTS, np.float32)
    d_day = np.zeros(MAX_DRAFTS, np.int16)

    seen = {}
    day0 = None
    t0 = time.time()
    rows = 0

    for chunk in pd.read_csv(SRC, chunksize=100_000, usecols=META_COLS + pack_cols,
                             low_memory=False):
        P = chunk[pack_cols].to_numpy(np.int8)
        r, c = np.nonzero(P)
        counts = np.bincount(r, minlength=len(chunk))
        bounds = np.concatenate([[0], np.cumsum(counts)])

        did = chunk["draft_id"].to_numpy()
        pn = chunk["pack_number"].to_numpy(np.int8)
        pk = chunk["pick_number"].to_numpy(np.int8)
        pick_id = chunk["pick"].map(card_idx).to_numpy()
        md = chunk["pick_maindeck_rate"].to_numpy(np.float32)
        day = pd.to_datetime(chunk["draft_time"]).dt.normalize()
        if day0 is None:
            day0 = day.iloc[0]
        day = (day - day0).dt.days.to_numpy()
        wins = chunk["event_match_wins"].fillna(0).to_numpy(np.int8)
        loss = chunk["event_match_losses"].fillna(0).to_numpy(np.int8)
        rnk = chunk["rank"].map({r_: i for i, r_ in enumerate(RANKS)}).fillna(-1).to_numpy(np.int8)
        ng = chunk["user_n_games_bucket"].fillna(0).to_numpy(np.int16)
        uwr = chunk["user_game_win_rate_bucket"].fillna(0).to_numpy(np.float32)

        for i in range(len(chunk)):
            d = seen.get(did[i])
            if d is None:
                d = len(seen)
                seen[did[i]] = d
                d_wins[d], d_loss[d], d_rank[d] = wins[i], loss[i], rnk[i]
                d_games[d], d_uwr[d], d_day[d] = ng[i], uwr[i], day[i]
            t = pn[i] * 14 + pk[i]
            offered = c[bounds[i]:bounds[i + 1]]
            packs[d, t, :len(offered)] = offered
            picks[d, t] = pick_id[i]
            maindeck[d, t] = md[i]
            valid[d, t] = True

        rows += len(chunk)
        if rows % 500_000 == 0:
            print(f"  {rows:,} rows  {len(seen):,} drafts  {time.time()-t0:.0f}s")

    D = len(seen)
    print(f"{rows:,} rows -> {D:,} drafts in {time.time()-t0:.0f}s")

    picks, packs, valid, maindeck = picks[:D], packs[:D], valid[:D], maindeck[:D]

    # label = index of the picked card within its pack
    label = np.full((D, STEPS), -1, np.int16)
    hit = packs == picks[:, :, None]
    has = hit.any(2)
    label[has] = hit.argmax(2)[has]
    bad = valid & ~has
    print(f"picked card missing from pack: {bad.sum()} (dropping)")
    valid &= has

    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / "draft.npz", picks=picks, packs=packs, valid=valid, label=label,
        maindeck=maindeck, wins=d_wins[:D], losses=d_loss[:D], rank=d_rank[:D],
        n_games=d_games[:D], user_wr=d_uwr[:D], day=d_day[:D],
    )
    (OUT / "cards.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")

    print(f"saved {OUT/'draft.npz'}  ({(OUT/'draft.npz').stat().st_size/1e6:.0f} MB)")
    print(f"valid steps: {valid.sum():,}   days: {d_day[:D].max()+1}")
    print(f"uwr>=0.60 & n_games>=100: {(valid & ((d_uwr[:D]>=0.60)&(d_games[:D]>=100))[:,None]).sum():,} steps")


if __name__ == "__main__":
    main()
