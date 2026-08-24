"""Turn a 17lands draft export into packed arrays.

    set MTG_DRAFT_CSV=C:\\path\\draft_data_public.MSH.PremierDraft.csv.gz
    python prep_data.py

or point at it directly:

    python prep_data.py --csv path/to/draft_data_public.FIN.PremierDraft.csv.gz

Nothing here is specific to a set. The card list, the number of packs, the picks
per pack and the pack size are all read off the file, so any 17lands draft export
works. Output goes to data/<SET>/.
"""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("MTG_DATA_DIR", Path(__file__).parent / "data"))
RANKS = ["bronze", "silver", "gold", "platinum", "diamond", "mythic"]
CHUNK = 100_000
BLOCK = 40_000          # drafts per allocation block

META_COLS = ["expansion", "draft_id", "draft_time", "rank", "event_match_wins", "event_match_losses",
             "pack_number", "pick_number", "pick", "pick_maindeck_rate",
             "user_n_games_bucket", "user_game_win_rate_bucket"]


def resolve_csv(arg):
    raw = arg or os.environ.get("MTG_DRAFT_CSV")
    if not raw:
        raise SystemExit(
            "No draft export given.\n"
            "  set MTG_DRAFT_CSV=<path to draft_data_public.<SET>.<EVENT>.csv.gz>\n"
            "  or: python prep_data.py --csv <path>\n"
            "Downloads: https://www.17lands.com/public_datasets")
    path = Path(raw).expanduser()
    if not path.exists():
        raise SystemExit(f"No such file: {path}")
    return path


def resolve_set(path, arg, first_chunk):
    if arg:
        return arg.upper()
    if os.environ.get("MTG_SET"):
        return os.environ["MTG_SET"].upper()
    m = re.search(r"draft_data_public\.([A-Za-z0-9]+)\.", path.name)
    if m:
        return m.group(1).upper()
    if "expansion" in first_chunk:
        return str(first_chunk["expansion"].iloc[0]).upper()
    raise SystemExit("Could not work out the set code. Pass --set.")


def grow(arr, extra):
    return np.concatenate([arr, np.full((extra,) + arr.shape[1:], -1 if arr.dtype == np.int16
                                        else 0, arr.dtype)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None, help="17lands draft export (.csv.gz)")
    ap.add_argument("--set", default=None, help="set code, otherwise taken from the filename")
    ap.add_argument("--out", default=None, help="output directory, default data/<SET>")
    a = ap.parse_args()

    csv = resolve_csv(a.csv)
    header = pd.read_csv(csv, nrows=0).columns.tolist()
    pack_cols = [c for c in header if c.startswith("pack_card_")]
    if not pack_cols:
        raise SystemExit(f"{csv.name} has no pack_card_* columns. Is it a draft export?")
    names = [c[len("pack_card_"):] for c in pack_cols]
    card_idx = {n: i for i, n in enumerate(names)}
    n_cards = len(names)
    usecols = [c for c in META_COLS if c in header] + pack_cols

    picks = packs = valid = maindeck = None
    n_packs = picks_per_pack = steps = max_pack = 0
    d_wins = d_loss = d_rank = d_games = d_uwr = d_day = None
    seen, day0, rows, t0 = {}, None, 0, time.time()
    set_code = None

    for chunk in pd.read_csv(csv, chunksize=CHUNK, usecols=usecols, low_memory=False):
        P = chunk[pack_cols].to_numpy(np.int8)

        if picks is None:                      # shape of the format, read off the data
            set_code = resolve_set(csv, a.set, chunk)
            n_packs = int(chunk["pack_number"].max()) + 1
            picks_per_pack = int(chunk["pick_number"].max()) + 1
            steps = n_packs * picks_per_pack
            max_pack = int((P > 0).sum(1).max())
            print(f"set {set_code}: {n_cards} cards, {n_packs} packs x {picks_per_pack} "
                  f"picks, up to {max_pack} distinct cards per pack")
            picks = np.full((BLOCK, steps), -1, np.int16)
            packs = np.full((BLOCK, steps, max_pack), -1, np.int16)
            valid = np.zeros((BLOCK, steps), bool)
            maindeck = np.zeros((BLOCK, steps), np.float16)
            d_wins, d_loss = np.zeros(BLOCK, np.int8), np.zeros(BLOCK, np.int8)
            d_rank, d_games = np.full(BLOCK, -1, np.int8), np.zeros(BLOCK, np.int16)
            d_uwr, d_day = np.zeros(BLOCK, np.float32), np.zeros(BLOCK, np.int16)

        r, _c = np.nonzero(P)
        cols = _c
        counts = np.bincount(r, minlength=len(chunk))
        bounds = np.concatenate([[0], np.cumsum(counts)])

        did = chunk["draft_id"].to_numpy()
        pn = chunk["pack_number"].to_numpy(np.int16)
        pk = chunk["pick_number"].to_numpy(np.int16)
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
                if d >= len(picks):            # more drafts than we allocated for
                    picks, packs = grow(picks, BLOCK), grow(packs, BLOCK)
                    valid, maindeck = grow(valid, BLOCK), grow(maindeck, BLOCK)
                    d_wins, d_loss = grow(d_wins, BLOCK), grow(d_loss, BLOCK)
                    d_rank, d_games = grow(d_rank, BLOCK), grow(d_games, BLOCK)
                    d_uwr, d_day = grow(d_uwr, BLOCK), grow(d_day, BLOCK)
                seen[did[i]] = d
                d_wins[d], d_loss[d], d_rank[d] = wins[i], loss[i], rnk[i]
                d_games[d], d_uwr[d], d_day[d] = ng[i], uwr[i], day[i]
            t = pn[i] * picks_per_pack + pk[i]
            offered = cols[bounds[i]:bounds[i + 1]]
            if t >= steps or len(offered) > max_pack:
                raise SystemExit(
                    f"row {rows+i} does not fit the format inferred from the first chunk "
                    f"(step {t} of {steps}, {len(offered)} cards of {max_pack}). "
                    "Mixed events in one file?")
            packs[d, t, :len(offered)] = offered
            picks[d, t] = pick_id[i]
            maindeck[d, t] = md[i]
            valid[d, t] = True

        rows += len(chunk)
        if rows % (CHUNK * 5) == 0:
            print(f"  {rows:,} rows  {len(seen):,} drafts  {time.time()-t0:.0f}s", flush=True)

    D = len(seen)
    print(f"{rows:,} rows -> {D:,} drafts in {time.time()-t0:.0f}s")
    picks, packs, valid, maindeck = picks[:D], packs[:D], valid[:D], maindeck[:D]

    label = np.full((D, steps), -1, np.int16)      # index of the picked card in its pack
    hit = packs == picks[:, :, None]
    has = hit.any(2)
    label[has] = hit.argmax(2)[has]
    dropped = int((valid & ~has).sum())
    if dropped:
        print(f"dropping {dropped} rows where the picked card was not in the pack")
    valid &= has

    out = Path(a.out) if a.out else DATA_DIR / set_code
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "draft.npz", picks=picks, packs=packs, valid=valid, label=label,
        maindeck=maindeck, wins=d_wins[:D], losses=d_loss[:D], rank=d_rank[:D],
        n_games=d_games[:D], user_wr=d_uwr[:D], day=d_day[:D],
        n_packs=n_packs, picks_per_pack=picks_per_pack, max_pack=max_pack)
    (out / "cards.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")

    size = (out / "draft.npz").stat().st_size / 1e6
    print(f"saved {out} ({size:.0f} MB)   {valid.sum():,} picks over {d_day[:D].max()+1} days")


if __name__ == "__main__":
    main()
