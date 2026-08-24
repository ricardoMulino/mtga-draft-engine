# MTG Arena draft assistant

A pick recommender for Magic: The Gathering Arena limited, trained on public
17lands draft logs for Marvel's Spider-Man (MSH) Premier Draft. You paste the
pack you're looking at, it ranks the cards given what you've already drafted.

The dataset is 68,633 drafts / 2.88M individual picks over the first month of
the format.

## How it's framed

Every pick is a ranking problem over the 14 (or fewer) cards actually in front
of you. The model scores each card in the pack and takes a softmax **over that
pack only**, with cross-entropy against the card the human took:

```python
scores = model(pool, pack, pack_no, pick_no)   # one score per card in the pack
loss   = F.cross_entropy(scores, chosen_index)
```

Restricting the softmax to the pack matters. Treating it as a 339-way
classification over the whole set and masking afterwards makes the model spend
capacity learning which cards weren't available, which is not a thing you ever
need to know at inference time.

## Whose picks to copy

The interesting wrinkle is that `rank` is useless as a skill signal here. Median
lifetime limited win rate by rank in this data:

| bronze | silver | gold | platinum | diamond | mythic |
|--------|--------|------|----------|---------|--------|
| 0.58   | 0.56   | 0.56 | 0.54     | 0.54    | 0.54   |

Rank measures how much you play, not how well, and it's confounded by season
resets. So the target cohort is `user_game_win_rate_bucket >= 0.60` with
`user_n_games_bucket >= 100` instead, about 409k picks. The games threshold is
doing real work: a 0.60 win rate over five games is noise.

Training is pretrain-on-everything then fine-tune on that cohort. The fine-tune
drops accuracy against the average drafter (0.6445 -> 0.6419) while raising it
against good ones. That trade is the entire point.

## Results

Evaluation holds out the last 5 days of the format *and* restricts to the
high-win-rate cohort, so it answers "would a good player have made this pick",
on a metagame the model never trained on.

| policy                                | top-1 | train time |
|---------------------------------------|-------|------------|
| static card rating, pool-blind         | 0.500 | -          |
| MLP, 1024 wide                         | 0.666 | 12 min     |
| cross-attention transformer            | 0.672 | 70 min     |
| MLP, 512 wide                          | 0.676 | 8 min      |
| both, log-averaged (what assist.py uses) | 0.682 | -        |

Top-3 is 0.947, and the confidence is calibrated: in the 0.85-0.95 confidence
band it's right 88% of the time. The gap over a pool-blind card rating is the
result I care about. Knowing which cards are good gets you to 50%. Knowing what
your pool needs gets you to 68%.

## Does agreeing with it correlate with winning?

The model never sees a game result, so `event_match_wins` is untouched by
training. Mean match wins by how often a held-out drafter agreed with the model
(`eval_wins.py`):

| agreement quintile | all drafters | high-skill only | weaker drafters |
|--------------------|--------------|-----------------|-----------------|
| bottom             | 2.74         | 4.26            | 2.18            |
| top                | 3.83         | 4.73            | 3.11            |
| correlation        | +0.18        | +0.10           | +0.17           |

This is correlational and I don't want to oversell it. An open lane produces
both obvious picks and a strong deck, which would produce this pattern with no
causal contribution from the advice at all. The middle column is the best
control available (skill roughly fixed) and it's also the weakest effect.

## What didn't work

- A wider MLP (1024) is worse than 512, 0.666 vs 0.676. The baseline saturates
  and extra capacity just overfits.
- The transformer never beat the MLP on its own. Two more epochs moved it from
  0.670 to 0.672 and it was still improving, so it might get there on a GPU, but
  it didn't here. It's in the ensemble because it fails on different picks than
  the MLP does, not because it's better.

## Running it

```
pip install -r requirements.txt
python prep_data.py                                          # ~4 min, one time
python train.py --arch mlp --epochs 8 --out mlp_all.pt
python train.py --arch mlp --good --init mlp_all.pt --epochs 2 --lr 4e-4 --out mlp_good.pt
python assist.py
```

`prep_data.py` expects the 17lands export at the path set at the top of the
file (`draft_data_public.MSH.PremierDraft.csv.gz`, from
17lands.com/public_datasets).

In `assist.py`, paste the pack one card per line or `;`-separated, blank line to
submit. Names are fuzzy-matched, and the pool updates as you pick.

## Data layout

Drafts are stored as sequences rather than pools:

```
picks[D, 42]        card taken at each step
packs[D, 42, 14]    cards offered at each step, -1 padded
```

so the pool at step `t` is `picks[d, :t]`, a slice. That's checked against the
dataset's own `pool_*` columns, and it saves about a gigabyte over storing
339-wide count vectors per row. The MLP bincounts that slice, the transformer
pads it into tokens, and nothing else differs between them.

Two details that bite:

- packs can contain two copies of a common, so the label has to be the index of
  the picked *card*, not a slot, otherwise two positions are both "correct" and
  the loss is ill-defined
- the last pick of each pack is a pack of one. That's 69k forced non-decisions
  and they're dropped from training.

## Limits

The honest description is that this is an imitation model. It answers "what
would a good drafter take here", not "what maximises your win probability". If
good players systematically misvalue a card, this reproduces the mistake.

`game_data_public.MSH.*` from 17lands would fix that. Per-game results give
per-card win rates and support a deck-strength model, which turns the objective
from imitation into something closer to value estimation. That's the next thing
I'd build.

Not done: self-play evaluation with a full pod of bots, Scryfall card features
for the rare cards the model barely sees, and parsing `Player.log` so the pack
is read automatically instead of typed.
