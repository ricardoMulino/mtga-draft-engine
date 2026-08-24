# MTG Arena draft assistant

A pick recommender for Magic: The Gathering Arena limited, trained on public
17lands draft logs for Marvel's Spider-Man (MSH) Premier Draft. Paste the pack
you are looking at and it ranks the cards against what you have already drafted.

Trained on 68,633 drafts, 2.88M individual picks, over the first month of the
format.

**[exploration.ipynb](exploration.ipynb)** is the place to start. It covers what
the data contains, how a pick ended up being represented, which players the model
imitates and why, and how well the whole thing works.

## How it's framed

Every pick is a ranking problem over the 14 or fewer cards actually in front of
you. The model scores each card in the pack and softmaxes over that pack only,
with cross-entropy against the card the human took:

```python
scores = model(pool, pack, pack_no, pick_no)   # one score per card in the pack
loss   = F.cross_entropy(scores, chosen_index)
```

Restricting the softmax to the legal action set is the design decision everything
else rests on. Treating it as 339-way classification over the whole set and
masking afterwards makes the model spend capacity learning which cards were not
available, which is not something you ever need to know at inference time.

Two models train against that loss. `PickMLP` takes the pool as a bag of counts.
`PickCross` lets pack cards self-attend and then cross-attend to the pool, so a
card can be scored against the specific cards you already own. `assist.py`
averages them in log space.

## Data layout

Drafts are stored as sequences rather than pools:

```
picks[D, 42]        the card taken at each step
packs[D, 42, 14]    the cards offered at each step, -1 padded
```

so the pool at step `t` is `picks[d, :t]`, a slice built at batch time. That is
checked against the dataset's own `pool_*` columns in the notebook, and it turns
4.3 GB of CSV into 34 MB. The MLP bincounts that slice, the transformer pads it
into tokens, and nothing else differs between them.

## Running it

```
pip install -r requirements.txt
python prep_data.py                                                              # ~4 min, one time
python train.py --arch mlp --epochs 8 --out mlp_all.pt
python train.py --arch mlp --good --init mlp_all.pt --epochs 2 --lr 4e-4 --out mlp_good.pt
python train.py --arch cross --epochs 2 --bs 2048 --limit 1200000 --out tf_all.pt
python train.py --arch cross --good --init tf_all.pt --epochs 2 --bs 2048 --lr 3e-4 --out tf_good2.pt
python assist.py
```

`prep_data.py` expects the 17lands export at the path set at the top of the file
(`draft_data_public.MSH.PremierDraft.csv.gz`, from 17lands.com/public_datasets).

In `assist.py`, paste the pack one card per line or `;`-separated, blank line to
submit. Names are fuzzy-matched and the pool updates as you pick.

`python eval.py --model mlp_good.pt --arch mlp` scores any checkpoint from the
command line.

## Files

| file | what |
|---|---|
| `prep_data.py` | 17lands CSV to packed arrays |
| `common.py` | loading, splits, batch construction |
| `models.py` | the models |
| `train.py` | training, pretrain and fine-tune |
| `eval.py` | score a checkpoint |
| `assist.py` | the draft-time tool |
| `exploration.ipynb` | data, design decisions, results |

## Limits

This is an imitation model. It answers "what would a good drafter take here", not
"what maximises your win probability", and it never sees a game outcome during
training. If strong players systematically misvalue a card, this reproduces the
mistake.

`game_data_public.MSH.*` from 17lands would fix that. Per-game results give
per-card win rates and support a deck-strength model, which turns the objective
from imitation into something closer to value estimation. That is the next thing
to build.

Also not done: self-play evaluation with a full pod of bots, Scryfall card
features for the rare cards the model barely sees, and parsing `Player.log` so the
pack is read automatically instead of typed.
