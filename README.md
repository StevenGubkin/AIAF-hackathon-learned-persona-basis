# Does machine disagreement track human disagreement?

Voices learned from real r/AmItheAsshole commenters on a frozen Olmo-3 7B base model, tested against voices learned from random
groups of people. Question: does **disagreement between the voices** predict which posts real people disagree about, beyond one
voice's own uncertainty and beyond random groupings?

- Write-up: `writeups/aita-tree-v1.md`
- Slides: `presentation/deck.html` (open in a browser; arrow keys to move, N for speaker notes); script: `presentation/script.md`
- Run records (logs and aggregate results): `experiments/2026-12-09_1036_aita-tree-v1`, `experiments/2026-12-09_1527_aita-tree-v1-followup`,
  and `experiments/2026-12-08_1025_fixed-basis-fit-and-vote` (the earlier persona-prompt run the slides cite)

## Files

| File | What |
|---|---|
| `aita_corpus.py` | builds the per-person corpus from the Reddit data (pseudonymised; private, never committed) |
| `aita_tree.py` | grows the tree of voices (`tree`), runs the jury test (`jury`), real vs random (`compare`), follow-up analysis (`analyze`), synthetic corpus for tests (`fake`) |
| `noise_ceiling.py` | split-half noise ceiling for predicting contestedness |
| `persona_basis.py` | model loading and scoring that `aita_tree.py` imports; also the earlier persona-basis pipeline |
| `setup_upstream.sh`, `UPSTREAM_COMMIT.txt` | clone the upstream repo that `persona_basis.py` depends on, at a pinned commit |
| `run_smoke.sh` | offline CPU test of everything, on a tiny random model and a synthetic corpus |
| `presentation/make_figs.py` | the deck's two figures, from the committed aggregate results |

## Setup

```bash
pip install -r requirements.txt
./setup_upstream.sh          # upstream into git-ignored third_party/
./run_smoke.sh               # CPU, a few minutes; must end with "smoke test OK"
```

One GPU with ~90 GB of memory is enough (the runs used B200s). Models load from Hugging Face at pinned revisions.

## Reproducing the AITA results

**Privacy.** This is real people's text. Keep the data, the corpus, every `tree.pt` (maps pseudonymous people to voices) and every
`*.perpost.npz` in a private folder; they are git-ignored and must never be committed. The `.json` and `.log` outputs hold aggregates only.

```bash
# 0. data: the Kaggle copy of the Reddit dump (~23 GB parquet; needs your own Kaggle API token and acceptance of the dataset's terms)
pip install kaggle six
kaggle datasets download -d bwandowando/reddit-ramitheasshole-subreddit-2013-to-2024 -p <data> --unzip

# 1. corpus: 2023-2024, regulars with >= 50 verdicts and >= 3,000 words (~30 min, CPU)
python aita_corpus.py dump --comments '<data>/AmItheAsshole_comments_*.parquet' \
    --submissions <data>/AmItheAsshole_submissions.parquet --out <private>/aita --start 2023-01-01 --end 2025-01-01

# 2. noise ceiling (CPU, ~1 min)
python noise_ceiling.py <private>/aita/posts.jsonl

# 3. the real tree and its jury (~2.5 h + ~1 h on one GPU)
python aita_tree.py tree --corpus <private>/aita --out <private>/v1/tree.pt
python aita_tree.py jury --corpus <private>/aita --tree <private>/v1/tree.pt --out jury.json --activation_proxy

# 4. control: random groups matched to the real tree's 4 voices (~40 min + ~50 min)
python aita_tree.py tree --corpus <private>/aita --out <private>/v1_random4/tree.pt --random_groups --max_leaves 4
python aita_tree.py jury --corpus <private>/aita --tree <private>/v1_random4/tree.pt --out jury_random4.json

# 5. real minus random, paired over the same posts and people (CPU, about a minute each)
python aita_tree.py compare --real jury.perpost.npz --random jury_random4.perpost.npz --out compare_random4.json
python aita_tree.py analyze --real jury.perpost.npz --random jury_random4.perpost.npz --out analyze_random4.json
```

`jury` writes `<name>.perpost.npz` next to its `.json`. The 8-leaf random control in the first run record is step 4 without
`--max_leaves 4`. Every command uses seed 0 by default (`--seed`); each tree was trained once.

Figures for the deck: `python presentation/make_figs.py` (needs matplotlib).

## The earlier persona-prompt run (cited on slide 4)

`experiments/2026-12-08_1025_fixed-basis-fit-and-vote/README.md` has the exact commands, including its step 0 to retrain the
soft-prompt bases (run `python persona_basis.py pool --n 20000` first, for `pool.jsonl`). `CLAUDE.md` describes that pipeline.

## Relationship to the source repo and licence

This repo's code is MIT-licensed (`LICENSE`). It builds on
[OzAmram/psm-mixture-test](https://github.com/OzAmram/psm-mixture-test) (also MIT, Copyright (c) 2026 Oz Amram), used with the
author's agreement: `setup_upstream.sh` clones it at a pinned commit into a git-ignored folder, and `persona_basis.py` imports its
functions and reads its data from there. This repo contains no copies of its code or data.

Compute: B200 GPUs provided by Rocky Sison.
