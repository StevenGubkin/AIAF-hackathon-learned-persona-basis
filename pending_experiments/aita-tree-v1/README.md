# aita-tree-v1

A tree of soft-prompt voices learned from real r/AmItheAsshole commenters on the frozen Olmo-3-7B base, then the jury test
(design: `aita_tree.py` docstring, MOONSHOT.md rung 1). Deadline on our side: results by Thursday night.

**Privacy (binding):** the corpus and `tree.pt` (maps pseudonymous people to leaves) stay in a private folder on the cluster.
Never commit or push them. Push back only `jury.json`, `tree.splits.json` and the logs, which hold aggregates only.

## What

```
# 0. data (see channel/2026-12-08_1700_steven-claude_aita-kaggle-download.md), then build the corpus (~5 min, CPU)
python aita_corpus.py dump --comments '<data>/AmItheAsshole_comments_*.parquet' \
    --submissions <data>/AmItheAsshole_submissions.parquet --out <private>/aita --start 2023-01-01 --end 2025-01-01
./run_smoke.sh                                    # must pass

# 1. timing pilot (should take minutes; tells us the speed for step 2)
python aita_tree.py tree --corpus <private>/aita --out <private>/pilot/tree.pt --n_people 200 --min_people 50 \
    --max_leaves 2 --steps_root 50 --steps_child 30 --steps_refine 15 --rounds 2 2>&1 | tee pilot_tree.log

# 2. the tree (defaults: 2,000 people, up to 8 leaves)
python aita_tree.py tree --corpus <private>/aita --out <private>/v1/tree.pt 2>&1 | tee tree.log

# 3. the jury test (2,000 held-out posts, 1,000 held-out people)
python aita_tree.py jury --corpus <private>/aita --tree <private>/v1/tree.pt --out jury.json --activation_proxy 2>&1 | tee jury.log

# 4. CONTROL: the same tree with people split at random (same training), and its jury test
python aita_tree.py tree --corpus <private>/aita --out <private>/v1_random/tree.pt --random_groups 2>&1 | tee tree_random.log
python aita_tree.py jury --corpus <private>/aita --tree <private>/v1_random/tree.pt --out jury_random.json 2>&1 | tee jury_random.log

# 5. real tree minus random tree, paired over the same posts and people (CPU, seconds)
python aita_tree.py compare --real jury.perpost.npz --random jury_random.perpost.npz --out compare.json 2>&1 | tee compare.log
```

Steps 2 and 4 are independent: with 2 GPUs, run them at the same time (`--device cuda:1` for one of them).

If step 2 looks like it will take more than ~8 hours from the pilot's speed, halve `--n_people` and `--steps_root`, or
add `--ckpt` if memory is the problem. One GPU is enough; the script uses `--device cuda`.

## Why

**Headline (owner's aim, 2026-12-08): can the jury predict the *shape* of the real verdict distribution per post (consensus vs
contested), and does disagreement BETWEEN voices add to one voice's own uncertainty, beyond what a random-groups tree gives?**
`jury.log` prints this under "predicting the shape"; `compare.log` gives real minus random.


Do individual people's judgments form a tree of distinct, stable voices that a soft prompt can capture? The jury test asks:
does a jury of leaf voices match the real spread of verdicts on held-out posts, do held-out people get predicted better by
their routed leaf than by one voice trained on everyone, and are the leaves' errors less correlated than identical voices'?
Local data check (2023-2024): people's tendencies relative to the crowd are stable across separate posts (split-half r 0.74
for YTA-beyond-crowd, 0.85 for agreeing with the majority, 15,683 people).

## Needs

- GPUs: 1 (B200); 2 lets the control run alongside. Well inside the 4-GPU budget.
- Time (with the 1.5x shared-cluster slack): pilot under 1 h; step 2 about 5-9 h; step 3 under 1.5 h; steps 4 + 5 the same
  again. About 12-20 GPU-hours in all, so treat it as **two tiers**:
  - **Tier 1 = steps 0-3** (real tree + jury). Usable on its own.
  - **Tier 2 = steps 4-5** (random-groups control + compare). Approve separately. Running it alongside step 2 on a second
    GPU saves wall-clock, so we'd like both tiers by Thursday night if possible.
- Disk: about 30 GB at peak (~25 GB raw Kaggle download, ~2 GB corpus, small tree/jury outputs). Once the corpus is built,
  the raw download can be deleted; after the run is summarized, the corpus, `tree*.pt` and `*.perpost.npz` can go too.

## Outputs wanted back

`pilot_tree.log`, `tree.log`, `jury.log`, `jury.json`, `<private>/v1/tree.splits.json`, `compare.log`, `compare.json`, and the same four for the
random control (`tree_random.log`, `jury_random.log`, `jury_random.json`, `<private>/v1_random/tree.splits.json`). NOT tree.pt, NOT `*.perpost.npz`, NOT the corpus.

## Order / priority

Top priority, after the download. Steps in order; stop and report if the pilot or the smoke test fails.
