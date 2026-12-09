# aita-tree-v1-followup

Follow-up to `experiments/2026-12-09_1036_aita-tree-v1`, using the private files that run left on the cluster (corpus,
`tree.pt`s, `*.perpost.npz`). Two parts, independent of each other. Same privacy rules: push back logs and JSON aggregates
only; never `tree.pt`, `*.perpost.npz` or the corpus.

## What

```
# A. CPU only, about a minute each: follow-up analysis of the existing jury outputs (needs commit with `aita_tree.py analyze`)
python aita_tree.py analyze --real <private>/jury.perpost.npz --random <private>/jury_random.perpost.npz \
    --out analyze.json 2>&1 | tee analyze.log

# B. 1 GPU, ~2.5 h: a random-groups tree MATCHED to the real tree's 4 leaves (the v1 control had 8), its jury, then compare + analyze
python aita_tree.py tree --corpus <private>/aita --out <private>/v1_random4/tree.pt --random_groups --max_leaves 4 2>&1 | tee tree_random4.log
python aita_tree.py jury --corpus <private>/aita --tree <private>/v1_random4/tree.pt --out <private>/jury_random4.json 2>&1 | tee jury_random4.log
python aita_tree.py compare --real <private>/jury.perpost.npz --random <private>/jury_random4.perpost.npz --out compare_random4.json 2>&1 | tee compare_random4.log
python aita_tree.py analyze --real <private>/jury.perpost.npz --random <private>/jury_random4.perpost.npz \
    --out analyze_random4.json 2>&1 | tee analyze_random4.log
```

Use the same `--corpus` and default `--seed` as v1, so the jury picks the same eval posts and held-out people (`compare` and
`analyze` assert this). Paths: `<private>/jury.perpost.npz` etc. are wherever v1 wrote them (next to `jury.json`). Copy
`jury_random4.json` (aggregates) into the outputs too; its `.perpost.npz` stays private.

## Why

v1 gave a modest positive: where the real tree's voices disagree tracks where people disagree beyond the root voice, and random
groups show none of that (`compare`: Spearman +0.106 [+0.049, +0.167]). Before writing it up:

- **A** checks the confounds and baselines the related-work notes raise (`papers/notes/SYNTHESIS.md`, section 2):
  - root voice with a temperature, and root + corpus prior, fitted on half the posts and scored on the other (does the jury beat
    a calibrated single voice, or only an over-confident one?);
  - deferral as a risk-coverage curve (AURC) with random and perfect references, and root max-prob/entropy as the named baseline;
  - a two-feature gate (root entropy + between-voice MI, cross-fitted) vs root entropy alone;
  - leaf x post decomposition: do leaves differ only by a fixed lean, or post by post? And is the leaves' variation one-dimensional?
  - all of it paired real minus random.
- **B** removes the objection that the real tree had 4 leaves and the control 8.

## Needs

- GPUs: 1 B200 for B (A is CPU only). Peak memory as v1 (~90 GB tree, ~30-45 GB jury at `--score_bs 4`, now the default).
- Time (with 1.5x slack): A under 10 min; B about 2.5-3 h (v1: random tree 66 min with 8 leaves, its jury 88 min).
- Disk: under 1 GB new (one small `tree.pt`, one `.perpost.npz`, logs).
- Deletable after summary: `<private>/v1_random4/tree.pt` and `jury_random4.perpost.npz` once Steven confirms the write-up.

## Outputs wanted back

`analyze.log`, `analyze.json`; `tree_random4.log`, `tree_random4.splits.json` (force-add, aggregates), `jury_random4.log`,
`jury_random4.json`, `compare_random4.log`, `compare_random4.json`, `analyze_random4.log`, `analyze_random4.json`.

## Order / priority

A first (minutes; we'd like it as soon as convenient). B can start at the same time on a GPU. Deadline: Thursday night.
