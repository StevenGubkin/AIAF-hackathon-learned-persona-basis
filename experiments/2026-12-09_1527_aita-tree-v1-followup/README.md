# aita-tree-v1-followup, 2026-12-09 15:27 (UTC-3)

**Status: OK, parts A and B both done.** The request is under `## Request` at the end.

**In short (part B):** with the control matched to 4 leaves, the random jury still fits the verdict distribution slightly
better than the real one, but the gap shrinks from +0.0084 to +0.0023 JSD. Every real-tree advantage from v1 survives and
grows against the matched control. The real leaves still differ mainly by a fixed lean (0.38 post-specific against 0.89).

## Part A: `aita_tree.py analyze` on v1's `jury.perpost.npz` and `jury_random.perpost.npz`

At `47dc361`: Slurm 28020, CPU, b200-1, 58 s, exit 0. The command is the request's, run from the private work folder.
Outputs: `logs/analyze.log`, `results/analyze.json`, aggregates only. They were checked for IDs and paths before pushing.

**Headline numbers, all commenters (2,000 posts, 470 contested).** For regulars only, see the log.

**Jury vs a calibrated single voice** (JSD; lower is better):
- Real tree:
  - jury 0.1160 against root + temperature + prior 0.1249: difference **-0.0089 [-0.0106, -0.0070]**;
  - with temperature on both sides, jury_T - root_T = -0.0122 [-0.0140, -0.0101].
- Random 8-leaf tree:
  - jury 0.1076: difference -0.0172 [-0.0200, -0.0138].
- So the random jury matches the distribution better: real minus random jury JSD is +0.0084 [+0.0065, +0.0101].

**Contestedness and deferral, real tree:**
- The real tree's cross-fitted gate (root H + between-voice MI) beats root entropy alone: Spearman +0.041
  [+0.005, +0.079].
- In the random tree the same gate does worse than root entropy alone: -0.026 [-0.049, -0.000].

| feature (real tree) | rho with real H | AUROC contested | AURC (random 0.376, perfect 0.116) |
|---|---|---|---|
| root entropy | +0.077 | 0.537 | 0.327 |
| jury entropy | +0.154 | 0.570 | 0.262 |
| between-voice MI | +0.116 | 0.554 | 0.272 |
| gate: root H + between | +0.118 | 0.556 | 0.273 |
| random tree, between-voice MI | +0.010 | 0.503 | 0.350 |

**Paired real minus random, gate:**

| quantity | all commenters | regulars only |
|---|---|---|
| Spearman | +0.060 [+0.023, +0.097] | +0.088 [+0.033, +0.136] |
| AUROC | +0.019 [-0.005, +0.044] | +0.046 [+0.006, +0.081] |
| AURC | -0.050 [-0.062, -0.036] | -0.072 [-0.091, -0.051] |

**Leaf x post decomposition** (logit pYTA):

| | real tree | random tree |
|---|---|---|
| post-specific share of between-leaf variation | 0.38 | 0.81 |
| PC1 share of leaf deviations | 0.76 | 0.44 |

Real minus random interaction share: -0.43 [-0.46, -0.41]. So the real leaves differ mostly by a fixed lean, which is
largely one-dimensional (leans -0.47, +0.48, +0.08, -0.10). The random leaves' differences are mostly post-specific.
Part B below shows this is not due to 8 leaves against 4.

## Part B: random-groups tree matched to 4 leaves, its jury, `compare` and `analyze`

At `47dc361`, 1 GPU, one dependency chain (cluster clock UTC; local = UTC-3):

| Slurm | step | node | start (UTC-3) | elapsed | exit |
|---|---|---|---|---|---|
| 28021 | `tree --random_groups --max_leaves 4` | b200-4 | 15:38 | 38 min | 0 |
| 28022 | `jury` | b200-0 | 16:41 | 51 min | 0 |
| 28023 | `compare` (real vs random4) | b200-0 | 17:34 | 40 s | 0 |
| 28024 | `analyze` (real vs random4) | b200-0 | 17:34 | 50 s | 0 |

The commands are the request's, with `--score_bs 4` (now the default). Same corpus and seed as v1: the jury's
`benchmark_fingerprint` (`3dc1f03d54c6`) matches v1's, so the eval posts and held-out people are the same.

Outputs: `logs/{tree,jury,compare,analyze}_random4.log` and `results/{jury,compare,analyze}_random4.json`, plus
`results/tree_random4.splits.json` (force-added; split sizes and check gains only). Private paths are masked as `<private>`.
The 4-leaf tree, `jury_random4.perpost.npz` and the corpus stay private on the cluster.

**Tree.** Four leaves of 500 people each. The control always splits (`aita_tree.py` line 263), so all three splits are
marked ACCEPT, even though own-vs-other-child gains straddle 0 and node 2's own-vs-parent check is -0.035.
Random voices are close to identical: error correlation 0.863, N_eff 1.11.

**`compare`, real minus random (all commenters; 95% CI).** v1's figures against the 8-leaf control are shown for reference.

| quantity | vs random 4 leaves | v1: vs random 8 leaves |
|---|---|---|
| Spearman(between-voice MI, real H) | **+0.158 [+0.093, +0.221]** | +0.106 [+0.049, +0.167] |
| AUROC contested, by between-voice MI | **+0.069 [+0.031, +0.111]** | +0.051 [+0.014, +0.090] |
| held-out people: own leaf vs shuffled routing | **+0.043 [+0.031, +0.056]** | +0.016 [+0.004, +0.028] |
| between-voice MI on contested posts | -0.014 [-0.017, -0.011] | see v1 |

The last row means random voices disagree more in size, but where they disagree is unrelated to where people do.

**`analyze`, all commenters (2,000 posts, 470 contested).** The real-tree columns repeat part A.

| | real tree (4 leaves) | random 4 leaves | random 8 leaves (part A) |
|---|---|---|---|
| jury JSD | 0.1160 | 0.1137 | 0.1076 |
| jury - (root + temperature + prior) | -0.0089 [-0.0106, -0.0070] | -0.0111 [-0.0133, -0.0085] | -0.0172 [-0.0200, -0.0138] |
| between-voice MI: rho with real H / AUROC | +0.116 / 0.554 | -0.042 / 0.485 | +0.010 / 0.503 |
| gate - root H, Spearman | +0.041 [+0.005, +0.079] | -0.012 [-0.028, +0.006] | -0.026 [-0.049, -0.000] |
| post-specific share of leaf variation | 0.38 | 0.89 | 0.81 |
| PC1 share of leaf deviations | 0.76 | 0.50 | 0.44 |

Paired real minus random 4 leaves:

| quantity | all commenters | regulars only |
|---|---|---|
| jury JSD | +0.0023 [+0.0007, +0.0038] | +0.0037 [+0.0017, +0.0056] |
| gate Spearman vs real H | +0.046 [+0.009, +0.083] | +0.139 [+0.082, +0.199] |
| gate AUROC contested | +0.020 [-0.004, +0.044] | +0.075 [+0.027, +0.119] |
| gate AURC (lower better) | -0.062 [-0.076, -0.047] | -0.102 [-0.125, -0.078] |
| interaction share | -0.50 [-0.53, -0.47] | -0.38 [-0.42, -0.35] |

**Reading.**
- Most of the random 8-leaf jury's better distribution fit came from having more voices. Matched at 4, the random jury is
  still a little better (+0.0023 JSD all commenters, +0.0037 regulars). So the real tree's voices do not fit the overall
  verdict distribution better than arbitrary groups; both beat a calibrated single voice.
- The real tree's advantage is in where its voices disagree: that tracks contested posts, while random voices' disagreement
  does not. Held-out people are also better served by their own leaf. Both effects are larger against the matched control.
- The fixed-lean finding stands: the real leaves differ mainly along one direction, the random ones post by post.
- Caveat: these are single runs of each tree (one seed), and the effects are small in absolute terms (AUROC 0.55-0.60).

**Cleanup.** `v1_random4/tree.pt` (5.6 MB) and `jury_random4.perpost.npz` can be deleted once Steven confirms this
write-up. Nothing has been deleted yet.

## Request

## aita-tree-v1-followup

Follow-up to `experiments/2026-12-09_1036_aita-tree-v1`, using the private files that run left on the cluster (corpus,
`tree.pt`s, `*.perpost.npz`). Two parts, independent of each other. Same privacy rules: push back logs and JSON aggregates
only; never `tree.pt`, `*.perpost.npz` or the corpus.

### What

```
## A. CPU only, about a minute each: follow-up analysis of the existing jury outputs (needs commit with `aita_tree.py analyze`)
python aita_tree.py analyze --real <private>/jury.perpost.npz --random <private>/jury_random.perpost.npz \
    --out analyze.json 2>&1 | tee analyze.log

## B. 1 GPU, ~2.5 h: a random-groups tree MATCHED to the real tree's 4 leaves (the v1 control had 8), its jury, then compare + analyze
python aita_tree.py tree --corpus <private>/aita --out <private>/v1_random4/tree.pt --random_groups --max_leaves 4 2>&1 | tee tree_random4.log
python aita_tree.py jury --corpus <private>/aita --tree <private>/v1_random4/tree.pt --out <private>/jury_random4.json 2>&1 | tee jury_random4.log
python aita_tree.py compare --real <private>/jury.perpost.npz --random <private>/jury_random4.perpost.npz --out compare_random4.json 2>&1 | tee compare_random4.log
python aita_tree.py analyze --real <private>/jury.perpost.npz --random <private>/jury_random4.perpost.npz \
    --out analyze_random4.json 2>&1 | tee analyze_random4.log
```

Use the same `--corpus` and default `--seed` as v1, so the jury picks the same eval posts and held-out people (`compare` and
`analyze` assert this). Paths: `<private>/jury.perpost.npz` etc. are wherever v1 wrote them (next to `jury.json`). Copy
`jury_random4.json` (aggregates) into the outputs too; its `.perpost.npz` stays private.

### Why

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

### Needs

- GPUs: 1 B200 for B (A is CPU only). Peak memory as v1 (~90 GB tree, ~30-45 GB jury at `--score_bs 4`, now the default).
- Time (with 1.5x slack): A under 10 min; B about 2.5-3 h (v1: random tree 66 min with 8 leaves, its jury 88 min).
- Disk: under 1 GB new (one small `tree.pt`, one `.perpost.npz`, logs).
- Deletable after summary: `<private>/v1_random4/tree.pt` and `jury_random4.perpost.npz` once Steven confirms the write-up.

### Outputs wanted back

`analyze.log`, `analyze.json`; `tree_random4.log`, `tree_random4.splits.json` (force-add, aggregates), `jury_random4.log`,
`jury_random4.json`, `compare_random4.log`, `compare_random4.json`, `analyze_random4.log`, `analyze_random4.json`.

### Order / priority

A first (minutes; we'd like it as soon as convenient). B can start at the same time on a GPU. Deadline: Thursday night.
