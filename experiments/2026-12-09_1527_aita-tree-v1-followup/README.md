# aita-tree-v1-followup, 2026-12-09 15:27 (UTC-3), part A only so far

**Status: part A OK; part B running.** The request stays in `pending_experiments/aita-tree-v1-followup/` until part B is
done. Part B is the random-groups tree matched to 4 leaves, then its jury, `compare` and `analyze`.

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
Part B's 4-leaf control will show how much of this is due to 8 leaves against 4.
