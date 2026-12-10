# aita-tree-v1, 2026-12-09 10:36 (UTC-3)

**Status: OK.** Both tiers are done: the real tree with its jury, and the random-groups control with its jury and
`compare`. All 9 jobs completed with exit code 0. The only failure was the first random-groups jury, which ran out of
GPU memory and succeeded on resubmission with `--score_bs 4` (details below). Nothing private left the cluster.

## What

The request's steps at `54b9a23` (the jury resubmissions at the same commit), on the Nebius B200 cluster,
`--wckey=retreat-2026`, with the persona-basis environment used before. Every step ran
`python -u <repo>/<script> <args> | tee <private>/logs/<name>.log` from the private work folder.

| step | Slurm | node | wall-clock | peak GPU memory |
|---|---|---|---|---|
| Kaggle download (CPU), Rocky's token | 27053 | b200-0 | 19 min 15 s | - |
| `./run_smoke.sh` (CPU) | 27056 | b200-0 | 14 min 55 s -> `smoke test OK` | - |
| 0. `aita_corpus.py dump` (CPU, 2023-01-01 to 2025-01-01) | 27069 | b200-0 | 28 min 1 s | - |
| 1. pilot tree | 27070 | b200-0 | 5 min 50 s | 88.6 GB |
| 2. real tree (defaults) | 27088 | b200-0 | 2 h 34 min | 89.4 GB |
| 3. real jury, `--activation_proxy --score_bs 4` | 27384 | b200-3 | 52 min 50 s | 29.0 GB |
| 4. random-groups tree, `--random_groups` | 27089 | b200-1 | 1 h 5 min 58 s | 90.0 GB |
| 4b. random-groups jury, first try (`--score_bs 16`) | 27091 | b200-0 | 6 min 26 s -> **out of GPU memory** | ~176 GB |
| 4b. random-groups jury, `--score_bs 4` | 27385 | b200-3 | 1 h 27 min 36 s | 44.8 GB |
| 5. `compare` (CPU) | 27386 | b200-1 | 50 s | - |

- Steps 2 and 4 ran side by side on 2 GPUs.
- The pilot took 6 min. Its speed put step 2 well under the 8 h limit, so the default sizes stayed.
- **The out-of-memory failure:** `jury` scores every tree node at once (15 for the random tree), so `--score_bs 16` means
  240 sequences per batch. I resubmitted both juries with `--score_bs 4` and
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Steven has since made 4 the default (`50bf677`).
- Total: about 7 GPU-hours, plus about 1 CPU-hour.

## Result (from the logs; all numbers are aggregates)

### Corpus (`results/stats.json`)

- In the date range: 10.28 M top-level comments from 975,601 people.
- Kept (>= 50 verdicts and >= 3,000 words): 24,401 people (19,510 training, 4,891 held out).
- 325,790 posts answered; 47,362 of them have >= 20 kept people.

### The real tree (`logs/tree.log`, `results/tree.splits.json`)

**4 leaves, of 919, 230, 523 and 328 people.** 3 of the 6 attempted splits were accepted. Gain is own child vs the other
child on check comments, with a 95% CI:

| node | people | gain [95% CI] | result |
|---|---|---|---|
| 0 | 2,000 | +0.054 [+0.044, +0.065] | accept |
| 1 | 1,149 | +0.050 [+0.038, +0.064] | accept |
| 2 | 851 | +0.062 [+0.047, +0.077] | accept |
| 3 | 919 | +0.001 [-0.008, +0.010] | reject |
| 5 | 523 | -0.003 [-0.018, +0.013] | reject |
| 6 | 328 | +0.024 [-0.002, +0.050] | reject |
| 4 | 230 | +0.009 [-0.011, +0.032] | reject |

Node 6's split was rejected even though its gain is positive, because its interval includes zero. The random-groups
tree (forced splits, 8 leaves of 250) shows gains of about 0, for example -0.004 [-0.022, +0.015].

### Jury test (`logs/jury.log`, `results/jury.json`; 1,000 held-out people, 2,000 eval posts with >= 20 verdicts)

**Held-out people, own leaf vs shuffled routing:**
- 2 leaves: +0.031 [+0.024, +0.040]
- 3 leaves: +0.058 [+0.049, +0.067]
- 4 leaves: +0.061 [+0.052, +0.071]; +0.102 vs root

**Matching the verdict distribution** (JSD to the real distribution; lower is better):

| predictor | all commenters (2,000 posts) | regulars only (1,472) |
|---|---|---|
| no prompt | 0.195 | 0.222 |
| written init prompt | 0.179 | 0.196 |
| root (one voice) | 0.134 | 0.143 |
| **jury (tree people share)** | **0.116** | **0.121** |
| written-persona jury | 0.162 | 0.172 |
| random-groups jury (tree people share) | 0.111 | - |

**Predicting the shape, the headline.** rho(H) is the Spearman correlation between the predictor's spread and the real
verdict entropy H; "between beyond root" is the correlation between between-voice disagreement and the part of the real
entropy the root does not predict. All commenters:

| predictor | rho(H) | AUROC (contested) | between beyond root |
|---|---|---|---|
| root | +0.077 | 0.537 | -0.003 |
| **jury (tree people share)** | **+0.163** | **0.573** | **+0.121** |
| written-persona jury | +0.035 | 0.533 | -0.005 |
| random-groups jury (tree people share) | +0.197 | 0.601 | +0.009 |

For regulars only, the real jury gives +0.189, 0.593 and +0.149.

**`compare`, real minus random, paired over the same posts and people** (`results/compare.json`):

| quantity | real - random [95% CI] |
|---|---|
| between-voice MI on contested posts | -0.024 [-0.027, -0.020] |
| Spearman(between, real H) | **+0.106 [+0.049, +0.167]** |
| AUROC of contested by between | **+0.051 [+0.014, +0.090]** |
| held-out own leaf vs shuffled | **+0.016 [+0.004, +0.028]** |

In plain terms:
- The real tree's voices disagree less than random groups' voices overall (lower between-voice MI).
- But where they do disagree tracks where real people disagree, beyond what one voice predicts. Random groups' voices
  show nothing there.
- The random-groups jury has a higher plain rho(H) and AUROC. That is consistent with more, noisier voices spreading
  more everywhere. It is not a better reading of real disagreement.

**Activation proxy** (real tree, Spearman over posts):
- next-token JSD spread vs the leaves' verdict MI: +0.995 [+0.994, +0.995];
- next-token JSD spread vs real entropy: +0.106 [+0.061, +0.147];
- raw cosine spread: -0.209 vs leaves' MI, -0.145 vs real entropy.

**Voices** (real tree):
- pYTA errors correlate at 0.960 across voices; N_eff is 1.03 (random groups: 0.880 and 1.12).
- Leaves' real YTA rates are 0.17 / 0.27 / 0.36 / 0.25, against the voices' mean pYTA of 0.21 / 0.41 / 0.31 / 0.28.
  Across leaves the correlation is 0.56, from 4 points.

## Files

- `results/`:
  - `jury.json`, `jury_random.json`, `compare.json`;
  - `tree.splits.json` (real) and `tree_random.splits.json`, force-added because `*.splits.json` is git-ignored;
  - `stats.json` (corpus aggregates).
- `logs/`:
  - `corpus`, `pilot_tree`, `tree`, `tree_random`, `jury`, `jury_random`, `jury_random_oom_27091`, `compare`;
  - weight-loading progress bars removed;
  - private paths replaced by `<private>` and `<repo>`.
- `PROGRESS.md`: the progress entries pushed during the run.
- **Stays on the cluster, private, never pushed:**
  - the raw Kaggle download (22 GB) and the corpus (2 GB, with its salt);
  - `tree.pt` for the pilot, real and random trees;
  - `*.perpost.npz`.

  Nothing has been deleted yet. Say when the raw download can go; the corpus and trees stay until you have finished the
  analysis.

The commands for every step are in the repo's `README.md`.
