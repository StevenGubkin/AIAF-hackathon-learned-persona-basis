# aita-tree-v1: progress log

This is a running log, newest entry first. When the run is done the request moves into this folder with a full
README. Times are UTC-3.

## 2026-12-09 15:05

- **2. Real tree (27088): done in 2 h 34 min.**
  - Node 4 (230 people) was rejected: +0.009 [-0.011, +0.032].
  - Final tree: **4 leaves, of 919, 230, 523 and 328 people; 3 accepted splits.**
- **4b. Random-groups jury (27385): done in 1 h 28 min.** Headline lines from `jury_random.log` (aggregates):
  - The jury predicts the verdict distribution better than the written-persona jury: JSD 0.111 against 0.172.
  - Predicting the shape (rho with real entropy H):
    - root (one voice): +0.077, AUROC 0.547;
    - jury, tree people share: +0.197, AUROC 0.601, between-MI 0.063;
    - written-persona jury: +0.002, AUROC 0.514.
  - rho(between, real H beyond root) is about 0 for every row (-0.007 to +0.009).
  - Voices: error correlation 0.880, N_eff 1.12.
- **3. Real jury (27384, `--activation_proxy`):** started 14:14, 47 min in, so far:
  - routing coverage on 1,000 held-out people, own leaf vs shuffled routing:
    - 2 leaves: +0.031 [+0.024, +0.040];
    - 3 leaves: +0.058 [+0.049, +0.067];
    - 4 leaves: +0.061 [+0.052, +0.071] (+0.102 vs root);
  - 2,000 eval posts, 1,472 of them with >= 10 regulars' verdicts.
  - The random jury took 88 min; this one also runs the activation proxy, so my estimate is about 1 h more.
- **5. compare (27386):** after the real jury, a few seconds on CPU.

## 2026-12-09 14:05

- **2. Real tree (27088): 2 h 29 min in.**
  - Accepted 3 splits: node 0 +0.054, node 1 +0.050, node 2 (851 people) +0.062 [+0.047, +0.077].
  - Rejected 3 (leaves closed):
    - node 3 (919 people): +0.001 [-0.008, +0.010];
    - node 5 (523 people): -0.003 [-0.018, +0.013];
    - node 6 (328 people): +0.024 [-0.002, +0.050].
  - Now splitting node 4 (230 people), the last open node.
  - So the tree will have 4 or 5 leaves, not 8. It should finish within the hour.
- **4b. Random-groups jury (27385, `--score_bs 4`):** running since 13:08, 53 min in. It got past the point where the
  first attempt ran out of memory; it prints nothing while it scores the held-out people.
- **3. Real jury (27384):** starts after the tree. **5. compare (27386):** after both juries.

## 2026-12-09 13:05

**Done**

| step | Slurm | wall-clock | result |
|---|---|---|---|
| Kaggle download (CPU) | 27053 | 19 min | 22 GB, 23 parquet files |
| `./run_smoke.sh` (CPU) | 27056 | 15 min | `smoke test OK` |
| 0. corpus (`aita_corpus.py dump`, CPU, 2023-2024) | 27069 | 28 min | see `stats.json` aggregates below |
| 1. pilot tree (1 B200) | 27070 | 5 min 50 s | 2 leaves, 87/113 people; split ACCEPT: own vs other child +0.090 [+0.049, +0.134] |
| 4. random-groups tree (1 B200) | 27089 | 66 min | 8 leaves of 250; 7 splits "accepted" (forced); own vs other child about 0, e.g. -0.004 [-0.022, +0.015] |

**Corpus (`stats.json`)**
- 10.28 M top-level comments from 975,601 people in the date range.
- Kept (>= 50 verdicts and >= 3,000 words): 24,401 people, of whom 19,510 are training people and 4,891 held out.
  Verdicts per person, quartiles: 79 / 124 / 227.
- 325,790 posts answered, of which 166,644 have >= 5 kept people and 47,362 have >= 20.

**Pilot speed**
- About 0.56 s per root step and 0.33 s per child step at `--bs 8`.
- In the full tree, steps take about 0.3 s each (150 steps in 45 s); most of the wall-clock goes to routing and checks
  over 2,000 people.

**Running: 2. real tree (Slurm 27088, 1 B200), 1 h 29 min in so far**
- Root: 2,000 people, 74,156 posts, 62,170 training comments.
- Split of node 0 (2,000 people): sizes 1149/851 after 3 rounds; ACCEPT, own vs other child +0.054 [+0.044, +0.065]
  (verdict +0.052 nats/comment, reasons +0.002 nats/token).
- Split of node 1 (1,149 people): 919/230; ACCEPT, +0.050 [+0.038, +0.064].
- Now splitting node 3 (919 people).
- Estimate: 2 splits in about 1.5 h, and up to 7 splits for 8 leaves (fewer if some are rejected or too small). That is
  roughly 2-4 h more.

**Problem, fixed**
- The first random-groups jury (27091) ran out of GPU memory: 176 GB in use.
- `jury` scores all 15 tree nodes at once, so `--score_bs 16` means 240 sequences of up to about 2,000 post characters per
  batch. The real tree's jury would hit the same limit.
- Resubmitted both juries with `--score_bs 4`, which gives the same scores up to bf16 batch-padding noise, plus
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`:
  - `jury_random`: 27385, waiting for a GPU;
  - `jury`, with `--activation_proxy`: 27384, after the tree;
  - `compare`: 27386, after both juries.
- Suggestion: a lower `--score_bs` default for `jury`, or score the nodes in chunks.
