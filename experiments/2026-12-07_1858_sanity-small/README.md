# sanity-small, 2026-12-07 18:58 (UTC-3)

**Status: OK.** All seven jobs completed, with no errors and nothing skipped.

## What

The request's commands at `13ef52e`, on the Nebius B200 cluster (`--wckey=retreat-2026`), with the same environment as
`experiments/2026-12-07_1637_first-gpu-run/` (torch 2.14.1+cu130, venv cuDNN first on `LD_LIBRARY_PATH`). Scripts are in `job_scripts/`.

| job | Slurm | node | wall-clock |
|---|---|---|---|
| `./run_smoke.sh` (CPU) | 23805 | b200-0 | 10 min 17 s → **smoke test OK** |
| train `s_nodiv` (`--lam_div 0`) | 23806 | b200-0 | 10 min 14 s |
| train `s_cov` (default) | 23807 | b200-3 | 10 min 16 s |
| train `s_corr` (`--div_corr`) | 23808 | b200-3 | 10 min 16 s |
| train `s_cov_coh` (`--lam_coh 1`) | 23809 | b200-3 | 10 min 49 s |
| train `s_corr_coh` (`--div_corr --lam_coh 1`) | 23810 | b200-7 | 10 min 26 s |
| `items` + `vote` | 23811 | b200-7 | 6 min 48 s |

The trains and the vote job ran in parallel (6 GPUs) after the smoke job. All trains: 100 steps, `--bs 16`, `--ckpt`,
`--eval_every 25`; the pool split is 13,424 train / 256 held-out pairs.

## Result

### Check 1: held-out pool metrics at step 100 (`logs/s_*.log`)

Step 0, shared by all five: mixture NLL 1.7209, persona NLL mean 1.7445 / max 1.7652, eff-rank 7.22, mean abs corr 0.29 (printed
by the two `_coh` runs). No-persona baseline: 1.7632.

| run | mixture NLL | persona NLL mean | persona NLL max | eff-rank (of 16) | mean abs corr | usage-entropy |
|---|---|---|---|---|---|---|
| `s_nodiv` | 1.6368 | 1.7086 | 1.7939 | 8.21 | 0.23 | 2.54 |
| `s_cov` (default) | 1.6446 | **2.6070** | **6.6473** | **1.82** | **0.77** | 2.26 |
| `s_corr` | 1.6474 | 1.7316 | 1.8459 | 8.15 | 0.23 | 2.39 |
| `s_cov_coh` | 1.6406 | 1.7158 | 1.9034 | 7.40 | 0.19 | 2.54 |
| `s_corr_coh` | 1.6438 | 1.7086 | **1.7631** | **9.74** | **0.17** | 2.50 |

- **`s_cov` breaks already by step 25**: eff-rank 1.50, mean abs corr 0.47, max persona NLL 2.98. By step 75 the max is 14.30
  (step 100: 6.65). This is the same failure as `first-gpu-run` (whose record only shows step 300), visible within 25 steps.
- **`s_corr`** stays coherent, with eff-rank about level with `s_nodiv` (8.15 vs 8.21).
- **`s_cov_coh`**: the coherence floor contains the blow-up (max 1.90) but eff-rank ends below `s_nodiv` (7.40).
- **`s_corr_coh`** has the highest eff-rank (9.74) and lowest mean abs corr (0.17), with max persona NLL (1.76) at the no-persona level.
- Mixture NLL is within 0.011 across all five runs.

Full trajectories (steps 25/50/75/100) are in the logs. The `s_*.pt` files (24 MB each) are on the cluster, in
`/data/rockysison/retreat-2026/persona-basis/repo/`.

### Check 2: voting pilot (`logs/vote_pilot.log`, `vote_pilot/`)

`items`: 400 items (200 fit-half, 200 hold-out) from 80 questions. `vote`: 64 soft voters in 4 swarms plus generic header ×16
wordings = 64,000 forward passes (about 4.5 min), then the Instruct judge. Hold-out output, verbatim:

```
Hold-out: 200 items. AUROC for rejecting flawed items (0.5 = chance), 95% CI over questions.
swarm                                        mean P(yes)              calibrated votes         voter AUROC mean/max err corr N_eff  veto k: rejected / accepted
learned                                      0.636 [0.604, 0.666]     0.579 [0.536, 0.621]     0.576/0.690              0.36    2.5  4: 0.11 / 0.93
nodiv                                        0.657 [0.623, 0.688]     0.625 [0.600, 0.651]     0.649/0.710              0.91    1.1  4: 0.15 / 0.91
init                                         0.685 [0.650, 0.721]     0.548 [0.527, 0.572]     0.682/0.722              0.96    1.0  1: 0.20 / 0.90
random                                       0.610 [0.581, 0.638]     0.496 [0.486, 0.504]     0.610/0.629              0.96    1.0  4: 0.06 / 0.95
identical (generic header x16)               0.708 [0.679, 0.739]     0.510 [0.498, 0.524]     0.708/0.708              1.00    1.0  1: 0.06 / 0.96
paraphrased (generic header, 16 wordings)    0.688 [0.661, 0.720]     0.642 [0.621, 0.661]     0.690/0.767              0.83    1.2  6: 0.01 / 1.00
instruct judge                               0.714 [0.694, 0.739]     0.613 [0.583, 0.640]     0.714/0.714               nan    nan  1: 0.28 / 0.95
best single voter (fit half)                 0.767 [0.745, 0.793]     0.662 [0.654, 0.667]     0.767/0.767               nan    nan  1: 0.33 / 1.00

learned minus each swarm, AUROC (mean P(yes)); diversity helps only if these exclude 0 for the no-diversity, paraphrased and best-single rows (PLAN.md decision rule):
  nodiv                                        -0.021 [-0.034, -0.010]
  init                                         -0.049 [-0.068, -0.034]
  random                                       0.026 [0.009, 0.048]
  identical (generic header x16)               -0.072 [-0.091, -0.055]
  paraphrased (generic header, 16 wordings)    -0.052 [-0.074, -0.032]
  instruct judge                               -0.078 [-0.106, -0.056]
  best single voter (fit half)                 -0.131 [-0.165, -0.100]
letter mass: {'learned': 0.7312644566566573, 'nodiv': 0.9536210468108766, 'init': 0.9677141301435768, 'random': 0.9308216014225036, 'identical (generic header x16)': 0.96936460101977, 'paraphrased (generic header, 16 wordings)': 0.9723254768486367, 'instruct judge': 0.9284385966488924}
WARNING: a swarm puts 0.731 < 0.9 on the answer letters (format problem)
```

As printed, on mean P(yes) every swarm is above chance (AUROC > 0.5, intervals excluding it). On calibrated votes, `random`
(0.496) and `identical` (0.510) are at chance. **No swarm beats the best
single voter (fit half): 0.767**. `learned` (the broken `first-gpu-run` basis) is below `nodiv`, `init`, both generic-header
swarms and the Instruct judge, with intervals excluding 0, and puts only 0.73 of its mass on the answer letters (the WARNING line).

## Notes / problems

1. The three runs without `--lam_coh` print no step-0 pool line (`--eval_every 25`), so the step-0 numbers above come from the `_coh` runs.
   Every run uses the same seed and init.
2. The smoke test took 10 min on CPU (8 cores), up from about 40 s on a laptop, because it now runs `items` and `vote` too.
3. `gpumem_pb-s-*.csv`: 15-second GPU memory traces per job. `slurm_out/`: raw Slurm logs.

## Request (as submitted)

Two small checks before any more large runs (requested by Steven after `first-gpu-run` showed the diversity term breaking the
personas). Both reuse files from `first-gpu-run`: `pool.jsonl`, `basis.pt`, `basis_nodiv.pt`.

### What

From the repo root, at the latest `main` (it needs `--lam_coh` and the `items` / `vote` subcommands; `./run_smoke.sh` first).

```bash
set -o pipefail
mkdir -p logs
./run_smoke.sh                                    # must end with "smoke test OK"

## Check 1: training only, 100 steps, held-out pool metrics every 25 steps. Independent: one GPU each, in parallel if possible.
T="python persona_basis.py train --pool pool.jsonl --ckpt --steps 100 --eval_every 25"
$T --out s_nodiv.pt     --lam_div 0                      2>&1 | tee logs/s_nodiv.log      # reference: no diversity
$T --out s_cov.pt                                        2>&1 | tee logs/s_cov.log        # current default: does the blow-up start by step 100?
$T --out s_corr.pt      --div_corr                       2>&1 | tee logs/s_corr.log       # diversity on angles only
$T --out s_cov_coh.pt   --lam_coh 1                      2>&1 | tee logs/s_cov_coh.log    # default + coherence floor
$T --out s_corr_coh.pt  --div_corr --lam_coh 1           2>&1 | tee logs/s_corr_coh.log   # both

## Check 2: voting pilot on 80 questions (40 per half, 1 answer each, 400 items). Can base-model personas tell flawed examples
## from clean ones at all? Uses the existing first-gpu-run bases.
python persona_basis.py items --questions_per_split 40 --answers_per_q 1 --out items_pilot.jsonl 2>&1 | tee logs/items_pilot.log
python persona_basis.py vote --items items_pilot.jsonl \
    --swarm learned=basis.pt:final --swarm nodiv=basis_nodiv.pt:final \
    --swarm init=basis.pt:init --swarm random=basis.pt:random \
    --boot 500 --out vote_pilot 2>&1 | tee logs/vote_pilot.log
```

No stop points: these are small. If a command fails, note the error and go on with the others.

### Why

- Check 1: in `first-gpu-run` the default diversity term (covariance) drove per-persona held-out NLL to mean 8.62, max 33.19
  nats/token (no-diversity: 1.71 / 1.79), and effective rank fell (4.51 vs 7.22): personas became extreme instead of distinct.
  `--div_corr` removes the reward for being extreme; `--lam_coh` penalises any persona whose own NLL rises more than 0.5 nats/token
  above the no-persona baseline. Choosing among these on pool metrics uses no Instruct data.
- Check 2: if no swarm separates flawed from clean examples better than chance, the voting setup needs rethinking before any
  more training. `learned` there is the broken basis from `first-gpu-run`; it is included only for completeness.

### Needs

- GPUs: one B200 per training job (64 GB peak at `--bs 16` in `first-gpu-run`). Time: about 8-10 min per training job (100 steps;
  300 took ~24 min), so ~45 GPU-minutes for check 1. Check 2: 400 items x 2 orders x 80 voters = 64,000 forward passes plus
  Instruct; guess 10-20 min.
- Disk: small (no `score` / `hid/` this time).

### Outputs wanted back

All of `logs/s_*.log`, `logs/items_pilot.log`, `logs/vote_pilot.log`, `vote_pilot/vote_summary.json`, `vote_pilot/vote_p_yes.json`.
The `s_*.pt` files are a few MB each; copying them out would be welcome. Wall-clock time per job.

### Order / priority

First in the queue. Both checks are independent; check 2 can run while check 1 trains.
