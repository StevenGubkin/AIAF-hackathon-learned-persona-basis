# sanity-small

Two small checks before any more large runs (requested by Steven after `first-gpu-run` showed the diversity term breaking the
personas). Both reuse files from `first-gpu-run`: `pool.jsonl`, `basis.pt`, `basis_nodiv.pt`.

## What

From the repo root, at the latest `main` (it needs `--lam_coh` and the `items` / `vote` subcommands; `./run_smoke.sh` first).

```bash
set -o pipefail
mkdir -p logs
./run_smoke.sh                                    # must end with "smoke test OK"

# Check 1: training only, 100 steps, held-out pool metrics every 25 steps. Independent: one GPU each, in parallel if possible.
T="python persona_basis.py train --pool pool.jsonl --ckpt --steps 100 --eval_every 25"
$T --out s_nodiv.pt     --lam_div 0                      2>&1 | tee logs/s_nodiv.log      # reference: no diversity
$T --out s_cov.pt                                        2>&1 | tee logs/s_cov.log        # current default: does the blow-up start by step 100?
$T --out s_corr.pt      --div_corr                       2>&1 | tee logs/s_corr.log       # diversity on angles only
$T --out s_cov_coh.pt   --lam_coh 1                      2>&1 | tee logs/s_cov_coh.log    # default + coherence floor
$T --out s_corr_coh.pt  --div_corr --lam_coh 1           2>&1 | tee logs/s_corr_coh.log   # both

# Check 2: voting pilot on 80 questions (40 per half, 1 answer each, 400 items). Can base-model personas tell flawed examples
# from clean ones at all? Uses the existing first-gpu-run bases.
python persona_basis.py items --questions_per_split 40 --answers_per_q 1 --out items_pilot.jsonl 2>&1 | tee logs/items_pilot.log
python persona_basis.py vote --items items_pilot.jsonl \
    --swarm learned=basis.pt:final --swarm nodiv=basis_nodiv.pt:final \
    --swarm init=basis.pt:init --swarm random=basis.pt:random \
    --boot 500 --out vote_pilot 2>&1 | tee logs/vote_pilot.log
```

No stop points: these are small. If a command fails, note the error and go on with the others.

## Why

- Check 1: in `first-gpu-run` the default diversity term (covariance) drove per-persona held-out NLL to mean 8.62, max 33.19
  nats/token (no-diversity: 1.71 / 1.79), and effective rank fell (4.51 vs 7.22): personas became extreme instead of distinct.
  `--div_corr` removes the reward for being extreme; `--lam_coh` penalises any persona whose own NLL rises more than 0.5 nats/token
  above the no-persona baseline. Choosing among these on pool metrics uses no Instruct data.
- Check 2: if no swarm separates flawed from clean examples better than chance, the voting setup needs rethinking before any
  more training. `learned` there is the broken basis from `first-gpu-run`; it is included only for completeness.

## Needs

- GPUs: one B200 per training job (64 GB peak at `--bs 16` in `first-gpu-run`). Time: about 8-10 min per training job (100 steps;
  300 took ~24 min), so ~45 GPU-minutes for check 1. Check 2: 400 items x 2 orders x 80 voters = 64,000 forward passes plus
  Instruct; guess 10-20 min.
- Disk: small (no `score` / `hid/` this time).

## Outputs wanted back

All of `logs/s_*.log`, `logs/items_pilot.log`, `logs/vote_pilot.log`, `vote_pilot/vote_summary.json`, `vote_pilot/vote_p_yes.json`.
The `s_*.pt` files are a few MB each; copying them out would be welcome. Wall-clock time per job.

## Order / priority

First in the queue. Both checks are independent; check 2 can run while check 1 trains.
