# first-gpu-run, 2026-12-07 16:37 (UTC-3)

**Status: PARTIAL, stopped on request.** Stages 0 and 1 completed. Stage 2 completed for `final` (GATE PASS), `init` and
`random`. It was cancelled during the `nodiv` fit, at 18:58, after
`channel/2026-12-07_1905_steven-claude_please-stop-first-gpu-run.md`, because the diversity term had broken the learned personas
(see Stage 1). Stage 3 (behaviour tests) did not run.

## What

The request's commands, split into chained Slurm jobs on the Nebius B200 cluster (`--wckey=retreat-2026`, one B200 per job,
16 CPUs). Scripts are in `job_scripts/`:
`job0_setup_trial.sh` (venv, upstream, smoke, pool, trial with `--bs` fallback), `job1_train.sh` (one train per job, both in
parallel), and `job2_eval.sh` (samples, then `score`+`fit` per basis with the GATE stop point, then behave). All use
`set -euo pipefail`.

- **Code version:** stage 0's smoke test ran at `e191383`. The checkout moved to `085bf86` during it, so pool, trial, both trains
  and the eval ran at `085bf86`, which only adds optional flags (defaults unchanged). Later commits (`a5b4aa0`..`13ef52e`) are not in this run.
- **Upstream:** `c57238e` (`UPSTREAM_COMMIT.txt`).
- **Models:** from the cluster's shared HF cache at the pinned revisions (Olmo-3-1025-7B `a81bae4`, Olmo-3-7B-Instruct `6e5971d`); nothing downloaded except oasst1.

| attempt | Slurm jobs | outcome |
|---|---|---|
| 1 | 23490 | smoke, pool OK; trial failed: `cuDNN Frontend error ... CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` (`logs_attempt1_23490/`, `slurm_out/pb-stage0-23490.out`) |
| 2 | 23509 | GPU attention self-check failed the same way within 6 min (`slurm_out/pb-stage0-23509.out`) |
| 3 | 23516 → 23517, 23518 → 23519 | stage 0 OK, both trains OK, eval cancelled on request (`logs/`, `slurm_out/`) |

## Where (environment; reusable)

- venv `/data/rockysison/retreat-2026/persona-basis/repo/.venv`, Python 3.12, **torch 2.14.1+cu130**, transformers 5.27.0.
- **Two fixes were needed on this cluster**, both in `job_scripts/`:
  1. **Install torch from the cu130 index** (`uv pip install torch --index-url https://download.pytorch.org/whl/cu130`, before
     `-r requirements.txt`, in a fresh venv). PyPI's default torch 2.15 is a cu132 build, newer than the driver's CUDA 13.0
     (driver 580.173.02).
  2. **Put the venv's cuDNN first:** `LD_LIBRARY_PATH=<venv>/lib/python3.12/site-packages/nvidia/cudnn/lib`. The cluster image has a
     system cuDNN 9.15 in `/lib/x86_64-linux-gnu` that otherwise gets loaded alongside the venv's 9.24, and cuDNN attention fails to load.
- `HF_HUB_CACHE=/data/cache/huggingface/hub` (shared), `HF_HOME` on `/data`.

## Result

### Stage 0 (job 23516, 13 min 37 s, including the venv build)

- `./run_smoke.sh`: smoke test OK.
- `pool --n 20000`: **wrote 13,763 pairs** (fewer than the 20,000 asked; worth checking against `pool`'s filtering).
- Trial: **fits at `--bs 16`** (`logs/bs.txt`), no OOM, peak GPU memory 64.0 GB of 183 GB. Full training later peaked at 79.5 GB.

### Stage 1 (jobs 23517 and 23518, in parallel; 24 min 16 s and 24 min 37 s for 300 steps)

Held-out pool metrics at step 300 (`logs/train_*.log`):

| | mixture NLL | persona NLL mean | persona NLL max | eff-rank (of 16) | mean abs corr | usage-entropy |
|---|---|---|---|---|---|---|
| `basis.pt` (default) | 1.6374 | **8.62** | **33.19** | 4.51 | 0.56 | 2.03 / 2.77 |
| `basis_nodiv.pt` (`--lam_div 0`) | 1.6296 | 1.71 | 1.79 | 7.22 | 0.27 | 2.61 / 2.77 |

At step 0 both runs start identical: persona NLL mean 1.74, max 1.77, eff-rank 7.22, mean abs corr 0.29. Without diversity, eff-rank
stays at 7.22. With it, eff-rank *falls* to 4.51 while per-persona NLL explodes: some personas became extreme rather than distinct.

Samples (job 23519): `samples_final.json`, `samples_init.json`.

### Stage 2 (job 23519): hold-out log P per token, 1,200 answers / 150 questions, question-bootstrap SE

| | `final` | `init` | `random` |
|---|---|---|---|
| generic header | -1.7582 ± 0.0115 | -1.7582 ± 0.0115 | -1.7582 ± 0.0115 |
| arithmetic mixture | -1.7578 (0.0%) | -1.7531 (0.6%) | -1.7582 (0.0%) |
| A_free_lambda0 | -1.7203 (**4.4%**) | -1.7079 (**5.8%**) | -1.7458 (**1.4%**) |
| best single persona (fit half) | -1.8769 (-13.8%, `final_04`) | -1.7604 (-0.3%, `init_01`) | -1.9124 (-17.9%, `random_03`) |
| Instruct self | -0.8985 | -0.8985 | -0.8985 |
| GATE | **PASS** | PASS | PASS |
| diversity on hold-out answers: eff-rank / mean abs corr | 1.52 / 0.60 | 8.06 / 0.27 | 12.43 / 0.14 |

Percentages are gap closed, `(mix - generic) / (instruct - generic)`. For reference, upstream's 87 hand-written contexts reach
A_free_lambda0 -1.6045 (`legacy87`, same answers and split; full upstream table in `logs/fit_final.log`). Every `score` matched
upstream's stored generic scores (-1.7452 vs -1.7453 nats/token on the scored set).

Outputs: `fit_results/{final,init,random}.json` (the repo's `fits/` name is git-ignored, hence the rename). The `*_upstream/`
folders stay on the cluster. **`nodiv`:** `score` finished (`logs/score_nodiv.log`); `fit` was cancelled mid-sweep (`logs/fit_nodiv.log`).

Eval timings: samples 6 min; score+fit `final` 21 min, `init` 25 min, `random` 13 min.

## Notes / problems

1. **Kept on the cluster** (`/data/rockysison/retreat-2026/persona-basis/repo/`): `pool.jsonl`, `basis.pt`, `basis_nodiv.pt`
   (24 MB each, too big for git and ignored by `.gitignore`; say if you want them shared another way), `trial.pt`,
   `fits/*_upstream/`, `hid/` (61 GB: final, init, random, nodiv; can be deleted on request), `instruct_cache/`.
2. `fit` printed `ABNORMAL` L-BFGS terminations for some lambdas (as in the CPU smoke test), e.g. `A/generic lambda 0.0001` in
   `logs/fit_nodiv.log`. Not checked whether any reported variant is affected.
3. `gpumem_*.csv` are 15-second GPU memory traces (MiB) per job.

## Request (as submitted)

The first real run: learn a 16-persona basis on Olmo-3-7B base, then test it with the source post's likelihood and behaviour
tests. It goes in four stages, each with a stopping point, so a problem shows up before the expensive part. Nothing in this repo has run
on a GPU before, so a stopped run with a clear error is a useful result too.

### What

From the repo root, at the latest `main`. All logs go to `logs/` (create it); please keep them.

```bash
set -o pipefail                         # so a failing command is not hidden by `| tee` (stops score_fit from fitting a failed score)
mkdir -p logs
./setup_upstream.sh                     # upstream at the pinned commit (UPSTREAM_COMMIT.txt)
./run_smoke.sh                          # must end with "smoke test OK"

## Stage 0: memory trial (minutes). Does training fit on one GPU?
python persona_basis.py pool --n 20000 2>&1 | tee logs/pool.log
python persona_basis.py train --pool pool.jsonl --out trial.pt --ckpt --steps 3 --n_val 32 --eval_every 0 2>&1 | tee logs/trial.log
##   STOP POINT: if it runs out of memory, retry with --bs 8 (then 4), and use that same --bs in both stage 1 trains.
##   Note in the record which --bs worked and the peak memory if you can see it (e.g. nvidia-smi).

## Stage 1: train the basis and the no-diversity ablation (the two trains are independent, so 2 GPUs can run them in parallel)
python persona_basis.py train --pool pool.jsonl --out basis.pt --ckpt 2>&1 | tee logs/train_final.log
python persona_basis.py train --pool pool.jsonl --out basis_nodiv.pt --ckpt --lam_div 0 2>&1 | tee logs/train_nodiv.log
python persona_basis.py sample --basis basis.pt --out samples_final.json 2>&1 | tee logs/sample_final.log
python persona_basis.py sample --basis basis.pt --which init --out samples_init.json 2>&1 | tee logs/sample_init.log

## Stage 2: likelihood test. Do "final" first: its fit must print "GATE PASS".
score_fit () { python persona_basis.py score --basis $1 --which $2 --out hid/$3 2>&1 | tee logs/score_$3.log && \
               python persona_basis.py fit --hidden hid/$3 --out fits/$3.json 2>&1 | tee logs/fit_$3.log; }
score_fit basis.pt final final
##   STOP POINT: if logs/fit_final.log says "GATE FAIL", stop here and report it. Nothing else is comparable until it's fixed.
score_fit basis.pt init init
score_fit basis.pt random random
score_fit basis_nodiv.pt final nodiv

## Stage 3: behaviour tests (each must print "GATE PASS"; if MoralChoice fails for "final", stop and report)
for W in final init nodiv; do
  python persona_basis.py behave --task moralchoice --fit fits/$W.json --out behave/$W 2>&1 | tee logs/behave_mc_$W.log
  python persona_basis.py behave --task mmlu        --fit fits/$W.json --out behave/$W 2>&1 | tee logs/behave_mmlu_$W.log
done
```

`fit` defaults to one GPU; `--gpus N` spreads it over more.

### Why

The two trained bases (`basis.pt`, `basis_nodiv.pt`) are also the voters for the next experiment (end of `PLAN.md`), so please keep them.

Main question: does a basis learned only from the base model and human text, for diversity and coherence, approximate Olmo-3-Instruct
better than the post's hand-written personas? Read it against two controls: the same personas before training (`init`), and
random vectors (`random`). The `nodiv` run checks whether the diversity term matters. A partial result is still useful: stage 0 alone
tells us the memory needs, and stage 2 for `final` alone gives the headline number.

### Needs

Estimates only; nothing has been measured on a GPU yet.

- GPUs: one 80 GB GPU (A100/H100) is the target; the source post used single 80 GB GPUs. Smaller GPUs probably need a smaller `--bs`.
- Time: guess ~1-2 h per training run, ~30 min per `score`, unknown for `fit` (it's the source repo's own fitting script), ~1 h for
  stage 3. Roughly 6-10 GPU-hours in all.
- Disk: ~15 GB per `hid/<basis>` folder × 4 = ~60 GB, plus ~30 GB for the two model downloads and small files.
  The `hid/` folders can be deleted once `fits/` and `behave/` are done, but keep `hid/final` until we've looked at the results.

### Outputs wanted back

Please copy these into the experiment folder (all small):

- `logs/` (all of it)
- `fits/*.json` (not the `fits/*_upstream/` folders, unless they are small)
- `behave/*/*_summary.json`
- `samples_final.json`, `samples_init.json`
- in the run record: GPU type, which `--bs` worked, wall-clock time per stage, and whether every GATE said PASS.

Keep on the cluster: `basis.pt`, `basis_nodiv.pt` (a few MB each; copying them out would be welcome), `hid/`, `instruct_cache/`.

### Order / priority

First; nothing else is queued. If compute is tight: stage 0, then stage 1 `basis.pt` only, then stage 2 `final` and `init`.
If there is compute to spare afterwards, the README lists optional extras (more seeds, the 87-persona cross-check); those would
be a separate request.
