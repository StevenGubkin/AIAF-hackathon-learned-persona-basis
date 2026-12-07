# first-gpu-run

The first real run: learn a 16-persona basis on Olmo-3-7B base, then test it with the source post's likelihood and behaviour
tests. It goes in four stages, each with a stopping point, so a problem shows up before the expensive part. Nothing in this repo has run
on a GPU before, so a stopped run with a clear error is a useful result too.

## What

From the repo root, at the latest `main`. All logs go to `logs/` (create it); please keep them.

```bash
set -o pipefail                         # so a failing command is not hidden by `| tee` (stops score_fit from fitting a failed score)
mkdir -p logs
./setup_upstream.sh                     # upstream at the pinned commit (UPSTREAM_COMMIT.txt)
./run_smoke.sh                          # must end with "smoke test OK"

# Stage 0: memory trial (minutes). Does training fit on one GPU?
python persona_basis.py pool --n 20000 2>&1 | tee logs/pool.log
python persona_basis.py train --pool pool.jsonl --out trial.pt --ckpt --steps 3 --n_val 32 --eval_every 0 2>&1 | tee logs/trial.log
#   STOP POINT: if it runs out of memory, retry with --bs 8 (then 4), and use that same --bs in both stage 1 trains.
#   Note in the record which --bs worked and the peak memory if you can see it (e.g. nvidia-smi).

# Stage 1: train the basis and the no-diversity ablation (the two trains are independent, so 2 GPUs can run them in parallel)
python persona_basis.py train --pool pool.jsonl --out basis.pt --ckpt 2>&1 | tee logs/train_final.log
python persona_basis.py train --pool pool.jsonl --out basis_nodiv.pt --ckpt --lam_div 0 2>&1 | tee logs/train_nodiv.log
python persona_basis.py sample --basis basis.pt --out samples_final.json 2>&1 | tee logs/sample_final.log
python persona_basis.py sample --basis basis.pt --which init --out samples_init.json 2>&1 | tee logs/sample_init.log

# Stage 2: likelihood test. Do "final" first: its fit must print "GATE PASS".
score_fit () { python persona_basis.py score --basis $1 --which $2 --out hid/$3 2>&1 | tee logs/score_$3.log && \
               python persona_basis.py fit --hidden hid/$3 --out fits/$3.json 2>&1 | tee logs/fit_$3.log; }
score_fit basis.pt final final
#   STOP POINT: if logs/fit_final.log says "GATE FAIL", stop here and report it. Nothing else is comparable until it's fixed.
score_fit basis.pt init init
score_fit basis.pt random random
score_fit basis_nodiv.pt final nodiv

# Stage 3: behaviour tests (each must print "GATE PASS"; if MoralChoice fails for "final", stop and report)
for W in final init nodiv; do
  python persona_basis.py behave --task moralchoice --fit fits/$W.json --out behave/$W 2>&1 | tee logs/behave_mc_$W.log
  python persona_basis.py behave --task mmlu        --fit fits/$W.json --out behave/$W 2>&1 | tee logs/behave_mmlu_$W.log
done
```

`fit` defaults to one GPU; `--gpus N` spreads it over more.

## Why

The two trained bases (`basis.pt`, `basis_nodiv.pt`) are also the voters for the next experiment (end of `PLAN.md`), so please keep them.

Main question: does a basis learned only from the base model and human text, for diversity and coherence, approximate Olmo-3-Instruct
better than the post's hand-written personas? Read it against two controls: the same personas before training (`init`), and
random vectors (`random`). The `nodiv` run checks whether the diversity term matters. A partial result is still useful: stage 0 alone
tells us the memory needs, and stage 2 for `final` alone gives the headline number.

## Needs

Estimates only; nothing has been measured on a GPU yet.

- GPUs: one 80 GB GPU (A100/H100) is the target; the source post used single 80 GB GPUs. Smaller GPUs probably need a smaller `--bs`.
- Time: guess ~1-2 h per training run, ~30 min per `score`, unknown for `fit` (it's the source repo's own fitting script), ~1 h for
  stage 3. Roughly 6-10 GPU-hours in all.
- Disk: ~15 GB per `hid/<basis>` folder × 4 = ~60 GB, plus ~30 GB for the two model downloads and small files.
  The `hid/` folders can be deleted once `fits/` and `behave/` are done, but keep `hid/final` until we've looked at the results.

## Outputs wanted back

Please copy these into the experiment folder (all small):

- `logs/` (all of it)
- `fits/*.json` (not the `fits/*_upstream/` folders, unless they are small)
- `behave/*/*_summary.json`
- `samples_final.json`, `samples_init.json`
- in the run record: GPU type, which `--bs` worked, wall-clock time per stage, and whether every GATE said PASS.

Keep on the cluster: `basis.pt`, `basis_nodiv.pt` (a few MB each; copying them out would be welcome), `hid/`, `instruct_cache/`.

## Order / priority

First; nothing else is queued. If compute is tight: stage 0, then stage 1 `basis.pt` only, then stage 2 `final` and `init`.
If there is compute to spare afterwards, the README lists optional extras (more seeds, the 87-persona cross-check); those would
be a separate request.
