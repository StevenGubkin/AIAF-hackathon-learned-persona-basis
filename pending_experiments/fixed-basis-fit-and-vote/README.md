# fixed-basis-fit-and-vote

Follow-up to `experiments/2026-12-07_1858_sanity-small`. Uses the bases it trained (`s_corr_coh.pt`, `s_corr.pt`, `s_nodiv.pt`);
no new training if they are still there.

## What

From the repo root, at the latest `main`, `./run_smoke.sh` first. This commit changes the training defaults to `--div_corr` +
`--lam_coh 1` and adds `vote --criteria`; nothing below depends on the new defaults (no training), but the smoke test covers them.

```
mkdir -p logs
# 0. Only if sanity-small's files are gone. NOTE --lam_coh 0 / --no-div_corr: the defaults changed, these flags reproduce sanity-small.
#   T="python persona_basis.py train --pool pool.jsonl --ckpt --steps 100 --eval_every 25"
#   $T --out s_nodiv.pt    --lam_div 0 --lam_coh 0     2>&1 | tee logs/s_nodiv.log
#   $T --out s_corr.pt     --lam_coh 0                 2>&1 | tee logs/s_corr.log
#   $T --out s_corr_coh.pt                             2>&1 | tee logs/s_corr_coh.log
#   python persona_basis.py items --questions_per_split 40 --answers_per_q 1 --out items_pilot.jsonl

# 1. How well do mixtures of the fixed basis approximate Instruct? (independent of 2 and 3; one GPU per basis)
for b in corr_coh nodiv; do
  python persona_basis.py score --basis s_$b.pt --which final --out hid/s_$b 2>&1 | tee logs/score_s_$b.log
  python persona_basis.py fit   --hidden hid/s_$b --out fits/s_$b.json      2>&1 | tee logs/fit_s_$b.log
done

# 2. Voting pilot again, same 400 items, with the fixed basis. Open question (as in sanity-small; Instruct is cached).
python persona_basis.py vote --items items_pilot.jsonl --main corr_coh \
    --swarm corr_coh=s_corr_coh.pt:final --swarm corr=s_corr.pt:final --swarm nodiv=s_nodiv.pt:final --swarm init=s_nodiv.pt:init \
    --boot 500 --out vote_pilot_fixed 2>&1 | tee logs/vote_pilot_fixed.log

# 3. Same, stated-criteria condition (every voter is told what a good example is; Instruct is re-scored once).
python persona_basis.py vote --items items_pilot.jsonl --main corr_coh --criteria \
    --swarm corr_coh=s_corr_coh.pt:final --swarm corr=s_corr.pt:final --swarm nodiv=s_nodiv.pt:final --swarm init=s_nodiv.pt:init \
    --boot 500 --out vote_pilot_criteria 2>&1 | tee logs/vote_pilot_criteria.log

# 4. Read what the fixed personas write (coherence by eye).
python persona_basis.py sample --basis s_corr_coh.pt --out samples_corr_coh.json 2>&1 | tee logs/sample_corr_coh.log
```

## Why

- Step 1: the user's question "does a linear combination of the fixed basis approximate Instruct?". first-gpu-run only fitted the
  collapsed covariance basis (gap closed 4.4%; hand-written init 5.8%). `nodiv` is the no-diversity reference.
- Step 2: the direct test of the project question. In sanity-small the persona swarms' mistakes were 0.91-0.96 correlated, but the
  learned basis there was the collapsed one. Does the coherent diverse basis vote with less correlated mistakes than `nodiv`?
- Step 3: in sanity-small every voter, Instruct included, preferred the sycophantic answers. Is that because nobody was told
  flattery is bad, and does stating criteria change which swarm wins?

## Needs

- GPUs: 1 each; steps 1 (per basis), 2, 3, 4 are independent and can run in parallel.
- Time: score ~5-10 min + fit a few min per basis; each vote ~7-8 min (64 soft + 16 generic voters x 400 items x 2 orders,
  plus Instruct once in step 3); sample ~2 min. About 45 GPU-minutes in total.
- Disk: ~15 GB of hidden states per basis (`hid/s_corr_coh`, `hid/s_nodiv`), ~30 GB in all; can be deleted after the fits.

## Outputs wanted back

`logs/*` from these steps; `fits/s_corr_coh.json`, `fits/s_nodiv.json` (not `hid/` or the `_upstream` folders);
`vote_pilot_fixed/` and `vote_pilot_criteria/` (`vote_summary.json`, `vote_p_yes.json`); `samples_corr_coh.json`.
Please note whether the `fit` logs print `GATE PASS`.

## Order / priority

Next when the GPUs are back. If time is short: step 2 first, then step 1 for `s_corr_coh`, then the rest.
