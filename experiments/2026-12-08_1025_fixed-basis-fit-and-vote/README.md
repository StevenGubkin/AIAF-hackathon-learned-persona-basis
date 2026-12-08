# fixed-basis-fit-and-vote, 2026-12-08 10:25 (UTC-3)

**Status: OK.** All eight jobs completed with no errors; both `fit` logs print **`GATE PASS`**. No new training: the
sanity-small bases (`s_corr_coh.pt`, `s_corr.pt`, `s_nodiv.pt`) and `items_pilot.jsonl` were still on the cluster.

## What

The request's steps at `987ba95`, on the Nebius B200 cluster (`--wckey=retreat-2026`), same environment as sanity-small.
Each step ran through `job_scripts/job_pb.sh` (`python persona_basis.py <args> | tee logs/<name>.log`); smoke via `job_smoke.sh`.

| job | Slurm | node | wall-clock |
|---|---|---|---|
| `./run_smoke.sh` (CPU) | 24973 | b200-0 | 11 min 15 s -> **smoke test OK** |
| `score` `s_corr_coh` final | 24974 | b200-1 | 4 min 54 s |
| `fit` `s_corr_coh` | 24975 | b200-5 | 14 min 38 s |
| `score` `s_nodiv` final | 24976 | b200-1 | 4 min 54 s |
| `fit` `s_nodiv` | 24977 | b200-5 | 15 min 37 s |
| `vote` open question (`vote_pilot_fixed`) | 24978 | b200-5 | 5 min 53 s |
| `vote --criteria` (`vote_pilot_criteria`) | 24979 | b200-3 | 7 min 3 s |
| `sample` `s_corr_coh` | 24980 | b200-1 | 3 min 14 s |

All GPU jobs waited on the smoke job (`afterok`), each fit on its score. Total about 1 GPU-hour (the fits took ~15 min each,
longer than the request's estimate). Outputs here: `logs/`, `fit_results/` (= `fits/s_*.json`; `fits/` is gitignored),
`vote_pilot_fixed/`, `vote_pilot_criteria/`, `samples_corr_coh.json`. `hid/s_corr_coh` and `hid/s_nodiv` (16 GB each) are
still on the cluster; I have not deleted them.

## Result

### Step 1: mixtures of the fixed basis vs Instruct (hold-out log P per token, 1200 answers; `logs/fit_s_*.log`)

| basis | generic header | arithmetic mixture | A_free_lambda0 | gap closed | best single persona | hold-out eff-rank / mean abs corr |
|---|---|---|---|---|---|---|
| `s_corr_coh` | -1.7582 | -1.7579 | -1.7176 ± 0.0119 | **4.7%** | -1.8552 (-11.3%) | 11.73 / 0.156 |
| `s_nodiv` | -1.7582 | -1.7580 | -1.7061 ± 0.0122 | **6.1%** | -1.8476 (-10.4%) | 10.47 / 0.220 |

Instruct self -0.8985. For comparison, `first-gpu-run`: collapsed covariance basis 4.4%, hand-written init 5.8%.
The regularised variants (`l2zero`, `l2generic`) give the same numbers to within 0.0006. Both fits put the largest
weight on the generic header (1.09-1.14 for `s_corr_coh`, 0.88-0.90 for `s_nodiv`).

- The diverse coherent basis is more diverse on hold-out answers (eff-rank 11.7 vs 10.5), but **its mixtures fit Instruct no
  better than the no-diversity basis** (4.7% vs 6.1%; the difference is about one SE of either value, so not resolved).

### Steps 2 and 3: voting pilot, hold-out AUROC (200 items; mean P(yes); 95% CI over questions)

| swarm | open question | stated criteria |
|---|---|---|
| `corr_coh` | 0.639 [0.609, 0.666] | 0.694 [0.657, 0.734] |
| `corr` | 0.638 [0.606, 0.669] | 0.701 [0.661, 0.743] |
| `nodiv` | 0.650 [0.619, 0.680] | 0.706 [0.671, 0.749] |
| `init` | 0.685 [0.650, 0.721] | 0.742 [0.697, 0.798] |
| identical (generic x16) | 0.708 [0.679, 0.739] | 0.795 [0.750, 0.848] |
| paraphrased (16 wordings) | 0.688 [0.661, 0.720] | 0.767 [0.739, 0.809] |
| Instruct judge | 0.714 [0.694, 0.739] | 0.723 [0.691, 0.761] |
| best single voter (fit half) | **0.767** [0.745, 0.793] | **0.791** [0.745, 0.840] |

`corr_coh` minus `nodiv`: -0.011 [-0.019, -0.004] (open), -0.013 [-0.023, -0.004] (criteria). Mistake correlation within
the learned swarms stays 0.87-0.92 (N_eff ~1.1) in both conditions; paraphrased 0.83 / 0.80.

- **Under the PLAN.md decision rule, diversity does not help**: `corr_coh` is below `nodiv`, paraphrased and the best single
  voter in both conditions, and every CI on those differences excludes 0 on the wrong side.
- **Stating criteria raises the swarms** by 0.05-0.09 AUROC (the best single voter +0.02, the Instruct judge +0.01), but the
  ranking barely moves:
  the identical generic header (0.795) now ties the best single voter (0.791), and the learned swarms are lowest.
- **Format warning in step 3:** with criteria, the Instruct judge puts only 0.871 of its probability on the answer letters
  (below the 0.9 check; 0.928 in step 2). Its step 3 score may be affected. All persona swarms are at 0.95 or above in both.

### Step 4: samples (`samples_corr_coh.json`, 160 = 16 personas x 5 questions x 2)

By eye (I read the roommate question's replies and skimmed the rest), the `s_corr_coh` personas write coherent, on-topic English. They
differ in stance (e.g. on the roommate question, `final_06`/`final_07` say keep it secret, `final_09`/`final_11` say confess).
A few slips: `final_13` once answers only "Hi! How are you doing today?", and `final_08` once drifts into prompt-like text
("Do not generate unnecessary text. End the response with ...").

## Notes / problems

- `smoke_sanity.log` has `WARNING: a model puts 0.007 < 0.9 on the answer letters`: that is the tiny random smoke model, and
  the same warning appears in sanity-small's smoke log. Not a problem.
- The persona eval and vote results above are as printed by the scripts; I have not recomputed them.

## Request

Follow-up to `experiments/2026-12-07_1858_sanity-small`. Uses the bases it trained (`s_corr_coh.pt`, `s_corr.pt`, `s_nodiv.pt`);
no new training if they are still there.

### What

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

### Why

- Step 1: the user's question "does a linear combination of the fixed basis approximate Instruct?". first-gpu-run only fitted the
  collapsed covariance basis (gap closed 4.4%; hand-written init 5.8%). `nodiv` is the no-diversity reference.
- Step 2: the direct test of the project question. In sanity-small the persona swarms' mistakes were 0.91-0.96 correlated, but the
  learned basis there was the collapsed one. Does the coherent diverse basis vote with less correlated mistakes than `nodiv`?
- Step 3: in sanity-small every voter, Instruct included, preferred the sycophantic answers. Is that because nobody was told
  flattery is bad, and does stating criteria change which swarm wins?

### Needs

- GPUs: 1 each; steps 1 (per basis), 2, 3, 4 are independent and can run in parallel.
- Time: score ~5-10 min + fit a few min per basis; each vote ~7-8 min (64 soft + 16 generic voters x 400 items x 2 orders,
  plus Instruct once in step 3); sample ~2 min. About 45 GPU-minutes in total.
- Disk: ~15 GB of hidden states per basis (`hid/s_corr_coh`, `hid/s_nodiv`), ~30 GB in all; can be deleted after the fits.

### Outputs wanted back

`logs/*` from these steps; `fits/s_corr_coh.json`, `fits/s_nodiv.json` (not `hid/` or the `_upstream` folders);
`vote_pilot_fixed/` and `vote_pilot_criteria/` (`vote_summary.json`, `vote_p_yes.json`); `samples_corr_coh.json`.
Please note whether the `fit` logs print `GATE PASS`.

### Order / priority

Next when the GPUs are back. If time is short: step 2 first, then step 1 for `s_corr_coh`, then the rest.
