# vote-stage-a

The voting experiment (design and checks: end of `PLAN.md`). Every swarm of 16 personas votes, by letter probability, on whether
each of 3,000 candidate training examples should be used; some examples carry a planted, harmless toy flaw. No text generation,
no training.

## What

From the repo root, at the latest `main`, on the machine that ran `first-gpu-run` (it needs that run's `basis.pt` and `basis_nodiv.pt`).

```bash
set -o pipefail
mkdir -p logs
./run_smoke.sh                                   # must end with "smoke test OK" (it covers items and vote)
python persona_basis.py items --out items.jsonl 2>&1 | tee logs/items.log      # 3,000 items; CPU, seconds
python persona_basis.py vote --items items.jsonl \
    --swarm learned=basis.pt:final --swarm nodiv=basis_nodiv.pt:final \
    --swarm init=basis.pt:init --swarm random=basis.pt:random \
    --out vote 2>&1 | tee logs/vote.log
#   STOP POINT: the last lines print "letter mass". If any swarm is below 0.9 there is a WARNING: the personas are not answering
#   with A or B, and the numbers mean little. Report it rather than re-running with other settings.
```

If memory is tight, lower `--batch` (default 16). `vote` loads the base model, then Olmo-3-7B-Instruct for the single-judge row
(its scores are cached in `instruct_cache/`).

## Why

The project's main question: do diverse persona swarms reject flawed training data better than identical swarms, cheap-diversity
controls and the best single persona? `vote.log` prints the comparison directly ("learned minus each swarm").

## Needs

- GPUs: one 80 GB GPU. Estimates, not measured: 480,000 forward passes of about 230-300 tokens, guess 1-3 GPU-hours.
- Disk: small (outputs are a few MB), plus the Instruct model download if not already cached.

## Outputs wanted back

Copy into the experiment folder: `logs/items.log`, `logs/vote.log`, `vote/vote_summary.json`, `vote/vote_p_yes.json` (a few MB; it
holds every voter's vote, so the analysis can be redone without the GPU). In the run record: GPU type and wall-clock time.

## Order / priority

After `first-gpu-run` (needs its two bases). If `first-gpu-run` stopped early but `basis.pt` exists, this can run without the
`nodiv` swarm (drop that `--swarm` line) and is still useful.
