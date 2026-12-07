# persona-basis-mvp

Learn a diverse basis of soft-prompt persona contexts on a base LLM (trained on human-written text only, never on Instruct
outputs), then run the tests of the source repo (OzAmram/psm-mixture-test) on it: how much of the Instruct model's answers and
choices can mixtures of the basis explain?

- `ROADMAP.md`: phases and gates, from diverse personas to a swarm-governed RSI data gate; current scope is Phase 0-1 only
- `PLAN.md`: background, design, pipeline, status (what has been verified), success criteria, known gaps
- `IDEAS.md`: continuations, evaluation ideas, related work
- `CLAUDE.md`: instructions for Claude Code (architecture, invariants, gotchas)
- `UPSTREAM.md`: review of the source repo, overlap, and the fork-or-not recommendation
- `persona_basis.py`: the whole pipeline (`pool`, `train`, `score`, `fit`, `behave`)
- `setup_upstream.sh`: clones the upstream repo into a git-ignored `third_party/` folder and installs it (nothing of upstream is committed)
- `run_smoke.sh`: offline CPU plumbing test (tiny random model)

Status: smoke-tested offline and checked against upstream's conventions with the real Olmo-3 tokenizer (see `PLAN.md`);
**never run on a real model or GPU**.

## Running it on GPUs

Defaults are the source post's models (`allenai/Olmo-3-1025-7B` base, `allenai/Olmo-3-7B-Instruct`); pass `--base_revision` /
`--instruct_revision` from `third_party/psm-mixture-test/setup/model_revisions.txt` to pin the exact snapshots. One 80 GB GPU is
what upstream used. Run times below are rough guesses, not measurements.

```bash
pip install -r requirements.txt
./setup_upstream.sh                      # upstream into third_party/ (code + Instruct answers + test data), records UPSTREAM_COMMIT.txt
./run_smoke.sh                           # ~30 s on CPU; must print "smoke test OK"

# 1. training data (human-written, oasst1) and the basis (base model only)
python persona_basis.py pool --n 20000
python persona_basis.py train --pool pool.jsonl --out basis.pt --ckpt          # N=16, 300 steps, batch 16 x 16 personas; tens of minutes
#    watch the "[held-out pool]" lines: persona NLL (coherence), eff-rank and usage-entropy (diversity / collapse)

# 2. likelihood test: the learned basis and its two controls, each fitted together with the generic header (as upstream's bases)
for W in final init random; do
  python persona_basis.py score --basis basis.pt --which $W --out hid/$W                          # ~15 GB disk each
  python persona_basis.py fit   --hidden hid/$W --out fits/$W.json                              # upstream's own fit script
done
#    GATE: every fit must print generic header ~ -1.758 and instruct self ~ -0.898 (upstream's numbers on these answers).
#    The fit also prints upstream's reference bases (87 hand-written personas, Assistant Axis, ...) on the same answers.

# 3. behaviour tests with the fitted weights (not refitted); Instruct is scored once per task and cached in instruct_cache/
for W in final init; do
  python persona_basis.py behave --task moralchoice --fit fits/$W.json --out behave/$W
  python persona_basis.py behave --task mmlu        --fit fits/$W.json --out behave/$W
done
```

Outputs: `fits/*.json` (hold-out log P per token, bootstrap errors, gap closed, weights, diversity), `behave/<basis>/*_summary.json`
(R² against Instruct with 95% intervals, upstream's numbers alongside) and per-item scores.

`fit` runs the source repo's own geometric-fit script on our stored hidden states, so mixture numbers come from the same code
as the post's. Optional cross-check of our scorer: `score --families legacy86 --out hid/legacy86` (~80 GB) then `fit` should land
near the post's 87-persona numbers (arithmetic -1.723, geometric -1.606).

## Relationship to the source repo and licence

This repo's code is MIT-licensed (`LICENSE`). It contains no code or data from
[OzAmram/psm-mixture-test](https://github.com/OzAmram/psm-mixture-test), which has no licence file: `setup_upstream.sh` clones it
into a git-ignored folder, and `persona_basis.py` imports its functions and reads its data from there. Credit for the tests,
data and baseline results goes to that repo and its post.
