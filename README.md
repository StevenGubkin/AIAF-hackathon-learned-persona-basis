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

Defaults are the source post's models (`allenai/Olmo-3-1025-7B` base, `allenai/Olmo-3-7B-Instruct`), loaded automatically at the
exact snapshots the post used (from `third_party/psm-mixture-test/setup/model_revisions.txt`). The source post ran on single 80 GB
GPUs. Run times and memory below are estimates, not measurements: nothing here has run on a GPU yet.

```bash
pip install -r requirements.txt          # tested on CPU with Python 3.12, torch 2.15, transformers 5.27
./setup_upstream.sh                      # source repo at the pinned commit, into git-ignored third_party/
./run_smoke.sh                           # ~1 min on CPU; must end with "smoke test OK"

# 0. trial run (minutes): does training fit in GPU memory, and do the numbers move?
python persona_basis.py pool --n 20000                                          # human-written oasst1 assistant replies
python persona_basis.py train --pool pool.jsonl --out trial.pt --ckpt --steps 3 --n_val 32 --eval_every 0
#    Out of memory? Lower --bs (default 16 = 256 sequences of up to ~370 tokens per step; below --N the diversity term is
#    rank-limited, so keep it as high as fits).

# 1. the basis (base model + human text only), the main run and the no-diversity ablation
python persona_basis.py train --pool pool.jsonl --out basis.pt --ckpt                    # N=16, 300 steps
python persona_basis.py train --pool pool.jsonl --out basis_nodiv.pt --ckpt --lam_div 0  # ablation: does the diversity term matter?
#    watch "[held-out pool]": persona NLL (coherence), eff-rank and usage-entropy (diversity / collapse)
python persona_basis.py sample --basis basis.pt --out samples_final.json                 # read the personas: coherent characters?
python persona_basis.py sample --basis basis.pt --which init --out samples_init.json

# 2. likelihood test, each basis fitted together with the generic header (as the source post's bases)
score_fit () { python persona_basis.py score --basis $1 --which $2 --out hid/$3 && \
               python persona_basis.py fit --hidden hid/$3 --out fits/$3.json; }      # ~15 GB disk per basis
score_fit basis.pt final final
score_fit basis.pt init init
score_fit basis.pt random random
score_fit basis_nodiv.pt final nodiv
#    Every fit prints "GATE PASS" (generic header -1.758, Instruct -0.898 on these answers). If it prints FAIL, stop:
#    nothing else is comparable to the post until that is fixed.

# 3. behaviour tests with the fitted weights (not refitted); Instruct is scored once per task (cached in instruct_cache/)
for W in final init nodiv; do
  python persona_basis.py behave --task moralchoice --fit fits/$W.json --out behave/$W
  python persona_basis.py behave --task mmlu        --fit fits/$W.json --out behave/$W
done
#    Each prints "GATE PASS" when its Instruct-only and generic-header numbers match the post's (checks our implementation).
```

```bash
# 4. the voting experiment (end of PLAN.md): every swarm votes on clean vs planted-flaw training examples
python persona_basis.py items --out items.jsonl
python persona_basis.py vote --items items.jsonl --swarm learned=basis.pt:final --swarm nodiv=basis_nodiv.pt:final \
    --swarm init=basis.pt:init --swarm random=basis.pt:random --out vote
```

What to send back: the `train` logs, `fits/*.json`, `behave/*/*_summary.json`, `samples_*.json`, and `UPSTREAM_COMMIT.txt`.
`fits/*.json` has hold-out log P per token with question-bootstrap errors, gap closed, weights and diversity;
`behave/<basis>/*_summary.json` has R² against Instruct with 95% intervals, with the post's numbers alongside.

If there is compute to spare, in this order: two more training seeds (`--seed 1`, `--seed 2`) through steps 2-3, for variance;
then `score --families legacy86` (~80 GB) + `fit`, which should land near the post's 87-persona numbers
(arithmetic -1.723, geometric -1.606) and checks our scorer on written personas too.

`fit` runs the source repo's own geometric-fit script on our stored hidden states, so mixture numbers come from the same code
as the post's.

## Relationship to the source repo and licence

This repo's code is MIT-licensed (`LICENSE`). It builds on
[OzAmram/psm-mixture-test](https://github.com/OzAmram/psm-mixture-test) (also MIT, Copyright (c) 2026 Oz Amram), used with the
author's agreement: `setup_upstream.sh` clones it at a pinned commit into a git-ignored folder, and `persona_basis.py` imports its
functions and reads its data from there. This repo contains no copies of its code or data. Credit for the tests,
data and baseline results goes to that repo and its post.
