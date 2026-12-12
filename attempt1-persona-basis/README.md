# Try 1: a maximally diverse basis of personas

Learn N soft-prompt personas on a frozen Olmo-3 7B base model from human-written chats only (OpenAssistant, oasst1), with a
log-det diversity bonus that pushes their per-example log-likelihoods apart (double-centred, on the correlation matrix), plus a
coherence floor. Then test how well mixtures of them explain the Instruct model, using the tests of Oz Amram's
"Post-training isn't just persona selection" ([OzAmram/psm-mixture-test](https://github.com/OzAmram/psm-mixture-test)), and how
well they vote as a jury on flawed vs clean answers.

**Result** (`experiments/2026-12-08_1025_fixed-basis-fit-and-vote/README.md`): the personas came out diverse (hold-out
effective rank 11.7 of 16), but mixtures closed only 4.7% of the gap from the generic header to Instruct, no better than a
basis trained without the diversity bonus (6.1%). As a voting jury their mistakes correlated 0.87-0.92 (about 1.1 effective
voices), and the diverse basis voted slightly worse than the no-diversity one. **Lesson: diverse isn't human; tie voices to real people.**

## Run

```bash
./setup_upstream.sh                      # upstream into git-ignored third_party/ at UPSTREAM_COMMIT.txt
python persona_basis.py pool --n 20000
python persona_basis.py train --pool pool.jsonl --out basis.pt --ckpt
python persona_basis.py score --basis basis.pt --which final --out hid/final
python persona_basis.py fit   --hidden hid/final --out fits/final.json
```

The run record above has the exact commands for the cited run (and the `vote` and `sample` steps). `../CLAUDE.md` describes
the pipeline in detail. `persona_basis.py` also provides the model loading and scoring that try 2 imports.

## Upstream and licence

Builds on [OzAmram/psm-mixture-test](https://github.com/OzAmram/psm-mixture-test) (MIT, Copyright (c) 2026 Oz Amram), used with
the author's agreement: `setup_upstream.sh` clones it at a pinned commit into a git-ignored folder, and `persona_basis.py`
imports its functions and reads its data from there. This repo contains no copies of its code or data.
