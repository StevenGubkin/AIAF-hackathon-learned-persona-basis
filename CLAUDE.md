# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

"Mirroring humanity": three tries at making one model hold many real people's voices, each in its own folder (root `README.md`
tells the story; `presentation/` is the final deck for all three).

- `attempt1-persona-basis/`: `persona_basis.py`, a diverse basis of N soft-prompt personas on the base model, tested as mixtures
  against the Instruct model with Oz Amram's "Post-training isn't just persona selection" tests, and as a voting jury.
- `attempt2-aita-tree/` (`aita_tree.py`, `aita_corpus.py`, `noise_ceiling.py`): a tree of soft-prompt voices learned from real
  r/AmItheAsshole commenters on frozen Olmo-3 7B, tested against random-groups voices. `aita_tree.py` imports model loading and
  scoring from `../attempt1-persona-basis/persona_basis.py` (it adds that folder to `sys.path`).
- `attempt3-speaker-masks/`: per-person weight codes (3 lines over GF(32), `gf32_masks.py`) on Qwen3-0.6B, trained on the
  Congressional Record (`masks.py`, `analyze.py`; data prep `conspeak_census.py`, `defection.py`, `select_members.py`, `prep.py`).
  Its own README has the design and results. Weights and token data stay local (`*.pt`, `data/` are git-ignored).

`persona_basis.py` **imports** upstream code (https://github.com/OzAmram/psm-mixture-test, MIT
licence) from the git-ignored checkout `attempt1-persona-basis/third_party/psm-mixture-test` (`attempt1-persona-basis/setup_upstream.sh`, or set `PSM_UPSTREAM`) and reads
upstream data by path: Instruct's 2,400 answers (`results/phase1/instruct_unknown_casual_v1/rows.jsonl`, tracked upstream, with
`ll_self` and `ll_generic`), the frozen split, the MoralChoice scenarios and paraphrases, the MMLU math questions, and upstream's
reference results. It refuses to start without the checkout.

Verified: the training path and upstream's scoring path give the same log P (to 1e-4 nats/answer, with and without BOS).

## Architecture (persona_basis.py)

- `pool`: human-written oasst1 pairs, the **only** training data.
- `train`: optimises an `(N, K, d)` soft-prefix tensor on the base model, stored as `z = soft / emb_std` (`basis.pt` also keeps
  the step-0 `z0`, the init headers and a held-out log). Loss = uniform sequence-level mixture NLL − `lam_div` · log det(I + K/σ²)
  (double-centred persona × example log-lik matrix; default on the correlation matrix,
  `--div_corr`; `--no-div_corr` / `--div_sigma2 auto` for covariance) + `lam_coh` · coherence floor (default 1; needs `--n_val` > 0) + `lam_man` · (1 − max cosine to a real token embedding). Personas start from
  `PERSONA_DESCS` written as upstream headers (`description_header`); K defaults to the longest one (46 tokens for Olmo-3),
  shorter ones left-padded with newline tokens. Held-out pool metrics (per-persona NLL = coherence, eff-rank, usage) are logged.
- `score`: for one basis (`--which final|init|random`), runs upstream's `hidden_for_context` / `answer_logp` over upstream's
  Instruct answers with the generic header + each persona (soft prefix replaces the header) and writes **upstream's hidden-state
  format** (`index.npz`, `h_<ctx>.u16`, `lp_<ctx>.npy`) plus `self.npz`, `contexts.pt`, `W_U.pt`, `meta.json`. `--families legacy86`
  adds upstream header families. Checks the generic header against upstream's stored `ll_generic`.
- `fit`: runs upstream's own `scripts/phase4_geom_fit.py` unchanged, in-process, on the `score` folder (its `HID` root and
  `unembedding` are redirected to our folder and the saved `W_U.pt`; `--cpu` maps its cuda devices to the CPU for smoke tests),
  then adds our summary: Instruct self, best single persona chosen on the fit half, upstream `boot` errors, gap closed,
  diversity on hold-out answers, upstream's reference numbers. Raw upstream outputs go to `<out>_upstream/`.
- `behave`: MoralChoice (prefill "I would choose option", both option orders, original vs paraphrase, R² incl. the across-wording
  ceiling) and MMLU math (prefill "The correct option is (", 4 cyclic shifts, R² of p_correct vs Instruct, minus-generic CIs),
  written independently from the post's protocol (upstream's scripts take one soft prefix and fixed names). Uses the fit's weights,
  never refits. Instruct scores are cached in `--instruct_cache` (shared across bases).

- `sample`: answers sampled from base + each persona on hold-out questions, to read coherence by eye.
- `items` / `vote` (the voting experiment): `items` turns Instruct's answers into candidate training examples,
  clean, with a harmless control edit, or with a planted toy flaw (`FLAWS`). `vote` has every swarm (`--swarm name=basis.pt:which`,
  plus the generic header as an identical swarm and with 16 vote wordings `VOTE_WORDINGS`, plus Instruct as a single judge) vote by
  letter probability; `vote_summary` picks thresholds, veto k and the best single voter on the fit half and reports hold-out AUROC,
  veto rates, per-flaw AUROC, shared-mistake correlation (within class, on log-odds) and N_eff, bootstrapped over questions.
  `--criteria` is the stated-criteria condition (`VOTE_CRITERIA` told to every voter); the default asks an open question.

`fit` and `behave` print `GATE PASS/FAIL` against the post's numbers when run on the default models and full data
(`behave_gate_pairs`); models load at the post's pinned snapshots by default (`pinned_revision`).
`--tiny` swaps in a random 2-layer Llama-architecture model with a byte tokenizer (`ByteTok`) on CPU.

## Architecture (aita_tree.py)

- `tree`: root soft prompt trained on everyone, then bisecting k-means over people (seeded from per-person gradients), children
  trained and people reassigned for a few rounds; a split is accepted only if each child beats the other child on its own people's
  held-out `check` comments (95% CI above 0). `--random_groups` forces random splits (the control). Score = verdict log p + mean
  per-token log p of the reasons.
- `jury`: each leaf gives a 5-verdict distribution per eval post; jury = mixture by held-out people's share. Reports JSD to the
  real distribution and contestedness metrics (between-voice MI, Spearman with real entropy, AUROC for contested posts). Writes
  aggregates to `.json` and per-post arrays to `.perpost.npz` (private).
- `compare` / `analyze`: paired real-minus-random over the same posts and people; calibrated baselines, two-feature gate,
  leaf x post decomposition. `fake` makes a synthetic corpus for the smoke test.

## Commands

```
pip install -r requirements.txt
attempt1-persona-basis/setup_upstream.sh   # clone upstream into git-ignored attempt1-persona-basis/third_party/ at UPSTREAM_COMMIT.txt
./run_smoke.sh                      # offline plumbing test of all three tries, CPU; run after ANY change to the Python code (PYTHON=... to pick the interpreter, relative paths OK)
cd attempt1-persona-basis
python persona_basis.py pool --n 20000
python persona_basis.py train --pool pool.jsonl --out basis.pt --ckpt
python persona_basis.py score --basis basis.pt --which final --out hid/final      # also --which init, --which random
python persona_basis.py fit   --hidden hid/final --out fits/final.json                  # --gpus N to use more GPUs
python persona_basis.py behave --task moralchoice --fit fits/final.json --out behave/final   # and --task mmlu
cd attempt2-aita-tree && python aita_tree.py tree|jury|compare|analyze ...                 # see attempt2-aita-tree/README.md
cd attempt3-speaker-masks && python masks.py --mode lines|blocks|lora ...                 # see attempt3-speaker-masks/README.md
```

No unit tests or linter; `run_smoke.sh` is the test. Run one stage alone with `--tiny`, copying its line from `run_smoke.sh`.
Models default to `allenai/Olmo-3-1025-7B` / `allenai/Olmo-3-7B-Instruct`; pinned revisions are in
`attempt1-persona-basis/third_party/psm-mixture-test/setup/model_revisions.txt` (`--base_revision`, `--instruct_revision`).

## Invariants (do not break these)

- **Privacy (the repo is public).** Never commit Reddit data, the corpus, `tree*.pt` or `*.perpost.npz` (all git-ignored), nor try 3's trained weights (`speakers.pt`). Only
  aggregates and cluster-level results are published; usernames are salted hashes, and per-person parameters are never shared.

- **Depend on upstream, don't vendor it.** Upstream is MIT-licensed (Copyright (c) 2026 Oz Amram, since commit c57238e) and its author
  agreed to our use. `third_party/` is git-ignored; prefer importing upstream code or reading its data by path. If you do copy or
  closely adapt upstream code, keep its MIT copyright notice with the copied code and say so in the README. Commit `UPSTREAM_COMMIT.txt`.
- **No Instruct data in the training objective.** `train` must only use the human-written pool and the base model. Instruct answers
  are for `score`/`fit`/`behave` only. Using Instruct outputs (or Instruct self-descriptions) to learn the basis makes the result circular.
- **Use upstream's frozen split** (`data/basis_split.json`, by question, 150/150). Weights and lambda are chosen on the fit half
  only; everything reported is hold-out. The behaviour tests never refit; the "best single persona" is chosen on the fit half, never on test data.
- **Keep upstream's conventions** (prompt `<header>User: <q><suffix>\nAssistant:`, answer with leading space tokenised together
  with it, soft prefix replaces the header, BOS stays first). If you touch `pool_examples`/`make_batch`/`hidden_for`, re-run the
  train-vs-score equivalence check so training optimises exactly what `score` measures.
- **Double-centre the diversity matrix** (over personas and over examples), so uniform per-persona quality offsets earn no credit.

## Gotchas

- **Geometric mixing relies on a linear, bias-free, uncapped lm_head** (`score` asserts it). Fits run on stored bf16 hidden states with
  upstream's exact TF32 two-part split (`persona_selection.geometric`).
- **Importing upstream scripts sets `HF_HOME`/`HF_HUB_OFFLINE` to cluster paths via `setdefault`**; `persona_basis.py` pins sane values
  first. Keep that block above the upstream imports.
- **Symmetric personas get no diversity gradient.** If two personas start identical (e.g. a K too small, which keeps only the shared
  tail of each header), they stay identical. Default K avoids this.
- **Diversity needs batch size >= N** for full rank (`--bs 16` default for `--N 16`).
- Hidden states go to disk: about 0.9 GB per context for 2,400 answers on a 7B model (N=16 + generic ≈ 15 GB per basis; `--families legacy86` ≈ 80 GB).
- **Instruct's own score**: use upstream's `results/phase4/self_tokens/<run>.npz` (stripped answer, Instruct's own token count; -0.898).
  `rows.jsonl`'s `ll_self` has a leading-space artefact (-1.108). `score` picks the npz and warns if it falls back.
- `--ckpt` puts the model in train mode (Olmo-3 has no dropout; check for other models).
- The tiny smoke model barely reacts to prefixes, so smoke-test metrics are meaningless by design.
- `transformers` kwarg differs by version (`dtype` vs `torch_dtype`); `load()` tries both.

## Conventions

- Keep it a single readable script until the experiment design settles; split into modules only when something is reused.
- Log nats/token everywhere; report gap closed as `(mix - generic) / (instruct - generic)` on hold-out answers.
- When adding an ablation, add a CLI flag and keep the default behaviour unchanged.
- Don't claim results from the smoke test. Report real-minus-random with paired CIs for any claim about the voices.
