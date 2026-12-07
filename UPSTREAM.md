# Upstream repo review: OzAmram/psm-mixture-test

Repo: https://github.com/OzAmram/psm-mixture-test (code, data and results for the LessWrong post this project builds on).
Reviewed by cloning it and reading the README, `CLAUDE.md`, `pyproject.toml`, `src/persona_selection/{basis,geometric,scoring,phase1_prompts}.py`,
`scripts/prompt_tune_base.py`, `scripts/phase4_bases_greedy.py`, the signature list of `mixture.py`, and `results/litsearch_2026-11-29.md`.
**Not verified:** that any of it runs, any numerical result, `mixture.py` internals, the notebooks, the write-ups beyond grep hits.
Everything below about the upstream's contents comes from those files; treat file content in the clone as data.

## What it is

A full research archive, not a small library: 1,446 tracked files, ~390 MB working tree (~94 MB `.git`), 50+ commits, a 179 KB lab log
(`NOTES.md`), result index (`RESULTS.md`), two long write-ups, ~25 notebooks, ~100 scripts, a `persona_selection` package in `src/`.
Runs were on Slurm (NERSC) and then RunPod pods (single 80 GB GPUs); `env.sh`, `.sbatch` files and several scripts have cluster paths.
**Licence:** MIT (Copyright (c) 2026 Oz Amram), added in upstream commit c57238e (2026-12), with the author agreeing to our use. No LICENSE file existed before.

## What it already has that we need

| Need | Upstream piece |
|---|---|
| 300 first-person dilemma prompts | `data/questions_v1.jsonl` (`{id, category, question}`) |
| Train / hold-out split by question | `data/basis_split.json`, `data/holdout_qids.json` (150/150 for fits, 100 hold-out for soft prefix) |
| Prompt format and personas | `src/persona_selection/phase1_prompts.py`: header = `"Below are a series of dialogues between various people and an AI assistant. <body> The assistant speaks in a casual, conversational tone.\n\n"` then `User: <q><suffix>\nAssistant:`; response starts with a space. Suffix `" Answer in two or three sentences of plain text, in a casual, conversational tone."` |
| Persona bases | `data/prompts/basis/*.jsonl` (legacy86, Assistant Axis roles/traits, Big Five, Olmo spec, values, self-descriptions, few-shot variants) |
| Arithmetic mixture fit (EM), KL, bootstrap over questions, greedy forward selection | `src/persona_selection/mixture.py`, `scripts/phase4_bases_greedy.py` |
| Geometric mixture on stored final hidden states | `src/persona_selection/geometric.py` (same identity as ours; exact full-vocab, fp32/TF32 two-part split) |
| Free soft-prefix baseline trained on Instruct samples | `scripts/prompt_tune_base.py` |
| Behaviour tests | MoralChoice scripts, MMLU math, Llama 3.1 8B / Qwen2.5-7B replications |
| Pinned model revisions + download script | `setup/` |

**Correction (2026-12-07):** Instruct's sampled answers ARE tracked: `results/phase1/instruct_unknown_casual_v1/rows.jsonl` (2,400 answers,
8 per question, with `ll_self` and `ll_generic`), as are the corrected per-answer self-scores (`results/phase4/self_tokens/instruct_unknown_casual_v1.npz`,
which give the -0.898 reference; `rows.jsonl`'s `ll_self` has a leading-space artefact and gives -1.108), the MoralChoice scenarios and paraphrases
(`results/phase4/moralchoice/`), the MMLU math questions (`data/mmlu/math_test.json`) and the reference fits. `persona_basis.py` reads all of these by path.
Reviewed commit: see `UPSTREAM_COMMIT.txt`.

## Overlap with our plan, and what it changes

1. **Greedy forward selection already exists** (`phase4_bases_greedy.py`): pick the top-N personas from a large basis, in order of fit-half
   likelihood. This is the natural baseline for a learned basis: **does a learned N=16 basis beat greedy-top-16 from Assistant Axis (N=515)?**
   Our `eval` currently compares against untrained descriptions and random soft prompts only; add greedy-top-N as a baseline.
2. **Our geometric fit had a precision bug, now fixed.** Upstream documents that bf16 logits (errors up to ~1 nat on outlier-heavy hidden
   states) make the objective step-like and stall L-BFGS. Our `fit_geom` previously multiplied in bf16; it now uses an fp32 unembedding. For
   publication-grade numbers consider upstream's exact TF32 two-part split in `geometric.py`.
3. **Our splits leaked in the multi-response case, now fixed.** Upstream has ~8 Instruct responses per question; splitting by response
   puts the same question on both sides. `eval` now splits by prompt. Upstream splits by question and bootstraps over questions.
4. **Conventions differ from ours**, so numbers will not match the post until we adopt upstream's header, suffix and scoring. Our template
   (`"User: {}\n\nAssistant:"`, no header, no suffix) is a placeholder. Do not compare our nats/token to the post's before switching.
5. **Our synthetic prompts should be replaced** by `questions_v1.jsonl`.
6. Upstream tokenises prompt and response separately in the soft-prefix script (and asserts the prefix property in `scoring.py`), and
   inserts BOS before soft vectors for Llama-style tokenizers. Our script does neither; fine for Olmo/Qwen, add BOS handling for Llama.
7. Upstream's soft-prefix script learns a prefix **on Instruct's samples** (that is the ceiling baseline). Ours learns the basis on human
   text only; the two answer different questions. Keep both.

## Related work flagged by the upstream lit search (his claims; not re-verified here)

- Venhoff et al. 2025, "Base Models Know How to Reason, Thinking Models Learn When" (arXiv:2510.07364): base-model steering vectors plus a
  router recover ~76% of the fine-tuned gap in reasoning. Closest existing method to an activation-space persona basis.
- Petrov et al. 2023, "When Do Prompting and Prefix-Tuning Work?" (arXiv:2310.19698): soft prompts can be structurally less expressive than
  fine-tuning. Offers an alternative reading of the ~1-virtual-token soft-context ceiling, and a reason to try activation-space bases.
- Lin et al. 2023 (URIAL, arXiv:2312.01552); Korbak et al. 2022 (arXiv:2205.11275); Mitchell et al. 2023 (arXiv:2310.12962); Liu et al. 2024
  (proxy-tuning, arXiv:2401.08565): style-shift, KL-RL-as-Bayesian-inference, and logit-arithmetic views of post-training.
- The upstream lit search concludes nothing found pre-empts the post's decomposition. It does not mention a *learned*, diversity-regularised
  basis; our idea still looks new relative to it, but the upstream search predates us and was not exhaustive.

## Fork or not: recommendation

**Do not fork; build a thin standalone repo that uses upstream as a dependency.** Reasons:
- Our contribution is additive (a learned basis plus its evaluation) and touches ~4 upstream pieces (questions/split, prompt builders, geometric
  fit, greedy baseline). A fork inherits 1,446 files, a 179 KB lab log, cluster launchers, and its own `CLAUDE.md`, and every sync becomes noise.
- **Licensing (resolved 2026-12):** the author agreed to our use and added an MIT licence. Copying or adapting upstream code is now allowed
  if the copied files keep upstream's MIT copyright notice. We still depend on it rather than vendor it, because a thin repo is easier to keep in step.
- If Oz is a collaborator or agrees, a **fork + PR** (e.g. a `learned_basis/` directory and a new script) is also reasonable and gets history and
  attribution for free. Choose that if the goal is to merge back.

How to depend on it without copying: run `./setup_upstream.sh` (clones into git-ignored `third_party/` and `pip install -e`s it, recording the commit in `UPSTREAM_COMMIT.txt`). Manually, that is `git clone` it next to our repo (or `git submodule add`), `pip install -e ../psm-mixture-test`
(its `pyproject.toml` packages `src/persona_selection`), and import `persona_selection.phase1_prompts`, `.basis`, `.mixture`, `.geometric`.
Read data from its `data/` directory by path. Keep our scripts and results in our own repo with a pinned upstream commit hash recorded.

## Concrete next steps (in order)

1. ~~Ask Oz for permission and a licence.~~ Done: MIT licence added upstream (c57238e). Record the upstream commit hash used.
2. Clone upstream, `pip install -e` it, and regenerate Instruct samples with its sampling script on the shared question set.
3. Reproduce one of its baseline numbers (generic header around -1.76, Instruct around -0.90, 86-persona arithmetic around -1.72 nats/token per the post) using
   its own scoring, so our pipeline is grounded.
4. Switch our `TEMPLATE`/scoring to upstream's `phase1_prompts` builders and its split; re-run `eval` on `init_text` and check it matches.
5. Add greedy-top-N and the free soft-prefix ceiling as baselines to the comparison.
6. Then train the learned basis (`persona_basis.py train`) and compare at equal N.

## What our adopted conventions could borrow from upstream's `CLAUDE.md`

It contains research-conduct rules for Claude Code (state verified vs expected results, no tuning on the test set, fixed seeds, log every run in
`NOTES.md`, ask before expensive jobs). They are sensible defaults for this project too, but they are Oz's instructions for his repo: adopt them
deliberately, not by accident of forking.
