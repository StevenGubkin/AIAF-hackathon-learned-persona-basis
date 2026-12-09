# Suh et al. 2025, "Language Model Fine-Tuning on Scaled Survey Data for Predicting Distributions of Public Opinions" (SubPOP, arXiv 2502.16761v2)

## 1. Summary

Task: predict a demographic subgroup's *distribution* of answers to a multiple-choice survey question. Data: SubPOP-Train, 3,229
questions from Pew ATP waves 61-132 (disjoint from OpinionQA's waves) x 22 subgroups (~70K subgroup-question distribution pairs);
evaluation on OpinionQA (unseen waves/topics) and SubPOP-Eval (133 GSS questions, a different survey family). Method: LoRA fine-tune
of *base* LMs (Llama-2-7B/13B, Mistral-7B, Llama-3-70B) with a prompt "group description + question + options", loss = forward
KL(p_human || p_model) over the option letters. Metric: Wasserstein distance (ordinal options), with an **upper bound** (uniform) and a
**human lower bound** (resample n_g respondents of the group with replacement, WD to the original sample, 1,000 bootstraps; App. D).
Headline (Table 1, OpinionQA): bounds 0.178 (uniform) / 0.031 (human); zero-shot prompting ~0.15-0.21; SubPOP-FT 0.094-0.106 (32-46%
less than the best baseline). Per-group "relative improvement" = share of the zero-shot-to-human-floor gap closed: 38-54% across
22 groups, mean 46.7% (Table 2, Fig. 3); unseen groups (e.g. age bands never trained on) 43.1% +- 6.7%. Steerability check (Fig. 4):
WD(human group t, model prompted as group s) shows the same "nearby groups agree more" locality as human-vs-human; zero-shot base
model does not. Explicit-distribution loss beats one-hot (0.163 vs 0.106) and beats replicate-by-frequency (0.107, Table 5). Chat
(RLHF) models do worse zero-shot because they put mass on one token (App. C.2); base models preferred. Data scaling: WD ~ x^-0.10..-0.12
(Fig. 5), 25% of the data gives 72-78% of the gain.

## 2. What it means for us

**Human noise floor (b) - most important.** Our jury compares predicted verdict distributions to real ones from as few as
`--min_verdicts 20` comments per post. That empirical distribution is noisy, which (i) puts a floor under JSD, (ii) caps the achievable
Spearman between predicted and real entropy, and (iii) mislabels "contested" (`real.max(1) < 0.7`) on small posts. SubPOP's
bootstrap lower bound is the right template. For `aita_tree.py jury` add, from the corpus counts (CPU only):
- JSD floor: JSD(real counts, bootstrap resample of the same commenters), and a split-half version (two random halves of each post's
  commenters) which is closer to what a perfect predictor could achieve.
- Entropy-rank ceiling: Spearman(H(half A), H(half B)) across eval posts, Spearman-Brown corrected; report our `spearman_H_pred_vs_real`
  as a fraction of this ceiling, and contested AUROC against the AUROC one half achieves for predicting the other half's contestedness.
- Then report "gap closed" like SubPOP: (root - jury) / (root - human floor). This matches our repo convention of reporting gap closed.
Without this, a Spearman of e.g. 0.3 is uninterpretable.

**Steerability matrix = our split test, generalised (b).** SubPOP's Fig. 4 is a cross matrix: human group t vs model prompted as group s.
Our split acceptance test (`check_gain_own_vs_other_child`) is the 2x2 version. In `jury`, a leaf x leaf matrix (held-out people routed
to leaf t, scored under leaf s's voice) would show whether the tree's structure is real (diagonal best, sibling leaves closer than
cousins). The coverage curve's "own vs shuffled routing" is the average of the diagonal minus the average of the rows; the full matrix
is more informative and nearly free (`Se` already holds every person x node score).

**Base model, not chat (supports design).** Their App. C.2 and the cited Moon et al. say base models give better-spread option
distributions than RLHF models. Supports using frozen Olmo-3 *base* for the voices.

**Distribution-level training (d).** Their one-hot vs explicit result is about training on the majority answer only; we train on every
comment, which in expectation is the forward-KL objective to each leaf's empirical distribution, so no change needed. The
"replicate by frequency" variant (closest to per-comment training) is within 0.001 WD of explicit.

**Novelty (e).** SubPOP models *groups defined by demographics*, not clusters of individuals, and does no per-person evaluation. It
doesn't undercut our claims. It does show fine-tuning (LoRA) on group distributions reaches ~47% of the gap to the human floor; a
LoRA-per-leaf variant would be the natural "stronger voice" comparison later.

## 3. Before Thursday vs later

- Before Thursday's write-up (CPU, can be done while the GPU run goes, from the private corpus, no change to the GPU steps):
  compute the human split-half / bootstrap floor and entropy-rank ceiling on the same 2,000 eval posts (use the
  `benchmark_fingerprint` to make sure the post set matches). This is what makes the headline numbers readable.
- Later: leaf x leaf steerability matrix; LoRA-per-leaf comparison.
