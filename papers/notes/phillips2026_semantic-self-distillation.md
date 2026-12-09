# Phillips, Wu, Gustafsson, Gao, Clifton 2026: Semantic Self-Distillation (arXiv 2602.04577v3)

## 1. Summary

Distils a model's sampled *semantic answer distribution* into a small mixture density network (MDN) that reads one hidden state
(last prompt token, one layer l*) and outputs a K-component diagonal Gaussian mixture over answer embeddings (EmbeddingGemma,
truncated to 128 d, PCA to 16 d for hallucination prediction). Teacher: S=32 samples at T=1 per prompt; 4,000 train / 1,000 test
prompts; TriviaQA and the open-ended subset of MMLU; 7 instruct models 3-8B (Qwen3, Llama-3.x, Ministral, Gemma-3, SmolLM3).
Dispersion score = closed-form Renyi-2 entropy of the mixture. Hallucination AUROC, macro-average (Table 1): TriviaQA SE 0.804,
correctness probe (PCP) 0.771, SEP 0.759, SSD 0.708, teacher dispersion (TD, SD of the 32 embeddings) 0.699; MMLU PCP 0.679, SE
0.663, TD 0.647, SEP 0.628, SSD 0.623. So SSD roughly matches its own sampled teacher and is a bit below specialised scalar probes.
Its extras: mismatch detection (model's answer vs a random other answer) AUROC mostly >0.95 (Table 3), cross-dataset 0.75-0.84;
multiple-choice selection from density above chance but below the model (Table 4, e.g. 0.363 vs 0.25 chance for Ministral).
Key diagnostic (App. B.1): **distillation fidelity** = Spearman between student entropy and teacher dispersion on test prompts;
detection AUROC tracks fidelity across models (rho_meta = 0.65), and Qwen3-4B has near-zero fidelity ("the relevant uncertainty
signal is not accessible from the chosen prompt representation"). Layer l* picked by a SEP-style binarised-SE probe sweep
(App. D.1); chosen layers are deep-ish but not last (Table A6: SEP layer 24/36 Qwen3-8B, 16/32 Llama-3.1-8B, 19/28 Llama-3.2-3B,
34/36 Ministral). Richer inputs (concat of last 3 layers; mean of last 10) helped 2 of 3 models, hurt Qwen3-4B (overfitting at
4k prompts; App. B.4).

## 2. What it means for us

- **(d) The right shape for MOONSHOT option 3.** Our owner cares about the *shape* (unimodal vs multimodal), not a scalar. SSD is
  the closest precedent for predicting a full answer *distribution* (not just its entropy) from a single pass. Our discrete verdict
  space makes this trivial for verdicts (we read it exactly in `label_dist`), so SSD only matters for free-text reasons: a
  student reading the N leaves' states and predicting a mixture over reason embeddings, where multimodality = mixture weights
  split across far-apart components. Later, not Thursday.
- **(b) Adopt their fidelity metric and their warning.** "Spearman between the cheap estimate and the expensive one, on held-out
  prompts" is exactly what our `activation_proxy` reports (`*_vs_leaves_verdict_MI`). Their advice: compute fidelity on held-out
  data before trusting the cheap estimate, and expect it to be model-dependent; one of 7 models had ~0. Do not generalise a good
  Olmo-3 proxy result to other base models.
- **(c) A trained correctness-style probe is a strong baseline.** On MMLU the supervised correctness probe (PCP) beat everything,
  sampled SE included. Our analogue: a probe supervised directly on real human verdict entropy. In-distribution it may beat both
  the jury and the activation proxy; see the Kossen note for why we still want the internal-target variant (OOD).
- **(c) Finite-sample teachers.** They note TD assigns zero spread when all 32 samples agree, and the smooth student can beat it.
  Same issue on our target side: real verdict entropy on a post with ~20 verdicts (`--min_verdicts 20`) is a noisy finite-sample
  estimate. Spearman ceilings are therefore below 1; a split-half reliability of real entropy (randomly halve each post's
  commenters, Spearman between halves) would give the ceiling for every Spearman we report. Worth adding later.
- **Layer.** Their probe-selected layers are often well before the last layer (e.g. 16/32). Our proxy uses only the final
  post-norm state. Fine for the one-token verdict, likely suboptimal for anything longer.
- **(e) Novelty:** prompt-conditioned distribution over *one model's* answers; nothing about multiple personas or human
  disagreement. Does not undercut our claim.

## 3. Before Thursday vs later

- Before: nothing to change in the run. When reading results, treat the proxy Spearman as a "fidelity" number and say it is
  Olmo-3-specific.
- Later: split-half ceiling on real entropy; MDN over reason embeddings as the free-text version of the jury; layer sweep.
