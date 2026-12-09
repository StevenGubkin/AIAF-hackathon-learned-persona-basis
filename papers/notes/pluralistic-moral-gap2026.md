# Russo, Nozza, Röttger, Hovy: "The Pluralistic Moral Gap" (arXiv 2507.17216v1, Jul 2025; filename says 2026)

## 1. Summary

The Moral Dilemma Dataset (MDD) is built from r/AmITheAsshole posts from **Jul-Dec 2024**: 22,451 posts and 684,360 top-level replies.
Only NTA/YTA verdicts are kept (63% NTA / 27% YTA; the paper also says the two make up "98.6%" of verdicts, which is inconsistent).
**Consensus** = the majority share of the binary verdicts, from 0.5 to 1.0, binned in 0.1-wide buckets. To reduce memorisation, every
post is rewritten by GPT-4o-mini, and **only the 7.2% that GPT-4o-mini never flags as AITA in 3 tries** are kept. That leaves 1,618
dilemmas with 51,776 judgments (about 32 per dilemma; **no explicit minimum-comments filter found** in the text). LLMs are sampled
N_i times per dilemma, matching the human count. The metric is **Δ = |p_human(acceptable) − p_LLM(acceptable)|**. Results
(Sec 3.3, Fig 2): GPT models Δ=0.25, Claude 0.28, demographic-persona prompting no better than plain GPT, and a multi-LLM council
**0.22**. Alignment degrades as consensus falls: near 0.5 consensus, Δ≈0.30 for the council and 0.34 for GPT, and models collapse to
"Acceptable". Values in rationales (a 60-value taxonomy via Value Kaleidoscope): an LLM's top 10 values cover 81.6% of mentions,
against 35.2% for humans. Value entropy is H 0.57 for humans and 0.46 for LLMs. **Dynamic Moral Profiling** (DMP) samples per-response
value profiles from a topic-level Dirichlet(α=10·G0) fitted on the *human rationales of the dataset* and puts them in the prompt. It
gives **Δ 0.22 → 0.08** (−64.3%), low-consensus 31pp → 5pp, top-10 concentration 51.3% and H=0.52 (Sec 5.1).

## 2. What it means for us

- **(a) A comparable baseline.** The period overlaps our corpus (2023-01-01 to 2025-01-01). Binarise our jury to p(NTA)/(p(NTA)+
  p(YTA)), compute Δ per post and stratify by their consensus buckets. Then "council of frontier LLMs Δ=0.22, low consensus ≈0.30"
  becomes a direct reference for the root voice and the jury. It is cheap post-processing of `jury.perpost.npz`. Caveat: their posts
  are rewritten and filtered to non-recognisable ones, ours are raw.
- **(b) Their Δ-by-consensus plot is the result we want to beat in shape.** Their failure mode, a single model defaulting to the
  majority verdict on split posts, is exactly "collapse to unimodal". If our jury's Δ stays flat across consensus buckets while the
  root voice's Δ rises, that is a clean, legible figure.
- **(c) Memorisation is a confound for us.** Our real verdict distributions come from 2023-24 AITA threads that may be in Olmo-3's
  pretraining data (not verified: check Olmo-3's data cutoff and whether its Reddit/Dolma mix covers 2023-24 AITA comments). If the
  base model has seen the threads, the root voice's entropy could track real entropy through memory. That inflates absolute
  `spearman_H_pred_vs_real` for every voice. Real-minus-random (`compare`) is fairly robust to this, since both trees share the base,
  but the absolute numbers are not. Possible cheap check: compare results on posts after Olmo-3's cutoff, if any exist in the window.
- **(c) A metric caution.** Δ on a binary marginal rewards a model that outputs about 50/50 everywhere on low-consensus posts. DMP's
  big low-consensus gain (31 → 5pp) may partly be that. DMP's G0 is also fitted on the same dataset's human rationales, with no
  held-out split described, so its 8pp is an in-sample number. Don't treat 0.08 as a clean bar.
- **(d) A stronger written-persona control.** Our `WRITTEN_PERSONAS` jury is a demographic/style-type control, which Russo et al.
  find no better than plain prompting. DMP-style "value profile" prompts (e.g. "you weigh autonomy, honesty, family obligation")
  would be a stronger, fairer written baseline for the claim "learned voices beat written ones". That comes later.
- **(e) Novelty.** "LLMs miss the human spread on contested AITA posts" is established. Learned voices from real people, the tree,
  and between-voice MI are not covered.

## 3. Before Thursday vs later

- Before: nothing blocks the run. Flag the memorisation caveat beside any absolute rho(H) we report.
- Later: Δ-by-consensus-bucket (binarised) for root / jury / random-tree as the comparison figure, and a DMP-style written-persona
  control.
