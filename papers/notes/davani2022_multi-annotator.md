# Davani, Díaz, Prabhakaran 2022: "Dealing with Disagreements: Looking Beyond the Majority Vote in Subjective Annotations" (TACL; arXiv 2110.05719)

## 1. Summary

Binary subjective classification: hate speech on the Gab Hate Corpus (27,665 posts, **18 annotators**, ~3.1 labels per item) and
6 Ekman emotions on GoEmotions (82 annotators, ~3.6 labels per item). Three multi-annotator architectures on BERT-base: an
**ensemble** (one model per annotator), a **multi-label** model (one sigmoid per annotator) and a **multi-task** model (shared
encoder, one head per annotator). The baseline is one model trained on majority vote. Majority-vote F1 on GHC (Table 1): baseline
57.32, ensemble 53.54, multi-label 56.94, multi-task **59.49**. Uncertainty: the target is per-item annotator disagreement σ² =
(#1·#0)/n² (Eq. 1). The multi-annotator uncertainty is the **variance of the predicted annotations across the heads**. On GHC, the
correlations with the real disagreement (Fig 2, read from the bar chart, so the correlation type is not stated in the extracted
text) are: Softmax of the majority model 0.38, MC dropout 0.35, **ensemble 0.48, multi-label 0.47, multi-task 0.47**. These
multi-head spreads correlate 0.6-0.7 with the softmax/MC estimates (Fig 3; multi-task vs MC dropout 0.53). Crucially, **a separate
BERT trained to regress disagreement directly gets 0.47**, the same as the multi-head spread (Sec 4.3.2). On GoEmotions the
multi-annotator spread beats Softmax and MC dropout for all 6 emotions except joy on the full set (Fig 4, no numbers in the text).
Sec 6.2 proposes, as **future work, clustering annotators and giving each cluster a head** for pools of thousands of annotators.

## 2. What it means for us: does it already cover our between-voice MI test?

**Partly, and the overlap needs stating.** The claim "spread across per-annotator models predicts real disagreement better than a
single model's own uncertainty" is Davani's headline (0.47-0.48 vs 0.38). Our `spearman_between_vs_real_H` and
`auroc_contested_by_between` (in `shape_report`, `aita_tree.py`) are the same kind of test, so **"between-voice spread predicts
contestedness" is not novel on its own.** What Davani does *not* do, and what we can still claim:

1. **Incremental value beyond the single voice.** They compare the two correlations side by side. They never test whether the head
   spread predicts disagreement *after controlling for* the softmax uncertainty, and the two are correlated 0.6-0.7, so much of the
   0.47 may be the same signal. Our `spearman_between_vs_real_H_beyond_root` (between-MI against real entropy residualised on root
   entropy) is the right test and is the novel part. **Make it the headline, not the raw correlation.**
2. **A within/between decomposition.** Their spread is variance of predictions. We split jury entropy into mean within-voice entropy
   plus between-voice MI, so "voices disagree" is separated from "each voice is unsure".
3. **A random-groups control.** Davani has no control for "any ensemble of differently trained heads spreads more on hard items".
   Our `--random_groups` tree plus `compare` (real minus random between-MI and AUROC) addresses exactly that. It is **essential**,
   since Davani's own ensemble of per-annotator models shows spread from training variation alone could carry the signal.
4. **Held-out people and unseen posts.** They use cross-validation over items with the same 18 annotators. Our test predicts the
   distribution over posts no training comment answered, voiced by thousands of people, mostly not in training.
5. **Clusters of people as heads.** This is the future work Davani proposes (Sec 6.2). Cite it as motivation, not as a threat.

- **(a) Baseline we must add (later): a direct disagreement regressor.** Davani's strongest point is that a model trained to
  predict disagreement directly ties with the multi-head spread (0.47). Our analogue: a ridge/logistic probe on the root voice's
  final hidden state, trained on TRAIN posts' real entropy and tested on EVAL posts. If the probe matches the jury's rho(H) or AUROC,
  the jury adds nothing *for deferral*, though it still gives interpretable voices. This baseline is currently missing from `jury`.
- **(c) Confound.** Their GHC items have about 3 labels each, so σ² is extremely coarse, and the correlations of about 0.4-0.5 are
  partly limited by label noise. The same applies to us at N>=20 (see the noise-ceiling note in `scruples2021.md`).
- Weak spot: binary tasks, few annotators, BERT fine-tuning. The architectures don't transfer, but the argument does.

## 3. Before Thursday vs later

- Before: change nothing in the run. **In the write-up, lead with `spearman_between_vs_real_H_beyond_root` and the real-minus-random
  `compare` numbers, and cite Davani for the raw "spread predicts disagreement" result.** Don't claim it as new.
- Later: add the direct-probe baseline (root hidden state → real entropy, trained on train posts) to `jury`.
