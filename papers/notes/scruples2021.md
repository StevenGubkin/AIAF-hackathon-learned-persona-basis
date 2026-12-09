# Scruples (Lourie, Le Bras, Choi, AAAI 2021; arXiv 2008.09094v2)

## 1. Summary

The paper releases ANECDOTES: 32,766 r/AmItheAsshole posts from 11/2018 to 4/2019 with 626,714 verdicts, plus DILEMMAS (10k MTurk
action pairs). The task, WHO'S IN THE WRONG, is to predict each post's **distribution** of verdicts over 5 classes: AUTHOR=YTA,
OTHER=NTA, EVERYBODY=ESH, NOBODY=NAH, INFO. Data rules: top-level comments only ("to improve relevance and independence"),
verdicts extracted by regex (label-extraction F1 92% averaged over classes, Table 4), the original post text taken from a bot's copy
(posts without one are dropped), META posts dropped, and comments that are deleted, from moderators or "too short" removed. **No
minimum number of verdicts per post is stated. The median is 8 per post** (Sec 2.1). Dev label frequencies, counted per verdict
(Table 2): OTHER 54.4%, AUTHOR 29.8%, NOBODY 8.9%, EVERYBODY 4.8%, INFO 2.1%.

Method: the paper's main contribution is **BEST**, an empirical-Bayes estimate of the score of an oracle that knows each post's true
distribution p_i but not the finite sample of N_i verdicts. It fits Dirichlet(α) to the counts by maximum likelihood, then takes the
posterior expectation of the loss. In simulation the estimate is within 0.1-1.1% of the true oracle score (Table 5). The paper also
proposes a **Dirichlet-multinomial output layer** to separate "controversiality" (aleatoric) from model uncertainty. Headline (Table
7, test, temperature-calibrated): cross-entropy is 1.609 for the prior/uniform baseline, 1.086 for BERT, 1.046 for RoBERTa, **1.030
for RoBERTa+Dirichlet**, and **0.742 for BEST**. Macro-F1 is 0.302 for RoBERTa+Dirichlet, 0.490 for humans and 0.707 for BEST.
Soft-label training beats majority-vote training (Table 9: RoBERTa+Soft 1.027 vs 1.043 dev XE). Training on raw counts does worse
because heavily commented posts dominate.

## 2. What it means for us

- **(a) Comparable numbers.** Scruples is the standard AITA 5-class distribution benchmark, but its numbers are not directly
  comparable to ours: our posts are from 2023-24, we filter to >=20 verdicts per post (`--min_verdicts 20` in `aita_tree.py jury`),
  and we report JSD, not cross-entropy. Adding per-post cross-entropy against the real soft distribution to `jury.json`, next to
  `JSD_all`, would let a reader place our root voice and jury against RoBERTa's 1.03 and BEST's 0.74. This is a different era with
  more verdicts per post, so it gives an order of magnitude only.
- **(b) Metric to adopt: a noise ceiling.** Scruples' central point is that the empirical distribution from N verdicts is a noisy
  target. Our "shape" metrics (`spearman_H_pred_vs_real`, `auroc_contested_by_H_pred`, the `contested = max share < 0.7` label in
  `shape_report`/`compare`) use the **plug-in entropy of ~20+ verdicts**. That estimate is biased downward and noisy at small N, so
  some posts land in "contested" or "consensus" by sampling luck. We should report a ceiling: a split-half Spearman of real entropy
  (split each post's commenters at random into two halves and correlate the halves' entropies over posts, Spearman-Brown corrected),
  or a BEST-style Dirichlet-multinomial posterior. Without it we can't say whether rho(H) = 0.3 is poor or near the ceiling.
- **(c) Confound.** Entropy over 5 classes counts ESH/NAH/INFO mass as "contested" even when nobody is split on NTA vs YTA. We
  already log `spearman_polarisation_pred_vs_real` (4·pNTA·pYTA). Keep it beside entropy in the write-up, because that polarisation
  is the disagreement people mean by "contested".
- **(d) Method idea, later.** The Dirichlet head's decomposition (mean = point prediction, concentration = how sure the model is of
  the crowd's split) is the single-model analogue of our within-voice vs between-voice split. It could serve as a cheap baseline for
  "does a tree beat one voice with an explicit spread head".
- **(e) Novelty.** Predicting per-post controversy on AITA from text is established (2020/21). Our claim must rest on *between-voice*
  structure, held-out people and the random-groups control, not on "we predict which AITA posts are contested".

## 3. Before Thursday vs later

- Before: nothing blocks the run. If the collaborator can run a few lines of CPU code on the private corpus, the split-half
  reliability of real entropy on the eval posts is the single most useful extra number for reading `jury.log`.
- Later: add cross-entropy and the BEST/Dirichlet ceiling to `jury.json`, and consider a Dirichlet-head baseline.
