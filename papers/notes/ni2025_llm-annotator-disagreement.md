# Can Reasoning Help LLMs Capture Human Annotator Disagreement? (Ni, Fan, Zouhar, ..., Hovy, Ash; arXiv 2506.19467 v3, Jan 2026)

## 1. Summary

Prompted LLMs (RLHF: Llama-3.x / Qwen2.5 Instruct, DeepSeek-V3; RLVR: DeepSeek-R1 distills and R1; 8B-671B) predict the
fraction of annotators giving the positive label on binary tasks from 5 datasets (HelpSteer2 preference, Gab Hate Corpus,
GoEmotions positive/negative/ambiguous). Factors crossed: reasoning (no CoT / CoT / RLVR), distribution expression
(**verbalised** "what % of annotators..." vs **sampling** 10 answers at T=0.7), few-shot steering, model size: 60 settings.
Subsets: Random (1k items, for VarCorr) and HighVar (minority share in [1/3, 1/2], >=2 dissenters, for DistAlign).
Metrics: **VarCorr** = Pearson correlation between human p(1−p) and predicted p̂(1−p̂) (from Davani et al. 2022);
**DistAlign** = mean L1 |p − p̂| (from Meister et al.); F1 on the majority label. Findings (Table 1 win rates, Wilcoxon):
verbalised beats sampling on VarCorr in 95.0% and on DistAlign in 92.5% of matched settings, but sampling wins on majority F1
(verbalised wins only 28.3%); RLVR is worse than RLHF on HighVar DistAlign (RLVR wins 18.0%); CoT helps RLHF models (64-72% wins);
forcing longer reasoning does not help; few-shot steering helps some datasets and hurts others. **Fine-tuned encoders on human
soft labels beat all prompted LLMs on most datasets** (Table 2, GHC Random: DeBERTa-V3 VarCorr 0.554 / DistAlign 0.115 vs best
LLM setting 0.461 / 0.135; HelpSteer2 is the exception where all methods are near zero VarCorr, encoders 0.003-0.020).
Section 7: calibration and disagreement modelling are "orthogonal": a model that predicts a 60/40 item's majority with 100%
confidence can be perfectly calibrated and capture no disagreement.

## 2. What it means for us

- **(b) Metrics to report alongside ours, for comparability.** Our jury reports JSD and Spearman of entropy
  (`aita_tree.py:shape_report`). This paper and Meister use **L1 / total variation** (DistAlign) and **Pearson of variance**
  (VarCorr). Add, post hoc from `jury.perpost.npz`: TVD = ½·L1 per post (all posts and contested); a multiclass VarCorr analogue
  = Pearson (and Spearman) of predicted vs real **Gini-Simpson index 1 − Σp²** (the multiclass p(1−p)); keep entropy Spearman
  as our primary. Also report the majority-verdict accuracy/F1 of each predictor, because the paper shows majority prediction
  and disagreement prediction come apart, and reviewers will want to see we do not buy contestedness by being worse at the verdict.
- **(a) Baselines a reviewer will expect.**
  1. **Instruct model, verbalised distribution**: prompt Olmo-3-7B-Instruct "what percentage of r/AmItheAsshole commenters would
     say NTA / YTA / ESH / NAH / INFO?", with and without CoT. Both this paper and Meister find verbalised beats sampling/log-prob
     for RLHF models, so a reviewer will say our "no prompt" and "written persona" baselines are the weakest form of the LLM
     baseline. Caveat: 7B models often fail the format (Meister Table 7: Llama-3-8B followed the verbalise format 40% of the time),
     so report the parse rate.
  2. **Instruct model, sampled verdicts** (e.g. 20-30 samples) as the "sample one model" baseline.
  3. **Supervised regressor on real distributions** (the paper's strongest baseline): e.g. ridge/logistic probe from frozen
     Olmo-3 base hidden states at the end of the post prompt to the real verdict distribution (or entropy), trained on posts in
     the TRAIN split. This is cheap and is the baseline most likely to beat us on entropy Spearman, because it is trained
     directly on the target; our claim must then be framed as "the voices get it without per-post distribution supervision, and
     additionally give who-disagrees structure" or we must beat it. Must not use eval posts.
- **(c) Failure mode: post-training collapse.** RLVR (and, per Meister, RLHF log-probs) under-represent disagreement. Our voices
  sit on the **base** model, which is the right side of this. Useful framing for the "collapse = RSI warning" goal: their
  RLVR-vs-RLHF gap is an existence proof that post-training on single-answer objectives narrows modelled disagreement. A cheap
  extra row later: the same jury metrics for Olmo-3-7B-Instruct log-probs ("no prompt", Instruct) vs base, to show the collapse on
  our own data.
- **(c) Subset design.** They evaluate VarCorr on a random subset and DistAlign on a high-variance subset, and refuse to score
  majority F1 on high-variance items. Our `contested = max(p) < 0.7` plays the HighVar role; their HighVar definition (minority
  share between 1/3 and 1/2 with >=2 dissenters) is a defensible alternative to cite if anyone asks why 0.7.
- **(e) Novelty.** Not a threat: prompted LLMs, binary tasks, no learned voices, no deferral. It supports our premise that
  disagreement modelling needs human data (their §6.3).

## 3. Before Thursday vs later

- Before Thursday (CPU, post hoc): TVD, Gini-Simpson VarCorr, majority-verdict accuracy per predictor from `jury.perpost.npz`.
  (Note: `perpost.npz` has `root`, `Q`, `Wp`, `w_verd` but not the "no prompt" and "written init prompt" distributions; those
  only live in `jury.json` aggregates.)
- Later (GPU, small): Instruct verbalised / sampled baselines; frozen-base probe regressor trained on TRAIN posts. These are the
  two baselines I would expect a reviewer to ask for first.
