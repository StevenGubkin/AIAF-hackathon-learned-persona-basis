# Crowd-Calibrator (Khurana, Nalisnick, Fokkens, Swayamdipta; COLM 2024, arXiv 2408.14141)

## 1. Summary

Selective prediction (abstention) for subjective tasks. A base classifier (RoBERTa-large trained on majority-vote labels,
`m_maj`) is gated by a "crowd estimator": small MLPs on the base model's [CLS] state, either one per individual annotator
(hate speech: annotators with >2000 labels from Gab Hate Corpus / DGHS, aggregated by label distribution, averaged confidence or
"weighted scoring") or one regressor onto ChaosNLI's 100-annotation soft labels (NLI). The abstention score is a distance
(KL / JSD / TVD) between the estimated crowd distribution and the base model's softmax, optionally **plus the base model's
entropy ("+E")**; abstain above a threshold. Metrics: coverage at fixed accuracy (Cov@Acc), area under the accuracy-coverage
curve (AUC, Geifman & El-Yaniv), AUROC of the gate for correct-vs-incorrect, area under coverage-Brier (AUBS).
Headline numbers: in-domain hate speech it only ties MaxProb (best AUC 0.9290 vs MaxProb 0.9302; AUROC 0.7790 vs 0.7807;
Table 1). On ChaosNLI test (312 items) TVD+E beats MaxProb: AUC 0.8579 vs 0.8114, AUROC 0.7557 vs 0.6720, Cov@Acc=0.9 0.3558 vs
0.0846 (Table 3). Out of domain it wins modestly (e.g. HateCheck AUC 0.7256 vs 0.5702, Table 2). Section 2: training on soft
labels from 3-5 annotators barely changed calibration and did *not* make confidence track disagreement (Fig. 3); they conclude
~100 annotations per item are needed to model a crowd. Appendix A: GPT-4 verbalised confidence was far worse than RoBERTa MaxProb
(AUC 0.8320 verbal, 0.8756 log-prob, vs 0.9302; Table 6); Llama-2-7B-chat refused the task. Entropy added to the distance
helped in almost all settings ("it prevents the model from making decisions when both model and crowd are uncertain").

## 2. What it means for us

- **(e) Novelty / framing.** MOONSHOT.md already lists it as "defer when the crowd disagrees, one model". Precise difference:
  Crowd-Calibrator abstains when *the model is far from the crowd* (a proxy for "the model will be wrong vs a sampled label");
  our jury defers when *the crowd itself is predicted to be split*. Their target is correctness, ours is contestedness. Their
  per-annotator MLPs are the nearest thing to our leaves (a crowd assembled from individual-annotator models), but flat, on a
  frozen encoder, and only as a gate. Keep the claim "learned voices whose between-voice spread predicts contestedness"; do not
  claim "first to abstain using crowd disagreement".
- **(b) Evaluation to adopt: a full risk-coverage curve, not only catch rates.** `aita_tree.py:catch_rate` reports the share
  of contested posts caught at 10/20/30/50% deferral against a binary `contested = max(p) < 0.7`. A reviewer from this literature
  expects the selective-prediction view: sort posts by predicted contestedness, act on the least contested, and plot
  *risk on the posts you act on* vs coverage, with area under it (AURC). Natural risk for us (my suggestion, not theirs):
  **share of real commenters overruled** = 1 − p_real(argmax of the acting voice) on non-deferred posts. Report AURC with two
  reference lines: random deferral and the oracle that defers by true entropy. This uses the continuous real distribution and
  removes the arbitrary 0.7 threshold. All computable post hoc from `jury.perpost.npz` (`real_all`, `Q`, `w_verd`, `root`).
- **(a) Baseline a reviewer will expect: MaxProb of the root voice.** `1 − max p` of `root (one voice trained on everyone)` as
  the deferral score. We already have root entropy (`shape_report("root (one voice)", ...)`), which is nearly the same; name it
  "MaxProb / entropy baseline" in write-ups so readers map it. MaxProb was very hard to beat in their in-domain experiment.
- **(d) Method hint: combine, don't replace.** Their "+E" result says the best gate combines a disagreement signal with the base
  model's own entropy. Our `spearman_between_vs_real_H_beyond_root` is a residual-on-root test; a cleaner, reportable version is
  AUROC/AURC of a 2-feature logistic score (root entropy + between-voice MI) fitted on one half of eval posts, tested on the other,
  vs root entropy alone. That directly answers "does between-voice disagreement add to one voice's uncertainty?" in the metric
  deferral people use.
- **(c) Failure mode: few labels per item make soft targets noisy.** They needed ~100 annotations; we use `--min_verdicts 20`.
  The real per-post entropy from 20 verdicts has substantial sampling noise, which caps every Spearman/AUROC we report. We should
  report a **noise ceiling** (split each post's verdicts randomly into two halves, Spearman of entropy between halves,
  Spearman-Brown corrected) and stratify results by verdict count. NOTE: `jury.perpost.npz` stores `real_all` normalised, so raw
  counts are lost; saving the per-post verdict counts (`real_all` before normalising) would let this be done offline.
- **(a) Verbal vs log-prob confidence.** Their GPT-4 result (log-prob beat verbal) is about confidence-in-correctness, and runs
  opposite to Meister/Ni's distribution-matching results. Lesson: report both elicitation methods for an Instruct baseline rather
  than assuming one.

## 3. Before Thursday vs later

- Before Thursday (CPU, post hoc on `jury.perpost.npz`, no code change to the run needed): AURC / risk-coverage with random and
  oracle lines; MaxProb-of-root baseline under that name; fit-half/test-half 2-feature gate vs root alone.
- Before the run if a one-line change is still allowed: save raw verdict counts per post in `jury.perpost.npz` (needed for the
  noise ceiling). Otherwise compute counts again from the private corpus later.
- Later: nothing else from this paper needs GPU.
