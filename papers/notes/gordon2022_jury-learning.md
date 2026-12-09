# Jury Learning (Gordon, Lam, Park, Patel, Hancock, Hashimoto, Bernstein; CHI 2022)

## 1. Summary

Toxicity classification where the practitioner specifies **whose voices** decide: a jury composition (e.g. 12 seats by
demographic group). Every annotator is modelled individually by a Deep & Cross Network recommender (annotator ID +
demographic embeddings) on top of BERTweet content embeddings, trained on Kumar et al.'s dataset (107,620 comments × 5
annotators, 17,280 annotators; 0-4 toxicity scale). At inference, many juries matching the specification are resampled, each
juror's rating predicted, and the verdict is the **median of jury means over 100 resampled juries**; the share of resampled
juries that flip gives an uncertainty readout. Extras: conditional juries (composition depends on the input) and
**counterfactual juries** (smallest composition change that flips the verdict, a quadratic program). Numbers (§6, test comments
unseen by any annotator, 5,000 comments / 24,545 annotations): per-annotator MAE 0.61 vs aggregate BERTweet baseline 0.90 vs
group-only ablation (no annotator ID) 0.81; baseline MAE varies by group (Asian 0.83, Black 1.12) while jury learning is
flatter (0.62 vs 0.65). Jury level, on 550 comments with 10 annotators used as a de-facto jury: MAE 0.27 vs 0.41 for the
aggregate model. User study (16 usable moderators): their juries had 2.9× more non-White and 31.5× more non-binary jurors than
the dataset's implicit jury and flipped 13.6% (sd 4.1%) of decisions; flipped comments were more divisive (pairwise annotator
disagreement 46.4% vs 37.2%, z = 2.89, p < .01).

## 2. What it means for us

- **(e) Novelty and vocabulary.** "Jury" of individually modelled annotators, with resampled-jury uncertainty, is theirs. Our
  differences: voices are *learned latent groups* (bisecting k-means over people in soft-prompt space, not demographic labels or
  per-ID embeddings), they are generative LM contexts producing reasons as well as verdicts, and the target is the *shape* of the
  distribution for deferral, not a practitioner-chosen verdict. Cite it for the term `jury` and for "who disagrees, not only
  how many"; do not claim the jury framing.
- **(a) Baseline: per-person model.** Their headline is that modelling *individuals* beats both the aggregate model and a
  group-only model (0.61 vs 0.81 vs 0.90). Our tree is a group-level model (leaves). A reviewer will ask: does a per-person model
  (e.g. a per-person soft-prompt offset, or the Davani/Gordon-style annotator embedding) beat routing to a leaf on held-out
  comments? Our `heldout_people.coverage_curve` (`gain_vs_root`, `gain_vs_shuffled_routing`) is the right place to put it. Not
  for Thursday; but the comparison "root < leaves < individuals?" is what their Table 1 would predict, and our answer to "why a
  tree" is the anonymity / can't-fake-spread argument in MOONSHOT.md, which should be stated explicitly.
- **(c) Failure mode they name: the ecological fallacy.** "Modelling each group as a singular representative voice, akin to
  personas" hides within-group disagreement (§8.2.2). That is exactly a leaf soft prompt. Our decomposition partly answers it:
  each leaf is a *distribution* over verdicts, so its own entropy (`mean_within_voice_H`) carries within-group spread. Report that
  within-voice entropy is non-trivial and correlates with real entropy; otherwise the critique lands.
- **(b) Metrics to borrow.**
  - **Pairwise disagreement rate** (probability two random commenters disagree = Gini-Simpson 1 − Σp²): their measure of
    divisiveness; easy to report alongside entropy (same suggestion as in the Ni note).
  - **Resampled-jury flip rate** as a deferral score: sample juries of 12 jurors from leaves by `w_verd`, each juror draws a
    verdict from its leaf's distribution, record how often the majority verdict changes. With our mixture this is a deterministic
    function of the mixture, so it adds little over entropy of the mixture; low priority.
  - **Counterfactual jury distance** (minimum weight shift that flips the verdict) as a contestedness score that depends only on
    *between-voice* disagreement (if all leaves agree, no composition flips it). Interesting as an alternative to between-voice
    MI; computable post hoc from `Q` and `w_verd` in `jury.perpost.npz` (linear program over the 8-simplex). Later.
  - **Disaggregated errors**: they insist on reporting performance per group. Our analogue: per-leaf held-out gain and per-leaf
    JSD to its own people's verdicts (MOONSHOT "competence"), so a small leaf is not badly served.
- **(c) Jury-level evaluation with few raters.** They used 10-annotator items as a de-facto jury and called it pessimistic.
  Same issue as ours with `--min_verdicts 20`: sampling noise in the target. See noise-ceiling note in crowd-calibrator2024.md.
- **(d) Conditional juries** map to item-dependent leaf weights (route each post to the voices of the people likely to comment
  on it). Not now.

## 3. Before Thursday vs later

- Before Thursday: nothing blocking. Optionally add Gini-Simpson (pairwise disagreement) to the post-hoc analysis.
- Later: per-person baseline on held-out people; counterfactual-jury distance as a deferral score; per-leaf disaggregated
  metrics in the write-up.
