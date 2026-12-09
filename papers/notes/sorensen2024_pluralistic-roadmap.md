# Sorensen et al. 2024, "Position: A Roadmap to Pluralistic Alignment" (ICML 2024, arXiv 2402.05070)

## 1. Summary

Position paper. Defines three kinds of pluralistic *model* (Sec. 3): **Overton** (a response, or response set, contains all reasonable
answers in the "Overton window"); **steerable** (the model can be faithfully steered to a given attribute/perspective); **distributional**
(for prompt x the model gives response y as often as reference population G does, i.e. it is calibrated to G; measured with JS
divergence, KL, Wasserstein, or accuracy/tetrachoric correlation). And three kinds of *benchmark* (Sec. 4): **multi-objective**
(Pareto over several objectives), **trade-off steerable** (can be steered to arbitrary trade-offs at inference), **jury-pluralistic**
(model each juror's utility j_i(x,y) explicitly and combine with a welfare function w; they give the alpha-fair family from
utilitarian alpha=0 to Rawlsian max-min alpha->inf; Gordon et al.'s Jury Learning is the cited implementation). Sec. 5 hypothesis:
current alignment reduces distributional pluralism; cross-entropy pretraining should learn population proportions (with caveats
about multiple epochs), alignment has no such property. Table 1 (their own experiment, JS *distance*, lower = closer to humans,
averaged over 5 prompts): pre-aligned models are closer in almost every cell, e.g. GlobalOpinionQA-Japan LLaMA 0.40 vs Alpaca 0.45 /
Tulu 0.54; LLaMA2-7B 0.47 vs 0.57; LLaMA2-13B 0.40 vs 0.55; Gemma-7B 0.33 vs 0.51; MPI personality LLaMA2-13B 0.42 vs 0.46, Gemma
0.29 vs 0.56; the exception is GPT-3 on MPI (0.60 vs 0.44), which they distrust because of unclear model provenance. Limitations they
name: distributional pluralism is proportional, so a frequent but harmful opinion gets output in proportion; it needs a chosen
target population; juror functions need much data per juror (mitigate by grouping); majoritarian welfare risks tyranny of the majority.

## 2. Where our project sits, and what it means for us

- **Placement in the taxonomy.**
  - *The chorus / jury test is distributional pluralism*, with target population G = AITA commenters 2023-24 (two variants: regulars
    only, all commenters; `jury` already reports both). `jury`'s JSD against the real verdict distribution is exactly their recommended
    metric.
  - *Each leaf is a steerable-pluralism handle*: "answer as leaf k" is steering by soft prompt; routing a held-out person to a leaf is
    steering by who you are. The held-out-people coverage curve is a steerability measurement.
  - *The spokesperson that shows the distribution* is Overton-flavoured (present the spectrum), but anchored to measured shares
    rather than to a designer's notion of "reasonable", which sidesteps their Overton-window-definition problem.
  - *The jury-as-gate (ROADMAP Phase 4, `vote` in persona_basis.py)* is a jury-pluralistic setup with a learned jury. Our veto-k rule
    in `vote_summary` is a max-min (alpha -> inf) welfare choice; majority vote is utilitarian. Say which alpha we use and why.
  - *What the taxonomy has no slot for*: predicting the **shape** of disagreement per item (consensus vs contested) and **abstaining /
    deferring to humans** when it is contested. Distributional pluralism asks for calibration of the answer distribution; it does not
    ask that the system *act differently* on high-entropy items. Our headline (contestedness prediction + deferral) is best framed as
    "distributional pluralism used as a meta-signal for when not to act". Provisional novelty framing; check Crowd-Calibrator and
    Meister et al. notes for overlap.
- **(a) Baseline we must beat: the base model itself.** Their Table 1 and the cross-entropy argument say the pre-aligned model is
  already the most distributionally pluralistic thing around. Our `no prompt` (base Olmo-3) and `root` (one voice on everyone, trained
  by likelihood on all commenters' comments, i.e. soft labels) baselines are therefore strong on JSD and possibly on entropy; the tree's
  value must show in the *beyond-root* metrics (`spearman_between_vs_real_H_beyond_root`) and in real-minus-random, as the design
  already says. Expect JSD gains of the jury over the root to be small; do not oversell them.
- **(c) Report convention.** They report JS *distance* (sqrt of divergence, log base unspecified in the text I read); `aita_tree.jsd`
  returns JS *divergence* in nats. Numbers are not comparable across papers unless converted; state "JSD in nats" in jury.log and the
  write-up, and if comparing to Sorensen/Santurkar/Meister give sqrt(JSD / ln 2) too.
- **(c) Proportionality limitation = our "Lang leaf" discussion.** Their warning is the same as MOONSHOT's no-oracle section; cite it.
  It also argues the deferral rule should not be "follow the majority leaf" on contested items.
- **(c) Target population.** "Who is G?" AITA regulars with >= 50 verdicts are a skewed slice of Reddit, which is a skewed slice of
  people. Write that the chorus is distributionally pluralistic w.r.t. AITA regulars, nothing more.
- **(b) Welfare-function family for the voting experiment.** Sweep alpha (utilitarian -> max-min) in `vote_summary` as a reported
  curve instead of one veto-k; cheap, CPU, uses existing vote outputs. Low priority.

## 3. Before Thursday vs later

- Before Thursday: in the write-up, label the jury test as a distributional-pluralism evaluation with G = AITA regulars / all
  commenters; state JSD units; present `no prompt` and `root` as the strong baselines this paper predicts.
- Later: position paper / MOONSHOT framing ("distributional pluralism as a deferral signal" is the gap in this taxonomy); welfare
  sweep in `vote`.
