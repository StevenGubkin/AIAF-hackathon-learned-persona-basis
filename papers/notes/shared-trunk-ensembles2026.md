# Singh 2026: Right Ranking, Wrong Scale (RWM / RWM-U dynamics-model reproduction; arXiv 2611.02699)

Mostly robotics (quadruped world model, offline model-based RL); only Sec. 5.2-5.3, 5.6-5.7 and App. K bear on us.

## 1. Summary

Reimplements the Robotic World Model dynamics model (bitwise-matching gradients) and tests RWM-U's ensemble-disagreement penalty
on 10 episodes of ANYmal D data (20 independent 400-step trajectories). Ensemble = one shared GRU trunk + 5 small heads; 89% of
each member's parameters identical (636,672 shared, 77,492 per head). Findings: (i) disagreement **ranks** error well (Spearman
+0.90 at h=100, released checkpoint, Sec. 5.6) but **sizes** it badly: at one step, ratio of MSE to spread-implied MSE is
174 [82, 255] for the released checkpoint, 7.6 for their shared-trunk arms, 2.6 for independently trained members (Table 3); at
h=100 one-sigma coverage 4.6% vs 68% nominal. (ii) Shared trunk: "members sharing one trunk can disagree only about what that
trunk carries" (Sec. 5.3). Pre-registered test (rule M-44, App. K): 5 independently trained full models improve the
error-to-spread factor at h=100 by 2.03x (MDE 1.45x), coverage +7.1 points; at h=100, 71% of the gain is larger spread, the rest
better accuracy; but independent members still are 5.2x overconfident (15.3% coverage). At matched capacity the gain (1.8x) is
below what the test resolves. (iii) Feeding every member the ensemble mean stops spread accumulating; per-member rollout closes
~0.72-0.75 of the log gap. (iv) Per-member sigma collapses because the loss is MSE on a sample, minimised at sigma=0. (v)
Per-horizon rescaling fitted on 9 episodes, scored on the 10th, restores 1-sigma but not 2-sigma coverage.

## 2. What it means for us

- **(c) The warning MOONSHOT.md already cites (objection 1), now with numbers.** Our soft-prompt leaves are the extreme case:
  ~100% of weights shared (only the `(K,d)` prompt differs). If 89% sharing already halves expressed spread vs independent
  models, expect our leaves' between-voice MI to *understate* real disagreement in scale. Check: `mean_H_pred_over_real_on_contested`
  in `shape_report` (ratio of predicted to real entropy on contested posts) is our scale metric; values well below 1 for the
  jury would be this effect (or Petrov's soft-prompt ceiling; the two are the same mechanism at the limit).
- **(b) Good news for our metric choice:** ranking survived where scale failed. Our headline metrics (Spearman of H, AUROC for
  contested, `defer_catch_rate` at fixed top-fraction) are all rank-based and so robust to a wrong scale. Any *absolute*
  threshold for deferral ("defer if between-MI > x") must be calibrated on held-out posts, the way they rescale per horizon on
  held-out episodes, and even then tails may stay off.
- **(c) "Ranks well" can be cheap.** They insist on comparing to a free signal (forecast step index; model's own step size).
  Our free signals: the root's own entropy (already used: `..._beyond_root`) and post length / a "yes-no-ness" style feature.
  The `beyond_root` cell is the analogue of their "disagreement beyond step size" test; keep it as the headline.
- **(c) Correlated errors.** Shared-trunk members have correlated errors by construction. We already compute
  `mean_offdiag_corr_of_pYTA_errors` and `N_eff`; expect high correlation / small N_eff and compare with the random-groups tree
  and written personas. MOONSHOT's "error correlation should fall with tree distance" is the right refinement.
- **Method lesson for rung 2a:** their independent-vs-shared contrast confounds capacity and data order; at matched capacity it
  was unresolved. When we compare soft prompt vs LoRA vs deeper splits, match trainable parameters (or report the confound).
- Weak relevance otherwise: no language, no people, one robot; the "ensemble mean fed back" issue has no analogue in the jury
  (each leaf reads the same post, no feedback), though it would if leaves ever condition on a shared generated text.

## 3. Before Thursday vs later

- Before: read `mean_H_pred_over_real_on_contested` as a scale-calibration number and expect it < 1; lead with rank metrics and
  the `beyond_root` cell. No code change.
- Later: held-out calibration of any absolute deferral threshold; parameter-matched depth sweep.
