# What the related work means for aita-tree-v1 (2026-12-09)

Six readers, 24 papers; per-paper notes are next to this file. Numbers below are as the readers reported them; spot-check
against the PDFs before quoting in a write-up.

## 1. Noise ceiling (computed 2026-12-09, local 2023-24 corpus, CPU, aggregates only)

Requested independently by three readers (Park, SubPOP, Scruples). Eval posts with >= 20 verdicts: 13,591, median 48 verdicts.
Each post's commenters split into two random halves (5 repeats):

| Quantity | Value | Use |
|---|---|---|
| Split-half Spearman of verdict entropy | 0.767 | |
| Full-sample reliability (Spearman-Brown) | 0.868 | |
| Ceiling for rho(predicted H, real H) | ~0.93 | read `spearman_H_pred_vs_real` against this |
| Half-vs-half AUROC for contested (max share < 0.7) | 0.932 | ceiling for `auroc_contested` |
| Split-half Spearman of polarisation 4·pNTA·pYTA | 0.670 | polarisation is the noisier target |
| Half-vs-half JSD (nats) | 0.031 | full-sample floor ≈ 0.008 |
| Corpus prior (same distribution for every post) JSD | 0.127 | must beat |
| Uniform JSD | 0.284 | |
| Contested share | 0.222 | |

Corpus prior: NTA 0.638, YTA 0.269, ESH 0.036, NAH 0.027, INFO 0.030. Rocky's corpus uses a different salt, so its eval posts
differ; these statistics should transfer. Person-level ceiling: split-half r 0.74 (YTA-beyond-crowd), from the README.

## 2. Confounds and baselines to handle when the results land (CPU, from `jury.perpost.npz`)

1. **Mixing flattens** (Meister, Modular Pluralism). Jury beats root on JSD can be smoothing alone. Control: root voice with
   one temperature (and root mixed with the corpus prior) fitted on half the eval posts, scored on the other half. Same for
   the written-persona jury. Rank metrics and the real-minus-random `compare` survive this; absolute JSD claims don't.
2. **Reference rows for the JSD table:** corpus prior, uniform, majority one-hot, sampling floor. Report TVD next to JSD
   (our `jsd` is JS divergence in nats; Sorensen reports JS distance).
3. **Deferral as a risk-coverage curve** (Crowd-Calibrator): risk = share of commenters overruled on posts the machine acts
   on; random and oracle lines; root max-prob/entropy is the named "MaxProb" baseline, hard to beat in their paper. Also a
   two-feature gate: root entropy + between-voice MI.
4. **Do leaves differ only by a fixed lean?** (Petrov: a soft prompt adds a post-independent push.) Decompose `Q` into leaf,
   post and leaf×post effects; compare the interaction share, real tree vs random tree. If it's all main effect, the
   beyond-root result will be weak, and that is the explanation.
5. **Is the tree one-dimensional?** Each split is seeded on the node's own gradient PC1, which may repeat the harsh/lenient
   axis at every level (Park's "share of variance on PC1": humans 0.14, demographic simulation 0.43). Check `tree.splits.json`
   and the leaves' verdict marginals.
6. **Activation proxy:** `next_token_JSD_spread_vs_leaves_verdict_MI` is close to circular (same states, same unembedding as the
   target). The informative cells are raw cosine vs leaves' MI, and both proxies vs real entropy. The proxy cells are not
   residualised on root entropy yet.
7. **Always-NTA baseline** for held-out people (Plepi: personalisation 66-70% on unseen posts vs 71% always-NTA).
8. **Expect smaller numbers than intuition says**: random clusters do worse than one model on everything (c-BTM §7.1), so
   random-tree leaves below root is expected; shared-trunk ensembles express about half the spread of independent models
   but keep the ranking (Spearman 0.90), so `mean_H_pred_over_real_on_contested` < 1 is expected and thresholds need calibrating.

## 3. Novelty, repositioned

- **Not new:** soft prompts per data-driven cluster of real people (Li et al. 2023); spread across per-annotator models
  predicts disagreement (Davani 2022: 0.47-0.48 vs 0.38 for one softmax); "jury" (Gordon 2022); "defer when the crowd would
  disagree" (Crowd-Calibrator); tree of adapters with gradients along the path (Chronopoulou 2022); community LMs mixed for
  distributional pluralism (Modular Pluralism).
- **Still ours, lead with these:** spread BETWEEN voices predicting contestedness **beyond** the single voice's own
  uncertainty, with a within/between split (formal backing: EM-DPO Lemma 4.1 - one aggregate can't tell "all unsure" from
  "two certain camps"); a tree grown from the LM's own fit with a held-out split test and a random-groups control; held-out
  people on unseen posts; the deferral framing (no slot for it in Sorensen's taxonomy); ensemble shape as a collapse monitor.
- **Wording:** rung 1 is not tree-structured weights (children start from the parent's prompt, then train alone).

## 4. Later (needs GPU or new code)

- Trained probe on the root voice's hidden state predicting real entropy / contested (Davani's direct-disagreement model tied
  the multi-head spread; Kossen probes beat accuracy probes OOD). Needs per-post states saved.
- Olmo-3-7B-Instruct stating a verdict distribution in words (Ni, Meister: verbalised beats sampling for post-trained models).
- "Actual commenters" jury: weight leaves by who commented on that post (Mixture-of-Personas); soft routing of held-out
  people (all three expert papers: top-2+ beats top-1); global soft-EM reassignment over leaves.
- Collapse-monitor statistics: PC1 variance share, variance compression, between-item correlation (Park); default collapse vs
  steerability vs recognition (Dierking); lineage diversity on a tree (Qiu). Lock-in needs a frozen reference chorus (Qiu's
  loop condition (N-1)λ1λ2 > 1 is exactly the mirror loop).
- Possible memorisation: Olmo-3 may have seen 2023-24 threads (unverified). Real-minus-random is robust to it.
- MOONSHOT's "85% of test-retest" (Park) is from the 2024 version; the revision in `papers/` reports 0.83-0.92.
