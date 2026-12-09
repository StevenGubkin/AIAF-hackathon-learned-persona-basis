# Bui et al. 2025, "Mixture-of-Personas Language Models for Population Simulation" (arXiv 2504.05019, Yale/CUHK)

## 1. Summary

Task: generate synthetic text whose *population* distribution matches a human corpus (AGNews, Yelp, SST-2, IMDB). Method (MoP):
a two-level mixture over a frozen LLM (Llama3-8B-Instruct), p(y|x) = sum_k pi_k(x) sum_j Omega_kj(x) p_LM^{tau_k}(y | g_k, x_j, y_j, x)
(Eq. 4): k indexes 100 written persona descriptions, j indexes 1,000 real exemplars placed in context. Personas are synthesised
by k-means (k=100) of *records* (not people; they assume no person ids) in all-mpnet-base-v2 space, then an LLM summarises each cluster
into a description. Only the gates are trained (linear maps on sentence embeddings, softmax of x.g_k, so weights are **input-dependent**),
plus a per-persona temperature tau_k, by maximum likelihood with top-M=4 sparse gating and masking the target from the exemplar pool.
Evaluation is population-level only: FID, MAUVE and a "KL Cosine" diversity histogram in sentence-embedding space, on 5,000 generated
samples, plus downstream classifier F1. Headline (Table 1): MoP FID 0.951 vs best baseline 1.980 on AGNews; MAUVE 0.871 vs 0.767.
Ablations (Table 4, AGNews): without exemplars FID 3.694 (vs 0.951), without the persona synthesiser (GPT-4 generic personas) 1.674,
random persona choice 1.814. More personas (20 -> 200) and more exemplars help; exemplars saturate at ~2,000 (Fig. 4, values only in
the figure, not verified). Mixing L=2 personas in one prompt helps slightly, L=4/8 hurts (Table 5).

## 2. What it means for us

**Mixture weighting (d, c) - the main point for `aita_tree.py jury`.** MoP makes the mixing weights a function of the input (their
footnote: art-house films attract critics, action films casual viewers). Our juries use **fixed** weights (`heldout_verdict_share`,
`tree_people_share`, equal). On AITA the *set of people who comment* varies by post (topic, time of day, how far the post spread).
So a mismatch between jury and the real per-post distribution can come from the weights, not the voices, and that confound also hits
the entropy/contestedness metrics. A cheap, non-circular diagnostic: an **oracle-composition jury** on eval posts, with per-post
weights = the share of that post's regular commenters in each leaf (tree people via `owner`, held-out people via `final_pick`;
posts are split by hash, so these are their `eval`-split comments, the same comments that build the `regulars_only` target).
Compare it against the `regulars_only` target, where the population matches. If the oracle-weight jury matches shape much better than the
fixed-weight jury, the voices are fine and the weights are the bottleneck. A learned gate (MoP-style) would fix weights on fit posts,
but it can learn to reproduce the real distribution from the post alone and so blurs "voices disagree" with "the gate predicts the
crowd"; keep it out of the headline.

**Cheap-diversity control (a).** MoP's ablation says real *exemplars* in context drive almost all the alignment (FID 3.69 -> 0.95),
far more than written persona descriptions. That makes our `WRITTEN_PERSONAS` jury a weak strawman. A stronger training-free
control: a jury of L voices, each = root prompt + a few real comments from one random training person (or from one leaf's people)
in context. If trained leaves don't beat that on the shape metrics, the training step isn't earning its cost. Later, not Thursday.

**Per-voice temperature (c).** MoP learns tau_k per persona. Our between-voice MI and `within` entropy depend on each leaf's
calibration; a leaf that is merely over/under-confident changes `mean_between_voice_MI` and `H_mix`. Rank metrics (Spearman of H) are
not invariant to per-leaf temperature either. A post-hoc check: fit one temperature per leaf on fit posts' real verdicts and see
whether the shape conclusions survive.

**Novelty (e).** MoP is a population-level mixture of persona-prompted LM agents; it is not per-person, has no notion of
disagreement structure, uses records not people, and evaluates only text-distribution similarity. It doesn't undercut our
claims; it is prior art for "arithmetic mixture of personas with learned (input-dependent) weights fit by likelihood", which
overlaps `persona_basis.py`'s uniform mixture NLL and its fitted mixture weights.

**Metrics (b).** FID/MAUVE in embedding space are for generated text; we score likelihoods and verdict distributions, so we
don't need them. Possibly useful later for the reasons text from `sample`-style generations.

## 3. Before Thursday vs later

- Before: no change to the run. When reading `jury.log`, keep in mind that fixed weights are a confound for JSD to all commenters.
- Soon after (CPU, from `jury.perpost.npz` + held-out routing + corpus): oracle-composition jury; per-leaf temperature check.
- Later: exemplar-in-context jury as the cheap-diversity control.
