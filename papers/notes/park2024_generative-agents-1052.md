# Park, Zou, Kamphorst et al., "AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion" (file park2024_generative-agents-1052.pdf)

Note: this PDF is a later, revised version of the 2024 arXiv paper "Generative Agent Simulations of 1,000 People" (2411.10109). It
uses Claude Opus 5.5 and GPT-4o as simulators and a fine-tuned Qwen3.5-27B. MOONSHOT.md quotes "85% of test-retest accuracy on the
GSS", which is the 2024 version's headline; the numbers below are from this PDF.

## 1. Summary

1,052 US adults gave 2-hour AI-voice interviews (American Voices Project protocol), surveys (GSS, Big Five), five economic games and
five replication experiments, then **re-took everything two weeks later**; their own retest agreement is the benchmark. Each person is
simulated from demographics, a self-written persona, survey answers, interview, or survey + interview (target item withheld).
GSS accuracy (Opus 5.5): demographic 60.4% and persona 59.7% (both about the sample's **modal-response baseline**), interview 69.4%,
survey 69.3%, combined 72.8%, vs **participants' own two-week retest 79.5%**; fine-tuned Qwen3.5-27B on others' self-reports + target
answers 75.2% (62.2% with demographics only). Big Five r: demographic 0.73, combined 0.86, retest 0.95. Economic games: no gain from
self-reports (MAE 0.27 vs 0.29; retest 0.21). Normalised accuracy (raw / own retest consistency, preregistered) is now only in SI
Table S5: GSS Opus combined 0.92, interview 0.88, demographic 0.77; GPT-4o interview 0.83, combined 0.86; Big Five Opus combined
**1.00** (raw 0.86). The main text deliberately reports "raw accuracy beside the base consistency instead ... for clearer
understanding" (SI 9.2). They also correct correlations for unreliability on both sides (polychoric 0.64 raw -> 0.74 corrected on
ordinal items, retest 0.76). They argue two-week retest is a *generous* (high) ceiling: it exceeds the GSS's own panel reliability for
108/131 items, likely partly memory (SI 9.17). **Distortions** (Table 1; demographic sim / combined sim / humans; share of gap closed):
mean bias 0.31/0.16/0, variance compression (SD ratio) 0.70/0.87/1, EMD between answer distributions 0.31/0.16/0, over-constraint
(mean |Spearman| between item pairs) 0.36/0.21/0.12, **dimensionality collapse (variance share on PC1) 0.43/0.24/0.14**, ideological
sorting 0.57/0.38/0.26, effect-size inflation 8.2x/4.9x/1x, hyper-rationality not reduced. Median 53.5% of gaps closed; fine-tuned
model 69%. Persona prompts lean toward the demographic stereotype (15.6 points) and demographic simulation agrees more with a
no-information simulation (75%) than with the person (61%).

## 2. What it means for us

**The question asked: should we report accuracy relative to a person's own split-half consistency?** Yes, but at the right level,
as a ceiling printed *beside* the raw number, not as a headline ratio. Reasons and specifics:

- **There is no per-verdict test-retest in AITA.** A person answers each post once, so Park's item-level 79.5% has no analogue for
  "does leaf k predict person i's verdict on post p". Do not invent one.
- **Two ceilings we can compute, both CPU-only, both should exist when Thursday's numbers come in:**
  1. *Post-level split-half of commenters (the important one).* `jury`'s targets are empirical verdict distributions from >= 20
     (all commenters, `--min_verdicts`) or >= 10 (regulars, `--min_regulars`) verdicts. Their entropy and the `contested = max < 0.7`
     label are noisy. Split each eval post's verdict counts at random into two halves (hypergeometric split of the counts in
     `posts.jsonl`; no identities needed), then report: Spearman of entropy(half A) vs entropy(half B), Spearman-Brown corrected to
     full size = the ceiling for `spearman_H_pred_vs_real`; AUROC of half A's entropy for half B's contested label = a ceiling-ish
     reference for `auroc_contested_by_H_pred`; JSD(half A, half B) (or JSD of the empirical distribution vs a multinomial resample) =
     the noise floor for `JSD_all`. Without this, rho(H) = 0.3 is uninterpretable: it might be 80% of the achievable or 30%. Use the
     same eval posts (`benchmark_fingerprint`) and the same bootstrap.
  2. *Person-level split-half of tendencies.* README already has it: YTA-beyond-crowd split-half r = 0.74, agree-with-majority 0.85
     (15,683 people). For "does a held-out person's routed leaf predict their tendency", the max achievable correlation with one
     observed half is about sqrt(reliability of that half); report raw r beside it, and a disattenuated r if wanted, as Park does.
- **(c) Don't headline a ratio.** Park's own SI shows why: per-person normalisation with a noisy denominator saturates (Big Five Opus
  normalised 1.00 for raw 0.86 vs retest 0.95), and the authors moved the ratio out of the main text. Same risk for us with small
  contested subsets.
- **(a) Baseline: the modal/base-rate predictor.** Park's demographic and persona simulations only matched the modal-response
  baseline. `jury` has no constant base-rate baseline (the training-set marginal verdict distribution predicted for every post). Add it
  to the JSD table in analysis; it is the number the `written-persona jury` and `no prompt` must beat to mean anything. (Entropy-rank
  metrics are undefined for a constant, which is fine.)
- **(b) Distortion battery = ready-made collapse-monitor statistics.** Park's cross-item distortions are exactly "collapse toward one
  voice / one dimension" measures and come with human reference values:
  - *Dimensionality collapse*: share of variance on PC1 of the voices x posts matrix of logit p(YTA) (or full verdict vectors),
    weighted by leaf share; compare to the same statistic for real people's per-person tendency vectors (YTA/ESH/NAH/INFO-beyond-crowd
    rates). A chorus whose leaves differ along one axis only is "collapsed" even if spread is large. **Design warning:** our tree splits
    each node at the median of the *first* PC of per-person gradients, so a one-axis (harsh vs lenient) factorisation is the default
    outcome; check whether different splits use different directions before claiming the tree captures more than one dimension.
  - *Variance compression*: SD across posts of predicted entropy / SD of real entropy (we have `mean_H_pred_over_real_on_contested`,
    a location version; add the SD ratio).
  - *Over-constraint / ideological sorting*: correlation between leaves' verdicts across posts (we have error correlation and N_eff;
    keep them in the monitor).
  For the RSI monitor, track these on the frozen benchmark per checkpoint: PC1 share rising, SD ratio falling, N_eff falling.
- **(c) Stereotype / non-individuation test is a cheap diagnostic for the written-persona baseline and the leaves.** Park: persona
  prompts agree more with a generic simulation than with the person. Analogue: does a held-out person's routed leaf agree more with the
  root's verdicts than with the person's own? If yes, the leaf is not individuating. Overlaps with the existing coverage curve (own leaf
  vs root on held-out people) but phrased as an agreement rate it is easier to read.
- **(d)/(e) Supports learning from people's own text.** Fine-tuning on demographics alone gave 62.2% vs 75.2% with rich self-reports:
  per-group parameters only help when grounded in the people's own words. Consistent with our soft prompts trained on commenters'
  comments rather than written descriptions. No novelty threat: prompting/fine-tuning a frontier model per person, not a tree of voices,
  and nothing about disagreement shape.
- **Privacy echo:** they keep per-person agents behind access control; our rule (per-person parameters never shared) matches.

## 3. Before Thursday vs later

- **Before Thursday (CPU, minutes, analysis only, does not touch the pending run):** compute the post-level split-half commenter
  ceiling (Spearman-Brown corrected rho(H), AUROC reference, JSD noise floor) and the constant base-rate JSD baseline on the same eval
  posts, so that Thursday's `jury.log` numbers can be read against "how well do half the humans predict the other half". This is the
  single most useful thing from my four papers for Thursday.
- Later: PC1-share / SD-ratio / N_eff as monitor statistics with human reference values; check split directions in `tree.splits.json`
  for one-dimensional collapse; update MOONSHOT's "85%" citation to the version actually in papers/.
