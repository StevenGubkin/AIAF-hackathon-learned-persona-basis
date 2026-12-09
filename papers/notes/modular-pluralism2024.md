# Feng, Sorensen et al. 2024: Modular Pluralism: Pluralistic Alignment via Multi-LLM Collaboration, arXiv 2406.15951 (EMNLP 2024)

## 1. Summary

Six "community LMs" (Mistral-7B-Instruct + LoRA, 1 epoch, lr 1e-6, App. B) are fine-tuned on **predefined** corpora: left/center/right
news and left/center/right Reddit from Feng et al. 2023; optional continent-level "cultural" LMs from CultureBank. A large LLM (Llama2
7B/13B/70B, Llama3-8B, Gemma-7B, ChatGPT; base and aligned) uses their generated comments in three modes: **Overton** (summarise
all comments), **steerable** (pick the comment matching a requested attribute), **distributional** (the LLM's answer distribution is
computed separately conditioned on each community's comment, then averaged with community priors w_i; **priors are uniform by
default**, App. B). Headline claims (abstract/§1): +68.5% value coverage (Overton, NLI), +26.6% / +10.4% steerability, distributional
"at least 10.9%" better. Distributional evals: **MoralChoice** with JS distance to a *fixed* target, [1,0] for low-ambiguity and
**[0.5,0.5] for high-ambiguity scenarios** (App. B item 5), not real human distributions; **GlobalOpinionQA** JS distance to country
survey distributions, average 14.9% reduction (Table 3; e.g. Llama2-13B unaligned .329 -> .274, ChatGPT aligned .435 -> .316). The
"MoE" baseline (LLM picks one community LM) is often *worse* than vanilla (Table 2, Llama2-13B aligned 40.3 vs vanilla 44.8).
Their explanation of the MoralChoice gain (§4): aligned LLMs are over-confident and base LLMs under-confident, and conditioning on
the pool "moves both to the center". Adding an Asian or African community LM cuts JS distance for those countries by 5.2% / 6.7%
(Fig. 6) while leaving others roughly unchanged. Community LM comments are only ~51% covered in Overton outputs (Fig. 5).

**How clusters are chosen / validated:** not chosen; given by corpus source. No check that communities actually differ.
**Routing:** none per user; uniform or population-prior mixture. **How many experts:** fixed at 6 (or 6 + cultural); no sweep, no
saturation result.

## 2. What it means for us

- **(e) Novelty: supports ours.** MOONSHOT.md line 89 already names it as nearest work on the goal. Differences that hold: our voices are
  learned from real individuals and their groups are discovered (and tested) rather than given by outlet; our target is the real
  per-post verdict distribution of real commenters, not a fixed 0.5 for "ambiguous"; we test whether disagreement between voices
  predicts real disagreement beyond one voice's own uncertainty. Their MoralChoice target rewards a model for putting 0.5 on every
  hard case, which is exactly the "averaged uncertainty" we are trying to tell apart from real camps.
- **(c) Confound to guard against: mixing tempers confidence.** Most of their distributional gain is plausibly a calibration effect
  (averaging distributions raises entropy). Our jury could beat the root on JSD for the same reason. The rank metrics in
  `shape_report` (Spearman of entropy, AUROC for contested, `spearman_between_vs_real_H_beyond_root`) are largely immune, but any JSD
  claim of "jury beats root" needs a **temperature-scaled root** as baseline: fit one temperature for the root's verdict distribution
  on half the eval posts, report JSD on the other half. This is post hoc and CPU-only from `jury.perpost.npz` (it stores `root`, `Q`,
  `w_verd`, `real_all`). Do the same for the written-persona jury (`Wp`).
- **(a) Baseline we already have:** our written-persona jury (`WRITTEN_PERSONAS`, equal weights) is the prompt-only analogue of their
  community pool. Their result that the predefined-community pool beats prompting gives a reason to expect the learned tree to beat the
  written jury; if it does not, that is informative.
- **(b) Their "routing to one community" (MoE) loses to the mixture**: the same pattern as c-BTM top-1 vs top-k and Chronopoulou 1 vs
  2 paths. For the chorus/spokesperson design: the spokesperson should read the whole distribution, not pick a voice.
- **Modularity / patching** (adding a community LM fixes an under-represented group, Fig. 6) is a selling point MOONSHOT's "grow new
  leaves" update rule can cite as precedent. It also shows the failure: the pool's coverage is limited by who is in it (their gains
  are largest for the US, smallest for Nigeria, Table 3 discussion). Our AITA population is Reddit regulars; say so.

## 3. Before Thursday vs later

Before reporting Thursday's results: add the temperature-scaled root (and temperature-scaled written jury) to any JSD comparison;
it is a few lines on the saved `.perpost.npz`, no GPU. Later: cite it as the nearest prior work on the goal and contrast its
evaluation targets with ours.
