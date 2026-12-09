# Continuations and ideas

The swarm and RSI-gate work is planned in `ROADMAP.md` (Phases 2-4); this file holds the broader menu of ideas.

Ordered roughly by value per effort. Everything here is a proposal, not something that has been run.

## 1. Evaluation that controls for style (highest value)

The post's main confound: writing style (em-dashes, casual register) may explain much of the likelihood gap, and it is hard
to separate from behaviour. Likelihood on free-form text will always mix the two.

- **Letter-likelihood test.** Multiple-choice dilemmas (MoralChoice-style); read the likelihood of the answer letter. Compare
  Instruct's choice distribution with the mixture's. The post found a soft context best predicted Instruct's choices on
  high-ambiguity scenarios; extend this to the learned basis. Limitation: multiple choice is narrow and unrealistic.
- **Action-level likelihood with rewording.** Score fixed pre-filled response actions, with per-persona rewordings so wording
  does not dominate. Needs care not to introduce bias.
- **Factored style/behaviour basis.** Train on pairs where the same action is expressed in several wordings; penalise any
  persona difference explained by wording alone. Give style its own small basis so the behavioural basis is not diluted.

## 2. Psychometric evaluation of the basis

Use established instruments to measure viewpoint diversity and internal coherence, read out via option likelihoods (no LLM judge).

- Candidates: Big Five inventories (IPIP-NEO / BFI; IPIP items are public domain), HEXACO, Moral Foundations Questionnaire,
  Schwartz values, Dark Triad scales, OpinionQA / GlobalOpinionQA.
- **Diversity:** how widely the basis spans the trait space; whether mixtures reproduce human population variance.
- **Coherence:** Cronbach's alpha within scales, reverse-keyed consistency, factor-structure recovery, paraphrase and
  test-retest stability. This is a principled version of the "stays a persona" constraint: gibberish contexts fail reliability.
- **Instruct in persona space:** administer the battery to Instruct and ask whether its profile lies inside the basis span while
  the token-level gap stays large. If yes, much of the gap is style. If no, stronger evidence post-training does more than mixing.
- Caveats: self-report validity for LLMs is shaky (format sensitivity, acquiescence, social desirability); these were validated
  on humans; coverage is broad traits, not deception/sycophancy/refusal, so add safety-relevant evals. Train diversity on one
  battery, evaluate on another (Goodhart).

Rationale for expecting human-like structure (user's intuition): next-token prediction rewards inferring the latent author,
so the model must represent a distribution over human viewpoints. Caveats: the useful latents may be genre/topic/register
rather than personality; Big Five structure comes from human self-report covariance; training authors are a biased sample;
questionnaires are rare in text; with short contexts the author posterior stays diffuse. Testable predictions: trait-conditioned
continuations covary like human data (watch for inflated, stereotype-driven correlations); linear probes recover author traits;
a basis learned with no psychometric supervision still recovers expected factors.

## 3. Activation-space basis

Represent each persona as a vector `v_i` added to the residual stream at layer L (`h <- h + sum_i w_i v_i`) instead of a text
or soft-prompt prefix. This is the persona-vector / steering-vector approach.

- Magnitude is a continuous coefficient (addresses the "persona present but only called forward in partial magnitude" worry).
- Not limited by what a short prefix can express (the post's soft-context ceiling applies to a single optimised *context*;
  mixtures and steering are more expressive).
- Costs: personas may be less "from pretraining"; layer choice matters (maybe one set per layer); harder to interpret
  (label via logit lens or by describing steered outputs). Add a constraint keeping steered activations in-distribution.
- Note the geometric-mixing identity already makes the final-layer version of this exact: mixing log-probs = mixing final hidden states.
- Likelihood evaluation unchanged, so numbers stay comparable.

## 4. Better diversity / assignment machinery

- **Balanced hard-EM** (Wen et al. 2022, https://arxiv.org/pdf/2209.14627): hard-assign each pool example to one persona with an
  equal-size constraint via the Hungarian algorithm. Their finding: soft-EM collapses (all components learn the same thing) and
  plain hard-EM starves components. Our current loss is soft-EM plus a diversity term, so test this as an ablation or replacement.
  Hard assignments also let you inspect and label what each persona "won".
- **DPP / log-det variants:** build the diversity matrix from per-token or per-position log-prob vectors, or a fixed probe set
  with a memory bank, so it does not depend on the batch size (currently need B >= N for full rank).
- **Behaviour-space diversity:** pairwise JS divergence between persona-conditioned next-token distributions on a fixed probe set.
- **Sparse dictionary view:** learn a dictionary of logit-space directions (SAE-like) over persona-conditioned output
  distributions, then realise each direction as a context.
- **Held-out diversity metric** to detect overfitting of the diversity term to the training batch.

## 4b. Baselines that make the claim meaningful

- **Greedy-top-N from a large basis** (upstream `phase4_bases_greedy.py`): learned N=16 vs greedy-16 from Assistant Axis (N=515). This is the
  fair test of "does learning the basis beat selecting from a big hand-built one".
- **Free soft prefix on Instruct samples** (upstream `prompt_tune_base.py`): the ceiling for a single context; a mixture of learned contexts
  can in principle exceed it.
- Petrov et al. 2023 (arXiv:2310.19698) suggest soft prompts are structurally limited, an argument for the activation-space basis in section 3.

## 5. Scientific extensions

- **Training stages.** The post found most of the gap appears at SFT and that a soft context learned from the SFT checkpoint gets
  within 0.05 nats/token of Instruct. Fit the learned basis to each checkpoint (base, SFT, DPO, RLVR) to see where
  non-persona structure enters.
- **Scaling N.** How small can N be while keeping the gap low? The post's saturation after one virtual token suggests capacity is not
  the bottleneck.
- **Cross-model transfer.** Does a basis learned on one base model, expressed in text or via nearest tokens, transfer to another family
  (Olmo, Qwen, Llama)?
- **Decoding the personas.** Logit-lens readout and nearest-token projection of each learned context; ask the base model to describe
  it; discard incoherent ones.
- **Does the basis audit anything?** The post suggests mixture fits could audit which personas contribute most to a model; test
  whether learned-basis weights flag known behavioural shifts (e.g. sycophancy fine-tunes).
- **Latent-author predictions** (see section 2): Instruct's trait variance across contexts should be much lower than the base
  model's if post-training narrows the author posterior.

## 6. Engineering

- Multi-GPU or gradient accumulation for larger batches (diversity wants B >= N).
- Proper config files and logging (wandb), seeds sweep, confidence intervals on test NLL via bootstrap over examples.

## Related work found (quick search, not a literature review)

- Qin & Eisner 2021, "Learning How to Ask: Querying LMs with Mixtures of Soft Prompts" (https://arxiv.org/abs/2104.06599):
  mixture of learned soft prompts with learned weights, for factual extraction; no persona or diversity objective.
- Bui et al. 2025, "Mixture-of-Personas Language Models for Population Simulation" (https://arxiv.org/abs/2504.05019):
  mixture of persona+exemplar prompted agents; text personas; goal is population simulation.
- Li et al. 2023, "The steerability of LLMs toward data-driven personas" (https://arxiv.org/abs/2311.04978): persona clusters in
  an embedding space of human opinions; soft-prompt steering.
- Dun et al. 2025, "Sweeping Heterogeneity with Smart MoPs"; Wang et al. 2024, "One Prompt is not Enough"
  (https://arxiv.org/abs/2407.00256): mixtures of prompts for task adaptation.
- Wen et al. 2022, "An Equal-Size Hard EM Algorithm for Diverse Dialogue Generation" (https://arxiv.org/abs/2209.14627):
  closest in the EM/collapse machinery; differs in goal (diverse generation), components (decoder adapters on T5-small) and eval.
- Per the upstream lit search (not re-verified): Venhoff et al. 2025 (arXiv:2510.07364, steering-vector components plus a router for base-vs-reasoning
  models, closest to an activation-space basis); Petrov et al. 2023 (arXiv:2310.19698); Lin et al. 2023 (URIAL, arXiv:2312.01552);
  Korbak et al. 2022 (arXiv:2205.11275); Mitchell et al. 2023 (arXiv:2310.12962); Liu et al. 2024 (arXiv:2401.08565).
- Things from memory, not searched: Andreas 2022 "Language Models as Agent Models"; janus "Simulators"; Serapio-Garcia et al. on
  personality in LLMs; Argyle et al. "Out of One, Many" (silicon sampling).

What looks new: a diversity-regularised, on-manifold persona basis learned from the base model only and then used to decompose a
post-trained model, with the leftover likelihood gap as the headline quantity. This is based on a quick search; double-check before claiming novelty.

## Novelty check for the AITA tree / chorus (2026-12-08)

Full tables and the "not found" list are in `MOONSHOT.md` ("Novelty check, 2026-12-08"). The comparisons a reviewer will expect
for the AITA jury test, in order:
- **Davani, Díaz & Prabhakaran, TACL 2022** (https://arxiv.org/abs/2110.05719): per-annotator heads; spread across heads predicts
  disagreement. Our analogue: per-leaf voices; add the comparison explicitly.
- **Scruples, AAAI 2021** (https://arxiv.org/abs/2008.09094): one model predicting AITA verdict distributions. Our root voice is
  this baseline.
- **Crowd-Calibrator, COLM 2024** (https://arxiv.org/abs/2408.14141): abstain when the crowd would disagree (one model).
- **Plepi et al., EMNLP 2022** (https://arxiv.org/abs/2210.14531): 13k individual AITA commenters modelled as annotators.
- **Li et al. 2023** (https://arxiv.org/abs/2311.04978): soft prompts per k-means cluster of real (survey) people; mechanically
  our rung 1.
- **Pluralistic Moral Gap, EACL 2026** (https://arxiv.org/abs/2507.17216): LLMs fail on contested AITA cases; natural benchmark.
- **Modular Pluralism, EMNLP 2024** (https://arxiv.org/abs/2406.15951) and **Chronopoulou et al., NAACL 2022**
  (https://arxiv.org/abs/2112.08786): nearest on the goal and on tree-structured weights.
Caution from the uncertainty literature: in seed ensembles, between-member disagreement is epistemic and entangled with aleatoric
noise. The random-groups tree (`aita_tree.py --random_groups`) is our control for that.
