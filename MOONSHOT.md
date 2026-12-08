# Moonshot: a model factored into people, governed by a jury of real voices

Status: motivation and research direction (2026-12-08). Not a plan of record: `ROADMAP.md` / `PLAN.md` say what is in scope now.
The ladder at the end says which rungs we can climb with this repo and which need a frontier budget.

## The idea in one paragraph

Today's language models learn from text written by millions of distinct people, then blend them into one anonymous voice;
post-training then picks a narrow region of that blend. Instead, build the factorization by people **into the architecture**: a
shared trunk (say the first ~80% of layers) that learns language and the world, and on top of it **separate heads** (the last
~20%) for clusters of real authors, with small per-author adapters below that. The model's "agents" are then explicit,
inspectable combinations of real human voices, each trained on auditable data. When such a system has to decide something that
matters, for example **which data a self-improving model may train on next**, it does not ask one voice. It asks a jury of
genuinely different voices and reports the **spread** of their judgments, escalating to humans when they disagree.

## Why it would matter for alignment

1. **One voice fails in one direction.** A single post-trained judge has one set of blind spots, and anything that games it
   games everything. Diverse judges only help if their mistakes are independent, and today they are not:
   - in our pilot, 16 soft-prompt personas on one base model made mistakes correlated at **0.87-0.96** (about 1.1 effective
     voters; `experiments/2026-12-08_1025_fixed-basis-fit-and-vote`);
   - across 350+ different LLMs, models agree on 60% of the items where both err, and more capable models err more alike
     ([Kim et al., ICML 2025](https://arxiv.org/abs/2506.07962));
   - nine frontier judges carry about two independent votes ([Nine Judges, Two Effective Votes](https://huggingface.co/papers/2605.29800);
     also [Agreement Overstates Evidence](https://arxiv.org/pdf/2609.22512)).
   The bet: **diversity has to be built into the parameters, from real human variation, not prompted on top of one network.**
2. **Auditability per voice.** Each head is trained on a known set of authors. "Which voices approved this, and what did those
   voices learn from?" becomes a question with an answer.
3. **Calibrated disagreement.** Humans disagree on hard cases. A jury whose spread matches real human spread knows when a case
   is contested, the moment to stop and ask a person. That is pluralistic alignment in the distributional sense
   ([Sorensen et al., ICML 2024](https://arxiv.org/abs/2402.05070)), applied to oversight.
4. **A target for the "persona basis" question.** If useful agents are combinations of people, then the space of competent
   personas has coordinates, and the orthogonal basis this repo set out to learn is something the architecture exposes, not
   something we fit after the fact to a frozen model.

## What exists (checked at abstract level unless marked)

| Piece | Prior work | What it does not do |
|---|---|---|
| Cluster data, train an expert per cluster | [c-BTM](https://arxiv.org/abs/2303.14177) (Gururangan et al. 2023: balanced k-means, one expert LM per cluster, sparse ensemble); [Branch-Train-Merge](https://arxiv.org/pdf/2208.03306.pdf); [BTX](https://arxiv.org/abs/2403.07816) (experts merged into MoE); [DEMix](https://arxiv.org/abs/2108.05036) (per-domain FFN experts) | Clusters are topics/domains, built for efficiency; no people, no judges |
| Condition pretraining on source | [MeCo](https://arxiv.org/abs/2501.01956) (URL prefix for 90% of pretraining: 33% less data, steerable); [follow-up](https://arxiv.org/pdf/2505.16570v2) (only URLs help). From memory: CTRL (2019) control codes; Korbak et al. 2023 conditional pretraining | Sources are sites, not authors; one shared network |
| One module per user | [OPPU](https://arxiv.org/abs/2402.04401) (one LoRA per user; strong on LaMP); critiques: storage and overfitting per user ([PLUME](https://arxiv.org/pdf/2609.04715)); cluster-level adaptation ([CARD](https://arxiv.org/pdf/2601.06352)). From memory: Li et al. 2016 speaker embeddings | Personalisation for one user's benefit; no jury, no basis |
| Model individual annotators, vote as a jury | [Jury Learning](https://arxiv.org/pdf/2202.02950) (Gordon et al. CHI 2022) | Small classifiers on toxicity; jurors are IDs, not a basis of people; not guarding a training loop |
| Simulate specific people | [Generative agents of 1,052 people](https://arxiv.org/abs/2411.10109) (interviews; 85% of test-retest accuracy on the GSS) | Prompting a frontier model; no parameters per person |
| Match the spread of human opinion | [Distributional alignment benchmark](https://arxiv.org/abs/2411.05403) (Meister et al. NAACL 2025); [Pluralistic Moral Gap](https://arxiv.org/pdf/2507.17216) (AITA: models match humans only on consensus cases) | Persona prompts on one model; the spread is not built in |
| Shared-trunk ensembles | Deep Sub-Ensembles, multi-head ensembles ([1910.08168](https://arxiv.org/pdf/1910.08168), [2107.04369](https://arxiv.org/abs/2107.04369)); a case study that shared-trunk members cannot express uncertainty the trunk lacks ([2611.02699](https://arxiv.org/pdf/2611.02699)) | Not language, not people; it is the warning for our design |

**What we have not found:** the whole package: people-factored heads on a shared trunk, learned as a basis of the space of
competent people, used as a jury whose disagreement is calibrated to real human disagreement, to gate what a self-improving system
trains on. This is a search of a few hours, not a systematic review; treat novelty as provisional.

## Architecture sketch (flat version; the tree version below is preferred)

- **Trunk:** first ~80% of layers, trained on everything (possibly with metadata conditioning, MeCo-style).
- **Cluster heads:** last ~20% of layers, one per cluster of authors. The number of clusters follows from the data: a head needs
  roughly 20 tokens per parameter, so clusters ≈ total tokens / (20 × head size); 10T tokens and 10B-parameter heads gives ~50.
- **Per-author adapters:** low-rank, on top of the cluster head, for authors with enough text; "unknown author" and
  cluster-level identities for the long tail (most web text has no reliable author).
- **Clustering = k-means with heads as centroids:** start from cheap clusters (soft-prompt k-means, see below), train heads,
  reassign each author to the head that predicts them best, repeat (c-BTM's recipe, with people instead of topics).
- **Agents:** convex combinations of heads (geometric mixtures of their outputs), staying inside the hull of vetted voices.
- **Decisions:** the jury's distribution of verdicts, with an escalation rule on its spread.

## Tree-structured version (preferred over flat clusters)

Instead of one split into flat clusters, grow a **tree of people** and let the layers specialise down it: the root owns the first
block of layers, each split owns the next block, leaves own the last few layers or an adapter.

- **Depth-matched budget.** Each node's parameters follow its data: the root sees everything and gets most layers; a split near
  the top halves or quarters the data and gets the next block; leaves, with the least data, get the fewest parameters. No single
  cluster count has to fit the whole data budget, and every node is trained about as well as its data allows.
- **Built by divisive clustering:** train the trunk, split the people with the most unexplained gain (bisecting k-means, heads as
  centroids), train the branches, recurse; reassign people among leaves by full-path likelihood (EM over leaves) so early splits
  are not locked in.
- **A falsifiable prediction about independence.** Two voices share every layer above their last common ancestor, so **their
  error correlation should fall with tree distance**: siblings nearly identical, voices across the root sharing only the trunk.
  The correlation left between the most distant voices measures what the shared trunk costs (objection 1 below). It also says how
  to pick a jury: take voices from distant branches.
- **Cheaper juries.** Voices reuse computation up to their branch point: one trunk pass, then a fan-out.
- **The doubt: human variation is partly cross-cutting** (politics, age, temperament, style vary somewhat independently). A tree
  must copy a cross-cutting trait into every branch that has it. Convex blends of leaves recover some of this; the real test is
  **tree vs flat clusters vs a factorial design** (separate adapters per axis, added) at equal parameter count.
- **Which layers specialise first is open.** Coarse-early / fine-late fits "style is near the surface", but judgment and values
  may live mid-network. Where to branch can itself be learned. Related, from memory and unverified: branched multi-task networks
  (Vandenhende et al. 2019, "learning where to branch"), hierarchical mixtures of experts (Jordan & Jacobs 1994).

## Objections we take seriously

1. **The trunk is shared.** Whatever the trunk gets wrong, every head inherits; the shared-trunk ensemble literature says spread
   cannot show uncertainty the trunk does not carry. How deep the split must be is the central empirical question (rungs 2a-2b).
2. **Combinations of people may not reach capable agents.** Mixtures of our 16 base-model personas closed only ~5% of the gap to
   Instruct. If capable agents need RL on top, they leave the hull and auditability weakens. For *judging* this may matter less
   than for *acting*.
3. **Spread may be falsely narrow** in exactly the cases that matter (see 1). Measure it against real human spread.
4. **Safe voices do not guarantee a safe combination**: geometric mixing is non-linear in behaviour.
5. **Data reality:** authors are a long tail; much text is anonymous.
6. **Dual use and privacy:** per-author models are impersonation and deanonymisation tools. Rule for this project: per-person
   parameters are never published or shared; only cluster-level voices and aggregates leave the machine.

## The ladder

Each rung has a kill criterion; a negative result at a low rung is informative about the ones above.

| Rung | What | Where | Key measurement | Continue if |
|---|---|---|---|---|
| 0 (done) | Soft-prompt personas on frozen Olmo-3 7B, diversity term on short human replies | this repo | voting error correlation | **failed**: 0.87-0.96, diversity hurt slightly |
| 1 | AITA people (Reddit dump, 2019-2024): per-person soft prompts (ceiling), k-means then convex blends (archetypes) on frozen Olmo-3 7B | this repo + B200s | gain over the corpus-average persona vs N on held-out people; jury spread vs real verdict spread on held-out posts | the gain keeps rising with N and the spread tracks human spread better than prompted personas |
| 2a | **Split-depth sweep:** same flat clusters, each given a soft prompt / LoRA on late layers / full last 20% / full last 50% | B200s, hours per arm | error correlation, spread vs human spread, per-head competence, as a function of depth | some depth decorrelates judgment without losing competence |
| 2b | **Tree vs flat vs factorial** at equal parameters, e.g. Olmo-3 7B: layers 24-27 split 4 ways (broad groups), layers 28-31 into 16 leaves (LoRA, thinner data) | B200s | held-out gain; error correlation vs tree distance; spread vs human spread | correlation falls with tree distance, and the tree matches or beats flat at equal parameters |
| 3 | Small model (~1B) pretrained from scratch with a trunk and people-factored heads | weeks of a small cluster | rung-2 metrics + general capability vs a dense model at equal compute | heads stay diverse and the model is not much worse |
| 4 | Frontier scale, jury gating a training loop (ROADMAP Phase 4 with these voices) | frontier lab | planted-flaw rejection, escalation precision, robustness to a gamed judge | n/a |

Rungs 1-2b are within this repo's means. Rungs 2a-2b go past the current Phase 1 scope (it trains weights) and needs the project
owner's go. ROADMAP's containment rules apply throughout.

## Measurements that make the claim falsifiable

- **Coverage of people:** held-out gain over the corpus-average persona, as a function of the number of voices (does it saturate?).
- **Independence:** within-class shared-mistake correlation and N_eff (as in `vote`).
- **Calibrated disagreement:** for held-out AITA posts, divergence (e.g. Jensen-Shannon) between the jury's verdict distribution
  and the real distribution over all commenters (Scruples-style label counts).
- **Competence:** each voice's agreement with its own cluster's real verdicts.
- **Oversight value:** planted-flaw rejection and escalation precision (the existing `items` / `vote` pipeline).
