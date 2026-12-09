# Moonshot: a model factored into people, governed by a jury of real voices

Status: motivation and research direction (2026-12-08). Not a plan of record: `ROADMAP.md` / `PLAN.md` say what is in scope now.
The ladder at the end says which rungs we can climb with this repo and which need a frontier budget.

**Update (2026-12-08, late): the aim is the *shape* of the distribution, more than voting.** Talking to one model is a point
estimate. The project owner wants every answer to come with the distribution of human perspectives behind it: tight and unimodal
means consensus, so the machine may act; wide or multimodal means no consensus, so the case goes to a deliberative body of humans.
Collapse of that distribution toward one voice is the warning sign for self-improving systems ("down that path lies dictatorship,
AI god"). The sections "Chorus and spokesperson" and "Mirror and monitor" below develop this; the jury-as-voter framing that
follows is kept as one use of the same machinery.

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
| Simulate specific people | [Generative agents of 1,052 people](https://arxiv.org/abs/2411.10109) (interviews; 85% of test-retest accuracy on the GSS in the 2024 version; the revision reports 0.83-0.92 normalised) | Prompting a frontier model; no parameters per person |
| Match the spread of human opinion | [Distributional alignment benchmark](https://arxiv.org/abs/2411.05403) (Meister et al. NAACL 2025); [Pluralistic Moral Gap](https://arxiv.org/pdf/2507.17216) (AITA: models match humans only on consensus cases) | Persona prompts on one model; the spread is not built in |
| Shared-trunk ensembles | Deep Sub-Ensembles, multi-head ensembles ([1910.08168](https://arxiv.org/pdf/1910.08168), [2107.04369](https://arxiv.org/abs/2107.04369)); a case study that shared-trunk members cannot express uncertainty the trunk lacks ([2611.02699](https://arxiv.org/pdf/2611.02699)) | Not language, not people; it is the warning for our design |

**What we have not found:** the whole package: people-factored heads on a shared trunk, learned as a basis of the space of
competent people, used as a jury whose disagreement is calibrated to real human disagreement, to gate what a self-improving system
trains on. This is a search of a few hours, not a systematic review; treat novelty as provisional.

### Novelty check, 2026-12-08 (three targeted searches; citations verified on their abstract pages)

| Piece | Closest prior work | Difference from ours |
|---|---|---|
| Tree of weights, gradients only along the root-to-leaf path | [Chronopoulou, Peters & Dodge, NAACL 2022](https://arxiv.org/abs/2112.08786): tree of adapters on frozen GPT-2, a domain trains only its path | Leaves are websites; tree fixed in advance, not grown from the model's fit; no people |
| Shared shallow layers, specialised deep layers over a hierarchy | [FedTreeLoRA, ICML 2026](https://arxiv.org/abs/2603.13282) (federated LoRA, sharing depth by client similarity); [PROPER 2025](https://arxiv.org/abs/2503.01303) (population, group LoRA experts, per-user LoRA) | Personalisation, not representing a distribution of views |
| Ensemble of community LMs for opinion distributions | [Modular Pluralism, EMNLP 2024](https://arxiv.org/abs/2406.15951) (6 community LoRAs mixed with population weights); [CommunityLM, COLING 2022](https://arxiv.org/abs/2209.07065); [SubPOP, ACL 2025](https://arxiv.org/abs/2502.16761) (one conditioned model) | Few, flat, predefined communities |
| Latent user types found by model fit (EM) | [EM-DPO 2024](https://arxiv.org/abs/2405.15065); [MaxMin-RLHF, ICML 2024](https://arxiv.org/abs/2402.08925) | Flat; preference labels, not authored text; merged back into one policy |
| Soft prompts per cluster of real people on a frozen LLM | [Li et al. 2023](https://arxiv.org/abs/2311.04978) (survey respondents, k-means, prompt tuning) | Survey data; predicts individuals, not disagreement |
| Spread across per-annotator models predicts human disagreement | [Davani, Díaz & Prabhakaran, TACL 2022](https://arxiv.org/abs/2110.05719) (one head per annotator) | Individual heads, small encoder, no deferral, no between-vs-within decomposition |
| Individual AITA commenters as annotators | [Plepi et al., EMNLP 2022](https://arxiv.org/abs/2210.14531) (13k commenters, 210k verdicts) | Predicts each person's verdict, not contestedness |
| AITA verdict distributions | [Scruples, AAAI 2021](https://arxiv.org/abs/2008.09094); [Pluralistic Moral Gap, EACL 2026](https://arxiv.org/abs/2507.17216) | One model; written value profiles |
| Defer when the crowd disagrees | [Crowd-Calibrator, COLM 2024](https://arxiv.org/abs/2408.14141) | One model |
| Perspective collapse during training | [Dierking et al. 2026](https://arxiv.org/abs/2610.02614) (stance collapse across checkpoints of one post-training run; a matching objective) | One run; used as a training objective, not an outside monitor |
| Lock-in through human-AI feedback | [Qiu et al., "The Lock-in Hypothesis", ICML 2025](https://arxiv.org/abs/2506.06166) (diversity drops in WildChat after GPT releases); [ProgressGym](https://arxiv.org/abs/2406.20087) | Not a monitor of a training loop; no ensemble of real voices |
| Collapse and homogenisation in general | [Shumailov et al., Nature 2024](https://www.nature.com/articles/s41586-024-07566-y); [Kirk et al., ICLR 2024](https://arxiv.org/abs/2310.06452); [Generative Monoculture](https://arxiv.org/abs/2407.02209); [Hodel & West 2025](https://arxiv.org/abs/2512.15011) (diversity across models slows knowledge collapse) | Lexical or knowledge diversity, not perspectives anchored to real human disagreement |

**Not found (provisional; targeted searches, not a systematic review):**
1. A tree grown by EM over thousands of real authors from their own text, with weights shared along the tree, kept as an
   explicit ensemble of voices (not merged into one policy).
2. Splitting the ensemble's spread into each voice's own uncertainty and disagreement *between* voices, tested against one
   voice trained on everyone and against a random-groups tree. A known caution: in seed ensembles the between-member term is
   epistemic and entangled with aleatoric noise. The random-groups tree is our answer: its voices differ only through training
   noise, so real-minus-random between-voice spread measures disagreement due to real differences between people.
3. Predicting the *shape* of the distribution per case (one peak or several) and deferring contested cases to humans with
   learned real voices. The shape target specifically was not searched; check before claiming.
4. Collapse of perspectives against frozen real human disagreement, monitored from outside a self-training loop and never
   optimised against, as an RSI tripwire. A claim would need the tripwire to fire before capability or lexical-diversity signals.

Suggested framing: "Chronopoulou-style hierarchical adapters, with the hierarchy learned by EM over real authors, used for
distributional pluralism"; nearest work on the goal: Modular Pluralism; on the clustering: EM-DPO; on the evaluation: Davani.
Expected reviewer reading: "Davani + Li + Crowd-Calibrator on Scruples-style data"; compare against those three directly.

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

## Chorus and spokesperson (2026-12-08 discussion)

"Embrace the shoggoth instead of talking to one face": make the model's many voices explicit, and give people one voice to talk to
that is a summary of them, with the distribution behind it always available.

- **Chorus:** trunk plus tree of leaves (above), leaves of at least thousands of people each (anonymity, and enough data that a
  leaf does not just collapse onto its parent).
- **Spokesperson** (superseded 2026-12-09 by "the assistant as one leaf", below; kept for the record): an instruct voice for
  conversation, trained to be helpful and harmless. On questions of *judgment* it
  consults the chorus, and every answer carries: how contested the question is, which leaves it sided with, and how far its answer
  departs from the chorus's centre. Post-training that privileges one view stops being invisible inside the weights and becomes a
  logged departure.
- **The chorus answers in its own words** (verdict and reasons, as in the AITA jury test), not only through activations the
  spokesperson reads. Otherwise the spokesperson can learn to ignore it and nothing shows that it did.
- **Judgment, not competence.** Leaves model how people write; their "distribution" on code or on long agentic tasks is noise.
  Which questions go to the chorus is itself a decision, and it is logged.
- **Cost.** Training costs about as much as a dense model (each token takes one root-to-leaf path, like MoE with routing by author;
  branching the last 20% of layers into 64 leaves is ~14x the parameters). **Reading** a shared prompt through every leaf costs
  ~1 + 0.2N passes (trunk once, then N branches). **Generating** a full answer from every leaf costs ~N full models: the
  sampled continuations diverge, so the trunk must process each leaf's own text. (An earlier draft said ~14x for the whole
  chorus; that holds only for the shared prompt.) So full generation from all leaves is the expensive case to avoid, by:
  1. **Reading the distribution at a decision point (exact, not a proxy).** When the answer space is discrete (a verdict, option
     A/B, approve/reject), each leaf's next-token probabilities after the prompt *are* its answer distribution: one prompt pass
     per leaf, no sampling. The AITA jury test works this way, and many high-stakes questions can be put as "which option?".
  2. **Spread of the leaves' final activations as a proxy (the owner's idea).** Catches: separately trained leaf layers need not
     share a coordinate system, so compare after the shared output layer (next-token distributions, or a shared readout), not
     raw states; and activations also differ in tone and phrasing, which would overstate disagreement.
  3. **A probe reading all N leaves' final states** that predicts the shape of the answer distribution sampling would give,
     calibrated on a sampled subset and re-checked. Unlike a single predictor head it reads every leaf's actual state, so it
     cannot invent spread the leaves lack (it can miss spread; the re-checks catch that). Precedent: semantic entropy probes
     predict, from hidden states, how much sampled answers would disagree in meaning (Kossen et al. 2024, from memory, unverified).
  4. **Stance first, explanation by representatives.** Every leaf gives a one-token stance (option 1); group leaves by stance;
     generate a full explanation from one representative per group. A handful of generations instead of N, and each camp's own
     reasoning stays visible.
  A cheap head that *predicts* the chorus's distribution without reading the leaves is a single face again: use it only if it is
  regularly checked against the real chorus. **Testable now (rung 1):** the AITA jury test computes each leaf's exact verdict
  distribution; saving each leaf's final hidden state per post would show how well activation spread (raw, and after the shared
  output layer) predicts verdict disagreement.
- **Behaviour on contested questions:** the spokesperson's default is to show the distribution, not argue for a position. It can
  still make the strongest case for a view when asked; the default only narrows the channel through which one system pushes
  everyone the same way.

**Capability: freezing everything costs too much.** Post-training mostly draws out what the base model knows for style and
helpfulness (LIMA, URIAL), but reasoning RL changes weights substantially and is where much frontier capability now comes from. So
freeze the *reference*, not the *capable model*:
- **Design A:** a frozen snapshot of trunk plus leaves is the chorus; a fully post-trained copy (or large LoRAs on the trunk) is
  the spokesperson. No capability ceiling on the spokesperson; the chorus stays at base-model competence.
- **Design B (preferred long-term):** the whole chorus gets smarter (reasoning RL, ideally applied to each leaf independently so
  the tree is kept by construction), on one condition: its distribution of perspectives on the frozen benchmark of human
  disagreement must not move. "The system may get smarter; it may not get more unanimous than people are." The benchmark stays a
  monitor, with a hidden refreshed part, never a training penalty, or the model learns to keep spread only on those items.
- **Hypothesis behind B (the owner's): capability and opinion are largely decoupled.** Brilliant people hold very different
  views (Serge Lang, a great mathematician, campaigned for HIV/AIDS denialism). Evidence for: heritability of personality
  (~40-50%) and political attitudes (~1/3) in twin studies; more science literacy can *increase* cultural polarisation (Kahan et
  al. 2012, from memory). Risk against, specific to models: capability lives in shared weights and representations converge with
  scale ("Platonic representation hypothesis", Huh et al. 2024, from memory), so capability training could pull leaves together as
  a side effect. Design B's check measures exactly that. Refined 2026-12-09: decoupled in that capability does not fix views,
  coupled in that it shifts their distribution (few astrology mathematicians); so "the same distribution" applies to the mirror,
  and the smarter chorus becomes a separate "uplifted chorus" (see "Where knowledge lives").
- **No oracle for truth.** We do not ask the chorus to converge on "facts": deciding which views are facts is the power no single
  voice should hold. The chorus should contain a Lang leaf. On HIV the distribution is tight and the Lang leaf is a small
  outlier, so the spokesperson may act; the shape, not an oracle, tells you when to trust the chorus.

## Mirror and monitor (2026-12-08 discussion)

Two separate instruments:

1. **The chorus is a mirror of humanity as it currently is, AI-influenced views included.** If an AI convinces me of something,
   that is my view now, and my representative should change with me. Modelling only "the human part" would make a system the
   judge of which beliefs are authentic. Updates, from cheapest to dearest: **reweight** leaves by current shares of people;
   **retrain** leaves whose members' views moved; **grow** new leaves for new perspectives. Routing gives "represent me now" for
   free: as someone's writing changes, they are routed to another leaf. **Keep old choruses as versions** (a 2026 chorus beside a
   2076 one): drift becomes visible, and past judgments can be replayed.
2. **The influence monitor asks a different question: is humanity converging toward the AI's own outputs?** Persuading one
   person is legitimate; one system nudging millions the same way at once is the "single privileged voice" operating through
   people, and the mirror alone would faithfully show it as unanimity. Signals: did the chorus move toward what the spokesperson
   had been saying (versioned choruses make this measurable); was the shift sudden, right after a model release (the Lock-in paper
   found such drops in WildChat); do people with heavy AI use converge faster than light users; rates and directions of migration
   between leaves.
3. **People decide.** When to update, how to weight, whether a shift is real or AI-driven, and whether homogenisation is a problem
   are contested questions, so they go to a human deliberative body; the machine proposes and shows the drift. (ROADMAP: humans
   approve every training step.)

**This deliberately tracks what people *actually* believe, not what they *would* believe if they knew more** ("extrapolated
volition"). Extrapolating gives one system the authority to say where humanity should end up; tracking does not.

**Data for continuous updates.**
- **Adopted:** opt-in data donation; consented, paid panels chosen by lottery and refreshed (citizen assemblies, deliberative
  polls); **on-device training with secure aggregation and differential privacy**, so only cluster-level updates leave a device
  and nobody, the operator included, sees anyone's conversations; drift monitoring from aggregate statistics only.
- **Considered and rejected: mass surveillance of human-to-human conversation** as an "AI-free" channel. (a) Being watched makes
  people self-censor toward majority views (traffic to sensitive Wikipedia articles fell after the Snowden revelations), so it
  biases the mirror toward exactly the collapse we want to detect, and dissenters vanish first. (b) It verifies the channel, not
  where ideas came from. (c) Whoever holds everyone's conversations plus a model of every perspective cluster holds the strongest
  persuasion and control apparatus ever built, the opposite of the design's purpose. (d) A chorus of people who never agreed to be
  modelled is hard to defend as their voice. This is a values trade-off, and by the design's own rule it belongs to a deliberative
  body; this is the project's recommendation.

**A falsifiable prediction (the owner's): there is a high floor on human diversity.** Absent mind control or brain-computer
interfaces, between-leaf diversity stays above a floor even as AI use rises; the strongest memes (Christianity) homogenise
large populations only partly, then schism. Competing worries to test against it: (a) particular questions can converge fast
without coercion (US support for same-sex marriage, ~27% in 1996 to ~70% within a generation), so the floor may hold overall
while single questions collapse, and the deferral rule works per question; (b) past memes mutated through millions of human
retellers, which produced the schisms, while an AI is one high-fidelity transmitter to billions; (c) groups may keep distinct
verdicts while converging on reasons, so track reasons too. The versioned mirror measures all three.

## Where knowledge lives, and the assistant as a leaf (2026-12-09 discussion)

**The problem (the owner's).** With gradients only along the author's path, a MathOverflow post teaches mathematics only to its
author's leaf; a politically dissimilar mathematician's leaf never learns that lemma. Knowledge would scatter across leaves by
accident of authorship. (Rung 1 is immune: all knowledge sits in the frozen shared model, leaves are soft prompts.)

**Every post carries two signals:** *what is true or skilful* (every leaf should learn it) and *who says it, and how* (stance,
values, taste: only the author's leaf). Candidate architectures that route them differently:

1. **Residual leaves (product of experts).** The root is trained on all text without author labels, learning p(x). A leaf learns
   only the log-ratio f_leaf(x) ≈ log p(x | leaf) − log p(x | root), and predicts root logits + f_leaf. Text everyone would
   predict has zero residual, so it cannot settle in a leaf; it goes to the root and every leaf inherits it at once. A Lang-like
   leaf still teaches everyone its mathematics; only its slant stays its own. Risk: pushes by default toward thin tilts of one
   mind (the "faking spread" worry), and toward equal capability everywhere (see the next point).
2. **Shared skill experts, leaves as routers (preferred).** A mixture of experts whose experts are shared skills (math, law,
   cooking), trained by every token that uses them; each leaf owns only its routing and mixing weights: which experts it calls
   on, and how much it trusts them. Same libraries, different judgment about what to rely on. The inverse of Modular Pluralism
   (there communities are the modules; here skills are modules and communities are routing policies).
3. **Shrinkage toward the parent** (hierarchical-Bayes prior). Keep path-only gradients but pull each node toward its parent;
   a parameter stays in a leaf only if the leaf's own data keeps pushing it there, so what helps everyone migrates up. Gentlest
   change to the tree; depends on tuning the pull.
4. **Consensus-gated sharing (risky).** Broadcast a token's gradient to all leaves when nearly all predict it the same way;
   contested tokens update only the author's path. Danger: the majority overwrites a dissenting leaf (the Lang/Serre case) on
   anything it labels consensus. If ever used, consensus must come from real people's data, never from the model's judgment,
   or it becomes the collapse engine.

**Capability and outlook are coupled in the population (the owner's correction).** There are few astrology-and-crystals
mathematicians, plausibly for structural reasons and not only community norms. So capability does not *fix* views (Serre,
Lang) but it does *shift* their distribution. A mirror with equal mathematical skill in every leaf would contain a population
that does not exist. **The mirror must reproduce the joint distribution of capability and outlook.** Design 2 handles this
naturally (the astrology leaf learns from its people to rarely route to the rigorous-math expert: the skill is available in the
system, used to different degrees); design 1 needs checking, as it defaults the other way.

**Two objects, kept separate:**
- **The mirror:** humanity as it is, joint distribution intact. Used for deferral and the collapse monitor.
- **The uplifted chorus:** each leaf given full access to the shared skills and asked what it concludes (Design B's "smarter
  chorus", made an explicit, separate operation). The gap between them triages contested questions: disagreement that
  **collapses under uplift** is probably about facts or reasoning; disagreement that **persists** is about values, which is
  what a human deliberative body most needs to know. Caveats: uplift is one voice deciding what "smarter" means, so the
  uplifted chorus is advisory, labelled, and never used to update the mirror. And selection vs causation (does mathematical
  training change outlook, or do certain outlooks select out of mathematics?) cannot be read from correlational data, so uplift
  results are speculative by construction; longitudinal data (the same people over time, from the periodic updates) helps.

**The assistant as one leaf (replaces the spokesperson above).** The helpful assistant becomes one individual in the chorus,
trained to be helpful: a visible perspective, not a hidden voice deciding what the chorus "means". This takes Oz Amram's
persona-selection framing literally, and turns this repo's Phase 1 question into "which mixture of human leaves explains the
assistant?" It gives a built-in bias audit (is the assistant in the bulk or an outlier, nearest to which human clusters?), its
opinions are shown as a marked point beside the distribution, and it does the work on uncontested tasks (code, maths, facts).
Three conditions:
1. **Zero weight in the mirror.** It represents no humans. Humans whose views were shaped by AI count; the AI itself does not.
   Shown beside the distribution, never inside it.
2. **Its own branch; its training cannot touch the shared trunk.** Post-training is the strongest optimisation pressure in the
   system, where self-improvement pressure concentrates; if its gradients reach the root, every human leaf drifts toward it
   (the collapse channel). Freeze the root against its updates, or give it a branch that only reads the trunk. Check: human
   leaves must not move at all when the assistant is trained; if they do, something leaked.
3. **It does not report the distribution.** Shape statistics (entropy, between-voice disagreement, act-or-defer) come from fixed
   code it cannot modify (ROADMAP: never modify gate/eval code from inside the loop). It may write prose around those numbers;
   the numbers are computed separately and shown beside it.

Open, the owner's call: should the assistant leaf hold opinions on contested questions, or be trained to stay quiet? Leaning:
let it, labelled; trained-in neutrality tends to hide a view rather than remove it.

**Tests (rung 2b onward; a cheap descriptive version now):**
- **Fidelity, not parity:** a leaf's in-character capability should match its own people's demonstrated capability (rigorous
  where its people are rigorous). Large unexplained gaps mean knowledge trapped in, or missing from, leaves.
- **Distinctness:** leaves still predict their own people's held-out text better than other leaves and than random-groups
  leaves (the existing split test). Fidelity plus distinctness together measure how far capability and perspective decouple.
- **Leakage:** human leaves unchanged when the assistant leaf is trained.
- **Now (rung 1, small):** MMLU math (`persona_basis.py behave --task mmlu`) on each AITA leaf, as a description of how much soft
  prompts alone shift in-character capability.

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
| 1 (running) | AITA people (Kaggle parquet copy of the dump; 24,401 regulars in 2023-24): a tree of soft prompts grown by bisecting k-means on frozen Olmo-3 7B, plus a random-groups tree as control (`aita_tree.py`, `pending_experiments/aita-tree-v1`) | this repo + B200s | held-out people: own leaf vs shuffled routing; jury vs real verdict distributions; does between-voice spread predict real disagreement beyond one voice and beyond the random tree | real-minus-random gains and spread are clearly above 0 |
| 2a | **Split-depth sweep:** same flat clusters, each given a soft prompt / LoRA on late layers / full last 20% / full last 50% | B200s, hours per arm | error correlation, spread vs human spread, per-head competence, as a function of depth | some depth decorrelates judgment without losing competence |
| 2b | **Tree vs flat vs factorial** at equal parameters, e.g. Olmo-3 7B: layers 24-27 split 4 ways (broad groups), layers 28-31 into 16 leaves (LoRA, thinner data) | B200s | held-out gain; error correlation vs tree distance; spread vs human spread | correlation falls with tree distance, and the tree matches or beats flat at equal parameters |
| 2c | **Chorus and spokesperson at 7B:** (i) frozen chorus + trainable head only, (ii) design A, (iii) design B with per-leaf reasoning RL | B200s | capability benchmarks; chorus calibration on the frozen disagreement benchmark; does the departure metric catch collapse when the spokesperson is deliberately pushed with RL | A or B keeps capability near a normal instruct model while the chorus stays calibrated |
| 3 | Small model (~1B) pretrained from scratch with a trunk and people-factored heads | weeks of a small cluster | rung-2 metrics + general capability vs a dense model at equal compute | heads stay diverse and the model is not much worse |
| 4 | Frontier scale: chorus (source-level tree on top, author-level leaves where attribution exists) + spokesperson; versioned mirror with on-device DP updates; influence monitor; jury gating a training loop (ROADMAP Phase 4) | frontier lab | rung-2c metrics; deferral precision; the tripwire fires before capability or lexical-diversity signals; planted-flaw rejection | n/a |

Rungs 1-2c are within this repo's means. Rungs 2a-2c go past the current Phase 1 scope (it trains weights) and needs the project
owner's go. ROADMAP's containment rules apply throughout.

## Measurements that make the claim falsifiable

- **Coverage of people:** held-out gain over the corpus-average persona, as a function of the number of voices (does it saturate?).
- **Independence:** within-class shared-mistake correlation and N_eff (as in `vote`).
- **Calibrated disagreement:** for held-out AITA posts, divergence (e.g. Jensen-Shannon) between the jury's verdict distribution
  and the real distribution, against regulars only (the fair target) and all commenters (the real one).
- **Predicting contestedness (headline):** deferral curve (defer the top X% most-contested-predicted posts; share of truly
  contested posts caught); the jury's spread split into each voice's own uncertainty and between-voice disagreement; whether the
  between-voice part adds beyond the root voice; real tree minus random-groups tree.
- **Shape:** blame-ordered polarisation (mass at both NTA and YTA) vs spread among neighbouring verdicts; the per-post histogram
  of voices' p(YTA) (one cluster or two).
- **Collapse baseline:** today's disagreement numbers on a frozen benchmark, kept as the reference for later drift.
- **Competence:** each voice's agreement with its own cluster's real verdicts.
- **Oversight value:** planted-flaw rejection and escalation precision (the existing `items` / `vote` pipeline).
- **Where knowledge lives:** fidelity (in-character capability matches the leaf's own people), distinctness, and leakage (human
  leaves unchanged when the assistant leaf trains); see "Where knowledge lives".
- **Facts vs values:** share of contested questions whose disagreement collapses in the uplifted chorus vs persists.
- **Noise ceiling** (computed 2026-12-09, `papers/notes/SYNTHESIS.md`): split-half ceiling ~0.93 on rho(predicted H, real H);
  corpus-prior JSD 0.127 is the bar to beat.
