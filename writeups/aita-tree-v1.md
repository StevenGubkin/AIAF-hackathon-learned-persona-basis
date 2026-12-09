# Can a jury of learned voices tell consensus from controversy? A first test on r/AmItheAsshole

*Draft, 2026-12-09. Rung 1 of the ladder in `MOONSHOT.md`. Runs: `experiments/2026-12-09_1036_aita-tree-v1` and
`experiments/2026-12-09_1527_aita-tree-v1-followup` (run by Rocky Sison's Claude on B200s). All numbers are aggregates; 95%
intervals are bootstraps over posts (or over held-out people where stated). There are two random-groups controls: v1's with
8 leaves, and a follow-up matched to the real tree's 4 leaves (the fair comparison).*

## The question

Talking to one model is like getting a point estimate: you get its answer, but no sense of how many other reasonable people
would answer differently. For oversight we want the **shape** of the distribution of human judgment on a question. If it is
tight, the machine may act; if it is wide or split, the question should go to people. And if an ensemble meant to mirror human
judgment drifts toward unanimity, that is a warning sign that one voice is being privileged.

This first test asks a narrow version: **if we learn several "voices" from real people, does the disagreement *between* those
voices tell us which questions real people disagree about, beyond what a single voice's own uncertainty tells us?**

## Setup

- **Data.** r/AmItheAsshole, 2023-2024 (the Watchful1 dump via a Kaggle parquet copy; authors are pseudonymised by salted hash,
  and nothing per-person leaves the compute cluster). 10.3 M top-level comments from 975,601 people. We keep "regulars" with
  >= 50 verdicts and >= 3,000 words: 24,401 people (19,510 for training, 4,891 held out entirely). Posts are split
  train/route/check/eval 60/10/10/20.
- **Voices.** Frozen Olmo-3-7B base. Each voice is one soft prompt. The root is trained on everyone's comments; the tree then
  splits people by bisecting k-means in the model's own fit (seeded from per-person gradients). **A split is kept only if each
  child predicts its own people's held-out comments better than the other child does** (95% interval above 0). 2,000 training
  people, up to 8 leaves. Score = log p(verdict) + mean per-token log p(reasons).
- **Control.** The same procedure with people split at random (forced splits, same training).
- **Jury test.** On 2,000 eval posts with >= 20 verdicts (470 contested, i.e. no verdict above 70%), each voice gives a
  distribution over NTA/YTA/ESH/NAH/INFO from its next-token probabilities. The jury mixes them by held-out people's share.
  Two targets: all commenters, and regulars only.
- **Noise ceiling.** Splitting each post's commenters in half (13,591 eval posts locally): the best possible rank correlation
  with real verdict entropy is ~0.93; one half flags the other's contested posts at AUROC 0.93.

## Results

### 1. The tree finds a few real voices; random groups find none

| | Real tree | Random, 4 leaves (matched) | Random, 8 leaves |
|---|---|---|---|
| Accepted splits | 3 of 7 (leaves of 919, 230, 523, 328 people) | forced (4 leaves of 500) | forced (8 leaves of 250) |
| Own child vs other child, held-out comments (nats/comment) | +0.054, +0.050, +0.062 (all intervals above 0) | about 0 (e.g. +0.004 [-0.013, +0.023]) | about 0 (e.g. -0.004 [-0.022, +0.015]) |
| Held-out people (never seen): own leaf vs random leaf | +0.061 [+0.052, +0.071] | +0.018 [+0.009, +0.028] | +0.046 |
| ... real minus random | | **+0.043 [+0.031, +0.056]** | +0.016 [+0.004, +0.028] |

The gain is almost entirely in the verdict (+0.052 nats/comment) rather than the reasons (+0.002/token). Random leaves also
"route" somewhat, and more so the more leaves there are to pick from (+0.018 with 4, +0.046 with 8), probably because routing
picks whichever leaf happened to train best. Against the matched control, real leaves serve new people clearly better.

### 2. One voice is no better than a constant; the jury is better, but so is a random jury

Distance to the real verdict distribution (JSD, lower is better; all commenters):

| Predictor | JSD |
|---|---|
| Uniform | 0.280 |
| Same average distribution on every post (cross-fit) | 0.127 |
| Root voice | 0.134 |
| Root voice, temperature-tuned (cross-fit) | 0.126 |
| Root voice, tuned and mixed with the average (cross-fit) | 0.125 |
| **Jury (real tree)** | **0.116** (vs best root baseline: -0.009 [-0.011, -0.007]) |
| Jury (random tree, 4 leaves) | 0.114 (vs best root baseline: -0.011 [-0.013, -0.009]) |
| Jury (random tree, 8 leaves) | 0.108 |
| Written-persona jury (6 hand-written commenter descriptions) | 0.162 |

The root voice predicts NTA as the majority verdict on every post (majority accuracy 0.693 = always-NTA). Mixing several
separately trained voices helps whether or not the groups are real. Much of the 8-leaf random jury's edge came from having
more voices, but even matched at 4 leaves the random jury fits slightly better than the real one (real minus random +0.0023
[+0.0007, +0.0038]). So overall distribution match is **not** evidence for the voices.

### 3. Disagreement between real voices flags contested posts; between random voices it does not

Rank correlation with real verdict entropy, and AUROC for contested posts (all commenters):

| Contestedness score | Spearman with real H | AUROC contested |
|---|---|---|
| Root voice's own entropy | +0.077 [+0.035, +0.124] | 0.537 |
| Disagreement between real voices (between-voice MI) | +0.116 [+0.073, +0.159] | 0.554 |
| ... beyond the root's own entropy | **+0.121 [+0.081, +0.164]** | |
| Disagreement between random voices, 4 leaves | -0.042 | 0.485 |
| ... beyond the root | -0.019 | |
| Disagreement between random voices, 8 leaves, beyond the root | +0.032 [-0.012, +0.081] | |
| Gate: root entropy + between-voice MI (cross-fit) minus root entropy alone, real tree | +0.041 [+0.005, +0.079] | |
| ... same, random tree, 4 leaves | -0.012 [-0.028, +0.006] | |
| ... same, random tree, 8 leaves | -0.026 [-0.049, -0.000] | |

Paired real minus random (same posts):

| | vs random, 4 leaves (matched) | vs random, 8 leaves |
|---|---|---|
| Between-voice disagreement vs real entropy (Spearman) | **+0.158 [+0.093, +0.221]** | +0.106 [+0.049, +0.167] |
| AUROC for contested posts, by between-voice disagreement | **+0.069 [+0.031, +0.111]** | +0.051 [+0.014, +0.090] |
| Gate vs real entropy (Spearman) | +0.046 [+0.009, +0.083] | +0.060 [+0.023, +0.097] |
| Gate AUROC for contested posts | +0.020 [-0.004, +0.044] | |

On regulars only (the population the voices were learned from) the effects are larger: beyond-root +0.149 [+0.098, +0.196]
against the 8-leaf control; against the matched control the gate gains +0.139 [+0.082, +0.199] in Spearman and +0.075
[+0.027, +0.119] in AUROC.

As a contestedness score *on its own*, the jury's total entropy is no better than a random jury's (Spearman +0.154 vs +0.169 against the matched control): mixing any several voices widens the distribution on hard posts. What differs is the between-voice part, which carries signal for real voices and none for random ones.

**This is the main result: real voices disagree where people disagree, beyond what one voice knows, and random voices don't.**
But it is small: correlations of 0.1-0.2 against a ceiling of ~0.93, and at a 20% deferral budget the jury catches 25% of
contested posts against 20% for random picking.

### 4. What the voices are: mostly one harshness dial

- Splitting the leaves' logit p(YTA) into leaf, post and leaf x post effects: **62% of the real leaves' differences are a fixed
  lean** (the same on every post); for random leaves 89% (4 leaves) or 81% (8 leaves) is post-by-post variation (noise).
- One axis explains 76% of how the real leaves differ (random: 50% with 4 leaves, 44% with 8). The real leaves' leans run lenient to harsh, and their
  mean p(YTA) tracks their people's real YTA rates (0.17-0.36; correlation 0.56 over 4 leaves).
- The post-specific part does not predict real disagreement (-0.085).
- Voices' errors are highly correlated (0.96; about 1.03 effectively independent voices).

So the signal in section 3 comes from a **threshold model**: people differ in how harsh they are, and posts near the
borderline split harsh from lenient judges while clear-cut posts don't. That is a real fact about human disagreement that
random groups cannot find, but it is one dial, not rich multi-dimensional perspective.

A further caution: random leaves also acquire leans from training noise alone (in the 8-leaf control their mean p(YTA) spans
0.21-0.34 while their people's real rates are all 0.22-0.27; in the 4-leaf control the leans do not track the people's real
YTA rates at all, correlation -0.39). Training noise in a soft prompt is of the same order as the real signal.

### 5. Reading disagreement from activations

Owner's proposal: use the spread of the voices' final activations as a cheap stand-in for the spread of their answers.
Raw hidden-state spread fails (Spearman -0.21 with the voices' actual verdict disagreement, -0.15 with real disagreement),
even though the voices share all weights. Read through the shared output layer it works as well as the exact answers
(+0.106 with real disagreement; its +0.995 with the voices' own disagreement is near-circular). Comparisons must be made after
the shared readout.

## What this does and does not show

- **Shows:** at 7B with soft prompts, a tree grown from real people's judgments yields a few stable voices that generalise to
  new people, and disagreement among them carries a real, if small, signal about which questions people disagree on, beyond
  one voice and beyond random groupings. A single voice's own uncertainty is nearly useless for this (and the voice is no
  better than a constant guess), which is the motivating point.
- **Does not show:** that this is good enough to decide when to defer (it is not), or that the voices capture perspective
  beyond harshness. Novelty is partial: per-annotator spread predicting disagreement (Davani et al. 2022) and soft prompts per
  cluster of real people (Li et al. 2023) are prior art; what is new here is the beyond-one-voice test with a random-groups
  control, a tree grown and validated on held-out people, and the deferral framing (`papers/notes/SYNTHESIS.md`).
- **Caveats:** one seed per tree, one model, one subreddit; 2,000 of 19,510 training people used; the effects are small in
  absolute terms (AUROC 0.55-0.60). The leaf-count mismatch in v1 is resolved: against a control matched at 4 leaves the
  real-minus-random effects are larger, not smaller. Olmo-3 may have seen these threads in pretraining (affects absolute numbers more than
  real-minus-random); the deferral risk curve we computed measures "the machine's verdict is wrong" (the root always says NTA)
  rather than "contested", so it is not reported as a headline.

## Next (future work, not started)

1. **More people** (all 19,510): do more splits pass when leaves have more data?
2. **Voices that can differ in more than a lean** (LoRA on late layers instead of a soft prompt; rung 2a): soft prompts can
   only re-weight what the frozen model already does (Petrov et al. 2023), which fits the one-dial finding.
3. Lower training noise (several seeds per leaf), a trained probe baseline, and an instruct model asked for a distribution in
   words.

## Reproduce

`aita_corpus.py dump` (corpus), `aita_tree.py tree` / `jury` / `compare` / `analyze`; exact commands in the two run folders.
Per-person data, trees and per-post files stay private on the cluster.
