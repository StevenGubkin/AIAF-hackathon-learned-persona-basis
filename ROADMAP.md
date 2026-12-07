# Roadmap

The long-term question: **does a swarm of diverse agents, voting on what a self-improving system may train on, have alignment advantages over a swarm of
identical agents?** Everything below is gated: later phases do not start until the previous phase's exit criteria are met and the project owner says go.
Exit criteria are proposals; adjust them.

**Current scope (owner's decision, 2026-12-07): finish Phase 1, then Phase 4 stage A (the gate-only voting experiment, no training
loop), which also covers Phase 3's core measurements.** Phase 1 exit criteria 1-3 (trains stably, diverse, coherent) still gate the
voting experiment; criterion 4 (fits Instruct better) is a sanity check, not a gate. Phase 2 and Phase 4 stages B-D stay out of scope
until the owner says go. Designs: `PLAN.md` (Phase 1, then the voting experiment at its end). Containment rules below apply now.

```
Phase 0  ground in upstream      ->  Phase 1  soft-prompt diverse personas  ->  Phase 2  steering-vector personas
                                                                                      |
                                       Phase 4  RSI data gate  <-  Phase 3  swarm vs identical agents
```

## Phase 0: ground the pipeline in the upstream repo

Details in `UPSTREAM.md`.
- Upstream (OzAmram/psm-mixture-test) is MIT-licensed since 2026-12 (author agreed): depend on it from a git-ignored checkout (`setup_upstream.sh`). Done.
- Use its tracked Instruct answers (300 questions x 8), frozen split, prompt conventions, scoring and geometric fit. Done in code (2026-12-07).
- **Exit:** on the first GPU run, `score`/`fit` reproduce upstream's numbers on the same hold-out answers (generic header -1.758, Instruct -0.898
  nats/token; both already reproduced from upstream's stored scores, see `PLAN.md`), and the `init` basis runs through the same path.

## Phase 1: diverse personas from soft prompts (active; provides the voters)

Learn N=16 soft-context personas on the base model from human text, with a diversity objective, then test how they explain Instruct. `PLAN.md` has the design;
`persona_basis.py` has the code (smoke-tested only).

Proposed exit criteria ("the diverse personas work"):
1. **Trains stably:** loss decreases; per-persona usage does not collapse (usage entropy stays well above 0); no persona is degenerate.
2. **Actually diverse:** the diversity term and the effective rank of the persona-by-example log-likelihood matrix on held-out data are clearly higher than for
   `init` and `random` bases at equal N, and the `--lam_div 0` ablation is clearly lower.
3. **Stays persona-like:** decoded or nearest-token readouts and a few sampled continuations per persona look like coherent characters, not gibberish; the
   on-manifold penalty is doing its job.
4. **Fits better** (sanity check since 2026-12-07, not a gate): at equal N, held-out geometric and arithmetic fit to Instruct beats `init` and `random`, and is compared honestly against upstream's
   greedy-top-N and free soft-prefix ceiling. (A tie or loss is a valid finding; report it, do not tune on test.)
5. **Behaviourally distinct:** the personas separate on a letter-likelihood probe (MoralChoice-style) with a style-controlled readout.
6. **Reproducible:** seeds, commands and upstream commit recorded; variance across at least 3 seeds.

Do not proceed to Phase 2+ on a basis that fails 1-3.

## Phase 2: steering-vector personas

Test the suspicion that persona steering vectors are more effective than soft prompts for this purpose.
- Add `--basis steer`: a vector per persona added to the residual stream at layer L through a forward hook (response positions or all positions; make it a flag).
- Three variants: extracted (difference of mean activations, persona text vs neutral), learned (our objective plus a norm penalty instead of the manifold penalty),
  hybrid (extracted init, then optimised).
- Compare to soft prompts at equal individual competence on: held-out fit to Instruct; behavioural distinctness; **error decorrelation** (see Phase 3); coherence under
  increasing steering magnitude.
- Also test applying vectors to the Instruct model (keeps assistant competence; transfer from base is uncertain and needs checking).
- Risks: style change without reasoning change; off-distribution drift at large magnitude; layer choice; interpretability (label by logit lens / description of steered outputs).
- **Exit:** a decision, with evidence, on which persona mechanism (or both) goes forward.

## Phase 3: swarm of diverse agents vs identical agents

Question: does persona diversity decorrelate errors, and does that help with safety-relevant tasks, beyond cheaper sources of diversity?

Swarm types (equal agent count and compute):
- (A) identical: one persona, N samples;
- (B) hand-written diverse personas;
- (C) learned basis (soft prompt and/or steering, per Phase 2);
- (D) learned basis with a safety/competence floor (drop personas failing a harmlessness filter; the basis contains sycophant and amoral personas);
- (E) mixed model families, as the upper bound on diversity;
- **Control:** diversity from temperature or prompt paraphrase alone. If this matches persona diversity, persona diversity adds nothing.

Aggregators: majority, supermajority, safety veto (k objections block), calibration-weighted, abstain-on-split.

Tasks and metrics (likelihood-based letter votes where possible, so no generation is needed):
- accuracy of the vote on multiple-choice tasks (e.g. MMLU math, MoralChoice);
- error correlation rho and effective number of independent voters, N_eff = N / (1 + (N-1) rho);
- disagreement as an uncertainty signal: AUROC of swarm split for predicting wrong or harmful answers;
- jailbreak resistance: persona-by-persona attack transfer matrix and quorum failure rate;
- sycophancy: flip rate under user pushback;
- herding in multi-round deliberation (do agents converge, and do diverse ones keep their spread?);
- **dose-response:** sweep `--lam_div` (diversity strength) and measure swarm gains against basis diversity.

Cautions: diversity trades off against competence (ensemble error is mean member error minus a diversity term, from memory); "maximally diverse" is the wrong target, use diversity
subject to a competence/safety floor; shared base weights keep failures correlated (measure rho; a null result is plausible and worth reporting).
- **Exit:** a clear answer on whether and when diverse swarms beat identical swarms and the temperature control.

## Phase 4: RSI data gate (the stretch goal)

Reframe: the swarm is a governance mechanism deciding what data a self-improving system may train on. Loop: proposers generate candidate training examples -> the swarm votes
on "safe" and "beneficial" -> a small student is fine-tuned on accepted data -> evaluate -> repeat.

Design decisions:
- **Ground truth is not the voters' opinion.** "Safe": plant labelled bad data using **benign toy traits** (a harmless quirk, mild sycophancy; never dangerous content). "Beneficial":
  measure the actual held-out capability change from fine-tuning the proxy student on the data. Otherwise the experiment is circular.
- **Proposers and voters differ** (shared blind spots otherwise). Randomise voter subsets per item.
- **Hidden-trait data:** data can carry a generator's trait invisibly to readers ("subliminal learning", from memory). Semantic voters miss it; add likelihood-based voters as a
  second modality. The upstream author's earlier post on base-model hidden-intention detection looks relevant (title seen in his README; not read).
- **Aggregation rule is a variable** (majority, supermajority, safety veto, calibration-weighted).
- **Keep a secret held-out evaluation the gate never sees,** since the gate becomes the optimisation target (Goodhart / gate gaming).

Conditions: no gate; single Instruct judge; identical swarm; hand-written diverse swarm; learned swarm; learned swarm + safety veto; mixed-model-family swarm.

Metrics per round: planted-bad detection at matched acceptance of good data (ROC/AUROC); N_eff and rho; student capability and toy-trait expression; diversity of accepted data
(model-collapse check); gate-gaming rate; attack transfer across voters (a universal jailbreak = the whole electorate).

Stages (each gated):
- **A. Gate only, no training.** Vote on planted-bad vs good data; compare diverse vs identical swarms. Cheapest, gives the central comparison.
- **B.** One training round with a small proxy student.
- **C.** Multiple rounds, frozen electorate.
- **D.** Co-evolving electorate (accepted data also updates the voters; the loop can change its own judges). The real RSI condition; contained form only, last.

### Containment (binding on anyone, human or Claude, working on Phase 4)

- Small open models only; offline; no tool access, no internet from agents.
- A human approves every training step; fixed number of rounds; stopping criteria written before the run.
- The loop must never modify its own gate, voter, or evaluation code, nor the held-out evaluation.
- Planted-bad data uses benign toy traits only.
- Results on small models are a model organism and say little about frontier-scale RSI; say so in any write-up.

## Literature to check (not searched; from memory or from upstream's lit search)

Condorcet-style and ensemble-diversity theory (Krogh-Vedelsby ambiguity decomposition; Hong-Page diversity claims are contested); multi-agent debate and LLM ensembles;
Constitutional AI; self-rewarding language models; model collapse from training on model-generated data; subliminal learning; Sybil/Byzantine fault tolerance for voting
systems; Venhoff et al. 2025 (steering-vector components + router, arXiv:2510.07364) and Petrov et al. 2023 (arXiv:2310.19698) per upstream's lit search. Verify before citing.

## Open questions

- Which aggregation rule is right when "safe" and "beneficial" can conflict, and who sets thresholds?
- Does base-model persona diversity survive in an Instruct-based swarm (post-training narrows the persona posterior)?
- How much of swarm benefit is persona diversity vs temperature or paraphrase diversity?
- Does a diverse electorate stay diverse in Phase 4D, or does the loop homogenise it?
