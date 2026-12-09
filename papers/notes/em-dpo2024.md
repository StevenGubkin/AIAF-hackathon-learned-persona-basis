# Chidambaram, Seetharaman & Syrgkanis: DPO with Unobserved Preference Heterogeneity: The Necessity of Ternary Preferences (EM-DPO), arXiv 2405.15065 v2 (Oct 2025)

## 1. Summary

Annotators have a latent discrete type z ∈ {1..K}; each type has its own policy. **EM-DPO (Alg. 1):** E-step computes each
annotator's soft responsibility γ_{i,k} ∝ η_k ∏_j P_k(their choices), using the DPO implicit-reward likelihood over all of that
annotator's comparisons; M-step updates mixture weights η and trains each policy with γ-weighted (multi-item) DPO. Initialised from
k-means; 5 EM iterations (Table 4); Mistral-7B v0.3. **MinMax Regret Aggregation (Alg. 2, MMRA):** combine the K policies into one by
multiplicative weights on the group with the largest regret (fairness = worst group's shortfall, not size-weighted). **Identifiability
(§4):** under a random-coefficient logit, one *binary* comparison per user cannot identify the type distribution (Lemma 4.1: types β
and −β in equal shares give aggregate p=0.5 everywhere, same as a population of indifferent users); one *ternary* choice per user can
(Thm 4.2, from Fox et al. 2012); many diverse binary choices per user identify that user's β (Lemma 4.3). **Experiments (§5) are small
and semi-synthetic:** GlobalOpinionQA with simulated annotators from 4 countries (1,500 train users × 32 questions), and MPI with 3
synthetic personality vectors, P2 = −P1 by design. MPI (Table 1): EM-DPO ternary accuracies 0.584/0.584/0.634 vs vanilla DPO
0.532/0.512/0.666 and true-label DPO 0.760/0.773/0.710. GlobalOpinion (Table 2): EM-DPO max-mean reward margins exceed even true-label
DPO, accuracies roughly equal across methods (0.70-0.77). MMRA max regret 1.73 vs uniform 3.54 vs vanilla 3.18 (Table 3, GlobalOpinion).
**Choosing K (App. D.3.1):** validation reward margin peaks at, or barely increases past, k=4 on both datasets, so k=4 is chosen,
although MPI has 3 true types (main text). Metric for cluster quality: for each true group, the **best** ensemble member's margin
("max-mean reward margin").

**How clusters are chosen / validated:** EM on per-annotator likelihood, K by a validation set; no split test. **Routing:** at inference
user type is unknown, so they aggregate (MMRA) rather than route. **Saturation:** plateau after the true K, with a small overshoot.

## 2. What it means for us

- **(e) Novelty:** MOONSHOT.md line 89 names it as nearest on clustering. It is flat EM over annotators with per-type full policies;
  ours is divisive, on soft prompts, with real people and free text. The "tree grown by EM over thousands of real authors" claim
  (MOONSHOT line 77) should cite EM-DPO for the EM-over-people part and claim only the tree + real-text + disagreement-test parts.
- **(d) Our tree does hard, local reassignment only.** `cmd_tree` reassigns people between the two children of one split (hard Lloyd
  rounds on ROUTE comments); once split, a person never moves to another branch. EM-DPO's soft, global E-step over all leaves is the
  principled version, and MOONSHOT's tree section already proposes "reassign people among leaves by full-path likelihood (EM over
  leaves)". Cheap version for later: after the tree is built, one global pass assigning each person to the best leaf on ROUTE
  comments, retrain leaves with soft weights γ, report how many people move. A lot of movement = early splits were wrong.
- **(c)/(support) Lemma 4.1 is the formal reason one voice cannot measure contestedness.** A 50/50 aggregate is the same whether
  everyone is unsure or two camps are each certain; a single model (our root voice) trained on everyone cannot tell these apart from
  its output. Our between-voice mutual information (`mean_between_voice_MI` in `shape_report`) and the test of between-voice spread
  *beyond the root's entropy* are exactly the quantities that separate them. Cite this in the write-up. Corollary for identifiability
  in our data: we have many comments per person (≥3 per split, ≤32 train) with a 5-way verdict plus text, i.e. their Case 3 (many
  diverse observations per user) and more than binary, so per-person types are identifiable in principle. Persons with few comments
  are the weak point; `--min_each 3` is low for routing.
- **(b) Metric to adopt (later): best-member coverage per group** ("max-mean reward margin") ≈ our held-out "own routed leaf vs root"
  curve. Already present in spirit (`coverage_curve`).
- **(c) Choosing the number of leaves:** their held-out criterion overshoots the true K by one (k=4 for 3 types). Our acceptance test
  (own vs other child, 95% bootstrap CI > 0 and ≥ `--min_gain`) is stricter than "validation metric still rises", but it also
  tests one split at a time with no multiple-comparison correction across splits; with ≤7 split attempts this is minor.
- **For the MOONSHOT spokesperson:** MMRA (minimise worst group's regret) is one concrete aggregation rule, but it ignores group
  size, which clashes with "mirror of current humanity" weighting. Useful as a reported diagnostic (worst-leaf regret of the
  spokesperson), not as the aggregation rule.

## 3. Before Thursday vs later

Nothing for Thursday's run. In the write-up: cite Lemma 4.1 as the reason for the between-voice decomposition. Later: global
soft reassignment over leaves after building the tree (MOONSHOT's EM-over-leaves), and report how many people move.
