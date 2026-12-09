# Li et al. 2023/24, "The steerability of large language models toward data-driven personas" (arXiv 2311.04978v2, Amazon)

## 1. Summary

Task: predict individual respondents' multiple-choice answers on OpinionQA (15 Pew ATP waves, 18,339 people, 1,476 questions).
Method, two stages that are trained **separately**: (i) collaborative filtering: matrix factorisation of the person x question
matrix of ordinal answers mapped to [0,1], 16-dim person and question embeddings, MSE loss (Eq. 1, App. A.2); (ii) a "soft-prompting
model" (SPM), a 2-layer MLP with 32 hidden units, maps a person's 16-dim CF embedding to prefix-tuning key/values for every layer
(**one** virtual token, App. A.3), trained with cross-entropy on that person's answers, LLM frozen (Eq. 2). Prompt-tuning
(input-embedding) variant is ~1-3 pp worse (Table 7). "Cluster personas" = k-means on the CF embeddings (k=6 by elbow on CF
reconstruction error), and the cluster's *centroid* is fed through the *same* SPM; no per-cluster training.
Evaluation: accuracy of the top answer on held-out questions of the **same** training people (R_tr^val), macro-averaged over people.
Headline (Table 3, GPT-J-6B): raw question 26.5%, + demographics 31.9%, + 5 retrieved own answers in context 39.3%, individual
embedding 61.8%. Cluster/demographic personas (Table 5, GPT-J): party centroid (6 groups) 55.64%, 6 clusters 55.82%, individual
61.84%. Number of clusters (Table 11, GPT-J): 6: 55.82, 10: 57.13, 20: 58.97, 30: 59.52, 50: 59.86, individual: 61.84.
Unseen people embedded from K answers (Table 6, GPT-J): K=1 41.4, 5 49.3, 10 52.2, 20 55.1, 50 57.7, 100 58.8.
Random (untrained) SPM is *below* raw prompting for small models (7.9% GPT-Neo-1.3B, Table 4).

## 2. What it means for us

**Mechanical closeness (e: novelty).** This is the nearest prior art to `aita_tree.py`: "data-driven personas = clusters of real
people learned from their responses, delivered as soft prompts to a frozen LM, beating demographic personas". We cannot claim that
idea as new. What differs, and what we *can* claim (after checking the rest of IDEAS.md related work):
- They cluster in a **CF space learned outside the LLM** (MSE on ordinal codes); we cluster in the **LLM's own likelihood space**
  (Lloyd rounds where each centroid is a trained soft prompt and the distance is the person's held-out NLL, seeded by gradient PC1).
- Their cluster persona is an interpolated input to an amortised MLP, never trained as a cluster voice; ours are trained per group.
- They have no held-out acceptance test for clusters, no hierarchy, no random-groups control, no free-text reasons term, and they
  never evaluate the **distribution** of answers per question (only top-1 accuracy). Our jury/shape metrics have no analogue there.

**Missing baseline in their paper that we already have (a).** They never compare against "one prompt trained on everyone" (our
root) or against the CF model's own prediction <u_i,q_j> without any LLM. Their 6 clusters beat the 6-way party centroid by only
0.18 pp (GPT-J), so most of the 26.5 -> 55.8 jump is learning the task/population, not personas. Our `root` and `--random_groups`
controls address exactly this; keep reporting leaf gains *vs root* and *vs random tree* (`compare.json`), never vs `no prompt`.

**How many clusters / how many people per cluster (bears on `--max_leaves 8`, `--min_people 100`, `--n_people 2000`).**
- Cluster gains keep coming to 20-30 clusters, then flatten: of the gap from 6 clusters to individuals (6.0 pp, GPT-J), 10
  clusters closes 22%, 20 closes 53%, 30 closes 62%, 50 closes 67% (my arithmetic from Table 11). With ~18k people (train fraction
  not stated), 20-50 clusters means a few hundred people per cluster. So 8 leaves is on the low side if the goal were per-person fit;
  for the shape-of-disagreement goal it may be enough, but expect the coverage curve (`jury.log` "own leaf vs shuffled routing")
  to still be rising at 8 leaves.
- Routing unseen people is data-hungry: with 10 answers an unseen person's embedding (52.2%) is *worse* than the 6-cluster
  centroid for seen people (55.8%); ~20 answers to match it. Our `--max_route 8` route comments per held-out person are in the
  noisy regime: expect routing noise to shrink the "own leaf vs shuffled routing" gain. Consider reporting it binned by number of
  route comments, and raising `--max_route` for people who have more.

**Failure mode / confound (c).** Their cluster tables (Tables 12-16) are suspicious: e.g. cluster 1 answers "always acceptable" to
"a white person using the n-word" at 87.4% and "being Jewish helps a lot" at 99.6%; cluster 3 says 0% "sometimes" to gun shows.
Near-100% concentration on one ordinal end across unrelated questions looks like **response-style clusters** (straight-lining / option
position under the [0,1] ordinal coding), not ideology. The paper does not notice. Our analogue: leaves could split on comment
*style* (length, boilerplate "NTA." comments, bots, formatting) rather than moral stance, since the reasons term is per-token and
style-heavy. We already log `verdict_nats_per_comment` vs `reasons_nats_per_token` per split in `tree.splits.json`; read those
before interpreting any split, and look at per-leaf comment length and leaf YTA rate (`leaf_real_YTA_rate`) to name the leaves.

**Metric (b).** Top-1 accuracy is a weak metric for our purpose (SubPOP makes the same point); do not adopt it.

## 3. Before Thursday vs later

- Before: nothing to change in the run. When reading results, (i) judge splits mainly on the verdict component, (ii) expect the
  coverage curve not to have saturated at 8 leaves, (iii) cite Li et al. as prior art in any write-up and state the differences above.
- Later: if per-person fit matters, scale leaves to 20-30 (Li's curve); add a route-comment-count breakdown of held-out routing gain;
  an amortised variant (person embedding -> SPM, like Li) is a natural comparison for the tree but not needed for rung 1.
