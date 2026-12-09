# Gururangan, Li et al. 2023: Scaling Expert Language Models with Unsupervised Domain Discovery (c-BTM), arXiv 2303.14177

## 1. Summary

Cluster a corpus, train one full expert LM per cluster from a shared seed (OPT-1.3B, replicated at 6.7B), ensemble at inference.
**Clustering (§2.1, §3.2):** tf-idf -> truncated SVD (100 dims) -> standardise -> **balanced k-means** (balanced assignment via the
auction algorithm, used only while fitting centres; new documents go to the nearest centre greedily), fit on one shard (384K C4 docs,
155K S2ORC docs), k in {2..128}. One round only; no hierarchy ("multiple iterations... perhaps with hierarchical clustering" is
future work, §9). **Routing (§2.2):** per context, weights ∝ top-k of exp(-dist(h_context, centre)²/T), T=0.1, updated each token
(can be frozen for the 2nd half of a document with no loss). **Results:** with compute matched by training tokens, every k>1 beats the
1-cluster dense model (Fig. 5); the gap grows with data. **Saturation (Fig. 6):** there is an optimal k per budget; at the largest
budget (168B tokens) **16 clusters is best on both C4 and S2ORC**, more clusters give each expert too little data and get worse
(but still beat dense). 6.7B experts: 8 clusters best at 21B tokens (Fig. 7). **Sparsity (Fig. 9-10):** top-1 expert already beats
dense; top-2/top-4 ≈ all experts, sometimes slightly better (interference from unrelated experts). 16 experts × 1.3B with top-4
matches a 6.7B dense model at 3.5x fewer FLOPs (Fig. 11). Few-shot classification (Table 1): 16-cluster top-16 69.9 avg vs 1-cluster
66.2. **Controls that matter for us:** random clusters underperform even the dense model, increasingly with k (§7.1, Fig. 13);
unbalanced k-means hurts at k=32, not at k=8 (§7.2, Fig. 14); experts do best on their own cluster, with a full expert × cluster
perplexity-ratio matrix (§7.3, Fig. 15); learned clusters slightly beat metadata domains on a Pile subset (§7.4, appendix Table 8,
not checked in detail).

## 2. What it means for us

- **(e) Novelty:** MOONSHOT.md line 47 already lists it correctly: clusters are topics for efficiency, no people, no disagreement.
  Flat, one-shot clustering on a fixed embedding; nothing like our split acceptance test.
- **(c) Our random-groups control may be stronger than needed, and c-BTM says what it will look like.** In c-BTM, experts trained on
  random clusters are *worse than one model on all data* (data split without specialisation = less data per expert). Expect the
  same in `--random_groups`: random-tree leaves will score below the root on held-out people. Hence the **own-vs-other-child** test
  in `cmd_tree` (both children trained equally) is the right acceptance test, and own-vs-root (`check_gain_own_child_vs_parent`)
  would be misleading in both directions. Our design already says this; c-BTM is the published evidence for it.
- **(b) Adopt their specialisation matrix (Fig. 15) as a report.** Our acceptance test only compares siblings. After the tree is
  built, a full leaf × leaf-group matrix (held-out people grouped by routed leaf, scored under every leaf, normalised to own leaf)
  shows whether distant leaves differ more than siblings. That is MOONSHOT's "error correlation should fall with tree distance"
  in likelihood form. `cmd_jury` already computes `Se` (held-out people × all nodes); it just isn't saved/printed as a matrix.
- **(c)/(d) Balance:** c-BTM finds balance matters more as k grows. Our `balance(..., min_frac=0.2)` allows 20/80 splits; with 8 leaves
  that is fine, but at MOONSHOT scale (dozens to hundreds of leaves) expect long-tailed leaf sizes and starved leaves. Note it for
  rung 2b. Counterpoint for our goal: forced balance would destroy minority views, which are the point. Prefer a minimum leaf size
  (`--min_people`) over equal sizes.
- **Saturation lesson for MOONSHOT:** the number of experts that helps scales with data per expert (16 at 168B tokens with 1.3B
  experts, i.e. ~10B tokens each). This is consistent with MOONSHOT's "~20 tokens per parameter" sizing rule and its tree with fewer
  parameters at the leaves. For rung 1, a soft prompt has ~K × 4096 parameters, so 8 leaves of ~250 people × ≤32 comments is not
  data-starved; leaf count will be limited by the acceptance test, not by data.
- **(d) Inference: per-context routing vs fixed population weights.** c-BTM weights experts by how close the *input* is to each
  cluster. Our jury weights leaves by people share (`w_ppl`, `w_verd`), the same for every post. For "mirror of the population"
  that is right. But the real verdict distribution on a post comes from whoever chose to comment on it, and that mix can depend on
  the post's topic. A post-dependent weight (each leaf's share of commenters on similar posts) is a possible later refinement and
  a confound to mention if the jury underestimates disagreement on some post types.

## 3. Before Thursday vs later

Before Thursday: nothing to change. When reading results, expect random-tree leaves < root on held-out likelihood, and do not
read that as evidence for the real tree; the paired real-minus-random comparison (`compare`) is the test. Later: print and save
the full leaf × group cross-score matrix from `Se`; minimum leaf size rather than balance at larger trees.
