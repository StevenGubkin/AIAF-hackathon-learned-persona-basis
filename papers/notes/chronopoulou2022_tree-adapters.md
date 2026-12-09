# Chronopoulou, Peters & Dodge 2022: Efficient Hierarchical Domain Adaptation (tree of adapters), NAACL 2022, arXiv 2112.08786

## 1. Summary

Frozen GPT-2 (112M params, 12 layers) gets one bottleneck adapter per transformer layer **per tree node**. A training batch from
domain (website) X activates only the adapters on the root-to-leaf path of X; the outputs of the path's adapters are **averaged**
at each layer (§2.5), so the root is updated on every batch and a leaf only on its own website. Two settings:
(a) **Few-domain (§3)**: hand-built tree, 4 C4 websites (frontiersin, journals.plos, booking, yelp), 7 nodes, adapter d=256,
FLOP-matched to one d=768 "multi-domain" adapter. In-domain perplexity (Table 2): GPT-2 27.7, single adapters 15.8, multi-domain
15.9, hierarchical 15.2. Out-of-domain on 7 held-out sites (Table 3): 29.2 / 26.2 / 24.8 / **23.8 (hierarchical, 2 paths)**.
(b) **Many-domain (§4)**: tree induced automatically. 1K sequences per website are embedded with GPT-2, PCA to 100 dims, a 30-component
GMM is fit, Gaussians that are no website's argmax are dropped (25 kept), then **agglomerative clustering with symmetrised KL between
the Gaussians** gives a 49-node tree over 30 websites (Fig. 2); average path length 8, adapter d=64 vs d=512 for the baseline.
In-domain: hierarchical beats multi-domain on every site, +1.3 ppl on average (Fig. 3). Out-of-domain on 38 held-out sites (Table 5):
GPT-2 26.8, multi-domain 22.3, **hierarchical 1 path 23.0 (worse than the baseline)**, **hierarchical 2 paths 21.7 (better)**.
Routing of a held-out site: embed 1,000 of its sequences, ask the GMM which leaf wins the most sequences (path 1) and second most
(path 2); these sequences are not used for perplexity (a "cached" routing set, §4.5). Leaves get very few updates (~400 vs 11K for
the root, Table 1).

**How the tree is chosen / validated:** fixed before any adapter training, from frozen-model embeddings (GMM + KL dendrogram).
There is **no** test of whether a split is real: no own-vs-other check, no stopping rule; the depth is whatever the dendrogram gives.
**Saturation:** not studied (one tree size per setting).

## 2. What it means for us

- **(e) Novelty: supports our claim, as MOONSHOT.md line 63 already says.** Gradients only along a root-to-leaf path is exactly their
  training rule, so we cannot claim that part. What they do not have: a tree grown from the model's own fit (our split acceptance by
  own-vs-other child on CHECK comments, `cmd_tree` in `aita_tree.py`), people instead of websites, and any test of disagreement.
- **(d) Our rung-1 tree is not a "tree of weights" in their sense.** In `aita_tree.py` a child prompt is *initialised* from the parent's
  `z` and then trained alone; at inference a leaf is one soft prompt, nothing is shared with the root. Theirs shares the root adapter
  at inference time (path average). That is fine for rung 1, but MOONSHOT's tree-structured-weights claim ("trunk shared, gradients
  along the path") is tested only from rung 2b on. Say so in the write-up; do not describe rung 1 as path-shared weights.
  Cheap rung-1 analogue if wanted later: leaf voice = parent prompt + leaf prompt concatenated (two soft prompts, root trained on all).
- **(c) Failure mode to expect at rung 2b: leaves starved of data.** Their single-path model loses to a FLOP-matched dense adapter
  out of domain (23.0 vs 22.3) because path adapters are smaller and leaves saw ~400 updates. MOONSHOT's "depth-matched budget"
  (fewer params at the leaves) is the right answer; their result is evidence that equal-size nodes waste leaf parameters.
- **(d) Soft/multi-path routing beats hard routing for new members.** 2 paths > 1 path everywhere it was tested (Tables 3-5).
  Our held-out-people coverage curve (`cmd_jury`, `gain_vs_root` / `gain_vs_shuffled_routing`) routes each person to the argmax leaf
  on route comments. A person-level soft mixture over leaves (posterior from route comments) is the analogue and would likely
  raise the held-out gain; worth adding later, not needed for the headline.
- **(b) Their tree-building is a cheap baseline for ours**: cluster people on frozen-model features (e.g. mean final hidden state of
  each person's comments, or the per-person gradients we already compute in `person_gradients`) with a GMM + agglomerative tree, then
  train prompts on that fixed tree. That isolates whether growing the tree from the fit (our method) matters. Later, rung 2.

## 3. Before Thursday vs later

Nothing here changes Thursday's run. Before writing results: do not call rung 1 "tree-structured weights"; it is a tree of
independently trained prompts with parent initialisation. Later: soft routing for held-out people; fixed-embedding-tree baseline;
depth-matched parameter budgets at rung 2b.
