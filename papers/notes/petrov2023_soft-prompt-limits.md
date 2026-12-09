# Petrov, Torr, Bibi 2024 (ICLR): When do prompting and prefix-tuning work? (arXiv 2310.19698)

## 1. Summary

Theory plus toy experiments on what context-based tuning (prompting < soft prompting < prefix-tuning) can and cannot do on a fixed
pretrained transformer. Positive: in principle a single virtual token can select any of V^N completions (Thm 1) or any token map
(Thm 2), and in LLaMA-7B one virtual token produced >=46,812 unique 10-token completions vs 24,426 from the 32,000 hard tokens
(footnote 3). Negative (Sec. 4): a prefix **cannot change the relative attention over the content tokens** in a layer; it only
steals attention mass, A_ij^pt = A_ij (1 - A_i0) (Eq. 6), and so **adds a bias in a fixed, content-independent direction**
W_V s to each attention output, weighted by how much each position attends to the prefix (Eq. 7). A length-n_S prefix spans at
most an n_S-dimensional bias subspace, and empirically attention over prefix positions is nearly constant across inputs, so even
that subspace is under-used (App. B). Cross-layer effects exist but are only linear in the bias, never the bilinear query-key
change full fine-tuning can make (Sec. 6). Toy experiments (1-4 layer minimal transformers): pretrained on ascending sort, prefix
tuning to descending gets 0% vs 85% for full fine-tuning (Table 1); pretrained on 4 tasks, a prefix selects any one at 90-98%
(Table 2); a prefix can learn a composition of pretrained skills (ascending+1: 93%) but not a new skill (double histogram: 1%,
Table 3), while a rank-1 LoRA with the same parameter count gets 92% on it. Their reading: context methods "can elicit or combine
pretrained model skills but cannot learn completely new behaviors"; the prefix acts as a task selector on a subspace of the
residual stream (Fig. 3).

## 2. What it means for us (soft-prompt leaves in `aita_tree.py`)

- **(c) Leaves are selections/blends of commenter-modes the base model already has.** Each leaf is a `(K,d)` soft prompt at the
  input on frozen Olmo-3-7B. Since the prefix comes first under causal attention, its keys/values at every layer do not depend on
  the post, so Petrov's bound applies at every layer: a leaf cannot make a head attend to a *different part of the post* than the
  base model does; it can only add a post-independent push in a few directions (scaled per position) and let later layers react
  to it linearly. That is enough to select "harsh commenter" vs "lenient commenter" if those modes exist in pretraining (Reddit
  text is probably in Olmo-3's data; unverified), and it is exactly what the tree needs if the voices are *re-weightings* of
  existing modes. It is not enough to learn a voice whose judgement depends on post features the base model does not already
  attend to in a voice-dependent way.
- **(c) Concrete prediction for Thursday's results:** leaf differences should be dominated by a **post-independent main effect**
  (each leaf's YTA-propensity / prior shift) with a small leaf x post interaction. If so, between-voice MI on a post is high mainly
  where the post sits near the decision boundary, i.e. where the root is already uncertain, and `spearman_between_vs_real_H_beyond_root`
  will be weak even if `spearman_between_vs_real_H` looks good. This is the metric to watch. A cheap post-hoc test from saved
  `Q` in `.perpost.npz`: two-way decomposition of leaf verdict log-odds (e.g. logit pYTA) into leaf + post + interaction; report
  the interaction's share of variance, real tree vs random-groups tree. A tiny interaction share = Petrov-style "prior shift"
  leaves. (`leaf_voice_mean_pYTA` vs `leaf_real_YTA_rate` already checks the main effect.)
- **(c) Diversity ceiling and the K choice.** Bias rank <= K per layer, and prefixes under-use even that; longer K buys less
  diversity than the parameter count suggests. Do not read a small leaf spread as "people agree"; it may be the method's ceiling.
  The written-persona and no-prompt controls do not distinguish these; the split-depth sweep (MOONSHOT rung 2a: LoRA on late
  layers, full last 20%/50%) is the right test, and Petrov's rank-1 LoRA result (92% vs 0%) says LoRA leaves can express things
  prefixes cannot at the same parameter count.
- **(c) Safety upside, for the record:** Petrov notes context methods cannot remove pretrained skills (no forgetting). For us
  that means leaves can't drift far from the base model's repertoire: good for "mirror of humanity as the base model saw it",
  bad if real disagreement depends on knowledge/attention patterns the base lacks.
- **Relevance to the activation proxy.** Petrov's Fig. 3: prefixes cluster the residual-stream activations at the last input
  position by a constant offset. So raw-cosine distance between leaves' final states will contain a large post-independent
  component (the leaves' fixed offsets), which inflates `raw_cosine_spread` uniformly and leaves only its *variation across
  posts* informative. Spearman is unaffected by a constant, but if the offset's projection varies with post norm/length it adds
  noise. A centred version (subtract each leaf's mean state over posts before cosine) isolates the post-specific part. Later.
- **(e) Novelty:** not a competitor; it bounds our method. Cite it when stating that soft-prompt voices are a lower bound on how
  diverse people-trained voices can be.

## 3. Before Thursday vs later

- Before: when writing up, report the leaf x post interaction share (computable from saved `Q`, no GPU) next to
  `between_vs_real_H_beyond_root`, for the real and random trees. Frame weak "beyond root" results as possibly a soft-prompt
  ceiling, not as evidence that people's disagreement has no structure.
- Later: rung 2a (LoRA / deeper splits) is the direct test of whether the ceiling binds; leaf-centred cosine for the proxy.
