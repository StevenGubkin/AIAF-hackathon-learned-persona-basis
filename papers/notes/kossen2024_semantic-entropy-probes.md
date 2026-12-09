# Kossen, Han, Razzak, Schut, Malik, Gal 2024: Semantic Entropy Probes (arXiv 2406.15927)

## 1. Summary

Task: cheap hallucination detection for short- and long-form QA (TriviaQA, SQuAD, BioASQ, NQ Open). Target: *semantic entropy*
(SE, Farquhar et al.), i.e. sample N=10 answers at T=1, cluster them by bidirectional NLI entailment (DeBERTa-large; GPT-3.5 for
long form), take the entropy of the cluster frequencies (discrete SE). SEP = scikit-learn logistic regression (default L2) on a
single hidden state, trained to predict SE *binarised* at a threshold chosen by a regression-tree style split (Eq. 5; soft labels
"did not improve", App. B). Models: Llama-2-7B/70B, Mistral-7B, Phi-3-3.8B, Llama-3-70B. Training sets: 2,000 (short) / 1,000
(long) prompts. Two positions: **TBG** (token before generating = last prompt token, one forward pass, no generation) and **SLT**
(second-last token of the greedy answer). Results: SEPs predict binarised SE with AUROC "between 0.7 and 0.95" (Fig. 2, SLT,
short form), AUROC generally rising with depth for short answers; TBG is "slightly below" SLT but still good (Fig. 3); for long
generations AUROC "more often" peaks at intermediate layers, because late layers are busy with the next (syntactic) token
(Sec. 6, Fig. 4). Aggregate numbers concatenate 5 adjacent layers chosen in-distribution (Table 4): SEP layers 28-32 of 32 for
Llama-2-7B and Mistral-7B, 21-25 of 32 for Phi-3, 76-80 of 80 for Llama-2-70B short form. For hallucination detection,
in-distribution SEPs ~ accuracy probes (Table 1, delta AUROC x100 from -2.0 to +2.8), but **out of distribution SEPs beat accuracy
probes by +2.2 to +10.5 AUROC points** (Table 2, leave-one-task-out). SEPs do not match 10x-costlier sampled SE (Fig. 7). Context
counterfactual: adding the TriviaQA context drops true SE 1.84 -> 0.50 and the SEP's p(high SE) shifts down accordingly (Fig. 5).
Caveat they flag: BioASQ AUROC is inflated because a probe can just detect yes/no questions.

## 2. What it means for us (`aita_tree.py jury --activation_proxy`, `activation_proxy()`)

- **(c) Our proxy is answering a different question from SEPs, and partly a tautological one.** SEPs read ONE model's state and
  predict THAT model's own sampling spread, with a *trained* probe. Our proxy reads N leaves' final states at the TBG position and
  takes an *untrained* pairwise distance. Against the target `leaves_verdict_MI`, the `next_token_JSD_spread` is computed from the
  very same final-layer states through the same `W` that `label_dist` uses for the verdict (label_dist renormalises over 5 labels
  and sums over label tokens; the proxy uses the full vocabulary at the first answer token). So a high Spearman for
  `next_token_JSD_spread_vs_leaves_verdict_MI` is nearly guaranteed and says little about the proxy's value for free-text answers,
  which is the use MOONSHOT.md wants it for. `raw_cosine_spread_vs_leaves_verdict_MI` is the non-trivial cell. Say this when
  reporting Thursday's numbers.
- **(c) Lexical vs semantic.** Kossen's core point is that token-level spread conflates "what it means" with "how it's phrased".
  Full-vocab JSD at the verdict position includes mass on non-label tokens (" I", " Y", newline, alternative spellings), and raw
  cosine includes tone/style directions. MOONSHOT.md already names this catch. Cheap check: split the JSD into the 5-label part
  and the rest-of-vocab part; if the rest-of-vocab part correlates with real entropy as well as the label part, the proxy is
  picking up style, not stance.
- **(a) A baseline we should add: a trained probe.** The fair comparison for "activation spread predicts real disagreement" is a
  cross-validated linear probe (ridge on entropy, or logistic on binarised "contested" = `real.max(1) < 0.7`, which mirrors their
  binarisation) on the **root** voice's TBG state. SEPs show a single state already carries the model's own uncertainty; if a probe
  on one root state predicts real human entropy as well as 8 leaves' spread, the leaves add nothing on this metric. Second
  variant: a probe reading all leaves' states (MOONSHOT option 3). Use k-fold over eval posts; report Spearman and AUROC with the
  same `boot_stat`. Not possible without code change (we only keep `last_hidden_state`; store per-post states in `.perpost.npz`).
- **(b) Their OOD finding transfers as a design hint.** Probes trained on a *model-internal* target (SE) generalise better than
  probes trained on an *external* label (accuracy). Our analogue: a probe trained to predict the leaves' own disagreement
  (`leaves_verdict_MI`, free, unlimited posts) vs one trained on real human entropy (needs comment counts). Expect the human-target
  probe to win in-distribution and the internal-target probe to transfer better to non-AITA domains. Later, not Thursday.
- **Layer / position.** For a one-token answer (our verdict) their short-form result says late layers and TBG are fine, so using
  the final post-norm state is defensible for the verdict. For the reasons text (long form), intermediate layers were often
  better; if the proxy is ever used for free-text disagreement, sweep layers (needs `output_hidden_states=True` in `hidden_for`,
  `persona_basis.py:188`). Note Llama-2-7B accuracy probes peaked much earlier (layers 12-22) than SEPs; layer choice matters.
- **(e) Novelty.** SEPs are prior art for "hidden states predict answer spread" (MOONSHOT.md cites this "from memory, unverified":
  now verified: arXiv 2406.15927, Kossen et al. 2024, the claims as stated are right). Predicting *between-people* disagreement
  from *several persona-conditioned* states is not in this paper.

## 3. Before Thursday vs later

- Before: when reporting `activation_proxy`, flag that JSD-vs-leaves-MI is near-tautological; lead with `raw_cosine` and with the
  `*_vs_real_entropy` cells. Also note the proxy cells are not residualised on root entropy (unlike `shape_report`'s
  `..._beyond_root`), so a positive proxy-vs-real-entropy Spearman may be just "hard posts look hard to every voice". A post-hoc
  partial Spearman from `.perpost.npz` is not possible (states/proxy values are not saved there); computing it needs the proxy
  arrays saved. Small code change, do it only if the run hasn't started.
- Later: trained probe baselines (root-state probe; all-leaves probe; internal vs human target), layer sweep, lexical/semantic split.
