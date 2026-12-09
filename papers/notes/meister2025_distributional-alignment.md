# Benchmarking Distributional Alignment of LLMs (Meister, Guestrin, Hashimoto; arXiv 2411.05403 v1, Nov 2024; venue not verified)

## 1. Summary

Benchmark of how well an LLM matches a demographic group's opinion distribution, varying (1) **distribution expression**:
next-token log-probs, temperature-scaled log-probs (TS-Log-p; τ fit against the ground truth), a 30-token sequence of sampled
answers, or a verbalised JSON distribution; (2) **steering**: none, persona ("simulate an answer from a group of Democrats"),
few-shot (5 most similar questions with that group's true distributions); (3) dataset: OpinionQA (100 contentious Pew
questions, 6 groups), GlobalOpinionQA (100 high-disagreement questions), and a new NYT Book Opinions set (235 books, 346
annotators, 4-point "how likely to read"). Metric: mean **total variation** ½‖y − ŷ‖₁ averaged over groups and questions (Eq. 1).
Results (Table 1a, all averaged): best are verbalised (Opus 0.226, GPT-4 0.229, Llama-3-70B 0.244); sequences 0.278-0.328; raw
log-probs are worst, **worse than uniform** (GPT-4 Log-p 0.550, Llama-3-70B 0.495, GPT-3.5 0.455) against reference lines
**uniform 0.363**, **majority vote 0.712**, and **discretisation error of 30 samples 0.115**. TS fixes log-probs for GPT models
(GPT-4 0.273) but not Llama-3-70B (0.469). "Knowledge-to-simulation gap" (Eq. 2, Seq TV / Verbalised TV − 1): 9% (GPT-3.5) to
44% (Opus) (Table 1b). Humans guessing other groups' distributions score 0.250 vs GPT-4 (V) 0.204 (Table 2). Persona steering
stereotypes (simulated Democrats "very unlikely to read" 13% vs real 33%; Fig. 5); few-shot steering helps. Biased-coin toy
(Fig. 2): log-probs are badly calibrated even when the true p is in the prompt. Only instruct/RLHF models were evaluated;
smaller models (Llama-3-8B, Llama-2) often failed to follow the verbalise / sequence formats (Table 7).

## 2. What it means for us

- **(c) The key failure mode is about log-probs of post-trained models; we use base-model log-probs.** Every model here is
  instruct/RLHF; the "log-probs are worse than uniform" result is a mode-collapse effect (they cite Durmus et al.: mass
  concentrated on one or two options, especially after RLHF). Our verdict distributions (`aita_tree.py:label_dist`) are
  renormalised label log-probs of the **base** model under soft prompts *trained by NLL on real verdicts*, so they are
  calibrated in expectation by construction. This is a point in our favour, but it is an argument, not a result: we have to
  show it. Two checks:
  1. **Reliability of verdict marginals**: per voice, mean p(label) over eval posts vs the real label rate (we already print
     `mean_p` per predictor in `verdict_distribution_match`; put it next to `real_mean_p` in the write-up).
  2. **Temperature-scaled root** baseline (below).
- **(a) Reference lines to add to the JSD table (cheap, post hoc).** Their table is only interpretable because of uniform,
  majority-vote and discretisation-error rows. Ours (`verdict_distribution_match`) has none. Add:
  - **uniform** over the 5 labels;
  - **corpus prior**: the mean real verdict distribution over TRAIN posts, the same for every post (on AITA, where NTA dominates,
    this constant may beat several voices on mean JSD, and a reviewer will check);
  - **majority one-hot** (oracle majority, as their 0.712 row);
  - **finite-sample floor**: expected JSD/TVD between a post's true distribution and the empirical distribution of n verdicts
    drawn from it (their "discretisation error"), using each post's own n. Our targets have n >= 20, so the floor is not zero;
    JSD near the floor means "as good as the data allow". Needs per-post counts (see crowd-calibrator note: `perpost.npz` stores
    normalised `real_all` only).
  Report TVD as well as JSD so numbers compare with this paper and Ni et al.
- **(c) Confound: mixtures are flatter than single voices.** A mixture of 8 voices has higher entropy than any one voice, so
  "jury JSD < root JSD" or "jury entropy tracks real entropy better" can come from smoothing alone. Their TS-Log-p row is the
  control: **root voice with one temperature τ (and/or mixing with the corpus prior) fit on a fit half of eval posts, scored on
  the other half**. If TS-root matches the jury on JSD/TVD, the jury's distribution-matching advantage is just smoothing; the
  between-voice claims (rank-based, and the random-groups control in `compare`) are the ones that survive. This is the single
  most important addition from this paper, and it is CPU-only on `jury.perpost.npz` (`root`, `Q`, `w_verd`, `real_all`).
- **(a) Baselines from the expression-method axis.** For an Instruct comparison row, a reviewer will expect verbalised (best
  here) rather than log-probs; our "written persona" jury (`WRITTEN_PERSONAS`) is persona steering on the base model via
  log-probs, i.e. the weakest cell of their grid. Fine as a control, but do not present it as "what prompting can do". The
  Instruct-verbalised baseline is described in ni2025 note; with a 7B model, report format-compliance rate (their Table 7).
- **(c) Persona steering stereotypes / polarises.** Their Fig. 5 is a warning for `WRITTEN_PERSONAS` ("a harsh commenter who
  usually finds that the poster is the asshole"): written personas will likely produce exaggerated spread, so a high
  between-voice MI for the written-persona jury is expected and is not a success. Interpret its rows as "caricature spread",
  and check its `mean_H_pred_over_real_on_contested` (>1 = over-dispersed).
- **(e) Novelty / framing.** Distributional alignment to *groups* with predefined labels; no learned voices, no per-item
  contestedness, no deferral. Our "shape" target is a different evaluation (per-item entropy ranking) than their mean TV. Their
  "few-shot with real distributions beats persona" supports learning voices from real people's text over writing them.
- **(b) Knowledge-to-simulation gap** is a nice framing for the later spokesperson (MOONSHOT): a spokesperson may *describe*
  the chorus's distribution well while its own sampling collapses. Later.

## 3. Before Thursday vs later

- Before Thursday (CPU, post hoc on `jury.perpost.npz`): uniform / corpus-prior / majority rows; TVD next to JSD; temperature-
  scaled (and prior-mixed) root fit on a fit half of eval posts, tested on the other half. Corpus prior needs the train-post
  distribution (from the private corpus) or, as a fallback, the fit-half mean of `real_all`.
- Finite-sample floor needs per-post verdict counts: save them in `perpost.npz` if the run can still be changed, else recompute
  from the private corpus.
- Later (GPU): Instruct verbalised / sequence baselines; base vs Instruct log-prob comparison on our posts as a direct
  demonstration of post-training collapse on AITA verdicts.
