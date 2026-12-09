# Dierking, Shapira & Boehmer 2026, "What Is Lost in Post-Training? Default Collapse and the Loss of In-Context Steerability across Diverse Perspectives" (arXiv 2610.02614)

## 1. Summary

Controlled study of what one-sided post-training does to a model's access to other perspectives. Data: CDEval (Hofstede's six
cultural dimensions, each with two poles; two-option everyday-decision MC questions; two whole domains, work and family, plus 1/3
of the rest held out), with a replication on Pew ATP questions (719 political, 97 religious; poles = majority positions of very
liberal Democrats vs very conservative Republicans, atheists vs Protestants; App. C.3). Models: GPT-4.1 mini, Llama-3.1-8B-Instruct,
Gemma-4-12B-IT; SFT on all three, DPO on GPT-4.1 mini, RLHF (exact, over the two options) on Llama-3.1. Each model is trained toward
one pole (12 runs = 6 dims x 2 poles) and checkpoints are scored on three per-question metrics, all from first-token letter
probabilities averaged over both option orders: **default collapse** (share of held-out questions where the neutral prompt picks the
trained pole), **steerability** (question counts only if the model follows BOTH poles when told to), **recognition** (model can say
which option matches each pole's description). Findings (Fig. 1, Sec. 3.2): under SFT the default goes to the trained pole on nearly
all held-out questions within a small fraction of the first epoch; steerability and recognition fall more gradually, toward near zero
by the end of training, including on held-out domains and in free-form answers (judge-rated, 7-point scale); free-form steerability
declines later than MC. Steering failures nearly always co-occur with recognition failures ("can't", not "won't"; Fig. 2), and SFT on
recognition questions alone brings both back to >90% while keeping the trained default (Fig. C.11). Higher DPO/RLHF beta (weaker KL)
gives faster loss: DPO steerability/recognition <25% at beta=20 vs >80% at beta=0.5 (App. C). **Disagreeing annotators:** at
beta=1000 RLHF default collapse is 93% for a 75/25 population vs 92% for unanimous labels, 70% for 55/45 (App. C.1.3): a 3:1
majority collapses exactly like unanimity. Pew: base model already picks the liberal-group answer on 82% of political questions;
after SFT default 93%, steerability 46% -> 31%. Section 4 proposes a "pluralism target" q over perspectives, proves the
KL-constrained RLHF optimum only reweights perspectives (geometric interpolation p_RLHF^(1-a) q^a, Thm 2), and implements it as
stance-distribution matching (SDM: LLM judge places pooled answers on a stance scale; PPO penalty on KL to target). Two preliminary
runs on Llama3-8B-SFT: KL to target 0.58 -> 0.24 (PDI) and 1.12 -> 0.67 (IDV) while the rewarded dimension still collapses
(43% -> 97% on MAS) (App. E.2).

## 2. What it means for us

- **(b) Metric template for the collapse monitor (MOONSHOT "Mirror and monitor", Design B check, rung 2c).** Their decomposition
  is exactly the one we need, and it says spread alone is not enough. For a chorus/spokesperson monitor on the frozen AITA benchmark
  report three numbers per checkpoint, not one:
  1. *default collapse*: our existing shape metrics (`shape_report` in `aita_tree.py`: entropy of the jury mix, between-voice MI,
     `spearman_H_pred_vs_real`, `mean_H_pred_over_real_on_contested`) computed for the checkpoint;
  2. *steerability*: can the trained model still produce leaf k's verdict distribution when conditioned on leaf k (its soft prompt,
     or a description of it)? Score: share of posts where, for EVERY leaf on contested posts, the steered verdict matches the frozen
     leaf's modal verdict (their both-poles rule generalised to all leaves);
  3. *recognition*: given two real comments with different verdicts, can the model say which one leaf k would write?
  Their timeline matters for a tripwire: default collapse is fast and early, steerability/recognition loss is slower and is the
  "can't go back" stage. So the default-distribution metric is the early warning and recognition is the severity gauge.
- **(c) Majority amplification is the argument for keeping the chorus explicit.** 75/25 annotators -> same collapse as unanimous.
  Any design that merges leaves into one policy via a reward model trained on pooled verdicts (EM-DPO/MaxMin-style merging, or a
  spokesperson RL'd on majority AITA verdicts) will erase the minority verdict on 75/25 posts. Cite this in MOONSHOT objection list
  and as motivation for "chorus answers in its own words".
- **(c) SDM is the Goodhart example for our "monitor, never a training penalty" rule.** A distribution-matching penalty moved the
  judged stance histogram toward target quickly (KL roughly halved) with an LLM judge as the only check. If the frozen AITA
  disagreement benchmark ever becomes a training signal, expect the same: the spread gets matched on the measured items. Supports
  MOONSHOT's hidden, refreshed benchmark part. Also note SDM matches a *pooled* (population-level) stance histogram, not per-prompt
  shape; our headline is per-post shape, which SDM-style training would not even target.
- **(e) Novelty.** MOONSHOT already lists this paper correctly ("one run; a training objective, not an outside monitor"). It measures
  collapse toward a *designer-chosen* pole on synthetic bipolar dimensions; it never anchors to real per-item human disagreement and
  has no ensemble of voices. Our "collapse against frozen real human disagreement, monitored from outside" claim survives, but we
  should cite it as the closest operationalisation of default-vs-steerability collapse.
- **(a)/(c) for the base-vs-instruct choice.** Their Pew base model already leans 82% liberal and recognises the group-matching
  answer on only 13% of questions. The leaves sit on Olmo-3 *base*, so post-training collapse does not apply, but the base model's own
  prior lean will be inherited by every leaf (shared-trunk objection). The `no prompt` baseline in `jury` measures that lean; report its
  verdict-mean bias next to the leaves'.
- **(d) Method detail worth copying:** they average over both option orders before thresholding. Our verdict read-out has no option
  order, but it does have a label-token prior (" NTA" is frequent text). Consider calibrating each voice's label distribution against a
  content-free post (contextual calibration) as an ablation; not needed for Thursday.

## 3. Before Thursday vs later

- Before Thursday: nothing to change in the pending run. When writing up, use their vocabulary ("default collapse" vs
  "steerability loss") so the shape result is framed as a *default-distribution* measurement, and say explicitly that steerability
  and recognition are not measured yet.
- Later (rung 2c): add the steerability and recognition probes above to whatever monitors the spokesperson; reproduce the 75/25
  amplification on AITA (RL a spokesperson on majority verdicts, watch contested posts collapse) as the positive control that the
  monitor fires.
