# Schwager et al. 2026, "Towards Simulating Social Media Users with LLMs: Evaluating the Operational Validity of Conditioned Comment Prediction" (arXiv 2602.22752)

## 1. Summary

Task (CCP): given a user's last <=29 stimulus-reply pairs, predict the user's reply to a new stimulus. Data: English X (7.79M tweets),
German X (3.38M), Luxembourgish RTL news comments (1.02M from 21,427 users); 3,800 training users and 650 **held-out users** per
language (user-level split), users with <4 interactions dropped, history capped at 30. Models: Llama-3.1-8B-Instruct, Qwen3-8B,
Ministral-8B, prompted or SFT'd (one epoch, full sequence). Conditioning: Control (no user info), History (implicit), generated
Biography (explicit, written by Qwen3-235B from the history), Bio+History. Metrics only on sampled text: BLEU, ROUGE-1, length ratio,
embedding cosine distance (Qwen3-Embedding-8B), mean of 5 sampled runs. Headline (Table 2, EN, Llama3.1, Bio+History): BLEU 0.053
-> 0.083 after SFT, embedding distance 0.420 -> 0.397. Luxembourgish: SFT improves BLEU/length but embedding distance gets worse
(0.579 -> 0.605), "form-content decoupling". Ablation (Table 3, EN Llama3.1): base model Control 0.615 / Bio 0.513 / History 0.428 /
Bio+History 0.420; **after SFT Control 0.418 / Bio 0.407 / History 0.399 / Bio+History 0.397**. Biography-only on the un-tuned model
fails on format (length ratio 4.9). History length 0-29 (Fig. 1): no saturation of BLEU/ROUGE.

## 2. What it means for us

**Most of the gain is the platform, not the person (c).** After SFT, a model told *nothing* about the user (0.418) is almost as good
as one given 29 of their past replies (0.399): ~0.02 of the 0.2 improvement over the un-tuned control is person-specific. Our analogue:
`no prompt -> root` will be large and `root -> leaf` small. This is why our headline comparisons must be vs `root` and vs the
`--random_groups` tree (as `compare.json` does), and why the split test is own-vs-other-child, not vs parent. Expect per-person leaf
gains of order 0.01 nats, consistent with `--min_gain 0.01`.

**Form vs content (c, d).** SFT on raw text learns style before stance. Our per-comment score adds the mean-token reasons term to the
verdict term (`--w 1`), and per-token reasons log-lik is mostly style. A split could pass the check on style alone. We already log
`verdict_nats_per_comment` and `reasons_nats_per_token` per split (`tree.splits.json`) and per coverage step (`jury.json`); treat a
split whose gain is all reasons and ~0 verdict as a *style* split, not a perspective. Later ablation: `--w` large (verdict-dominated)
or reasons term with style-normalisation, to see if the tree's shape survives.

**Per-user data (bears on `--max_train 32`, `--max_route 8`, `--max_eval 8`).** Their no-saturation up to 29 examples (for generation
metrics) plus Li et al. 2023's routing numbers say 8 route comments leaves held-out routing noisy. Not a bug, but it biases the
held-out "own leaf vs shuffled routing" gain toward 0; report it binned by route-comment count if cheap.

**Evaluation of per-user validity (b).** Their "operational validity" standard (compare to the real individual's held-out behaviour,
on held-out users, against a no-user-info control) is what our held-out-people coverage curve already does, and does better: we score
log-likelihood of the real comment rather than BLEU/embedding similarity of one sample, which is noisy and rewards generic replies.
Their paper is a useful citation for why per-person likelihood on held-out people + a no-person-info control is the right test.
Their embedding-distance metric isn't worth adopting.

**Written personas are a weak baseline on base models (a).** Biography-only prompting of an un-tuned model fails on format. Our
`WRITTEN_PERSONAS` are embedded in `INIT_TEXT` (which states the format) and scored by likelihood of the verdict label, so the format
failure mostly doesn't apply; still, describe that baseline as weak, and note that history (real exemplars) beats descriptions
(same conclusion as Bui et al. 2025's MoP ablation).

**Novelty (e).** Doesn't touch our claims: no clustering, no mixtures, no disagreement structure. Weakly relevant beyond the points above.

## 3. Before Thursday vs later

- Before: nothing to change in the run. When reading results: judge splits on the verdict component; expect small root -> leaf gains.
- Later: `--w` ablation (verdict-only tree) to rule out style splits; route-count-binned routing gain.
