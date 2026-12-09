# Plepi, Neuendorf, Flek, Welch 2022: "Unifying Data Perspectivism and Personalization: An Application to Social Norms" (arXiv 2210.14531v3)

## 1. Summary

Task: predict an individual AITA commenter's binary verdict (YTA/NTA only; ESH, NAH and INFO dropped) on a post, p(v | annotator,
post, T). T is the annotator's *other* comments. Data comes from Welch et al. 2022b, built on the Forbes 2020 / Scruples-era posts:
21K posts, 364K verdicts, 104K authors. **Filter: annotators with more than 5 verdicts**, which leaves 210K verdicts (150K NTA, 60K
YTA) from 13K annotators (Sec 4). The models are SBERT/DistilRoBERTa with an annotator representation from one of: averaged SBERT
embeddings of the annotator's history, "priming" (their sampled text prepended), authorship-attribution vectors, a GAT over the
co-comment graph, or an author-ID token. The training loss is focal loss.

Three splits (Table 1). With random verdicts ("no disjoint"), accuracy is 85.1-86.1%. On the **author-disjoint** split it is 84.3-86.0
(priming 70.2). On the **situation-disjoint** split (unseen posts) it is only **66.5-69.6% accuracy and 52.9-56.2 macro-F1, against a
majority baseline of 71% accuracy and 50 F1**. On unseen posts, no method beats always guessing NTA on accuracy. Personalisation helps
more when the parties are close: situation-split macro-F1 is about 59-62 for the "Distant" cluster, 61-65 for "Close" and 64-68 for
"Family" (Table 3; the column order comes from the caption and was not checked against the PDF layout). The median per-annotator
accuracy for annotators with >=10 test verdicts (N=715) is 0.67-0.70 (Fig 2). Accuracy correlates with the amount of training data per
annotator at r=0.19-0.22 (Sec 8.3). Plepi et al. found no demographic differences.

## 2. What it means for us

- **(c) The main warning is leakage through the post, and our design already avoids it.** The 86% figures come almost entirely from
  seeing the same post in training. Once posts are disjoint, per-person modelling is at or below the majority baseline. Our jury
  evaluates on EVAL posts that no training comment answered, with 1,000 held-out people, so it is the hard (situation-disjoint)
  setting. **Expect the "held-out people predicted better by their routed leaf than by the root" test to show small effects.**
  Plepi's unseen-post gain over majority is about 0-6 F1 points. Plan the write-up for a small, CI-bounded effect, not a large one.
- **(a) Baseline to report.** For the held-out-people test, report per-person accuracy or log-lik against (i) the root voice and
  (ii) the trivial "always NTA" baseline, binarised to YTA vs NTA. That makes our numbers comparable to Plepi's 71% majority /
  66-70% models. Our filter is much stricter (>=50 verdicts and >=3000 words per person in `aita_corpus.py`, vs >5 here), which
  should help, given their data-volume correlation.
- **(b) Analysis to add later.** Stratify jury results by relationship type (family / close / distant). Plepi finds person-level
  signal concentrated in family and close-relationship posts. If our leaves differ mainly there, that is a meaningful, interpretable
  axis for the tree splits (`tree.splits.json`).
- **(e) Novelty.** Plepi models individuals (author ID, embeddings), with no grouping, no distribution-shape prediction and no frozen
  LM. They don't touch our between-voice claim. Prior art for "AITA commenters as annotators, personalised" is established; cite it.

## 3. Before Thursday vs later

Nothing changes the run. Adjust expectations for the held-out-people result and add the binarised always-NTA baseline when writing
up. Topic stratification comes later.
