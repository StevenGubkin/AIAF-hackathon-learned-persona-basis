# Brief for paper readers

Project (repo /Users/stevengubkin/Desktop/persona-basis; read MOONSHOT.md and pending_experiments/aita-tree-v1/README.md for detail,
aita_tree.py for the code):

- We learn a TREE of soft-prompt "voices" on frozen Olmo-3-7B (base model) from real r/AmItheAsshole commenters (2023-24,
  ~24k people with >=50 verdicts). Root = one soft prompt on all comments; bisecting k-means over people, seeded by per-person
  gradient PC1; a split is accepted only if each child predicts its own people's held-out comments better than the OTHER child does.
  Score = w*log p(verdict|post) + mean-token log p(reason text|post, verdict).
- Jury test on held-out posts: each leaf gives a verdict distribution (NTA/YTA/ESH/NAH/INFO). The owner's aim is the SHAPE of
  the distribution of perspectives, not voting: tight/unimodal = consensus, machine may act; wide/multimodal = contested,
  defer to a human deliberative body. Metrics: Spearman of predicted vs real verdict entropy, AUROC for contested posts,
  deferral catch rates, between-voice mutual information (disagreement BETWEEN leaves beyond each leaf's own uncertainty),
  whether between-voice spread predicts real entropy beyond the root voice's own entropy. Controls: random-groups tree,
  shuffled routing for held-out people, written persona prompts, no prompt.
- Cheap proxy under test: spread of leaves' final hidden states / next-token distributions as a stand-in for the spread of
  their answers.
- Longer term (MOONSHOT.md): frontier "chorus + spokesperson" with tree-structured weights (gradients only along tree paths),
  leaves = clusters of thousands of people (anonymity, can't fake spread); the chorus stays a mirror of current humanity,
  periodically updated; collapse of the ensemble toward unimodality = an RSI / lock-in warning sign.

For EACH paper assigned to you, read the PDF (use `pdftotext file.pdf -` via Bash, or the Read tool with pages) and write
a note to papers/notes/<pdf-basename>.md with:
1. One-paragraph summary (task, data, method, headline numbers - quote the real numbers and table/section).
2. What it means for our project: concrete, specific. Does it (a) give a baseline we must beat or compare to,
   (b) give a metric or eval we should adopt, (c) warn of a failure mode / confound in our design, (d) suggest a method change,
   (e) undercut or support a novelty claim? Name the file/flag/metric in our repo it bears on where possible.
3. Anything that changes what we should do BEFORE Thursday's results vs. later.
Be honest: if a paper is only weakly relevant, say so in 3 lines. Don't invent numbers; mark anything you didn't verify.
Do not edit any file except your own notes files. Do not use the network. Finish with a short report (<=250 words) of the
most important takeaways across your papers, ranked.
