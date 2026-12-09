# Presentation script (REAL DATA)

About 651 words, roughly 4.7 minutes at 140 words per minute.
Every number cites an experiments record or repo file. Narration below is also in the deck's speaker notes (press N).
Slides 13-15 are backup for questions.

**Slide 1: Does machine disagreement track human disagreement?** (~18 s)

> When should an AI act on its own judgment, and when should it hand the question to people? We think the answer is: when people would disagree. This talk is a big idea, and a very small first test of it.

**Slide 2: One model gives you a point estimate** (~22 s) (source: local corpus aggregates, eval posts with >= 20 verdicts (data/ stays private; only shares shown))

> Ask a model a moral question and you get one answer: a point estimate. Ask a hundred people and you get a distribution. Sometimes it's tight, and the machine may act. Sometimes it's split down the middle, and the question should go to humans. We want models that know which is which.

**Slide 3: Prompted diversity is fake diversity** (~27 s) (source: experiments/2026-12-08_1025_fixed-basis-fit-and-vote; Nine Judges, Two Effective Votes; Kim et al. ICML 2025)

> The obvious fix is to prompt one model with many personas. It doesn't work. In our earlier run, sixteen persona prompts made almost perfectly correlated mistakes: about one point one independent voters out of sixteen. Published work finds nine frontier judges give about two effective votes. Our bet is that diversity has to be built into the weights, learned from real people.

**Slide 4: The Saturn V: a model factored into people** (~29 s)

> So here is the Saturn V. A model whose architecture is factored into people: a shared trunk for language and knowledge, and a tree of branches and leaves, each trained on a real cluster of human authors. Ask the jury, read off the spread. Tight spread: act. Wide spread: defer. And if the spread collapses toward one voice over time, that's an alarm bell for any self-improving system.

**Slide 5: What we actually built: the bottle rocket** (~30 s) (source: kill criterion: MOONSHOT.md ladder rung 1, commit be6a86d (2026-12-08 23:20 -03), before the run)

> What we actually built is a bottle rocket. A frozen 7-billion-parameter model; each voice is just a learned soft prompt. Two thousand Reddit regulars. One kind of judgment. The tree splits people and keeps a split only if each half predicts its own people's held-out comments better. And the control is the same pipeline with people split at random. We wrote down the kill criterion the night before the run.

**Slide 6: The test** (~18 s)

> The test: two thousand held-out posts, each with at least twenty real verdicts. Each voice gives a verdict distribution. Does the disagreement between voices predict where people disagree, beyond what one voice's own uncertainty says, and beyond voices learned from random groups?

**Slide 7: The tree finds real voices** (~23 s) (source: experiments/2026-12-09_1036_aita-tree-v1/results/tree.splits.json; followup compare_random4.log)

> First: the tree finds real voices. Three of seven attempted splits passed. People the tree never saw are fit better by their own voice than by another one, and that beats the random control with a confidence interval well above zero. Almost all of it is in the verdict, not in writing style.

**Slide 8: Real voices disagree where people do. Random voices don't.** (~18 s) (source: followup analyze_random4.log, compare_random4.log; v1 jury.log (beyond-root residual))

> Here's the headline. One voice's own uncertainty barely tracks where people disagree. Disagreement between the real voices does better, and adds to it. Disagreement between random-group voices tracks nothing. Real minus random is clearly above zero, so the kill criterion is passed.

**Slide 9: …and it is tiny** (~28 s) (source: noise ceiling: papers/notes/SYNTHESIS.md; catch@20% and JSD: analyze_random4.log)

> And now the honest scale. Against what's achievable, half the crowd predicting the other half at 0.93, our bar is tiny. If you defer the 20 percent most-contested-looking posts, you catch 25 percent of the truly contested ones, versus 20 by chance. And a jury of random groups matches the overall spread of verdicts just as well. Mixing voices helps; it's where they disagree that's real.

**Slide 10: What the voices learned: one harshness dial** (~29 s) (source: analyze_random4.log (PC1 share, interaction share); v1 jury.log (error corr 0.96, N_eff 1.03))

> What did the voices learn? Mostly one dial: how harsh you are. Clear-cut posts get the same verdict from everyone; borderline posts split harsh judges from lenient ones. That's a real fact about human disagreement, and random groups can't find it. But it's one dial, not a space of perspectives. The voices still make the same mistakes, and training noise is about as big as the signal.

**Slide 11: From bottle rocket to Saturn V** (~19 s) (source: MOONSHOT.md, The ladder)

> So, from bottle rocket to Saturn V. Every rung has a kill criterion. This one passed, barely. The obvious next step is voices that own real weights, because a soft prompt can only re-weight what the frozen model already does, which fits the one-dial finding.

**Slide 12: It flew. A little.** (~18 s)

> So: it flew, a little. Voices learned from real people disagree where people disagree, and random voices don't. It's small. Whether building the diversity into the weights makes it big enough to decide when to defer to humans is the next rung. Thanks.

**Slide 13: Caveats** (backup)

**Slide 14: Numbers** (backup)

**Slide 15: Can you read disagreement off activations?** (backup)
