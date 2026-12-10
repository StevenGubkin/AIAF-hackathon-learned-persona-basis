# Presentation script (REAL DATA)

About 641 words, roughly 4.6 minutes at 140 words per minute.
Every number cites an experiments record or repo file. Narration below is also in the deck's speaker notes (press N).

**Slide 1: Does machine disagreement track human disagreement?** (~15 s)

> When should an AI act on its own judgment, and when should it hand the question to people? One reasonable answer: when people would disagree. We ran a small test of whether a model can tell.

**Slide 2: Why: AI that trains AI** (~31 s)

> Why does this matter? AI systems increasingly help train their successors: they generate the data, judge the outputs, write the feedback. Each of those is a judgment humans used to make, now taken at machine speed. Humans can't review every step, so the system has to know which judgments people would disagree on, and hand those back. And if its picture of human opinion narrows toward one view, that's a warning sign.

**Slide 3: One model gives you a point estimate** (~22 s) (source: local corpus aggregates, eval posts with >= 20 verdicts (data/ stays private; only shares shown))

> Ask a model a moral question and you get one answer: a point estimate. Ask a hundred people and you get a distribution. Sometimes it's tight, and the machine may act. Sometimes it's split down the middle, and the question should go to humans. We want models that know which is which.

**Slide 4: Prompted diversity is fake diversity** (~24 s) (source: experiments/2026-12-08_1025_fixed-basis-fit-and-vote; Nine Judges, Two Effective Votes; Kim et al. ICML 2025)

> The obvious fix is to prompt one model with many personas. It doesn't work. In our earlier run, sixteen persona prompts made almost perfectly correlated mistakes: about one point one independent voters out of sixteen. Published work finds nine frontier judges give about two effective votes. So we tried learning voices from real people's judgments instead.

**Slide 5: What we built** (~29 s) (source: kill criterion: MOONSHOT.md ladder rung 1, commit be6a86d (2026-12-08 23:20 -03), before the run)

> So instead of writing personas, we learned voices from real people. A frozen 7-billion-parameter model; each voice is a learned soft prompt. Two thousand Reddit regulars. The tree splits people and keeps a split only if each half predicts its own people's held-out comments better. The control is the same pipeline with people split at random. We wrote down the kill criterion the night before the run.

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

**Slide 11: What would make it bigger** (~24 s) (source: writeups/aita-tree-v1.md, Next)

> What would make it bigger? Voices with their own weights, because a soft prompt can only re-weight what the frozen model already does, which fits the one-dial finding. All nineteen thousand training people instead of two thousand. Several seeds per voice, since training noise is as big as the signal. And baselines we didn't get to. The moon shot: instead of a shoggoth wearing a smiley-face mask, a model that is an explicit mirror of humanity, with voices you can inspect and a spread that matches the real spread of human views.

**Slide 12: Summary** (~14 s)

> To sum up: voices learned from real people disagree where people disagree, and random voices don't. The signal is real and small, far from good enough to decide when to defer. Thanks.
