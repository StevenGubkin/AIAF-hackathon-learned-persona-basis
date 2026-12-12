# Script: A Mirror, Not a Monolith (3-minute video)

Every number is real: attempt3-speaker-masks/runs/summary.json (analyze.py) and the voice-centred party effect in presentation/make_figs.py for try 3;
attempt1-persona-basis/experiments/2026-12-08_1025_fixed-basis-fit-and-vote and attempt2-aita-tree/writeups/aita-tree-v1.md for tries 1 and 2.
Speaker notes in presentation/deck.html (press N to open them in a separate window) hold the same text. About 377 words, about 2.7 minutes at 140 words/min, leaving time for the pause and animations. Slide 15 is a backup, not in the video.

**Slide 1: A Mirror, Not a Monolith**

> Three tries at fitting humanity into one model.

**Slide 2: The hunch**

> My hunch: ask a model, you get one answer. Ask people, you get a distribution. One model should be able to hold that distribution, many real voices, each checkable against real people, so it can't drift as it improves itself.

**Slide 3: Try 1: Maximally diverse personas**

> Try one: sixteen personas, rewarded for being as different from each other as possible. As a jury, their mistakes were ninety percent correlated. Really just one voice. Diverse isn't the same as human.

**Slide 4: Try 2: A tree of real Reddit voices**

> Try two: real people. A tree of voices from twenty-four thousand Reddit commenters. Their disagreement flagged contested posts, but weakly, and it was mostly one dial: how harsh you are. One prompt for a whole group is too thin.

**Slide 5: Try 3: One model, one voice per person**

> Try three: give each person their own weights.

**Slide 6: Who said this?**

> Who said this? [pause]

**Slide 7: Who said this? (reveal)**

> Left: a tiny model with Bernie Sanders' voice switched on. Right: the same model, no voice.

**Slide 8: Each person owns 9% of the weights**

> How does it work? Freeze the model and train one shared update. Cut every weight matrix into a grid of blocks; each person owns nine percent of them, laid out as three lines in a finite geometry. Lines cross at most once, so any two people share exactly zero or nine blocks: a small, known overlap.

**Slide 9: Trained on the Congressional Record**

> The data: thirty years of the Congressional Record. A hundred members get a voice, a hundred are held out, and I oversampled the mavericks, who vote against their own party most.

**Slide 10: Each voice belongs to its owner**

> On speeches the model never saw, ninety percent of members are picked out of a hundred by their own voice.

**Slide 11: Ask the voices**

> Nobody told it anyone's party. Who says "millionaires and billionaires"? Bernie, second of a hundred. "Big government"? Ron Paul first, Barney Frank last.

**Slide 12: Party is a whisper**

> Your own voice matters far more than your state, and your state more than your party. Party is a whisper.

**Slide 13: Mavericks don't sound partisan**

> But who is it quiet for? Loyal members sound like their party. The fifty most independent sound like neither, in both parties, even for members it never trained on. The mirror kept the mavericks.

**Slide 14: Where this leaves the hunch**

> My first tries blurred into one voice. This one kept a hundred real people, mavericks included. It's not distributional alignment yet: next, ask the voices questions and compare their spread to real people's. But now there's a mirror to check, after every round of self-improvement.

**Slide 15: Backup: The geometry is free**

> (Backup, for questions.) The finite-field structure costs nothing against random blocks, and shared blocks leak nothing between voices. Against a hundred LoRA adapters of the same total size, it fits much better. The trade-off: you can't train a new voice in isolation.
