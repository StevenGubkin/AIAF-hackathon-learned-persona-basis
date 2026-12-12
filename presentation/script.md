# Script: A Mirror, Not a Monolith (3-minute video)

Every number is real: attempt3-speaker-masks/runs/summary.json (analyze.py) and the voice-centred party effect in presentation/make_figs.py for try 3;
attempt1-persona-basis/experiments/2026-12-08_1025_fixed-basis-fit-and-vote and attempt2-aita-tree/writeups/aita-tree-v1.md for tries 1 and 2.
Speaker notes in presentation/deck.html (press N to open them in a separate window) hold the same text. About 405 words, about 2.9 minutes at 140 words/min, leaving time for the pause and animations. Slide 14 is a backup, not in the video.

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

> The data: thirty years of the Congressional Record. A hundred members get a voice, a hundred are held out, and I oversampled the mavericks.

**Slide 10: Each voice belongs to its owner**

> On speeches the model never saw, ninety percent of members are picked out of a hundred by their own voice.

**Slide 11: Party is a whisper**

> How much does party matter? Raise e to the number on each bar and you get how many times more likely the model finds each word a member actually said. Their own voice: e to the 0.12, about thirteen percent more likely. A voice from their state: half a percent. A voice from their party: a fifth of a percent. Party is a whisper.

**Slide 12: Mavericks don't sound partisan**

> But who is it quiet for? Loyal members sound like their party. The fifty most independent sound like neither, in both parties, even for members it never trained on. The mirror kept the mavericks.

**Slide 13: A faster way to ask humanity**

> Why does this matter? A self-improving AI can't poll eight billion people before every decision, but it can ask a mirror of them. To be worth asking, the mirror has to keep each voice its own, keep the mavericks, and split the way people do. And because every voice is tied to real words, we can keep checking it.

**Slide 14: Backup: The geometry is free**

> (Backup, for questions.) The finite-field structure costs nothing against random blocks, and shared blocks leak nothing between voices. Against a hundred LoRA adapters of the same total size, it fits much better. The trade-off: you can't train a new voice in isolation.
