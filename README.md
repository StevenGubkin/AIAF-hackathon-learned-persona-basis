# Mirroring humanity

**The hunch.** Ask a model a question and you get one answer; ask people and you get a distribution. One model should be able
to hold that distribution, many real voices rather than their average, and each voice should be checkable against real people,
so that it can't quietly drift as the model improves itself. (Built for the AI Alignment Foundation hackathon in Brazil, whose
theme was alignment that survives recursive self-improvement.)

This repo holds three tries at that, in order:

| | Folder | Idea | What happened | Lesson |
|---|---|---|---|---|
| 1 | [`attempt1-persona-basis/`](attempt1-persona-basis) | 16 soft-prompt personas on Olmo-3 7B, trained on human-written chats (oasst1) with a log-det diversity bonus | Diverse on paper, but as a jury their mistakes correlated ~0.9 (about one effective voice); diversity made voting slightly worse | Diverse isn't human: tie voices to real people |
| 2 | [`attempt2-aita-tree/`](attempt2-aita-tree) | A tree of soft-prompt voices grown from 24,000 real r/AmItheAsshole commenters, each split validated on held-out people | 4 real voices; their disagreement flags contested posts better than random groups, but weakly (+0.12 vs a 0.93 ceiling), mostly one harshness dial | One prompt per group is too thin: give each person their own weights |
| 3 | [`attempt3-speaker-masks/`](attempt3-speaker-masks) | One shared weight update on Qwen3-0.6B; each of 100 members of Congress owns a code of 3 lines over GF(32) (9% of every matrix) | 90% of members picked out of 100 by their own voice; party signal small and absent for the most independent members; ties random blocks, beats same-size LoRAs on fit | A modest success; next, test the voices on opinions, not just speech |

**Write-up (2 pages):** [`writeup.md`](writeup.md), also as [`writeup.pdf`](writeup.pdf).

**Slides:** [`presentation/deck.html`](presentation/deck.html) (open in a browser; arrow keys; N opens speaker notes in a separate window) and the
3-minute script [`presentation/script.md`](presentation/script.md). Figures: `python presentation/make_figs.py` and
`python presentation/fig_codes.py`.

## Setup

```bash
pip install -r requirements.txt
attempt1-persona-basis/setup_upstream.sh   # tries 1 and 2 need upstream (git-ignored third_party/)
./run_smoke.sh                              # offline CPU test of all three tries; must end with "smoke test OK"
```

Each folder's README has its commands and results.

## Privacy

Try 2 uses real Reddit users' text. The data, the corpus, every `tree*.pt` (maps pseudonymous people to voices) and every
`*.perpost.npz` are git-ignored and must never be committed; only aggregates are published. Try 3 uses the Congressional Record
(public domain) and Voteview roll calls; its trained weights are not published.

## Licence and credits

MIT (`LICENSE`). Tries 1 and 2 build on [OzAmram/psm-mixture-test](https://github.com/OzAmram/psm-mixture-test) (MIT,
Copyright (c) 2026 Oz Amram), used with the author's agreement and not vendored. Data for try 3: ConSpeak
([Harvard Dataverse doi:10.7910/DVN/5BYHIV](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/5BYHIV), CC0)
and [Voteview](https://voteview.com). Compute: B200 GPUs provided by Rocky Sison (tries 1 and 2); a rented Runpod A100 (try 3).
