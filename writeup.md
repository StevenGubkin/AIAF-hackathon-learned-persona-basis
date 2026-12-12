# A Mirror, Not a Monolith: three tries at fitting humanity into one model

**Steven Gubkin** · AI Alignment Hackathon in Brazil · AI Alignment Foundation · December 2026

Code, data pointers and run records: github.com/StevenGubkin/AIAF-hackathon-mirroring-humanity

## The hunch

Ask a model a question and you get one answer; ask people and you get a distribution. A model meant to stay aligned with
humanity through recursive self-improvement should be able to hold that distribution, many real voices rather than their
average, and each voice should be **checkable against what a real person actually said**. Values defined inside the model can
drift as it rewrites itself; people's recorded words cannot. A mirror whose voices stay distinct, and stay faithful to their
owners, is something we can re-test after every round of self-modification. If the voices blur into one, that is a warning
light. This project is three attempts to build such a mirror; the first two failed instructively, the third partly worked.

## Try 1: maximally diverse personas

Sixteen soft-prompt personas on frozen Olmo-3 7B, trained only on human-written chats (OpenAssistant oasst1), with a log-det
bonus that pushes their per-example log-likelihoods apart, plus a coherence floor. They came out diverse on paper (effective
rank 11.7 of 16 on held-out answers), but as a voting jury their mistakes correlated 0.87-0.92, about 1.1 effective voices,
and the diverse basis voted slightly worse than one trained without the diversity term (AUROC -0.011 [-0.019, -0.004]).
**Lesson: diversity in the abstract isn't human diversity. Tie each voice to real people.**

## Try 2: a tree of real Reddit voices

Soft-prompt voices on Olmo-3 7B grown as a tree from 24,000 regular r/AmItheAsshole commenters; a split was kept only if each
child predicted its own people's held-out comments better than the other child did. Four real voices emerged. Their
disagreement predicted which posts people disagree about better than voices from random groups (paired Spearman +0.16
[+0.09, +0.22]), but weakly (+0.12 beyond a single voice's own uncertainty, against a split-half ceiling of 0.93), and 62% of
their differences were one fixed "harshness" lean. **Lesson: one prompt for a whole group is too thin. Give each person
their own weights.**

## Try 3: one model, one voice per person

**Method.** Freeze Qwen3-0.6B and train one shared update Δ to all 7 attention and MLP matrices in every layer (440M
parameters). Cut each matrix into a 32 × 32 grid of blocks; person *k*'s weights are W + mask_k ⊙ Δ, where mask_k selects 96
of the 1,024 blocks (9.4%). The 96 blocks are three parallel lines β = sα + c over the finite field GF(32), one slope *s* and
three intercepts per person. Lines with the same slope never meet and lines with different slopes meet exactly once, so any two
people share exactly 0 or 9 blocks, and every row and column of the grid holds exactly 3 blocks per person: overlap is small and
known in advance, and any mix of 100 people can be served in one batch with about 9% extra compute, routed like a
mixture of experts. A person's own data is just four small numbers; everything else is shared. Each training step takes 8
people, one micro-batch each, so overlapping codes are fit jointly. Baselines at the same total storage: 96 *random* blocks per
person, and a separate rank-7 LoRA per person (4.4M parameters each).

**Data.** The Congressional Record by speaker, 1995-2024 (ConSpeak, CC0). Independence is each member's party-unity
defection rate from Voteview roll calls (how often they voted against their own party's majority on the 18,019 votes where
most Democrats and most Republicans voted opposite ways). From 440 eligible members (enough text, ≥ 200 such votes, never
switched party) we took the 50 most independent and 50 at random from each third of the rest, split 100 trained / 100
held-out, balanced on independence band × caucus × chamber. Each member's latest 8k tokens of speeches are held out for
testing; trained members get 0.4M tokens of earlier speeches, whose last 4k tokens choose the learning rate (3e-4 for all
methods, bracketed). One run each on a rented A100, about 4 GPU-hours in all.

**Results.** All on held-out speeches; brackets are 95% bootstrap intervals over members.

| | GF(32) lines | Random blocks | LoRA rank 7 |
|---|---|---|---|
| Own voice better than the base model (nats/token) | 0.516 [0.49, 0.54] | 0.513 | 0.404 |
| Own voice better than other members' voices | 0.121 [0.11, 0.14] | 0.121 | 0.152 |
| Own voice is best of 100 (top 1 / top 5; chance 1%) | **90% / 98%** | 88% / 97% | 85% / 93% |

- **Voices are specific to their owners**: 90 of 100 members are picked out of 100 by their own voice on speeches the model
  never saw. Although the model was never told anyone's party, the probability of "millionaires and billionaires" ranks Bernie Sanders' voice 2nd of 100;
  "big government" ranks Ron Paul's first and Barney Frank's last.
- **The structure is free**: lines tie random blocks on specificity (paired difference +0.0002 [-0.0012, +0.0016]), and
  sharing blocks causes no measurable crosstalk (voices sharing 9 blocks help each other 0.394 nats vs 0.398 for voices
  sharing none). Against same-size per-person LoRAs, the masks fit each member better (+0.11 nats/token) because shared blocks
  learn common "Congress English" together, while LoRA voices are slightly more distinct from each other (+0.03).
- **Party is a whisper, and mavericks don't have it.** After removing each voice's overall quality (measured on held-out
  members only), same-party voices fit a member's speeches better than other-party voices by about 0.002 nats/token, against
  0.006 for same-state voices and 0.12 for the member's own voice. This party advantage falls with independence (Spearman
  -0.25 [-0.38, -0.11] with defection rate) and is zero for the 50 most independent members. The trend holds within each party
  (-0.26 Democrats, -0.25 Republicans), for held-out members the voices never saw, with random blocks and LoRA, and after
  controlling for the era of each member's speeches (-0.22). The mirror kept the people who don't fit the party line.

## Limitations and next steps

This is one seed of a 0.6B model, which invents facts; generations are synthetic, not quotes. The voices were scored on how
well they predict speeches, not on opinions, so this is not yet distributional alignment: party and region together are a small
part of what distinguishes speakers, and the sample is House-heavy, with many mavericks from the 1990s and 2000s. Voices are
entangled: training a new one touches blocks nine others use. Next: ask the voices questions with known human answers (roll-call
votes, survey items) and compare the spread of their answers with how real people split; scale codes to larger fields
(GF(128) gives 5,334 voices with the same exact-overlap property, each owning 2.3% of blocks); and compare against a shared fine-tune plus per-person LoRAs.

**Related work.** Superposed task masks (Wortsman et al. 2020, Supermasks in Superposition), sparse fine-tuning that limits
interference (Ansell et al. 2022), and finite-geometry codes in LDPC design (Kou, Lin and Fossorier 2001) are closest; per-group
soft prompts for annotators (Li et al. 2023) and annotator-disagreement modelling (Davani et al. 2022) informed try 2; try 1
builds on Oz Amram's psm-mixture-test. What is new here is designed, exactly-overlapping per-person weight codes with balanced
batched serving, applied to real people and tested for whether independent voices survive.

*Compute: B200 GPUs provided by Rocky Sison (tries 1-2); a rented Runpod A100 (try 3).*
