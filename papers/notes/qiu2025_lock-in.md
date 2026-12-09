# Qiu, He, Chugh & Kleiman-Weiner 2025, "The Lock-in Hypothesis: Stagnation by Algorithm" (ICML 2025, arXiv 2506.06166)

## 1. Summary

Three parts. (i) **Formal model** (Sec. 3): N Gaussian-estimating agents who share aggregate beliefs through a trust matrix W;
because agents cannot see others' private evidence, they double-count. Thm 3.2: if spectral radius rho(W) > 1, some agent's
belief converges to a wrong value with probability 1 (all agents if W invertible). For one AI and N-1 humans (AI trusts each human
lambda1, humans trust AI lambda2, no human-human edges), lock-in to a false belief iff (N-1) lambda1 lambda2 > 1 (Cor. 3.3; phase
change shown in Fig. 1); with N=101 this needs only lambda1, lambda2 > 0.1. (ii) **LLM agent simulation** (Sec. 4): 100
GPT-4.1-nano agents hold r/ChangeMyView belief statements, consult an "authority" (also GPT-4.1-nano) that reads all agents' beliefs;
GPT-4.1 places beliefs on a [0,1] axis. Over 200 rounds entropy drops and beliefs converge, often to an *extreme* (~0.9 or ~0.1),
robust over 8 runs and 4 topics (Fig. 3-4). (iii) **WildChat** (Sec. 5): 837,989 conversations from 167,062 users over 12 months;
5,446,744 concepts extracted by LLM, hierarchically clustered into a concept tree T; primary metric **lineage diversity**
D = (log|T| - log E_{u,v}[ |T| / |T_lca(u,v)| ]) / log|T| over the top 2.5% value-laden concepts (1 = unrelated concepts, 0 =
identical). Secondary: depth diversity, topic entropy (cut at 1% clusters), Jaccard distance. Regression kink design at the dates
WildChat switched model versions finds downward kinks for gpt-3.5-turbo-0613 (p=.024), gpt-4-1106 (p=.018), gpt-4-0125 (p=.008)
on the primary metric (Fig. 5, Table 1); ambiguous for 3.5-turbo-0125 on secondary metrics; per-user regression (top 1% users,
controlling for identity, language, engagement) gives a decrease at p=.07 on the primary metric. GPT-3.5 overall time trend is
mixed (one metric rises). Authors call it "early-stage evidence", confounders not ruled out (Sec. 6).

## 2. What it means for us

- **(c) The "mirror" design IS their feedback loop.** MOONSHOT's chorus is a mirror that re-trains on people whose views were
  shaped by the spokesperson; the spokesperson consults the chorus; people trust the spokesperson. In their notation lambda1 = how
  strongly a chorus update follows current people, lambda2 = people's trust in the spokesperson. Cor. 3.3 says the loop locks in
  once (N-1) lambda1 lambda2 > 1, which is a weak condition. Implications for MOONSHOT "Mirror and monitor": (1) the versioned frozen
  chorus is not optional; it is the only component outside the loop, so the influence monitor must compare against a *frozen*
  version, never against the current mirror; (2) the reweight/retrain/grow update rate is lambda1; the deliberative body that
  approves updates is effectively choosing lambda1, so say so. Worth a paragraph in MOONSHOT.
- **(b) Lineage diversity is a tree-aware diversity metric and we have a tree.** Our people tree plays the role of their concept tree.
  Two direct uses for the "collapse to unimodal = RSI warning" monitor:
  1. *Population lineage diversity*: route each active person (or each comment-writer in a time window) to a leaf; D = normalised
     log of the expected (|people| / |people under LCA of two random people|). It falls when people migrate into one branch, and it
     discounts migration between sibling leaves relative to migration across the root, which plain entropy over leaf shares does not.
  2. *Verdict lineage diversity per post*: sample two verdict-givers from the jury (leaves weighted), D over the LCA of their leaves,
     restricted to pairs that disagree. A "contested within one subtree" post differs from a "contested across the root" post.
  Both are cheap given `tree.splits.json` and the routing; neither needs the GPU.
- **(b) Regression kink design for the influence monitor.** MOONSHOT asks "was the shift sudden, right after a model release".
  RKD at release/switch dates, plus the per-user regression controlling for identity, is the ready-made method. The AITA corpus
  (2023-24) spans several ChatGPT/GPT-4 releases, so a retrospective test is possible: monthly real verdict entropy on posts, share of
  regulars routed to each branch, per-person drift between leaves, kinks at release dates. Caveats (mine, not verified in the paper):
  Reddit's mid-2023 API change and moderator protests changed who posts on Reddit, and some AITA posts/comments in 2023-24 are likely
  LLM-written; both would produce kinks unrelated to belief change. Use as an exploratory analysis only.
- **(c) Collapse can be to an extreme, not to the middle.** In their simulation the group converges to ~0.9 or ~0.1. A monitor
  keyed on "mean verdict drifts" or "spokesperson departs from centre" can miss a chorus that is collapsing onto one pole; entropy,
  between-voice MI and lineage diversity catch it. Keep shape metrics, not location metrics, as the tripwire.
- **(c) Their evidence is weak** (three kinks, p=.008-.024, a per-user effect at p=.07, some metrics up). Do not cite it as proof that
  lock-in is happening; cite it as the measurement design and the formal condition.
- **(e) Novelty:** MOONSHOT's row is accurate. They measure diversity of human *messages to* the AI (topics), not perspectives on
  fixed items, and have no ensemble of voices or frozen reference of human disagreement.

## 3. Before Thursday vs later

- Before Thursday: nothing. Only weakly relevant to the jury test itself.
- Later: (a) add lineage diversity over our tree as one of the monitor statistics (cheap, CPU, after the tree exists); (b) consider a
  retrospective RKD on the 2023-24 AITA corpus as a first "influence monitor" pilot, with the Reddit-API and LLM-written-content
  confounds named up front; (c) add the (N-1) lambda1 lambda2 argument to MOONSHOT's mirror section.
