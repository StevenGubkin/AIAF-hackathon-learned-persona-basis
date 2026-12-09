# Related papers

PDFs are git-ignored (third-party copyright): fetch them from arXiv with the IDs below. Notes on each, written for this
project, are in `notes/` (`notes/_BRIEF.md` is what the readers were asked to look for; `notes/SYNTHESIS.md` pulls them together).

| File | arXiv | Theme |
|---|---|---|
| scruples2021 | 2008.09094 | AITA verdict distributions, one model |
| plepi2022_aita-annotators | 2210.14531 | AITA commenters as individual annotators |
| pluralistic-moral-gap2026 | 2507.17216 | LLMs vs humans on contested AITA cases |
| davani2022_multi-annotator | 2110.05719 | Per-annotator heads; spread predicts disagreement |
| crowd-calibrator2024 | 2408.14141 | Abstain when the crowd would disagree |
| ni2025_llm-annotator-disagreement | 2506.19467 | Can LLMs predict annotator disagreement? |
| gordon2022_jury-learning | 2202.02950 | Jury learning |
| meister2025_distributional-alignment | 2411.05403 | Benchmark for matching opinion distributions |
| li2023_data-driven-persona-softprompts | 2311.04978 | Soft prompts per cluster of real people |
| bui2025_mixture-of-personas | 2504.05019 | Mixture-of-personas population simulation |
| subpop2025 | 2502.16761 | Fine-tuning on survey data for opinion distributions |
| conditioned-comment-prediction2026 | 2602.22752 | Simulating individual social-media users |
| chronopoulou2022_tree-adapters | 2112.08786 | Tree of adapters, gradients along paths |
| gururangan2023_c-btm | 2303.14177 | Cluster-branch-train-merge experts |
| modular-pluralism2024 | 2406.15951 | Community LMs for pluralistic alignment |
| em-dpo2024 | 2405.15065 | Latent preference types found by EM |
| dierking2026_perspective-collapse | 2610.02614 | Default collapse in post-training |
| qiu2025_lock-in | 2506.06166 | Lock-in hypothesis |
| sorensen2024_pluralistic-roadmap | 2402.05070 | Roadmap to pluralistic alignment |
| park2024_generative-agents-1052 | 2411.10109 | Simulating 1,052 real people |
| kossen2024_semantic-entropy-probes | 2406.15927 | Hidden-state probes for semantic entropy |
| phillips2026_semantic-self-distillation | 2602.04577 | Predicting answer distributions from hidden states |
| petrov2023_soft-prompt-limits | 2310.19698 | What soft prompts / prefix tuning can and can't do |
| shared-trunk-ensembles2026 | 2611.02699 | Shared-trunk ensembles under-express uncertainty |

Fetch all: `while read f id _; do curl -sL -o $f.pdf https://arxiv.org/pdf/$id; done` over the table rows.
