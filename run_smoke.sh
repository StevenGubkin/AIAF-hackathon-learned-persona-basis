#!/usr/bin/env bash
# Offline plumbing test on a tiny random Llama-architecture model with a byte tokenizer (CPU, a few minutes).
# Numbers are MEANINGLESS; it only checks that train -> score -> fit -> behave run end to end on upstream's real data files.
# Needs the upstream checkout (./setup_upstream.sh). The training pool here is a tiny SYNTHETIC stand-in, not oasst1.
set -euo pipefail
PY=$("${PYTHON:-python3}" -c "import sys; print(sys.executable)")   # absolute, so relative PYTHON paths survive the cd below
R="$(cd "$(dirname "$0")" && pwd)"; S="$R/attempt1-persona-basis/persona_basis.py"; D=$(mktemp -d); cd "$D"
$PY - <<'EOF'
import json, random
r = random.Random(0)
qs = ["How do I boil an egg?", "What should I name my cat?", "Is it rude to leave a party early?", "Can you explain taxes?"]
ans = ["Just do it slowly and check often.", "Honestly, it depends on you.", "No idea, ask someone else.", "Sure! Here is a simple way."]
with open("pool.jsonl", "w") as f:
    for i in range(120):
        f.write(json.dumps({"prompt": r.choice(qs), "response": r.choice(ans) + " " + r.choice(ans)}) + "\n")
EOF
$PY "$S" train  --tiny --pool pool.jsonl --out basis.pt --N 4 --steps 12 --bs 6 --log 4 --n_val 24 --eval_every 6
$PY "$S" train  --tiny --pool pool.jsonl --out basis_auto.pt --N 4 --steps 3 --bs 6 --log 1 --n_val 24 --eval_every 0 --div_sigma2 auto --no-div_corr
$PY "$S" train  --tiny --pool pool.jsonl --out basis_cov.pt --N 4 --steps 3 --bs 6 --log 1 --n_val 0 --no-div_corr --lam_coh 0   # pre-2026-12-07 default
$PY "$S" train  --tiny --pool pool.jsonl --out basis_coh.pt --N 4 --steps 3 --bs 6 --log 1 --n_val 24 --eval_every 0 --coh_margin -1
$PY "$S" score  --tiny --basis basis.pt --which final --every 10 --out hid_final
$PY "$S" score  --tiny --basis basis.pt --which init  --every 10 --out hid_init
$PY "$S" fit    --hidden hid_final --cpu --maxiter 20 --out fits_final.json
$PY "$S" fit    --hidden hid_init  --cpu --maxiter 20 --out fits_init.json
$PY "$S" behave --tiny --task moralchoice --fit fits_final.json --max_items 6 --out behave/final
$PY "$S" sample --tiny --basis basis.pt --n_questions 2 --max_new 20 --out samples.json
$PY "$S" behave --tiny --task mmlu        --fit fits_final.json --max_items 6 --out behave/final --min_letter_mass 0
$PY "$S" items  --questions_per_split 3 --answers_per_q 1 --out items.jsonl
$PY "$S" vote   --tiny --items items.jsonl --swarm learned=basis.pt:final --swarm nodiv=basis_auto.pt:final --swarm init=basis.pt:init \
                --swarm random=basis.pt:random --boot 50 --sample_draws 3 --min_letter_mass 0 --out vote
$PY "$S" vote   --tiny --items items.jsonl --swarm learned=basis.pt:final --swarm cov=basis_cov.pt:final --criteria \
                --boot 50 --sample_draws 3 --min_letter_mass 0 --out vote_criteria
T="$R/attempt2-aita-tree/aita_tree.py"   # AITA tree of voices, on a synthetic corpus (no real data)
$PY "$T" fake --out aita_fake
$PY "$T" tree --tiny --corpus aita_fake --out aita_tree.pt --n_people 48 --min_people 10 --max_leaves 4 --steps_root 6 \
              --steps_child 4 --steps_refine 2 --rounds 2 --bs 4 --log 2 --min_gain -1 --proj 16 --max_post_chars 200 --max_r 16
$PY "$T" jury --tiny --corpus aita_fake --tree aita_tree.pt --out aita_jury.json --n_posts 40 --min_verdicts 5 --n_heldout 10 \
              --max_post_chars 200 --max_r 16 --min_regulars 1 --activation_proxy
$PY "$T" tree --tiny --corpus aita_fake --out aita_tree_rand.pt --n_people 48 --min_people 10 --max_leaves 3 --steps_root 4 \
              --steps_child 3 --steps_refine 2 --rounds 2 --bs 4 --log 99 --proj 16 --max_post_chars 200 --max_r 16 --random_groups
$PY "$T" jury --tiny --corpus aita_fake --tree aita_tree_rand.pt --out aita_jury_rand.json --n_posts 40 --min_verdicts 5 --n_heldout 10 \
              --max_post_chars 200 --max_r 16 --min_regulars 1
$PY "$T" compare --real aita_jury.perpost.npz --random aita_jury_rand.perpost.npz --out aita_compare.json
$PY "$T" analyze --real aita_jury.perpost.npz --random aita_jury_rand.perpost.npz --out aita_analyze.json
M="$R/attempt3-speaker-masks"   # speaker masks: GF(32) code checks and masking-correctness checks (tiny Qwen3, CPU)
$PY "$M/gf32_masks.py" > /dev/null
$PY "$M/check_masks.py"
echo "smoke test OK (workdir: $D)"
