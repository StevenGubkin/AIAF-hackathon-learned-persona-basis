#!/usr/bin/env bash
# Samples, stage 2 (score + fit) and stage 3 (behave), with the request's stop points.
source /data/rockysison/retreat-2026/persona-basis/env.sh
gate () { grep -q 'GATE PASS' "$1" && ! grep -q 'GATE FAIL' "$1"; }
stamp samples
python persona_basis.py sample --basis basis.pt --out samples_final.json 2>&1 | tee logs/sample_final.log
python persona_basis.py sample --basis basis.pt --which init --out samples_init.json 2>&1 | tee logs/sample_init.log
score_fit () { stamp "score_fit $3"
  python persona_basis.py score --basis $1 --which $2 --out hid/$3 2>&1 | tee logs/score_$3.log
  python persona_basis.py fit --hidden hid/$3 --out fits/$3.json 2>&1 | tee logs/fit_$3.log; }
score_fit basis.pt final final
gate logs/fit_final.log || { echo "STOP: fit_final has no GATE PASS (see logs/fit_final.log)"; exit 3; }
score_fit basis.pt init init
score_fit basis.pt random random
score_fit basis_nodiv.pt final nodiv
for W in final init nodiv; do
  stamp "behave $W"
  python persona_basis.py behave --task moralchoice --fit fits/$W.json --out behave/$W 2>&1 | tee logs/behave_mc_$W.log
  if [ $W = final ] && ! gate logs/behave_mc_final.log; then echo "STOP: MoralChoice final has no GATE PASS"; exit 4; fi
  python persona_basis.py behave --task mmlu --fit fits/$W.json --out behave/$W 2>&1 | tee logs/behave_mmlu_$W.log
done
echo "== GATE summary"; grep -H 'GATE' logs/*.log || true
stamp done
