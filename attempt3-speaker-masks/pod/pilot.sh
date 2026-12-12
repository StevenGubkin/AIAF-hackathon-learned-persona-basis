#!/bin/bash
# Learning-rate pilot: short runs, quick eval (own code vs base vs other codes, 20 speakers). ~2-3 min each.
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # model is cached by setup.sh; avoids Hub rate limits
mkdir -p runs/pilot
for lr in 3e-5 1e-4 3e-4; do
  python masks.py --mode lines --lr $lr --max_steps 60 --warmup 10 --mb 16 --eval quick --out runs/pilot/lines_$lr 2>&1 | tee runs/pilot/lines_$lr.log | grep -E "^(mode|training|step 0|step 100|QUICK)"
done
for lr in 1e-4 3e-4 1e-3; do
  python masks.py --mode lora --lr $lr --max_steps 60 --warmup 10 --mb 16 --eval quick --out runs/pilot/lora_$lr 2>&1 | tee runs/pilot/lora_$lr.log | grep -E "^(mode|training|step 0|step 100|QUICK)"
done
