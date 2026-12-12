#!/bin/bash
# The three main runs with full evaluation. Usage: pod/main.sh <mask_lr> <lora_lr> [train_tokens_per_speaker]
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1  # model is cached by setup.sh; avoids Hub rate limits
MLR=$1; LLR=$2; TT=${3:-0}
mkdir -p runs
for mode in lines blocks; do
  python masks.py --mode $mode --lr $MLR --train_tokens $TT --mb 16 --out runs/$mode > runs/$mode.log 2>&1
  grep -E "^(RESULT|wrote)" runs/$mode.log
done
python masks.py --mode lora --lr $LLR --train_tokens $TT --mb 16 --out runs/lora > runs/lora.log 2>&1
grep -E "^(RESULT|wrote)" runs/lora.log
