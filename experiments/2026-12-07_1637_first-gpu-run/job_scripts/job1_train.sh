#!/usr/bin/env bash
# Stage 1, one train per job. $1 = out file, $2 = log name, rest = extra args (e.g. --lam_div 0).
source /data/rockysison/retreat-2026/persona-basis/env.sh
OUT=$1; NAME=$2; shift 2; BS=$(cat logs/bs.txt)
stamp "train $OUT bs=$BS $*"
python persona_basis.py train --pool pool.jsonl --out "$OUT" --ckpt --bs "$BS" "$@" 2>&1 | tee "logs/train_$NAME.log"
stamp done
