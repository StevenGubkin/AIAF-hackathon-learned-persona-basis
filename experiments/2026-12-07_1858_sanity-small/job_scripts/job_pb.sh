#!/usr/bin/env bash
# Generic persona_basis step: $1 = log name (logs/<name>.log), rest = persona_basis.py arguments.
source /data/rockysison/retreat-2026/persona-basis/env.sh
NAME=$1; shift
stamp "$NAME: persona_basis.py $*"
python persona_basis.py "$@" 2>&1 | tee "logs/$NAME.log"
stamp done
