#!/usr/bin/env bash
# sanity-small check 2: items then vote (one GPU).
source /data/rockysison/retreat-2026/persona-basis/env.sh
stamp items
python persona_basis.py items --questions_per_split 40 --answers_per_q 1 --out items_pilot.jsonl 2>&1 | tee logs/items_pilot.log
stamp vote
python persona_basis.py vote --items items_pilot.jsonl \
    --swarm learned=basis.pt:final --swarm nodiv=basis_nodiv.pt:final \
    --swarm init=basis.pt:init --swarm random=basis.pt:random \
    --boot 500 --out vote_pilot 2>&1 | tee logs/vote_pilot.log
stamp done
