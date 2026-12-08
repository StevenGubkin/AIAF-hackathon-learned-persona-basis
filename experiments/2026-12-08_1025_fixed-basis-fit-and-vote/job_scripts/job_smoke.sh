#!/usr/bin/env bash
source /data/rockysison/retreat-2026/persona-basis/env.sh
stamp smoke; ./run_smoke.sh 2>&1 | tee logs/smoke_sanity.log | tail -1; grep -q "smoke test OK" logs/smoke_sanity.log
