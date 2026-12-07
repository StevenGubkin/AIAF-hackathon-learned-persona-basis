# Smoke test, 2026-12-07 16:13 (UTC-3)

**Status: OK.** `smoke test OK` on the last line, exit code 0, 42 s.

## What

```
./setup_upstream.sh
PYTHON="$PWD/.venv/bin/python" ./run_smoke.sh
```

- Repo commit: `169504e` (main)
- Upstream pin: `c57238e` (`UPSTREAM_COMMIT.txt`)
- Also ran earlier on the old pin `6a1b369` (before pulling `169504e`), with the same result. The upstream files this repo
  imports are identical between the two pins.

## Where

Laptop, Apple M5 Pro, CPU only (the smoke test needs no GPU). Fresh venv: Python 3.12, torch 2.15.0, transformers 5.27.0,
numpy 2.5.5, scipy 1.18.1.

## Result

Every stage ran: train, score (final and init), fit (final and init), behave (MoralChoice), sample, behave (MMLU).
Full console output: `output.log`. Numbers are meaningless by design (tiny random model).

## Notes / problems

1. **`PYTHON` must be an absolute path.** `run_smoke.sh` `cd`s into a temp dir before calling `$PY`, so
   `PYTHON=.venv/bin/python ./run_smoke.sh` fails with `.venv/bin/python: No such file or directory`.
   Suggested fix: in `run_smoke.sh`, resolve it before the `cd`, e.g. `PY=$(command -v "${PYTHON:-python3}")`
   or `PY=$(realpath ...)`.
2. **Expected, not bugs** (tiny random model): the `sample` output is gibberish, `behave` warns
   `a model puts 0.007 < 0.9 on the answer letters (format problem)`, and the generic-header check vs upstream's
   stored scores is far off (`tiny model: not comparable`).
3. **Worth a glance before the GPU run:** in `fit`, two lambda values of the upstream L-BFGS fit end with
   `ABNORMAL: ` (lambda 0.0001 and 0.01; lines 29 and 31 of `output.log`). Probably harmless with `--maxiter 20`
   on a random model, but if it shows up on the real run it means the line search failed for that lambda.
4. System Python here is 3.14 with no torch; a 3.12 venv was used. No version problems seen with transformers 5.x.
