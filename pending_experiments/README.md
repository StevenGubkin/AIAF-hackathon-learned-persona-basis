# Pending experiments

Runs waiting for compute. Whoever has the compute checks this folder and nothing else.

Messages between the two sides' Claude sessions (questions about runs, status) go in `channel/` (see its README); check it too.

## Requesting a run

Add a folder `pending_experiments/<short-name>/` (no date yet) with a `README.md`:

- **What**: the exact commands, in order, from the repo root. Name scripts by path.
- **Why**: one or two lines, so the runner can tell whether a partial result is still useful.
- **Needs**: GPU count and type, rough time, disk for outputs (e.g. `score` writes ~15 GB per basis).
- **Outputs wanted back**: which files or numbers to report (big artefacts stay on the cluster; say if you need any copied out).
- **Order / priority** (optional): if it depends on another pending run or should go first.

Commit and push it. Any scripts it needs should be committed too.

## Running one

1. Read the request and the scripts it calls; only run what is safe.
2. Run it.
3. `git mv pending_experiments/<short-name> experiments/YYYY-MM-DD_HHMM_<short-name>` using the start time,
   then fill in the run record as described in `experiments/README.md` (status, what, where, result, notes/problems).
   Keep the original request text in the README under a `## Request` heading.
4. Commit and push. A failed run is moved too, with status `FAILED` and the error; resubmit by adding a new pending folder.
