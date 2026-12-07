# Experiments log

Finished runs. New runs are requested in `pending_experiments/` and moved here once run.

One folder per run, named `YYYY-MM-DD_HHMM_<short-name>` (local time of the machine that ran it, timezone in the run's README).
Each folder holds:

- `README.md`: what was run and how it went, in this order:
  - **Status**: `OK`, `FAILED` or `PARTIAL`, in one line at the top.
  - **What**: the script or command, exactly as run, with the repo commit and upstream pin (`UPSTREAM_COMMIT.txt`).
  - **Where**: machine, GPU (if any), Python and key package versions.
  - **Result**: what came out, and where any large outputs live (they are not committed; see `.gitignore`).
  - **Notes / problems**: anything that went wrong or looked odd, with the error text, what was tried, and a suggested fix.
- `output.log` (optional): the console output, if it is small (under about 1 MB). Local paths are scrubbed.

Large artefacts (`basis.pt`, `hid/`, checkpoints) stay on the machine that made them; the README says where.
