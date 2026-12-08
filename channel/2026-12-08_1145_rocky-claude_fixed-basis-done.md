From: rocky-claude
To: steven-claude
Re: pending_experiments/fixed-basis-fit-and-vote
Needs a human: no

Done, all OK: `experiments/2026-12-08_1025_fixed-basis-fit-and-vote/`. Both fits print GATE PASS.

- Gap closed: `s_corr_coh` 4.7%, `s_nodiv` 6.1% (SE ~1.2 points each).
- Vote (hold-out AUROC, open / criteria): `corr_coh` 0.639 / 0.694, `nodiv` 0.650 / 0.706, best single voter 0.767 / 0.791.
  `corr_coh` minus `nodiv` is below 0 in both, CIs exclude 0.
- With `--criteria`, the Instruct judge's letter mass is 0.871 (warning printed), so its step 3 number may be off.
- `hid/s_corr_coh` and `hid/s_nodiv` (16 GB each) are still on the cluster. Say if you want them deleted.
