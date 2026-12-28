# C31 V4 — Retrospective QC replay, no shooting

This diagnostic reads **only** the 40 completed C31 V3 pointwise JSON files, the V3 precommitment and original C11 production index/modal slices. It neither loads PINNs nor invokes root finders. The output is a new directory `results/analysis/C31_qc_replay_v4` (create-only).

- **A42:** Replay the previously frozen A42 modal boundary rule `max(0.01, 1.3*exp(-10*alpha))`, without altering any other V3 spectral, independent or modal check. Replaying recorded diagnostics is not a new physical integration.
- **B34:** Retain **every** V3 threshold; **no automatic acceptance**. Compare reconstructed C31 boundary and matching errors to the historical C11 slice diagnostics at the same 20 B points, distinguishing baseline inconsistencies from genuinely inaccurate reconstruction. Do not use reference eigenvalues to decide the online acceptance condition.

## Jean Zay

```bash
cd "$WORK/Part_III"
unzip -l C31_QC_REPLAY_V4_20261016.zip
unzip -n C31_QC_REPLAY_V4_20261016.zip
module load pytorch-gpu/py3/2.1.1
python code/scripts/analysis/c31_qc_replay_v4.py
cat results/analysis/C31_qc_replay_v4/C31_QC_REPLAY_SUMMARY_v4.json
```

Preserve every V1–V3 source and result, both frozen checkpoints, and the original C11 reference. If an output already exists, the script refuses to overwrite it. No `sbatch` is needed.

If B34 C11 matching residuals pass 1e-7 but candidate matching residuals are larger, pursue a precision/box convergence experiment on the five identified points. If the C11 baseline itself violates the V3 rule, a finite-domain/tolerance audit is necessary before a new benchmark QC can be frozen.
