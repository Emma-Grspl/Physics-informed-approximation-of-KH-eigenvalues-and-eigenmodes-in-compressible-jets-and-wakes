# C31 V6 — B34 two-point numerical root acceptance check

The V5 refinement of B points 25 and 26 produced low residuals but the `solve_once()` internal `accepted` flag was False. The original `C30J42` root tolerance is `1e-9`. V5 had explicitly tightened it to `1e-10`; its roots lie between those two tolerances. The original solver also requires a positive interior ci, so V6 preflight checks the source V5 reports for inactive ci bounds and every OTHER V5 numerical/modal check already passing before submission.

Changes to the **versioned V5 copy only**:
- Target only B points 25 and 26 (original 40-point precommitment unchanged).
- Preserve `C11_SETTINGS` numerical integration, optimization tolerances 1e-12, max_nfev 200, two parameterizations, B34 SHA controls, and all independent/modal QC.
- Restore `root_tolerance=1e-9`, as `NUM_CONFIG` requires. Boundary amplitude remains diagnostic, matching remains < 1e-7, independent L40 remains < 1e-6.
- Write results solely under `results/analysis/C31_b34_root_acceptance_v6/`.

No trained models or V3/V4/V5 data will be modified. This is a numerical diagnostic only, not a measured acceleration or a final 20/20 validated benchmark. No C11 eigenvalue is used for initialization or stopping.

## Jean Zay

```bash
cd "$WORK/Part_III"
unzip -l C31_B34_ROOT_ACCEPTANCE_V6_20261019.zip
unzip -n C31_B34_ROOT_ACCEPTANCE_V6_20261019.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c31_b34_root_acceptance_v6.py --preflight
bash code/scripts/hpc/C31_B34_ROOT_SUBMIT_V6.sh
bash code/scripts/hpc/C31_B34_ROOT_CHECK_V6.sh
python code/scripts/analysis/c31_b34_root_acceptance_summary_v6.py
```

Only run the submit command after the preflight passes. Jobs: two independent CPU array tasks, 30 minutes each. No more computation is triggered by the check or summary scripts.
