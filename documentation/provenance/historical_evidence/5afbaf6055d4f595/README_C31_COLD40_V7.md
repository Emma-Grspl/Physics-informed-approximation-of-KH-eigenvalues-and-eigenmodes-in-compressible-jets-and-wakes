# C31 V7 — 40-point cold-start comparison, **NOT C9 historical production**

## C9 provenance outcome
The C9 source-discovery ZIP contains only 7 Python/Slurm sources, all C10-era fixed-C9 validation or the source-discovery script itself. It **does not contain the C9 original producer**, nor a demonstrable continuation/initial-seed policy. Avoid calling this V7's deterministic policy the historical baseline; this task proceeds with newly specified reproducible heuristics instead.

## Scientific scope and safeguards
- Reuse the already **precommitted 40 C11 calibration coordinates** and existing frozen A42/B34 checkpoints. No re-training or reference root access for initialization/stopping.
- A42 QC: `|p|boundary < max(0.01,1.3 exp(-10 alpha))`, per validated A42 policy.
- B34 QC: boundary amplitude **diagnostic, non-eliminatory**; strict modal matching `<1e-7`, center/parity/phase/symmetry and L40 independent verification retained. B34 projection remains `ci_final=max(0, ci_raw)`, with strictly positive **shooting initialization only** `max(ci,1e-6)`.
- Initial root correction: unchanged C30J42 `solve_with_fallbacks` root tolerance `1e-9`. If there is a root whose independent/modal QC does not pass, a **C11-precision polishing step** is attempted: linear then log ci, `root_tolerance=1e-9`, max_nfev=200. Same procedure for every shooting method. The *first accepted* root stops the method; if wrong target it is scored as wrong **only after timing**, not rejected with target knowledge.
- All shooting strategies get **up to four start points** (not equal CPU time): A/B-specific static deterministic vs PINN first plus 3 static backups vs 4 reproducible random starts. The deterministic starts are newly chosen C31 V7 heuristics, **not** reconstructed C9 practice.
- The optimizer's fallback steps, independent check, mode reconstruction, QC, polishing, failed tries and PINN-seed inference cost are timed. **Reference-based scoring takes place outside the clock**, as do model/checkpoint loading and offline accuracy-mode reconstruction; this follows the no-leakage contract but is not a cold start measuring disk load.
- CPU PyTorch 2.1.1 single-thread process. Array uses 2 assigned CPUs with 1 numerical thread, at most 3 simultaneous tasks; 4-hour task limit. Two guarded smoke points (`0`, `20`) must succeed before other 38 tasks are queued (`afterok`). 40 C11 calibration points are *not* independent testing and 4,000-point production is not launched here.
- New output exclusively in `results/analysis/C31_cold40_v7/` with fail-if-exists guards. No source/frozen checkpoint is modified. For final publication compare an independently precommitted held-out set and add separate map-continuation experiments; historical C9 policy is undocumented in available files.

## Usage
1. `unzip -n C31_COLD40_FAIR_BENCHMARK_V7_20261019.zip` (after listing with `unzip -l`)
2. `module load pytorch-gpu/py3/2.1.1`
3. `export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"`
4. `python code/scripts/analysis/c31_cold40_run_v7.py --preflight`
5. `bash code/scripts/hpc/C31_COLD40_SUBMIT_V7.sh`
6. `bash code/scripts/hpc/C31_COLD40_CHECK_V7.sh` and `python code/scripts/analysis/c31_cold40_summary_v7.py`

Do not repeat the `--prepare` step from V3; the coordinate manifest must already exist and remain unchanged. V3/V4/V5/V6 results are untouched.
