# C31-V3 — calibrated 20 points per branch: A42 and projected B34

Purpose: measure whether the pilot's one-point PINN-seeded benefit survives across Mach/alpha, **before** the final independent 2,000-point-per-branch benchmark. These are **historical C11 reference coordinates**. They are not a new independent test, nor the actual historically seeded C11 shooting policy.

Requirements: C31 ONEPOINT V2 must have been installed in `code/scripts/analysis/`. It is imported unchanged. No checkpoint, past code, or result is modified.

- 20 geometrically precommitted points for each branch, 5 in each region (low alpha, high alpha, subsonic interior, supersonic interior).
- 4 methods: PINN direct; 4-start deterministic policy; PINN-first followed by 3 predetermined fallback starts; 4 independent RNG starts. Same `solve_with_fallbacks`, tolerance, mode reconstruction, parity, and physics checks.
- The timed shooting strategies stop at the first **numerically/parity/modal acceptable** result, **not** at the reference eigenpair (that would leak oracle information).
- Numerically admissible wrong-branch results are scored as wrong branches after timing. No cheating by continuing to try until the truth is matched.
- CPU float64, one torch thread, CPU PINN checkpoint loaded and warmed before timings. Pure PINN reports single-point spectrum and full eigenpair inference separately. PINN-seeded cost includes its fresh PINN spectrum evaluation.
- B34 uses its official `ci_final=max(0,ci_raw)` scoring, while a zero/negative seed is made positive at 1e-6 **only for shooting's required strictly positive numerical starting value**. This repair is documented; modal PDE at projected c is not claimed revalidated.
- Random policy: independent deterministic per-point RNG, recorded seeds. Four starts is the max for each shooting policy, including failures; each start still invokes the solver's full fixed fallback policy. Root evaluations, unsuccessful times, and wrong-branch convergence are all preserved.
- The deterministic multi-start **is NOT the production C11 continuation**, whose runtime depends on preceding points and should be separately benchmarked. Absolutely no C11 eigenvalues may be read to initialize any timed method.
- **No average conditional-on-success speedup should be reported as a general performance figure.** Report success coverage and time consumed by failures.
- Slurm CPU job array: 40 independent tasks, at most three simultaneously, per-task wall limit 6 hours; no GPUs or training. This is not the eventual 2000-point production campaign.

### On Jean Zay

```
cd "$WORK/Part_III"
unzip -n C31_PILOT20_BENCHMARK_V3_20261016.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c31_pilot20_preflight_v3.py --prepare
python code/scripts/analysis/c31_pilot20_preflight_v3.py
bash code/scripts/hpc/C31P20_SUBMIT_v3.sh
bash code/scripts/hpc/C31P20_CHECK_v3.sh
```

Then use `bash code/scripts/hpc/C31P20_CHECK_v3.sh` and `python code/scripts/analysis/c31_pilot20_summary_v3.py`; all outputs are new under `results/analysis/C31_pilot20_v3/`. No attempt is made to overwrite completed results, and a repeated `--prepare` is refused.
