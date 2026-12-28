# C31 V9 — independent off-grid 4,000-point test + classical continuation

**New files only.** No modification of A42, B34, C11, or C31 V1–V8. Output root:
`results/analysis/C31_independent4000_v9/`.

## Frozen experiment

- A42: 42 full anchors, seed 12345; SHA256 `d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa`.
- B34: 34 anchors, seed 34567; SHA256 `b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509`; inference projects `ci=max(0,ci_raw)`.
- 2,000 previously unselected, geometrically off-C11 coordinates per branch; 500 per region (`low_alpha`, `high_alpha`, `subsonic`, `supersonic`). Pseudorandom seed 20261020. Boundaries inherited from frozen neural-network domain. Displacement magnitude 0.0015–0.0065 in both coordinates; minimum Euclidean separation 0.0003 from any branch-specific C11 grid location and any enumerated training-anchor geometry. Anchors are collected by reading geometry-only CSVs in `assets/anchors/`, including mandatory A30 and additional A12 offgrid files. Selection does **not** read values of `cr`, `ci`, mode, or model performance. This selection is **not a uniformly random test over the entire rectangle**; the sample stays near C11 numerical support. No conclusion about unsampled regions.
- Immutable sample and 8 frozen 500-point greedy nearest-neighbor routes (A/B × 4 regions), each hashed. The 2,000 samples per branch form four disjoint routes, **not** one 2,000-point continuous physical trajectory.

## Separated numerical workflows

1. **Benchmark**: frozen PINN inference, deterministic four-start cold shooting, PINN-seeded four-start shooting and random four-start shooting. Uses the V8 root solver, numerical polishing, modal QC and timing definitions. Does not access reference values, neither in seed choice nor in stopping. Stores a standalone **unscored** JSON report and pure-PINN modal NPZ. CPU, warm model and single torch thread. Training and model loading excluded; all shooting attempts, numerical polishing, and modal checks included. Workload order rotated using sample_id to reduce order artifacts.
2. **Reference oracle**: a **separate** program may initialize shooting from nearby **C11 classic reference roots**. This is **allowed only for reference production**, outside all measured methods. A candidate oracle label is marked verified only if two distinct nearest-neighbor C11 source seeds independently converge to the same strict numerically/modal-validated root within 1e-5. Cases with no confirmation or ambiguity remain unverified and are not assigned fabricated precision scores. The oracle shares underlying Riccati numerical formulation with the benchmark; independent reimplementation and spatial-domain-convergence verification are still separate scientific questions. This is a numerical validation, not mathematical ground truth.
3. **Classical continuation**: eight independent route chains; at each point, first attempt uses the latest previously accepted **self-generated** classic root on the *same route*, then up to three fixed-classic backup seeds. An initial route point has four fixed-classic seeds. No PINN or C11 roots enter these timed chains. Continuation outputs are created in `continuation/pointwise` and timed separately; pre-read bookkeeping is excluded from pointwise `end_to_end_time_s`.
4. **Offline scorer**: after reference, cold-run and continuation reports exist, compare each accepted eigenpair to the separate verified oracle and align eigenmodes only by complex phase (no amplitude fitting); report `|Δcr|`, `|Δci|`, relative spectral and modal L2 errors and overlaps. Reject references not numerically verified; distinguish numerical success from oracle target-branch match. Scoring and extra modal reconstruction are always **outside** runtime.

## Safety and scientific gates

- Stage `--prepare` creates the two frozen CSVs and manifest **exclusively once**, refusing to overwrite.
- Before full submissions, perform 8 smoke points per path: one point in each region of each branch. Full submission is prohibited if any smoke reference is not independently repeated or any smoke job report is missing.
- Each full *oracle* or *cold benchmark* kind is split into **20 Slurm arrays of at most 200 tasks**, chained sequentially by `afterok`, capped at three concurrent tasks of that kind. Smoke IDs are excluded from later arrays.
- Continuation is 8 routes × 20 blocks × 25 steps. It requires the previous 25-point block of each route. The 20 Slurm arrays are chained, capped at three route tasks at once. Run the first 25-point block as a continuation smoke, then explicitly release the 19 further stages.
- All full submissions require an explicit `C31_APPROVE_FULL=YES` user action. Submission scripts refuse duplicate ID manifests, and writers use exclusive-create semantics; do not delete/overwrite outputs to restart experiments.
- Slurm CPU account `fdb@cpu`, partition `cpu_p1`. Pointwise oracle/benchmark/score tasks ≤4 h; continuation block tasks ≤6 h. Real resource use can exceed pilot projections; review smoke timings before full release.
- `C31 V9` does not claim to reconstruct the unavailable *historical C9 production* continuation. This is a new explicit, benchmarked continuation strategy.

## Installation (user's Mac, then Jean Zay)

```bash
scp ~/Downloads/C31_INDEPENDENT4000_BENCHMARK_V9_20261020.zip \
  jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

```bash
cd "$WORK/Part_III"
unzip -l C31_INDEPENDENT4000_BENCHMARK_V9_20261020.zip
unzip -n C31_INDEPENDENT4000_BENCHMARK_V9_20261020.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python -m pytest -q tests/test_c31_indep4000_v9.py
python -B code/scripts/analysis/c31_indep4000_common_v9.py --prepare
python -B code/scripts/analysis/c31_indep4000_common_v9.py
```

## Smoke jobs (no full-release yet)

```bash
bash code/scripts/hpc/C31_INDEP4000_SUBMIT_V9.sh oracle smoke
bash code/scripts/hpc/C31_INDEP4000_SUBMIT_V9.sh benchmark smoke
bash code/scripts/hpc/C31_INDEP4000_CONT_SUBMIT_V9.sh smoke
bash code/scripts/hpc/C31_INDEP4000_CHECK_V9.sh
python -B code/scripts/analysis/c31_indep4000_summary_v9.py
```

Check Slurm and output. Reference and benchmark smoke both must complete and reference statuses must all be `REPEATED_NUMERICALLY_VERIFIED` before full cold/oracle submission. The continuation smoke must complete 25 sequential points in each of 8 routes before its full release. The 8 sampled points used in the oracle/benchmark smoke may be different route steps; continuation works on the fixed route order independently.

## Full stages — only after smoke review and explicit acceptance

```bash
C31_APPROVE_FULL=YES bash code/scripts/hpc/C31_INDEP4000_SUBMIT_V9.sh oracle full
C31_APPROVE_FULL=YES bash code/scripts/hpc/C31_INDEP4000_SUBMIT_V9.sh benchmark full
C31_APPROVE_FULL=YES bash code/scripts/hpc/C31_INDEP4000_CONT_SUBMIT_V9.sh full
```

**Do not** run scoring until **all three** data pipelines are complete. Then:

```bash
bash code/scripts/hpc/C31_INDEP4000_SUBMIT_V9.sh score smoke
# After the 8 score smoke tasks succeed:
C31_APPROVE_FULL=YES bash code/scripts/hpc/C31_INDEP4000_SUBMIT_V9.sh score full
bash code/scripts/hpc/C31_INDEP4000_CHECK_V9.sh
python -B code/scripts/analysis/c31_indep4000_summary_v9.py
```

If smoke references are unresolved, **do not bypass the gate** or manually label them as correct. Examine the oracle diagnostics and design a new, versioned reference-rescue protocol. No background automatic remediation is included.

## Known limitations

The B34 C26 positivity projection was frozen without recomputation of the *PINN-predicted mode* at projected `ci`. C31 continues that frozen convention. The B34 classical mode boundary amplitude remains a spatial-domain diagnostic, not a universal rejection threshold. Modal correctness does not by itself prove domain convergence. All methods re-use one classical solver backend and can share systematic numerical errors. The C11-seeded reference is source-independent of timing, but is not a wholly independent numerical implementation. All comparative accuracy statistics must condition on valid reference coverage and correct eigenpair branch.
