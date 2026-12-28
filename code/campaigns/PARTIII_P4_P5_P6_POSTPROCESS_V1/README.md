# Part III — P4/P5/P6 frozen postprocessing

One independent CPU job; no inference, solver, training or changes to the router/acceptance protocol. Inputs are the exact frozen P1 (historical), P2 independent direct/shooting/classical and P10 interface results. The historical and independent populations are never pooled. Source final manifest hashes and every listed artifact are verified. The direct full fields are re-read from P2 archived chunks; not regenerated.

## What is produced
- P4: strict/canonical/permissive rates per model/method/seed, region, pipeline and pooled descriptive rates. P1 strict/permissive are retrospective application of the pre-existing P2 thresholds to the sealed metrics, not newly computed physics. P2 direct/primary shooting flags reproduced; the two other shooting pipelines retain their authoritative frozen flags. Raw interpolation is spectral-only. P10 separately measures agreement, not reference accuracy.
- P5: exclusive primary categories (whole attempts in denominators) and non-exclusive metric failure indicators; matched direct vs assisted outcomes; diagnostic bounded-search capture; the five B46 failures and their exact frozen diagnostics. A spectral mismatch is not labelled a different branch without proof. Aliases retained as logical outcomes.
- P6: native FD4 against exact classical ODE derivative (primary), stored AD/ODE derivative and common241 controls, positive/negative changes in success, finite sample counts and distributions by region and outcome. P1 stored derivative is AD for neural direct and stored ODE for reconstructed modes; not one common derivative method. Recompute all 9000 P2 direct scores using frozen fields and metric kernels, as well as pressure-scaled derivative norm ratios and 2000 reference-FD4-vs-ODE diagnostics. P2 shooting derivative results are consolidated from the sealed scores, not full-field replay. The 9000 direct fields must remain present on Jean Zay. No changes to the test population.

## Run
On Jean Zay with the usual modules:
```bash
module purge
module load pytorch-gpu/py3/2.1.1
bash "$WORK/PARTIII_P4_P5_P6_POSTPROCESS_V1/submit.sh"
bash "$WORK/PARTIII_P4_P5_P6_POSTPROCESS_V1/status.sh"
# after P456_POSTPROCESS_COMPLETE
bash "$WORK/PARTIII_P4_P5_P6_POSTPROCESS_V1/export_review.sh"
```
Output: `$WORK/PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222/FINAL`. Only new output directories/files are written. A completed FINAL cannot be overwritten. Failed attempts can be resubmitted once inactive and before FINAL exists. Export has its own checksum.

## Validation
Local compact-only integration test against the actual prior review archives: all 5 source manifests and artifact hashes; 180000 historical rows, 9000 independent direct, 81000 logical pipeline rows, 27000 primary shooting, 618 supported seam rows and 2000 classical fields. All thresholds and five documented bounded-search failures passed. Full direct prediction arrays are not in the local compact archive; the additional 9000-score replay is enforced on Jean Zay, not claimed locally tested at full scale. A compact testing flag exists for developer verification only and its status cannot be exported as a completed run.
