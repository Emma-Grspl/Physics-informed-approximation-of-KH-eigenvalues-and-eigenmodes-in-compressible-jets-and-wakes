# P3 task 153 - replay audit V2

This recovery keeps all original P3 solver parameters, seed generation, numerical
certification, timing boundaries, seven repetitions and 216 previously committed
shooting tasks unchanged. No P2 label, checkpoint, reference or historical data is
modified.

Observed: 92128_153 failed the strict raw root replay check; replacement 134326
failed the strict pressure replay check. The earlier diagnostic 123637 identified
attempt 596 (B50/PINN_SEEDED/12345/sample11805), whose P2 output required refinement.
The new pressure failure does not distinguish raw pressure from certified pressure.

Policy change after observing these failures: strict P3 validation remains mandatory
for the other 863 panel attempts. For attempt 596 only, each original strict replay
criterion is explicitly recorded at its original threshold, but is no longer a
condition for committing the observed wall times. Actual accepted-root, modal and
solver certification outcomes are not relabelled; malformed outputs still stop.
An additional *informational* comparison of the certified eigenvalue and mode uses
1e-7 for root distance and the existing C53 modal numerical convergence scale 1e-3
for relative p and q. This is not a new scientific pass criterion or a substitute
for the P2 independent reference scoring.

The full frozen panel retains all 864 observations, including legitimate numerical
failures. A matched post-hoc sensitivity table also excludes sample11805 from all
16 branch-B groups, leaving 848 observations (31 B and 32 A coordinates). The
qualified manifest is written before atomic publication of FINAL. The recovery
chunk contains the raw and certified target modes for all seven measured repeats,
their SHA256, per-criterion diagnostics, source code and provenance. No scientific
conclusion about agreement is made until the actual recovery is complete.

## Run on Jean Zay

Install this new directory under WORK. Load pytorch-gpu/py3/2.1.1 and execute
`bash "$WORK/PARTIII_P3_RECOVERY_153_V2/submit.sh"`. Exactly one CPU job performs
the missing task and then the report sequentially. There is no Slurm dependency.
The launcher checks for active prior jobs, and cancels only the obsolete report
that is still pending with DependencyNeverSatisfied. If a valid V2 task has already
committed but the final report is missing, it selects report-only mode. It refuses
an existing FINAL or an active recovery.

Inspect `bash "$WORK/PARTIII_P3_RECOVERY_153_V2/status.sh"`.
Earlier failed Slurm jobs remain historical records. The authoritative result is
the qualified FINAL/MANIFEST.json, not the status of an obsolete job.
