# Part III — P11 historical construction cost and amortization

One independent CPU postprocessing job; no new model training, solver, inference, or benchmark. Uses fixed P1, P2, P3 manifests and the selected checkpoint lineage. Does not read neural checkpoint tensors. Does not modify frozen files or delete/move historical data.

## Scope
- The 21 selected training-stage manifests were copied from the prior verified priority evidence and are hashed individually. The final checkpoints bind exactly to the P2 plan. A27 is a full scratch training; B46/B50 have B34, B42 and final stages. Identical parent weight hashes are not assumed to be the same execution. The final paired labels are counted by branch-qualified exact coordinates; B46 is nested in B50. Expert overlap is not double-counted.
- Collect distinct evidence for actual historical allocations: explicit log dates/job IDs, exact stage status + seed + checkpoint digest and matching successful Slurm accounting. The prior B50 archive member index is included; its hash is checked when actual matching members are read. PID filenames in Python audit logs are **not job IDs**. Job name alone is only a candidate, not an attribution. Deduplication of costs uses exact job identity (job ID + start), never stage rows. Actual GPU allocation hours and allocated CPU-core-hours are separate; neither is actual utilization. Unknown costs remain missing.
- Scan only targeted sealed staging entries, selected family directories, and named historical STORE archives from the prior audit. No archive extraction, nested archive traversal or checkpoint loading. The compressed archive/member size limits, read errors and missing archives are recorded in SCAN_SCOPE. A bounded scan is not an exhaustive history search. Original job records may be expired; P11 can complete with declared missing evidence. Possible per-anchor timers are listed as candidates only, with exact coordinate binding and source scope; validation timers must not be used as if they were measured historical anchor-creation costs.
- P1/P2 measured validation timers are separate from construction. P3 paired repeated panel: for each model and seed compare neural initialization + shooting to IDW and nearest, same coordinates; report all-attempt and paired-success strata, with original and previously declared case-11805 exclusion sensitivity. The P3 full-population composed cost is separately preserved, not mixed into repeated-panel timing. Direct and certified output have different contracts.
- Amortization uses the formula ceil(K / mean matched time saving) only when saving is positive, for explicit **hypothetical** K of 1, 10, 100 equivalent CPU wall hours. No conversion of GPU hours into CPU wall seconds, no claimed measured construction break-even until complete compatible costs are actually recovered. Full-cost and anchor-cost statuses are deliberately not silently upgraded based on unrelated log timers.

## Run
```bash
module purge
module load pytorch-gpu/py3/2.1.1
bash "$WORK/PARTIII_P11_COST_AUDIT_V1/submit.sh"
bash "$WORK/PARTIII_P11_COST_AUDIT_V1/status.sh"
# after P11_COST_AUDIT_COMPLETE_WITH_DECLARED_COVERAGE
bash "$WORK/PARTIII_P11_COST_AUDIT_V1/export_review.sh"
```
Output: `$WORK/PARTIII_P11_COST_AUDIT_RUN_V1_20261222/FINAL`. No dependency on P4/P5/P6; submit both jobs independently. With archive/accounting access limitations, report partial evidence and missing values rather than inventing times. Accounting is read-only and candidate discovery is filtered to the project families.

Key outputs: TRAINING_LINEAGE.csv, ANCHOR_BUDGETS.csv, ANCHOR_UNION.json, ACCOUNTING_ROWS.csv, STAGE_JOB_EVIDENCE.csv, STAGE_COST_ATTRIBUTION.csv, UNIQUE_ATTRIBUTED_JOBS.csv, CONSTRUCTION_COST_REGISTER.csv, ANCHOR_TIMER_CANDIDATES.csv, SCAN_SCOPE.csv, P3_SAVINGS_SUMMARY.csv, AMORTIZATION_SCENARIOS.csv, VALIDATION_COSTS_SEPARATE.csv and manifest.

## Validation
Local integration with the actual prior P1/P2/P3 data passed: all five manifests and artifacts, all 21 lineage manifests, 9 model-seed chains, 864 timing rows and 216 sensitivity/amortization scenarios. A synthetic accounting fixture independently exercised log matching, allocation parsing, deduplication and one complete three-stage chain. It did not contact Jean Zay or query real accounting. Real historical logs/STORE/Slurm accounting are only inspected when you run this job; coverage cannot be promised in advance.
