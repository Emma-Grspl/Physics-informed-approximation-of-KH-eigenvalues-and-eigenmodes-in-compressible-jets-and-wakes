# C10 — Final classical spectral reference

Status: CLOSED / PASS.

This directory contains the frozen final Bickley-jet spectral
reference used by the Part-III PINN study.

## Contents

- reference_jet_all_full.csv
- reference_jet_branchA_full.csv
- reference_jet_branchB_full.csv
- C10_STATUS.json
- C10K_ASSEMBLY_STATUS.json
- C10L_AUDIT_STATUS.json
- C10L_AUDIT_SUMMARY.csv
- C10L_SONIC_AUDIT.csv
- C10_FROZEN_NUMERICS.json
- SHA256SUMS.txt

## Validation

The reference contains 8750 unstable eigenvalues:

- branch A: 3578
- branch B: 5172

Validation classes:

- 7189 C9_direct
- 1431 C10f_primary
- 128 C10g_alt_matching
- 2 C10f_continuity_conditioned

Thus 8748 / 8750 points satisfy the universal residual
certification threshold.

The two conditioned points are global indices 5000 and 8563.
They retain the C10f eigenvalues and are explicitly documented as
continuity-conditioned rather than universal residual passes.

Their acceptance is based on branch identity, correct even-pressure
parity, local spectral continuity and the dedicated C10j/C10j2 audits.

## Immutability

C9 remains unchanged.

C10 is the frozen spectral input for construction of the global
pressure-mode reference, training assets and PINN benchmarks.

Do not modify these files in place. Any later correction must create
a new reference version.
