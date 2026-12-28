# C9 — Final classical reference

Status: CLOSED / PASS.

This directory is the frozen classical spectral reference for the
Bickley-jet Part-III study.

## Canonical spectral roots

- Branch A:
  - 3578 certified roots
  - Mach 0.000 -> 1.900

- Branch B:
  - 5172 certified roots
  - Mach 0.000 -> 1.493

For subsonic data, duplicate coordinates are resolved with the
predeclared priority

    c4_refined > c4_lowalpha > c4_scan

and strict-refined eigenvalues are used whenever available.

For supersonic branch A, the certified coarse atlas is supplemented
by the validated high-alpha continuation.

For supersonic branch B, the coarse atlas is supplemented by the
C6 terminal-wedge consensus data. The canonical reference is limited
to M <= 1.493. This is a numerical resolution
limit and must not be described as an exact physical neutral or
disappearance boundary.

## Sonic join

Independent subsonic and supersonic calculations at M=1 agree within:

- branch A: max |Delta c| = 8.609793e-14
- branch B: max |Delta c| = 1.537449e-09

Tolerance: 1.0e-08.

## Wake validation

C8 independently validated the exact transformation

    c_W = 1 - c_J^*

over subsonic, sonic and supersonic representative points.

No wake neural network is introduced.

## Files

- reference_jet_branchA_full.csv
- reference_jet_branchB_full.csv
- reference_jet_all_full.csv
- reference_jet_subsonic_domain_fronts.csv
- reference_growth_ridge_A.csv
- reference_growth_ridge_B.csv
- diagnostic_B_neutral_surface.csv
- wake_independent_validation_full.csv
- source_manifest.csv
- C9_STATUS.json
- SHA256SUMS.txt

The canonical root files must be treated as immutable inputs for
the subsequent machine-learning split construction.
