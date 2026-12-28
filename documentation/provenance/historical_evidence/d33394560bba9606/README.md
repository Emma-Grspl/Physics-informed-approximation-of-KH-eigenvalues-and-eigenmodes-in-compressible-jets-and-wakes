# C6d — Complete Bickley-jet growth ridges

Status: CLOSED / PASS.

## Canonical quantities

For each spectral branch k = A, B,

    alpha_max,k(M)
    omega_i,max,k(M)

are assembled over the resolved Mach range.

## Branch A

Resolved over:

    0 <= M <= 1.90

Sources:

- C6b refined subsonic ridge for 0 <= M <= 1
- frozen supersonic A ridge for M > 1

The independent subsonic/supersonic calculations agree at M = 1.

No dedicated sonic refinement is required.

## Branch B

Resolved over:

    0 <= M <= 1.493

Sources:

- C6b refined subsonic ridge
- C6c1 refined supersonic ridge
- C6c4b terminal consensus ridge through M = 1.487
- frozen C6c4d terminal repairs for M >= 1.488

Terminal result:

    M = 1.492 : alpha_max = 0.054
    M = 1.493 : alpha_ridge in [0.050, 0.051]
    M = 1.494 : unresolved

M = 1.494 is a numerical resolution front only.
It must not be interpreted as a physical neutral point or proof of
spectral-branch disappearance.

## Sonic join

Both A and B pass the C6d sonic-overlap and slope-consistency audit.

Therefore the planned dedicated C7 sonic refinement is not numerically
motivated and is omitted.

## Interpretation

Across all resolved canonical points:

- the most-amplified wavenumber is non-increasing with Mach for A and B;
- the maximum temporal growth rate is non-increasing with Mach for A and B;
- the B ridge shifts much more strongly toward low alpha and weak growth
  than the A ridge in the supersonic regime.

The parabolic ridge estimates are diagnostics.
Grid maxima remain the primary reported numerical values unless explicitly
stated otherwise.
