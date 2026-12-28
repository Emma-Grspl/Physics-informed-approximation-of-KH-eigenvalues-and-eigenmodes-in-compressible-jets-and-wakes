# C6c4d — frozen terminal B-ridge result

Status: CLOSED.

## Canonical interpretation

The supersonic B ridge remains numerically certifiable through Mach 1.493.

- M = 1.488--1.492:
  a strict local grid maximum is resolved.
- M = 1.493:
  the terminal ridge is resolved only as the bracket
  alpha in [0.050, 0.051].
- M = 1.494:
  the ridge is unresolved at the required numerical precision.

This is a numerical resolution front. It must NOT be interpreted as a
physical neutral point or as proof that the B spectral branch disappears
between Mach 1.493 and 1.494.

## Solver hierarchy

Primary terminal surface:
- C6c4b consensus continuation.

Local ridge repair:
- C6c4d path continuation.

Independent rescue / validation:
- C6c4d3 direct-pressure half-domain even-parity solve.
- C6c4d4 inward direct-pressure solve.

Rejected as a certification method:
- C6c4d5 BVP collocation.
  It failed positive-control tests and is not used in the frozen ridge.

## Final terminal ridge

M=1.488 : alpha=0.065
M=1.489 : alpha=0.062
M=1.490 : alpha=0.059
M=1.491 : alpha=0.059
M=1.492 : alpha=0.054
M=1.493 : alpha in [0.050, 0.051]
M=1.494 : unresolved

For M <= 1.487, the canonical terminal values remain those from the
accepted C6c4b strict-local-peak surface.

Do not overwrite these frozen conclusions without opening a new
numerical-validation phase.
