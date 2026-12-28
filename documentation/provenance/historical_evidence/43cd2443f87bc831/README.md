# C8 — Full-domain Bickley jet/wake spectral symmetry audit

Status: CLOSED / PASS.

The exact spectral transformation

    c_W = 1 - c_J^*

was checked through independent wake shooting.

Coverage:
- 16 representative jet/wake cases
- 6 subsonic cases
- 3 sonic cases
- 7 supersonic cases
- both spectral branches A and B

Certification:
- accepted wake roots: 16/16
- parity pass: 16/16
- max symmetry error: 1.3877787807814457e-17
- max wake residual: 1.4494551365579136e-10
- max gamma mismatch: 1.460061960881355e-10

The wake roots were recomputed independently using BickleyWake;
the jet-to-wake symmetry relation was used only to initialize the
wake solver.

No separate wake neural network is required.
