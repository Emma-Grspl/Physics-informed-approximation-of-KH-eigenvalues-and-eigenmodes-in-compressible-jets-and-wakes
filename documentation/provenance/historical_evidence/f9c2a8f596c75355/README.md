## Final learning target and benchmark protocol

The objective of Part III is to construct a physics-informed surrogate for the compressible Kelvin–Helmholtz eigenvalue problem over a two-dimensional parameter domain \((M,\alpha)\), covering both subsonic and supersonic regimes.

For each physical spectral branch, the learned model must predict

\[
(M,\alpha)
\longmapsto
\left(
c_r(M,\alpha),
c_i(M,\alpha),
p(y;M,\alpha)
\right),
\]

where

\[
c(M,\alpha)=c_r(M,\alpha)+i\,c_i(M,\alpha)
\]

is the complex phase velocity and \(p(y;M,\alpha)\) is the associated complex pressure eigenmode.

The pressure mode is the primary modal quantity learned by the PINN. The velocity perturbations \(u(y)\), \(v(y)\), and the density perturbation \(\rho(y)\) are not independent PINN outputs: they are reconstructed from the predicted or classically corrected pressure mode and eigenvalue using the linearized governing equations.

### Definition of an anchor

A single anchor corresponds to one parameter point \((M,\alpha)\) and contains both spectral and modal reference information:

\[
(M,\alpha)
\rightarrow
\left[
c_r^{\mathrm{ref}},
c_i^{\mathrm{ref}},
p^{\mathrm{ref}}(y)
\right].
\]

Therefore, the anchor budget always refers to the number of joint spectral-modal anchor points. Spectral and modal anchors are not counted independently.

### Classical reference

The classical solver remains the reference solution used throughout Part III. The final reference database must provide, over the complete admissible \((M,\alpha)\) domain,

\[
c_r^{\mathrm{ref}}(M,\alpha),
\qquad
c_i^{\mathrm{ref}}(M,\alpha),
\qquad
p^{\mathrm{ref}}(y;M,\alpha).
\]

The spectral and modal references must belong to the same continuously tracked physical branch.

### Branch organization

The distinction between subsonic and supersonic regimes is not, by itself, a reason to define separate learned models.

For each branch, subsonic and supersonic reference data will be merged into a single branch only if continuation across the Mach-number domain demonstrates continuity of:

- the eigenvalue \(c(M,\alpha)\);
- the pressure eigenmode \(p(y;M,\alpha)\);
- modal parity;
- modal overlap under continuation;
- branch identity.

If the subsonic and supersonic solutions instead correspond to distinct spectral branches, they will remain separate.

### Model organization

The default objective is one global PINN per continuous physical branch.

An atlas of PINNs, mixture-of-experts architecture, or multiple local charts will only be introduced if the complete classical reference or subsequent training experiments demonstrate that a single global representation is inadequate because of branch topology, strong non-smoothness, disconnected domains, terminal fronts, or systematic learning failure.

### Final benchmark

The final benchmark will compare, on the same dense two-dimensional \((M,\alpha)\) evaluation domain:

1. direct PINN prediction;
2. PINN-seeded classical shooting;
3. randomly seeded classical shooting.

All three methods will be compared against the same classical reference using:

\[
|c_r-c_r^{\mathrm{ref}}|,
\qquad
|c_i-c_i^{\mathrm{ref}}|,
\]

pressure-mode error and modal overlap,

\[
E_p,
\qquad
\mathcal O_p,
\]

as well as branch-recovery rate, solver convergence, number of attempts/function evaluations, and total computational time.

For shooting-based methods, the pressure mode is reconstructed classically from the recovered eigenvalue. For direct PINN inference, both the eigenvalue and pressure mode are predicted directly by the learned model.
