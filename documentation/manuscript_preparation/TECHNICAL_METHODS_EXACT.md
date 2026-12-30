# Technical Methods Exact

**Status: TECHNICAL_METHODS_EXTRACTION_COMPLETE**

## Scope and evidence rules

This file is a code and frozen-configuration extraction for ARTICLE_JET_SILLAGE. It is narrower than the existing scientific audits and manuscript preparation notes. It records only mechanisms visible in the cited implementation or frozen configuration. Labels are:

- **IMPLEMENTED IN CODE**: executable source defines the behavior.
- **FROZEN CONFIGURATION**: a retained protocol, manifest, or checkpoint registry fixes the value.
- **DOCUMENTATION ONLY**: a report describes the behavior without the cited executable definition.
- **NOT_ESTABLISHED**: the inspected sources do not define the requested quantity.

No new training, inference, shooting, benchmark, figure generation, or numerical solve was performed. ARTICLE_KH was read in read-only mode. Short source names in the prose are resolved to absolute paths in the exact-source index.

## 1. Physical model

### 1.1 Base-flow definitions

The implementation exposes three nondimensional base-flow classes:

| Flow | Implemented definition | Far field | Status and source |
|---|---|---|---|
| Tanh shear layer | $U(y)=\tanh y$, $U'(y)=\operatorname{sech}^2 y$ | $U(-\infty)=-1$, $U(+\infty)=+1$ | IMPLEMENTED IN CODE, profiles.py:27-59 |
| Bickley jet | $U(y)=\operatorname{sech}^2 y$, $U'(y)=-2U(y)\tanh y$ | $U(\pm\infty)=0$ | IMPLEMENTED IN CODE, profiles.py:61-89 |
| Bickley wake | $U(y)=1-\operatorname{sech}^2 y$, $U'(y)=2U(y)\tanh y$ | $U(\pm\infty)=1$ | IMPLEMENTED IN CODE, profiles.py:92-120 |

The stable evaluation of $\operatorname{sech}^2 y$ is implemented by the clipped exponential form in profiles.py:11-24. The exact relation between the two Bickley profiles is $U_{\rm wake}=1-U_{\rm jet}$; their far-field constants differ. The generic solver accepts a base-flow object and its derivative, but no additional physical equivalence is asserted. Source: profiles.py:61-120.

### 1.2 Nondimensionalization and Mach number

The solver uses nondimensional coordinates $y$, $M$, $\alpha$, and complex phase speed $c=c_r+i c_i$. The inspected sources do not provide a dimensional reference velocity, sound speed, or length scale, and do not define $M$ as a particular dimensional ratio. Thus

$$
M=U_{\rm ref}/a_{\rm ref}
$$

is **NOT_ESTABLISHED**. In the implementation, $M$ is an input nondimensional coordinate that appears through $M^2$ in the pressure equation and asymptotic residual. Sources: c48_pressure_matching_pilot_v2.py:36-65; riccati_shooting.py:116-138.

### 1.3 Pressure equation and Riccati form

The executable pressure equation is

$$
p''(y)-\frac{2U'(y)}{U(y)-c}\,p'(y)
-\alpha^2\left[1-M^2\left(U(y)-c\right)^2\right]p(y)=0.
$$

Source: c48_pressure_matching_pilot_v2.py:36-65.

The generic solver defines

$$
P(y)=-\frac{2U'(y)}{U(y)-c},\qquad
R(y)=1-M^2\left(U(y)-c\right)^2,
$$

and, with $\gamma=p'/p=\kappa+i q$, integrates

$$
\gamma'=-\gamma^2-P\gamma+\alpha^2R.
$$

Sources: riccati_shooting.py:116-138 and :217-261.

At constant $U_\infty$,

$$
\gamma_\infty^2=\alpha^2[1-M^2(U_\infty-c)^2].
$$

The left sign uses $\Re\gamma_\infty\geq0$ and the right sign uses $\Re\gamma_\infty\leq0$. Sources: riccati_shooting.py:146-209.

For the Bickley jet, $U_\infty=0$ and the right-decaying Robin condition is

$$
p'(y_R)+\kappa p(y_R)=0,\qquad
\kappa=\alpha\sqrt{1-M^2c^2}.
$$

The square-root branch is selected with nonnegative real part before the right-decay sign is applied. Sources: c48_pressure_matching_pilot_v2.py:36-65; global_kh_pinn.py:399-470.

### 1.4 Parity, boundary conditions, normalization, grid

Odd mode A uses $p(0)=0$ and even mode B uses $p'(0)=0$. For an even base flow, $p(-y)=-p(y)$ for A and $p(-y)=p(y)$ for B; derivatives have opposite parity. Sources: mode_symmetry.py:18-31 and :102-120. The projection routine sets the center condition and reflects with the corresponding sign: mode_symmetry.py:183-193.

Modes use the common scale $s_p=\max_y|p(y)|$ and apply it to both $p$ and $p'$. Modal reconstruction integrates amplitude and phase, takes $\phi(y_{\rm match})=0$, reconstructs $p=|p|\exp(i\phi)$, forms $\gamma=\kappa+i q$, and returns $p'=\gamma p$. Sources: mode_symmetry.py:229-260; modal_reconstruction.py:314-329 and :404-486.

The C52 native grid is $Y_+=\operatorname{linspace}(0,15,376)$ and 751 reflected points on $[-15,15]$, with $\Delta y=0.04$. Sources: c52_native_reference_bank_v1.py:12-15 and :88-111. The continuation half-domain is 0 to 12 with 301 points; the full modal range is -15 to 15 with 751 points. Source: PARTIII_P2_CLASSICAL_FULL_V1/full.py:81-83. P2 uses the same native 751-point grid, evaluates modal metrics on $|y|\leq12$, masks $|p_{\rm ref}|>0.02\max|p_{\rm ref}|$, requires at least 32 points, and keeps FD4 and stored ODE derivatives separate. Source: PARTIII_P2_DIRECT_PREDICTIONS_V1/PROTOCOL.json:152-182.

The jet-wake statement is limited to $U_{\rm wake}=1-U_{\rm jet}$; shared physical scaling, spectrum, or certification domain is **NOT_ESTABLISHED**.

## 2. Classical solver

The root unknown is $c=(c_r,c_i)$ with $c_i>0$. At the matching point,

$$
F(c)=
\begin{bmatrix}\kappa_L-\kappa_R\\q_L-q_R\end{bmatrix}.
$$

Sources: riccati_shooting.py:359-426 and :434-559. The $c_i$ coordinate is linear below direct_ci_switch=$10^{-3}$ and logarithmic otherwise; $c_i$ has floor $10^{-12}$ and upper bound $0.20$. Sources: riccati_shooting.py:565-585 and :710-860.

| Setting | Value | Source |
|---|---:|---|
| Integrator | DOP853 | riccati_shooting.py:592-704 |
| Root tolerance | $10^{-8}$ | riccati_shooting.py:592-704 |
| $c_r$ global range | $[-0.2,1.2]$ | riccati_shooting.py:592-704 |
| $c_r$ local half-width | 0.08 | riccati_shooting.py:592-704 |
| Maximum evaluations | 100 | riccati_shooting.py:592-704 |
| Least-squares method | trust-region reflective | riccati_shooting.py:868-906 |
| Jacobian | three-point numerical | riccati_shooting.py:868-906 |
| xtol, ftol, gtol | $10^{-11}$ each | riccati_shooting.py:868-906 |
| Nominal extent/match/max step | 20 / 1 / 0.50 | riccati_shooting.py:56-108 |
| Nominal rtol/atol | $10^{-9}/10^{-11}$ | riccati_shooting.py:56-108 |
| Strict L30/L40 | extent 30/40; max step 0.25/0.20; rtol/atol $10^{-10}/10^{-12}$ and $10^{-11}/10^{-13}$ | riccati_shooting.py:56-108 |

Acceptance requires finite residual norm no larger than the root tolerance, $c_i$ above the floor, and no solution at a $c_i$ bound. Growth rate is $\omega_i=\alpha c_i$. Source: riccati_shooting.py:950-1027.

C49 continuation uses DOP853, rtol $2.5\times10^{-14}$, atol $10^{-16}$, step 0.1, a bounded Newton-like corrector with finite-difference Jacobian, trust radius, line search, and at most 14 iterations. It compares two source paths and applies mode-continuity checks. Sources: c49_continuation_pilot_v1.py:71-153. C51 uses two parent attempts and two path families; its manifest states ROOTED_CONTINUATION_EVIDENCE_NOT_UNIQUENESS_PROOF. Sources: c51_rooted_continuation_v1.py:44-133 and :161-186. P2 reuses 48 pilot points and adds 1952, producing 1000 A and 1000 B modes on 751 points. Sources: PARTIII_P2_CLASSICAL_FULL_V1/full.py:31-49 and :63-115.

C53 checks D80, D40, R40, match/center $10^{-8}$, Robin $10^{-5}$, relative pressure $10^{-3}$, small threshold $10^{-7}$, trust radius $10^{-5}$, and contour drift $10^{-7}$. It distinguishes ORIGINAL_CERTIFIED from REFINED_CERTIFIED after corrections at $(H,L)=(0.06,40)$ and $(0.10,80)$. Sources: c53_shooting_certification_v1.py:20-23 and :98-155. C54 keeps spectral, pressure, and derivative metrics separate and uses $p_{\rm rel}\leq0.35$, pressure overlap $\geq0.9$, and derivative overlap $\geq0.8$. Source: c54_final_scoring_v2.py:42-77.

## 3. Neural architectures

### 3.1 Common canonical network

GlobalKHPINN takes $(M,\alpha)$ and returns $(c_r,c_i)$ plus $(p_r,p_i)$. It uses input dimension 2; an encoder of latent dimension 96, width 160, depth 3; a spectral head of width 128, depth 2, output 2; and a modal head of input 97, width 160, depth 4, output 2. Hidden layers are Linear plus Tanh; weights use Xavier normal initialization and biases are zero. Sources: global_kh_pinn.py:7-46 and :75-152.

Inputs are mapped to [-1,1]:

$$
M_n=2\frac{M-M_{\min}}{M_{\max}-M_{\min}}-1,\qquad
\alpha_n=2\frac{\alpha-\alpha_{\min}}{\alpha_{\max}-\alpha_{\min}}-1.
$$

Source: global_kh_pinn.py:154-204.

The modal coordinate is $t=(y/y_{\rm extent})^2$ and the gauge coordinate is $t_g=(y_{\rm gauge}/y_{\rm extent})^2$. A uses $\tanh(y)/\tanh(y_{\rm gauge})$ times $(t-t_g)$, enforcing odd parity and $p(0)=0$; B uses base one times $(t-t_g)$, enforcing even parity and $p'(0)=0$. Reflection is hard-coded and no artificial $p(L)=0$ is imposed. Sources: global_kh_pinn.py:206-320. The Robin residual is the jet far-field relation with detached $c$ gradient: global_kh_pinn.py:399-470.

### 3.2 Retained models

| Model | Unique coordinates | Experts | Seeds | Registry source |
|---|---:|---:|---|---|
| A27 | 27 | 1 | 12345, 23456, 34567 | PROTOCOL.json:86-127; CHECKPOINTS.json:1-35 |
| B46 | 46 | 2 | 12345, 34567, 54321 | PROTOCOL.json:86-127; CHECKPOINTS.json:36-68 |
| B50 | 50 | 2 | 12345, 34567, 54321 | PROTOCOL.json:86-127; CHECKPOINTS.json:69-100 |

CHECKPOINTS.json fixes checkpoint paths, evaluation manifests, and SHA256 values. The declared network has 189,924 parameters per expert (encoder 67,456; spectral head 29,186; modal head 93,282); the B atlas records 379,848 for two experts. Sources: c37_b0_scratch_curriculum_v1.py:101-115; C31_B42_ATLAS_C2_V1/inputs/ATLAS_MANIFEST.json:277-278.

The A core-factor module defines $c_r=\alpha c_{r,\rm raw}$ and $c_i=\sqrt{\alpha}c_{i,\rm raw}$ with nonnegative alpha clamp. Sources: global_kh_pinn_A_corefactor_spectral_v1.py:1-47 and global_kh_pinn_A_corefactor.py:10-148. The checkpoint registry does not expose a model-class field, so the exact association of the retained A27 checkpoint with this optional override is **NOT_ESTABLISHED** by this extraction alone.

### 3.3 B routing and raccord

The frozen P2 router is B-only:

$$
\operatorname{expert}(M,\alpha)=
\begin{cases}0,&\alpha\leq0.1,\\1,&\alpha>0.1.\end{cases}
$$

A has one expert. Source: PARTIII_P2_DIRECT_PREDICTIONS_V1/PROTOCOL.json:78-84.

The B local-CI adapter shares an encoder and spectral trunk, uses two final affine heads, and optionally blends $c_i$ with

$$
t=\operatorname{clip}((M-1)/0.25,0,1),\qquad g=t^2(3-2t).
$$

This Mach transition is distinct from the alpha router. Sources: c41_b1_local_ci_v1.py:28-51 and :116-125. Its manifests record DEVELOPMENT_NOT_BLIND, reference_test_labels_read=false, and optimizer_steps=0. Sources: c41_b1_local_ci_v1.py:116-125; B46 MANIFEST.json:166-181 and :260-280.

Development information informed support, partitions, architectures, and routing. P10 forced-expert comparisons are local interface diagnostics; global continuity is not certified.

## 4. Training

### 4.1 A27

The A script uses multiplied_pressure_residual and asymptotic_robin_residual. It samples 128 modal $y$ points and 512 physical collocations per step: 384 uniform in [0,4] and 128 in [4,15]. Source: c33_a_strict_curriculum_v2_fine.py:63-86.

$$
L_{\rm A}=
w_{\rm pde}L_{\rm pde}+w_{\rm robin}L_{\rm robin}
+w_{\rm cr}L_{\rm cr}+w_{\rm ci}L_{\rm ci}
+w_{\rm mode}L_{\rm mode}+w_{\rm neg}L_{\rm ci<0}
+0.2L_{\rm rel}.
$$

Frozen weights are:

| Branch | PDE | Robin | cr | ci | mode | negative ci |
|---|---:|---:|---:|---:|---:|---:|
| A | 1 | 0.3 | 3 | 6 | 0.5 | 1 |
| B | 100 | 3 | 1 | 6 | 0.6 | 1 |

Sources: C13D_PILOT_WEIGHTS.json:1-22; c33_a_strict_curriculum_v2_fine.py:63-86.

A uses PRE 10,000, F0 2,000, JOINT 2,000 steps. Learning rates are PRE $10^{-3}\rightarrow3\times10^{-4}\rightarrow10^{-4}\rightarrow3\times10^{-5}$, F0 $10^{-4}$, and JOINT $3\times10^{-5}\rightarrow10^{-5}\rightarrow3\times10^{-6}$. The retained A budget is 27 unique coordinates and zero spectral-only coordinates. Source: c33_a_strict_curriculum_v2_fine.py:91-117.

### 4.2 B46/B50

B scratch training uses paired modal targets, FD derivative targets, a $0.02\max|p|$ pressure mask, and two pools split by $(M\leq1,\alpha\leq0.01)$ versus the remainder; 32 examples per pool are sampled each step. The exact post-mask number of modal $y$ points is **NOT_ESTABLISHED**. Source: c37_b0_scratch_curriculum_v1.py:129-158.

The loss groups are spectral plus positive-anchor, modal pressure plus derivative plus overlap, PDE, and Robin. PRE, JOINT, and POLISH use normalized-gradient group weights $w_f=0.1,0.5,1$; individual group coefficients are one. Schedules are PRE $10^{-3}\rightarrow3\times10^{-4}$, JOINT $10^{-4}\rightarrow3\times10^{-5}$, and POLISH $10^{-5}\rightarrow3\times10^{-6}$; budgets are 2,000, 4,000, and 2,000 steps. Source: c37_b0_scratch_curriculum_v1.py:129-202.

The residual-tail stage freezes non-modal parameters, trains only the mode head with Adam at $10^{-5}$ then $3\times10^{-6}$ for 2,000 steps, combines modal pressure, derivative, overlap, and physics losses with physics multiplier 1 then 3, and clips gradients at 10. Sources: c39_b0_residual_tail_v1.py:170-224. The local-CI stage performs zero optimizer steps. Source: c41_b1_local_ci_v1.py:116-125.

The coordinate budgets A27=27, B46=46, and B50=50 are complete spectral-plus-modal anchor coordinates, not the 2,000 independent P2 test coordinates. Sources: PARTIII_P2_DIRECT_PREDICTIONS_V1/PROTOCOL.json:86-127 and checkpoint manifests.

P9 is a separate matched scratch ablation and is not the source of canonical A27/B46/B50 architecture. Unlisted P9 hyperparameters remain **NOT_ESTABLISHED** here.

## 5. Shooting

The random generator is rng=default_rng(SeedSequence([master,sample_id])). Random $c_r$ is uniform on [-0.3,1.3]. Random $c_i$ is uniform on [$10^{-4},0.4$] or log-uniform between the same bounds. Sources: shoot.py:76-85 and :24-31.

Logical counts are 9,000 PINN, 3,000 nearest, 3,000 IDW, 6,000 uniform-random, and 6,000 log-uniform-random rows, totaling 27,000. Exact aliases share one numerical timing observation while remaining logical rows. Sources: shoot.py:88-138; PARTIII_P2_SHOOTING_V1/PROTOCOL.json:17-33.

Nearest and IDW use

$$
d^2=\left((M-M_a)/s_M\right)^2+\left((\alpha-\alpha_a)/s_\alpha\right)^2,
\qquad
w_a=\max(d_a^2,10^{-18})^{-2}.
$$

Nearest takes the minimum distance. P2 labels are not used to construct initializations; B routing remains alpha <= 0.1 versus alpha > 0.1. Source: PARTIII_P2_DIRECT_PREDICTIONS_V1/PROTOCOL.json:47-84.

The primary P2 pipeline is augmented; original and original_certified are diagnostics. No P2 reference root initializes, repairs, or stops shooting. Timing excludes external initialization and neural inference. Source: PARTIII_P2_SHOOTING_V1/PROTOCOL.json:17-33; shoot.py:141-169.

Convergence, numerical certification, and branch agreement are separate predicates. A universal combined success equation is **NOT_ESTABLISHED**. Sources: c53_shooting_certification_v1.py:98-155; c54_final_scoring_v2.py:42-77.

## 6. Methodological comparison with ARTICLE_KH

ARTICLE_KH remains read-only. Its documentation states that the final solver integrates left and right Riccati branches with solve_ivp/DOP853, matches kappa and q, and uses bounded trust-region reflective least squares with a three-point numerical Jacobian. It documents root tolerance $10^{-8}$, maximum 100 evaluations, $c_r\geq0$, $c_i>0$, $c_i\leq0.20$, and stricter fallback settings. Source: /Users/emma.grospellier/Documents/ARTICLE_KH/supersonic/reports/documentation/CLASSICAL_METHODS.md:1-5.

The shared algorithmic description does not establish identical governing equations, base flows, domains, or certification contracts. Equation-by-equation identity is **NOT_ESTABLISHED**.

ARTICLE_KH uses a spectral network with normalized alpha/Mach features $(a,a^2,a^3,m,m^2,am)$, width 96 and depth 3, and a modal network with width 256 and depth 7, Fourier encoding with 12 frequencies, and output $(\kappa,q,\mathrm{raw\_log\_amp})$. Sources: /Users/emma.grospellier/Documents/ARTICLE_KH/supersonic/scripts/pipelines/SHARED_DEPENDENCIES/objects/3ebb0362c92853c0d7bafcb3bab7a7b2c00c4a471d45765a0d289e1f675556f7/kh_supersonic_global_kappa_q_logamp.py:9-49 and :98-292.

Its resolved configuration uses alpha split 0.16, gate width 0.02, $c_i$ floor $10^{-6}$, maximum 0.25, $c_r$ range [-0.1,0.65], 24 modal anchors, 24 spectral anchors, seed 266003, and loss weights boundary kappa/q 10, log-amplitude compatibility 5, modal kappa/log-amplitude/q one, Riccati kappa/q one, spectral 50. Source: /Users/emma.grospellier/Documents/ARTICLE_KH/supersonic/scripts/pipelines/REFERENCE/PINN_03/resolved_config.json:1-70.

ARTICLE_JET_SILLAGE uses the 2-input GlobalKHPINN, hard parity/gauge factors, A27/B46/B50 budgets, and B alpha routing. These are implementation differences, not relative-performance claims. ARTICLE_JET_SILLAGE separates root convergence, numerical certification, modal scoring, and branch agreement, while the inspected ARTICLE_KH material does not expose an identical P2 population, denominator policy, or C53/C54 contract. Exact evaluation equivalence is **NOT_ESTABLISHED**.

## 7. Exact-source index and unresolved items

| Topic | Exact source | Status |
|---|---|---|
| Bickley profiles | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_SHOOTING_V1/runtime/code/src/base_flows/profiles.py:61-120 | IMPLEMENTED IN CODE |
| Pressure ODE and Robin condition | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_SHOOTING_V1/runtime/_release/home_sources/c48_pressure_matching_pilot_v2.py:36-65 | IMPLEMENTED IN CODE |
| Riccati equation and integration | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_SHOOTING_V1/runtime/code/src/classical_solver/riccati_shooting.py:116-351 | IMPLEMENTED IN CODE |
| Solver tolerances and acceptance | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_SHOOTING_V1/runtime/code/src/classical_solver/riccati_shooting.py:56-108, :592-704, :868-1027 | IMPLEMENTED IN CODE |
| Parity and normalization | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_SHOOTING_V1/runtime/code/src/classical_solver/mode_symmetry.py:18-31, :102-120, :183-260 | IMPLEMENTED IN CODE |
| P2 grid and modal mask | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/PROTOCOL.json:152-182 | FROZEN CONFIGURATION |
| Budgets and seeds | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/PROTOCOL.json:78-127 | FROZEN CONFIGURATION |
| Checkpoint registry | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json:1-100 | FROZEN CONFIGURATION |
| Canonical neural architecture | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/reproduction/stage/code/models/global_kh_pinn.py:7-470 | IMPLEMENTED IN CODE |
| A core-factor variant | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/reproduction/stage/code/models/global_kh_pinn_A_corefactor_spectral_v1.py:1-47 | IMPLEMENTED IN CODE; retained association NOT_ESTABLISHED |
| B routing adapter | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/reproduction/stage/code/scripts/learning/c41_b1_local_ci_v1.py:28-125 | IMPLEMENTED IN CODE |
| A training loss/schedule | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/reproduction/stage/code/scripts/learning/c33_a_strict_curriculum_v2_fine.py:63-117; C13D_PILOT_WEIGHTS.json:1-22 | IMPLEMENTED IN CODE and FROZEN CONFIGURATION |
| B training/tail stages | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/reproduction/stage/code/scripts/learning/c37_b0_scratch_curriculum_v1.py:101-202; c39_b0_residual_tail_v1.py:170-224 | IMPLEMENTED IN CODE |
| Shooting laws/counts | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_SHOOTING_V1/shoot.py:24-169 | IMPLEMENTED IN CODE |
| Certification contract | /Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE/code/campaigns/PARTIII_P2_SHOOTING_V1/runtime/_release/home_sources/c53_shooting_certification_v1.py:20-155; c54_final_scoring_v2.py:42-77 | IMPLEMENTED IN CODE |
| ARTICLE_KH solver summary | /Users/emma.grospellier/Documents/ARTICLE_KH/supersonic/reports/documentation/CLASSICAL_METHODS.md:1-5 | DOCUMENTATION ONLY |
| ARTICLE_KH architecture/configuration | /Users/emma.grospellier/Documents/ARTICLE_KH/supersonic/scripts/pipelines/REFERENCE/PINN_03/resolved_config.json:1-70; kh_supersonic_global_kappa_q_logamp.py:9-292 | FROZEN CONFIGURATION and IMPLEMENTED IN CODE |

Unresolved items that must remain NOT_ESTABLISHED unless a cited frozen manifest is added are: the dimensional definition of Mach number; the exact model-class override used by retained A27 checkpoints; the exact post-mask number of modal $y$ points in each B training step; a universal combined success predicate; and equation-by-equation identity between ARTICLE_JET_SILLAGE and ARTICLE_KH beyond documented Riccati/least-squares similarities.

