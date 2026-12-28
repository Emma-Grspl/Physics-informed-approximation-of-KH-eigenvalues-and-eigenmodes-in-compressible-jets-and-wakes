# C31 — One-point pilot V2: selected A42 and projected B34

## Scientific correction

The C31-V1 B9 run was **not** the frozen final B model. It remains untouched and is not a valid reported result for B34. The correct B checkpoint is the C26 34-anchor seed 34567 model, with SHA256 `b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509`.

Official B freeze: `results/learning/global_pinn/FINAL_AB_B_PROJECTION_V1/C26B_PROJECTED_OUTPUT_FREEZE_V1.json`.

The frozen output postprocessing is **exactly** `cr_final=cr_raw`, `ci_final=max(0.0,ci_raw)`. For timing, this clipping occurs *inside* the inference function. Both B pure spectral scoring and B PINN-seeded shooting receive the projected ci. The mode prediction remains the original model mode; the frozen C26 documentation explicitly says modes and PDE residuals were **not** recomputed/revalidated following projection. No new claim about physical consistency of clipped points is made.

A42 is unchanged: `C30J42_joint_v1/A_N042_seed12345_steps2000_joint` SHA256 `d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa`.

## What this pilot measures

One fixed point `(M,alpha)=(0.6,0.65)`, both branches, CPU float64, 50 repeated warm inference calls, 1 fixed deterministic seed `(.5,.1)`, 1 PINN-seeded root attempt, and 4 independently sampled random single-start root attempts. The three root policies use identical numerical solver, independent check, and modal QC. The reference C11 eigenpair is used **only after timing** to score numerical accuracy and selection of correct eigenpair, NEVER to initialize a timed root search. Failed attempts are recorded with wall time.

**Warning**: This is an *integration / diagnostic pilot*, not the fair definitive classical-versus-PINN benchmark. The fixed seed `(.5,.1)` is not the historical classical initialisation policy, and four random starts do not constitute a matched multi-start budget. A result with an unsuccessful root attempt must not be interpreted as evidence that PINNs are globally faster or more robust. Computational layout and batch performance on 2,000 points have not been measured.

Checkpoint loading / warm-up and training are excluded. Pure PINN full eigenpair is measured as 376 positive-half y samples; classical mode is reconstructed and checked at the same samples after parity symmetrisation.

## Install

Copy this ZIP to `$WORK/Part_III`, and run:

```bash
cd "$WORK/Part_III"
unzip -l C31_ONEPOINT_B34_PROJECTED_PILOT_V2_20261016.zip
unzip -n C31_ONEPOINT_B34_PROJECTED_PILOT_V2_20261016.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c31_onepoint_preflight_v2.py --branch both
bash code/scripts/hpc/C31_ONEPOINT_SUBMIT_v2.sh
```

Watch jobs/results:

```bash
cd "$WORK/Part_III"
bash code/scripts/hpc/C31_ONEPOINT_CHECK_v2.sh
squeue -u "$USER" | grep -E 'C31V2|JOBID' || true
python code/scripts/analysis/c31_onepoint_summary_v2.py
```

Run status and stdout/stderr are also in `results/analysis/C31_onepoint_B34_projected_v2/slurm_logs`. A `COMPLETED` Slurm status does not itself guarantee scientifically successful roots; review the per-method `target_eigenpair_match` statuses.

## Integrity / immutability

- No V1 script/result, freeze manifest, training checkpoint, historical reference or source model is modified.
- All new filenames use `_v2` and output goes to a new `C31_onepoint_B34_projected_v2` directory.
- The preflight verifies SHA256 of A42 and selected B34 checkpoints and the frozen B projection module; the freeze manifest must agree exactly with the selected paths and projection semantics.
- JSON outputs are exclusively created using `open('x')` and the submitter refuses previous results / an existing job-ID manifest.
