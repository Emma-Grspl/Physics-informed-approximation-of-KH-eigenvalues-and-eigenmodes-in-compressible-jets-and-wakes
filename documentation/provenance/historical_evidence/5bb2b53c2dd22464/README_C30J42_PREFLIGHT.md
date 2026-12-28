# C30-J42 — Preflight & source collection (NOT the final scientific chain)

## Exact scope
This is an actual safe deployment ZIP. It is **not** the final requested classical shooting / 42-anchor training pipeline. The full original C11/C28S/C30F0 sources were absent from the attached passation. Generating an executable science pipeline without them requires guessing solver function signatures, numerical-branch criteria and loss implementations, which this package refuses to do.

It contains:

- `code/scripts/analysis/c30j42_preflight_v1.py` — read-only checks of the historical 30-anchor CSV, the 12 candidate coordinates, sources, and checkpoint SHA256.
- `code/scripts/analysis/c30j42_collect_sources_v1.py` — packages the exact original source files plus AST signatures, samples of small CSV schemas, and C10's first three rows. It does **not** package the checkpoint, huge modal NPZ, or C10 full table.
- `code/scripts/hpc/C30J42_PREFLIGHT_AND_COLLECT_v1.sh` — convenience launcher; no sbatch and no frozen-source modification.
- `assets/anchors/C30j42/C30J42_CANDIDATES_A_N012_V1.csv` — the exact 12 requested points, uncomputed and explicitly labeled.

The following actions are *not implemented* in this ZIP: C10 shooting root finding, C11 mode reconstruction, numerical certification of new modes, 30+12 dataset assembly, joint optimization, Slurm training chain and scientific acceptance audits. The prior `C30J42_package.zip` is not reused: it passed guessed keyword args and synthetic grid IDs into scientific routines.

## Mac -> Jean Zay

First check the canonical destination **on Jean Zay**:

```bash
cd "$WORK/Part_III" && pwd -P
```

If this prints `/lustre/fswork/projects/rech/fdb/usv13rn/Part_III`, on Mac:

```bash
scp ~/Downloads/C30J42_SOURCE_PREFLIGHT_V1_20261015.zip \
  jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

On Jean Zay:

```bash
cd "$WORK/Part_III"
unzip -l C30J42_SOURCE_PREFLIGHT_V1_20261015.zip
unzip -n C30J42_SOURCE_PREFLIGHT_V1_20261015.zip
bash code/scripts/hpc/C30J42_PREFLIGHT_AND_COLLECT_v1.sh
```

If the preflight complains about missing Python packages on a login shell, run the exact same command after loading the existing `pytorch-gpu/py3/2.1.1` environment. The original source/checkpoint checks do not require GPU.

Back on Mac, using the verified absolute destination (adapt if `pwd -P` differed):

```bash
scp jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/C30J42_SOURCE_BUNDLE_20261015.tar.gz ~/Downloads/
```

Upload the source bundle to the conversation. It contains the real function definitions and data schemas that the final runnable adapter must use.

## Safety guarantees

- Only creates paths with a unique `c30j42_` / `C30J42_` name or uses `unzip -n`.
- Never writes to any C11, C16, C27, C28S, C28M, C29W, C30F0 or branch B original.
- Never mutates, copies or loads a Torch checkpoint; uses streamed SHA256 only.
- No job submission, no synthesized roots, no inferred modal reference.
- The 12 candidates are explicitly **not** yet validated classical anchors.
- Numerical acceptance thresholds remain: holdout spectral mean <2%, max <5%; modal max phase-invariant L2 <7%; `ci<0` count = 0; scientific ALL_PASS is separate from audit execution.
