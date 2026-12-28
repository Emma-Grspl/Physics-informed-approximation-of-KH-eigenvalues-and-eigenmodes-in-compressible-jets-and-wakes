#!/bin/bash

# IMPORTANT:
# This is a standalone script.
# Any "exit" below exits THIS SCRIPT ONLY,
# never the interactive SSH shell.

set -u
set -o pipefail

if ! cd "$WORK/Part_III"; then
    echo "ERROR: cannot cd to $WORK/Part_III"
    exit 1
fi

export PYTHONPATH="$WORK/Part_III${PYTHONPATH:+:$PYTHONPATH}"

echo "============================================================"
echo "1) PATCH C15Z PYTHON IMPORT CONTEXT"
echo "============================================================"

python - <<'PY'
from pathlib import Path

p = Path(
    "code/scripts/learning/c15z_audit_B_final.py"
)

if not p.exists():
    raise FileNotFoundError(p)

s = p.read_text()

if "C15Z_REPO_CODE_SHIM" not in s:

    if "import types" not in s:
        s = s.replace(
            "import sys\n",
            "import sys\nimport types\n",
            1,
        )

    needle = (
        "ROOT = Path(__file__).resolve().parents[3]\n"
    )

    if needle not in s:
        raise RuntimeError(
            "Could not find ROOT definition in C15Z."
        )

    insert = '''ROOT = Path(__file__).resolve().parents[3]

# C15Z_REPO_CODE_SHIM
# The repository package is named "code", which can collide
# with Python's standard-library module "code".
# Explicitly register the repository directory as the package.
sys.path.insert(0, str(ROOT))

repo_code_dir = ROOT / "code"

if not repo_code_dir.is_dir():
    raise RuntimeError(
        f"Repository code directory missing: {repo_code_dir}"
    )

repo_code_pkg = types.ModuleType("code")
repo_code_pkg.__path__ = [str(repo_code_dir)]
repo_code_pkg.__package__ = "code"
repo_code_pkg.__file__ = str(repo_code_dir)

sys.modules["code"] = repo_code_pkg
'''

    s = s.replace(
        needle,
        insert,
        1,
    )

    p.write_text(s)

    print("PATCHED:", p)

else:
    print(
        "Import shim already present:",
        p,
    )
PY

PATCH_RC=$?

if [ "$PATCH_RC" -ne 0 ]; then
    echo "ERROR: patch failed."
    exit 1
fi


echo
echo "============================================================"
echo "2) PYTHON COMPILE"
echo "============================================================"

python -m py_compile \
  code/scripts/learning/c15z_audit_B_final.py

COMPILE_RC=$?

echo "compile rc=$COMPILE_RC"

if [ "$COMPILE_RC" -ne 0 ]; then
    echo "ERROR: compile failed."
    exit 1
fi


echo
echo "============================================================"
echo "3) IMPORT TEST"
echo "============================================================"

python - <<'PY'
import sys
from pathlib import Path
import types

root = Path.cwd()

sys.path.insert(
    0,
    str(root),
)

pkg = types.ModuleType("code")
pkg.__path__ = [
    str(root / "code")
]
pkg.__package__ = "code"

sys.modules["code"] = pkg

from code.models.global_kh_pinn import GlobalKHPINN

print(
    "IMPORT GlobalKHPINN: PASS"
)
PY

IMPORT_RC=$?

if [ "$IMPORT_RC" -ne 0 ]; then
    echo "ERROR: repository import still fails."
    exit 1
fi


echo
echo "============================================================"
echo "4) CPU STRUCTURAL CHECK B8..B15"
echo "============================================================"

python \
  code/scripts/learning/c15z_audit_B_final.py \
  --c15-check-only

CHECK_RC=$?

echo
echo "structural check rc=$CHECK_RC"

if [ "$CHECK_RC" -ne 0 ]; then
    echo
    echo "============================================================"
    echo "STOP: STRUCTURAL CHECK FAILED"
    echo "NO SLURM JOB WAS SUBMITTED."
    echo "============================================================"
    exit 1
fi


echo
echo "============================================================"
echo "STRUCTURAL CHECK PASSED"
echo "NOW BUILDING SLURM JOBS"
echo "============================================================"


cat > code/scripts/hpc/C15Z_preflight_B8.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C15Z_PREF
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C15Z_PREF_%j.out
#SBATCH --error=results/logs/C15Z_PREF_%j.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export PYTHONPATH="$WORK/Part_III${PYTHONPATH:+:$PYTHONPATH}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python \
  code/scripts/learning/c15z_audit_B_final.py \
  --branch B \
  --budget 8 \
  --seed 12345 \
  --steps 10000
SLURM


cat > code/scripts/hpc/C15Z_B08_15_modal.slurm <<'SLURM'
#!/bin/bash
#SBATCH --job-name=C15Z_BMODAL
#SBATCH --account=fdb@v100
#SBATCH --partition=gpu_p13
#SBATCH --gres=gpu:1
#SBATCH --array=0-23
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=results/logs/C15Z_BMODAL_%A_%a.out
#SBATCH --error=results/logs/C15Z_BMODAL_%A_%a.err

set -euo pipefail

module purge
module load pytorch-gpu/py3/2.1.1

cd "$WORK/Part_III"

export PYTHONPATH="$WORK/Part_III${PYTHONPATH:+:$PYTHONPATH}"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

BUDGETS=(
    8
    9
    10
    11
    12
    13
    14
    15
)

SEEDS=(
    12345
    23456
    34567
)

TASK_ID="$SLURM_ARRAY_TASK_ID"

BUDGET_INDEX=$(( TASK_ID / 3 ))
SEED_INDEX=$(( TASK_ID % 3 ))

BUDGET="${BUDGETS[$BUDGET_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"

echo "============================================================"
echo "C15Z FINAL B MODAL AUDIT"
echo "task   = $TASK_ID"
echo "budget = $BUDGET"
echo "seed   = $SEED"
echo "============================================================"

python \
  code/scripts/learning/c15z_audit_B_final.py \
  --branch B \
  --budget "$BUDGET" \
  --seed "$SEED" \
  --steps 10000
SLURM


bash -n \
  code/scripts/hpc/C15Z_preflight_B8.slurm

PRE_SYNTAX=$?

bash -n \
  code/scripts/hpc/C15Z_B08_15_modal.slurm

ARRAY_SYNTAX=$?

if [ "$PRE_SYNTAX" -ne 0 ] || [ "$ARRAY_SYNTAX" -ne 0 ]; then
    echo "ERROR: Slurm syntax failed."
    exit 1
fi


echo
echo "============================================================"
echo "5) SUBMIT SINGLE PREFLIGHT"
echo "============================================================"

PRE_SUBMIT=$(
    sbatch \
      code/scripts/hpc/C15Z_preflight_B8.slurm
)

PRE_RC=$?

echo "$PRE_SUBMIT"

if [ "$PRE_RC" -ne 0 ]; then
    echo "ERROR: preflight submission failed."
    exit 1
fi

C15Z_PREF_JOBID=$(
    echo "$PRE_SUBMIT" \
    | awk '{print $4}'
)

if [ -z "$C15Z_PREF_JOBID" ]; then
    echo "ERROR: empty preflight job ID."
    exit 1
fi


echo
echo "============================================================"
echo "6) SUBMIT 24 AUDITS WITH afterok PREFLIGHT"
echo "============================================================"

ARRAY_SUBMIT=$(
    sbatch \
      --dependency="afterok:${C15Z_PREF_JOBID}" \
      code/scripts/hpc/C15Z_B08_15_modal.slurm
)

ARRAY_RC=$?

echo "$ARRAY_SUBMIT"

if [ "$ARRAY_RC" -ne 0 ]; then
    echo "ERROR: array submission failed."
    exit 1
fi

C15Z_JOBID=$(
    echo "$ARRAY_SUBMIT" \
    | awk '{print $4}'
)

if [ -z "$C15Z_JOBID" ]; then
    echo "ERROR: empty array job ID."
    exit 1
fi


mkdir -p \
  results/learning/global_pinn/C15_B08_15_campaign

cat > \
  results/learning/global_pinn/C15_B08_15_campaign/C15Z_job_ids.env <<EOF
export C15Z_PREF_JOBID="$C15Z_PREF_JOBID"
export C15Z_JOBID="$C15Z_JOBID"
EOF


echo
echo "============================================================"
echo "SUBMITTED"
echo "============================================================"
echo "PREFLIGHT = $C15Z_PREF_JOBID"
echo "ARRAY     = $C15Z_JOBID"
echo
echo "The 24-task array can run ONLY if preflight succeeds."
echo

squeue \
  -j "$C15Z_PREF_JOBID,$C15Z_JOBID" \
  -o "%.18i %.16j %.2t %.10M %.6D %R"
