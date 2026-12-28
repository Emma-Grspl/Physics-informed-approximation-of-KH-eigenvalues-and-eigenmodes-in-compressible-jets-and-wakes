#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
for NAME in PILOT FULL REPORT; do
    f="$OUT/${NAME}_JOBID.txt"
    if test -f "$f";then
        J=$(cat "$f")
        echo "========== $NAME SLURM =========="
        sacct -X -j "$J" --format=JobID,JobName%28,State,ExitCode,Elapsed
    fi
done
"$PYTHON" -B "$KIT/control.py" status --out "$OUT" --prep "$PREP"
if test -f "$OUT/FINAL/POOLED.csv";then
"$PYTHON" -B - "$OUT/FINAL/POOLED.csv" <<'PY'
import pandas as pd,sys
d=pd.read_csv(sys.argv[1])
print(d[['model','arm','n','joint_pass','spectral_pass','native_modal_pass']].to_string(index=False))
PY
fi
