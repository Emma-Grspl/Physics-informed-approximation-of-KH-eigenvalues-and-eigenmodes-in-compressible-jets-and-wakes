#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys

import pandas as pd


# ============================================================
# C15 compatibility redirect
#
# Historical audit metadata can still point to:
#
#   assets/anchors/C12d/C12D_EVAL_B_Nxxx.csv
#
# For the new fine B-budget campaign N=8..15, the derived
# nested datasets intentionally live in:
#
#   assets/anchors/C15/
#
# We DO NOT modify frozen C12d data or historical metadata.
# We only redirect reads inside this derived C15 audit wrapper.
# ============================================================

_original_read_csv = pd.read_csv


def _redirect_c15_csv(path, *args, **kwargs):

    if isinstance(
        path,
        (str, Path),
    ):
        p = Path(path)

        name = p.name

        is_c15_fine_b_file = (
            (
                name.startswith(
                    "C12D_EVAL_B_N"
                )
                or
                name.startswith(
                    "C12D_ANCHORS_B_N"
                )
            )
            and name.endswith(".csv")
        )

        if (
            is_c15_fine_b_file
            and "C12d" in p.parts
        ):
            try:
                n = int(
                    name
                    .split("_N", 1)[1]
                    .split(".", 1)[0]
                )
            except Exception:
                n = None

            if (
                n is not None
                and 8 <= n <= 15
            ):
                root = Path(
                    __file__
                ).resolve().parents[3]

                alt = (
                    root
                    / "assets"
                    / "anchors"
                    / "C15"
                    / name
                )

                if not alt.exists():
                    raise FileNotFoundError(
                        "C15 compatibility target "
                        f"does not exist: {alt}"
                    )

                print(
                    "[C15 COMPAT REDIRECT]",
                    p,
                    "->",
                    alt,
                    flush=True,
                )

                return _original_read_csv(
                    alt,
                    *args,
                    **kwargs,
                )

    return _original_read_csv(
        path,
        *args,
        **kwargs,
    )


pd.read_csv = _redirect_c15_csv


# ============================================================
# Execute derived C15 auditor with unchanged CLI arguments.
# ============================================================

target = (
    Path(__file__).resolve().parent
    / "c15d_audit_B_fine_budget.py"
)

if not target.exists():
    raise FileNotFoundError(
        f"Missing derived auditor: {target}"
    )

sys.argv[0] = str(target)

runpy.run_path(
    str(target),
    run_name="__main__",
)
