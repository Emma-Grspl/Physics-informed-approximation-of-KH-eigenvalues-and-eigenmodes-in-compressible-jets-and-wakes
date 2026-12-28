#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys

import pandas as pd


ROOT = Path(
    __file__
).resolve().parents[3]

CLEAN = (
    ROOT
    / "assets/anchors/C15_clean"
)

AUDITOR = (
    ROOT
    / "code/scripts/learning"
    / "c15d_audit_B_fine_budget.py"
)

_original_read_csv = pd.read_csv


def redirected_read_csv(
    path,
    *args,
    **kwargs,
):

    if isinstance(
        path,
        (str, Path),
    ):

        p = Path(path)
        name = p.name

        is_b_file = (
            name.startswith(
                "C12D_EVAL_B_N"
            )
            or
            name.startswith(
                "C12D_ANCHORS_B_N"
            )
        )

        if (
            is_b_file
            and name.endswith(".csv")
            and "C12d" in p.parts
        ):

            try:
                N = int(
                    name
                    .split("_N", 1)[1]
                    .split(".", 1)[0]
                )
            except Exception:
                N = None

            if (
                N is not None
                and 8 <= N <= 15
            ):

                target = (
                    CLEAN
                    / name
                )

                if not target.exists():
                    raise FileNotFoundError(
                        target
                    )

                print(
                    "[C15 FINAL REDIRECT]",
                    p,
                    "->",
                    target,
                    flush=True,
                )

                return _original_read_csv(
                    target,
                    *args,
                    **kwargs,
                )

    return _original_read_csv(
        path,
        *args,
        **kwargs,
    )


# pandas is a shared module object:
# when the original auditor imports pandas,
# it receives this patched read_csv.
pd.read_csv = redirected_read_csv

if not AUDITOR.exists():
    raise FileNotFoundError(
        AUDITOR
    )

sys.argv[0] = str(
    AUDITOR
)

runpy.run_path(
    str(AUDITOR),
    run_name="__main__",
)
