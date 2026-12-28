#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys
import re

import pandas as pd

import code.models.global_kh_pinn_c24a_v1 as base_model

from code.models.global_kh_pinn_c24a_v1_A_corefactor import (
    GlobalKHPINNACoreFactor,
)


ROOT = Path(
    __file__
).resolve().parents[3]

TARGET = (
    ROOT
    / "code/scripts/learning"
    / "c24a_audit_impl_v1.py"
)

FULL = {
    "A": (
        ROOT
        / "assets/anchors/C16_v4_full_domain"
        / "C12D_EVAL_A_N030.csv"
    ),

    "B": (
        ROOT
        / "assets/anchors/C16_v4_full_domain"
        / "C12D_EVAL_B_N009.csv"
    ),
}

EXPECTED = {
    "A": 3809,
    "B": 5403,
}


# ============================================================
# Architecture
# ============================================================

OriginalGlobalKHPINN = (
    base_model.GlobalKHPINN
)


def FinalGlobalKHPINN(
    *args,
    **kwargs,
):

    branch = kwargs.get(
        "branch",
        args[0] if args else None,
    )

    if str(branch).upper() == "A":

        kw = dict(
            kwargs
        )

        kw["core_scale"] = 1.0

        return GlobalKHPINNACoreFactor(
            *args,
            **kw,
        )

    return OriginalGlobalKHPINN(
        *args,
        **kwargs,
    )


base_model.GlobalKHPINN = (
    FinalGlobalKHPINN
)


# ============================================================
# Full-domain evaluation redirect
# ============================================================

_original_read_csv = (
    pd.read_csv
)


def c18_read_csv(
    path,
    *args,
    **kwargs,
):

    if isinstance(
        path,
        (str, Path),
    ):

        p = Path(path)

        m = re.fullmatch(
            r"C12D_EVAL_([AB])_N\d{3}\.csv",
            p.name,
        )

        if m:

            branch = (
                m.group(1)
            )

            target = (
                FULL[branch]
            )

            df = _original_read_csv(
                target,
                *args,
                **kwargs,
            )

            if len(df) != EXPECTED[
                branch
            ]:
                raise RuntimeError(
                    f"{branch}: full-domain "
                    "row-count mismatch"
                )

            print(
                "[C18 FULL DOMAIN]",
                p.name,
                "->",
                target,
                f"n={len(df)}",
                flush=True,
            )

            return df

    return _original_read_csv(
        path,
        *args,
        **kwargs,
    )


pd.read_csv = (
    c18_read_csv
)


sys.argv[0] = str(
    TARGET
)

runpy.run_path(
    str(TARGET),
    run_name="__main__",
)
