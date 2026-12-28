#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys

import pandas as pd

import code.models.global_kh_pinn as base_model

from code.models.global_kh_pinn_A_corefactor_spectral_v1 import (
    GlobalKHPINNACoreFactorSpectralV1,
)


ROOT = Path(
    __file__
).resolve().parents[3]

TARGET = (
    ROOT
    / "code/scripts/learning"
    / "c29w_modal_audit_impl_wmode1000_v1.py"
)

FULL = (
    ROOT
    / "assets/anchors/C16_v4_full_domain"
)


# ============================================================
# EXACT FINAL MODEL ARCHITECTURES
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

        kw = dict(kwargs)

        kw["core_scale"] = 1.0

        print(
            "[C27 MODAL MODEL] "
            "A / core_scale=1.0",
            flush=True,
        )

        return GlobalKHPINNACoreFactorSpectralV1(
            *args,
            **kw,
        )

    print(
        "[C27 MODAL MODEL] "
        "B / standard GlobalKHPINN",
        flush=True,
    )

    return OriginalGlobalKHPINN(
        *args,
        **kwargs,
    )


base_model.GlobalKHPINN = (
    FinalGlobalKHPINN
)


# ============================================================
# REDIRECT ONLY THE TWO EVALUATION CSVs.
#
# Everything else, including C12a/load_regions(), is read
# normally by the original validated auditor.
# ============================================================

_original_read_csv = pd.read_csv


def final_read_csv(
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

        mapping = {
            "C12D_EVAL_A_N030.csv":
                3809,

            "C12D_EVAL_B_N009.csv":
                5403,
        }

        if name in mapping:

            target = (
                FULL
                / name
            )

            if not target.exists():
                raise FileNotFoundError(
                    target
                )

            df = _original_read_csv(
                target,
                *args,
                **kwargs,
            )

            expected = mapping[
                name
            ]

            if len(df) != expected:
                raise RuntimeError(
                    f"{target}: expected "
                    f"{expected}, got {len(df)}"
                )

            print(
                "[C16 FINAL FULL DOMAIN]",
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


pd.read_csv = final_read_csv


if not TARGET.exists():
    raise FileNotFoundError(
        TARGET
    )

sys.argv[0] = str(
    TARGET
)

runpy.run_path(
    str(TARGET),
    run_name="__main__",
)
