#!/usr/bin/env python3

from pathlib import Path
import inspect
import runpy
import sys

import pandas as pd

import code.models.global_kh_pinn as base_model

from code.models.global_kh_pinn_A_corefactor import (
    GlobalKHPINNACoreFactor,
)


ROOT = Path(
    __file__
).resolve().parents[3]

TARGET = (
    ROOT
    / "code/scripts/learning"
    / "c16_full_domain_audit_impl.py"
)

FULLDIR = (
    ROOT
    / "assets/anchors/C16_full_domain"
)


# ============================================================
# A architecture: FORCE frozen core scale = 1.
# ============================================================

sig = inspect.signature(
    GlobalKHPINNACoreFactor.__init__
)

source = inspect.getsource(
    GlobalKHPINNACoreFactor
)

candidates = [
    "core_scale",
    "yc",
    "y_c",
    "core_y",
    "core_width",
]

CORE_PARAMETER = None

for name in candidates:

    if name in sig.parameters:
        CORE_PARAMETER = name
        break

if CORE_PARAMETER is None:

    for name in candidates:
        if name in source:
            CORE_PARAMETER = name
            break

if CORE_PARAMETER is None:
    raise RuntimeError(
        "Cannot identify A corefactor scale parameter.\n"
        f"signature={sig}"
    )

print(
    "[C16 V3] A corefactor parameter:",
    CORE_PARAMETER,
    "= 1.0",
    flush=True,
)


OriginalGlobalKHPINN = (
    base_model.GlobalKHPINN
)


def C16GlobalKHPINN(
    *args,
    **kwargs,
):

    branch = kwargs.get(
        "branch",
        None,
    )

    if branch is None and args:
        branch = args[0]

    if str(branch).upper() == "A":

        kw = dict(kwargs)

        # Remove any accidental alternative spellings.
        for name in candidates:
            if name != CORE_PARAMETER:
                kw.pop(
                    name,
                    None,
                )

        kw[CORE_PARAMETER] = 1.0

        print(
            "[C16 V3] constructing A with "
            f"{CORE_PARAMETER}=1.0",
            flush=True,
        )

        return GlobalKHPINNACoreFactor(
            *args,
            **kw,
        )

    return OriginalGlobalKHPINN(
        *args,
        **kwargs,
    )


# ============================================================
# FULL-DOMAIN CSV REDIRECT
#
# The inherited C15 auditor gets ANCHOR_DIR from the old
# training module, therefore simply replacing strings in the
# audit source was insufficient.
#
# Redirect only these exact two evaluation files.
# ============================================================

_original_read_csv = pd.read_csv


def c16_read_csv(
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
                FULLDIR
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

            expected = mapping[name]

            if len(df) != expected:
                raise RuntimeError(
                    f"{target}: expected "
                    f"{expected} rows, got {len(df)}"
                )

            print(
                "[C16 V3 FULL-DOMAIN REDIRECT]",
                p,
                "->",
                target,
                f"[n={len(df)}]",
                flush=True,
            )

            return df

    return _original_read_csv(
        path,
        *args,
        **kwargs,
    )


# Patch shared modules BEFORE executing the copied auditor.
pd.read_csv = c16_read_csv

base_model.GlobalKHPINN = (
    C16GlobalKHPINN
)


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
