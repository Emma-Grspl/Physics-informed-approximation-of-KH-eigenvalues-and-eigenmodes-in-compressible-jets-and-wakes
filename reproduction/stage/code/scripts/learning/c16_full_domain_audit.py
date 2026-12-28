#!/usr/bin/env python3

from pathlib import Path
import runpy
import sys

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

        return GlobalKHPINNACoreFactor(
            *args,
            **kwargs,
        )

    return OriginalGlobalKHPINN(
        *args,
        **kwargs,
    )


# The copied auditor imports:
#
# from code.models.global_kh_pinn import GlobalKHPINN
#
# therefore patch the module BEFORE executing it.
base_model.GlobalKHPINN = (
    C16GlobalKHPINN
)

sys.argv[0] = str(
    TARGET
)

runpy.run_path(
    str(TARGET),
    run_name="__main__",
)
