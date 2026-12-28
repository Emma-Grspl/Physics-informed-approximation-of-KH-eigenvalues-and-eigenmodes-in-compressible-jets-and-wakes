#!/usr/bin/env python3

from pathlib import Path
import importlib.util
import sys
import types

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]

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

AUDITOR_PATH = (
    ROOT
    / "code/scripts/learning"
    / "c15d_audit_B_fine_budget.py"
)

C15_DIR = (
    ROOT
    / "assets/anchors/C15"
)

COL = "diagnostic_complexity_score"


# ============================================================
# 1. Load the actual derived auditor as a module.
# ============================================================

spec = importlib.util.spec_from_file_location(
    "c15d_auditor",
    AUDITOR_PATH,
)

if spec is None or spec.loader is None:
    raise RuntimeError(
        f"Cannot import {AUDITOR_PATH}"
    )

audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


# ============================================================
# 2. Ask THE AUDITOR ITSELF for its canonical C12a regions.
#    No guessed file paths.
# ============================================================

c12a_path, regions, complexity_thresholds = (
    audit.load_regions()
)

if COL not in regions.columns:
    raise RuntimeError(
        f"{COL!r} absent from canonical regions "
        f"loaded by audit.load_regions(): {c12a_path}\n"
        f"columns={list(regions.columns)}"
    )

print(
    "[C15Z] canonical complexity source:",
    c12a_path,
    flush=True,
)

print(
    "[C15Z] region columns:",
    list(regions.columns),
    flush=True,
)


# ============================================================
# 3. Inject canonical diagnostic_complexity_score.
#
# Prefer global_index.
# Fallback: branch + Mach + alpha.
# ============================================================

def add_complexity(df):

    if COL in df.columns:
        if df[COL].isna().any():
            raise RuntimeError(
                f"{COL} exists but contains NaN."
            )
        return df

    out = df.copy()

    # --------------------------------------------------------
    # Preferred join: global_index
    # --------------------------------------------------------

    if (
        "global_index" in out.columns
        and "global_index" in regions.columns
    ):

        r = regions[
            [
                "global_index",
                COL,
            ]
        ].copy()

        r["global_index"] = (
            r["global_index"].astype(int)
        )

        # Check canonical consistency.
        conflicts = (
            r.groupby("global_index")[COL]
            .nunique(dropna=False)
        )

        if (conflicts > 1).any():
            bad = (
                conflicts[
                    conflicts > 1
                ]
                .index
                .tolist()[:10]
            )

            raise RuntimeError(
                "Canonical regions contain conflicting "
                f"{COL} for global_index {bad}"
            )

        mapper = (
            r.drop_duplicates(
                "global_index"
            )
            .set_index("global_index")[COL]
        )

        gids = (
            out["global_index"]
            .astype(int)
        )

        values = gids.map(mapper)

        if values.notna().all():

            out[COL] = values.to_numpy()

            print(
                "[C15Z] injected complexity "
                "using global_index",
                flush=True,
            )

            return out


    # --------------------------------------------------------
    # Fallback join: branch + Mach + alpha
    # --------------------------------------------------------

    if (
        "Mach" in out.columns
        and "alpha" in out.columns
        and "Mach" in regions.columns
        and "alpha" in regions.columns
    ):

        r = regions.copy()

        if "branch" in r.columns:
            r = r[
                r["branch"].astype(str) == "B"
            ].copy()

        def key_frame(x):

            return pd.DataFrame(
                {
                    "_M":
                        np.round(
                            pd.to_numeric(
                                x["Mach"]
                            ).to_numpy(
                                dtype=float
                            ),
                            12,
                        ),

                    "_a":
                        np.round(
                            pd.to_numeric(
                                x["alpha"]
                            ).to_numpy(
                                dtype=float
                            ),
                            12,
                        ),
                }
            )

        rk = key_frame(r)

        r2 = pd.DataFrame(
            {
                "_M": rk["_M"],
                "_a": rk["_a"],
                COL:
                    pd.to_numeric(
                        r[COL]
                    ).to_numpy(),
            }
        )

        conflicts = (
            r2.groupby(
                ["_M", "_a"]
            )[COL]
            .nunique(dropna=False)
        )

        if (conflicts > 1).any():
            raise RuntimeError(
                "Canonical regions are ambiguous "
                "for (Mach, alpha)."
            )

        r2 = r2.drop_duplicates(
            ["_M", "_a"]
        )

        ok = key_frame(out)

        tmp = ok.merge(
            r2,
            on=[
                "_M",
                "_a",
            ],
            how="left",
            validate="many_to_one",
        )

        if tmp[COL].notna().all():

            out[COL] = (
                tmp[COL].to_numpy()
            )

            print(
                "[C15Z] injected complexity "
                "using (Mach, alpha)",
                flush=True,
            )

            return out

        nmiss = int(
            tmp[COL].isna().sum()
        )

        raise RuntimeError(
            f"Could not map {COL}: "
            f"{nmiss}/{len(out)} rows missing "
            "after (Mach, alpha) join."
        )

    raise RuntimeError(
        "Cannot inject diagnostic complexity. "
        f"Eval columns={list(out.columns)} ; "
        f"region columns={list(regions.columns)}"
    )


# ============================================================
# 4. Redirect ONLY B8..B15 derived C15 files.
# ============================================================

_original_read_csv = pd.read_csv


def c15_read_csv(path, *args, **kwargs):

    if isinstance(
        path,
        (str, Path),
    ):

        p = Path(path)
        name = p.name

        fine_file = (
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

        if fine_file:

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
                    C15_DIR
                    / name
                )

                if not target.exists():
                    raise FileNotFoundError(
                        f"C15 target missing: {target}"
                    )

                print(
                    "[C15Z REDIRECT]",
                    p,
                    "->",
                    target,
                    flush=True,
                )

                df = _original_read_csv(
                    target,
                    *args,
                    **kwargs,
                )

                return add_complexity(
                    df
                )

    return _original_read_csv(
        path,
        *args,
        **kwargs,
    )


# ============================================================
# 5. CPU-only structural preflight.
# ============================================================

if "--c15-check-only" in sys.argv:

    print()
    print(
        "========== C15Z STRUCTURAL CHECK =========="
    )

    for N in range(8, 16):

        p = (
            C15_DIR
            / f"C12D_EVAL_B_N{N:03d}.csv"
        )

        if not p.exists():
            raise FileNotFoundError(p)

        df = _original_read_csv(
            p,
            low_memory=False,
        )

        df = add_complexity(
            df
        )

        if COL not in df.columns:
            raise RuntimeError(
                f"N={N}: {COL} absent"
            )

        if df[COL].isna().any():
            raise RuntimeError(
                f"N={N}: NaN in {COL}"
            )

        expected = 5403 - N

        if len(df) != expected:
            raise RuntimeError(
                f"N={N}: expected {expected} "
                f"rows, got {len(df)}"
            )

        print(
            f"N={N:02d}: "
            f"rows={len(df)} "
            f"{COL}=PASS"
        )

    print()
    print(
        "C15Z STRUCTURAL CHECK: PASS"
    )

    sys.exit(0)


# ============================================================
# 6. Run the real auditor.
# ============================================================

pd.read_csv = c15_read_csv
audit.pd.read_csv = c15_read_csv

audit.main()
