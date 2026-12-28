#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from code.models.global_kh_pinn import GlobalKHPINN


ROOT = Path(__file__).resolve().parents[3]

ANCHOR_DIR = (
    ROOT
    / "assets/anchors/C12d"
)

MODAL_DIR = (
    ROOT
    / "classical_ref/modal/C11/slices"
)

OUTDIR = (
    ROOT
    / "results/learning/global_pinn/C14e"
)

OUTDIR.mkdir(
    parents=True,
    exist_ok=True,
)

DTYPE = torch.float64

RUNS = [
    {
        "budget": 16,
        "checkpoint": (
            ROOT
            / "results/learning/global_pinn/C13f/"
            / "A_N016_seed12345_steps10000/"
            / "checkpoint.pt"
        ),
    },
    {
        "budget": 32,
        "checkpoint": (
            ROOT
            / "results/learning/global_pinn/C14a/"
            / "A_N032_seed12345_steps10000/"
            / "checkpoint.pt"
        ),
    },
    {
        "budget": 48,
        "checkpoint": (
            ROOT
            / "results/learning/global_pinn/C14a/"
            / "A_N048_seed12345_steps10000/"
            / "checkpoint.pt"
        ),
    },
]


def load_reference(
    anchors,
):

    modes = []
    yref = None

    for row in anchors.itertuples(
        index=False
    ):

        path = (
            MODAL_DIR
            / str(
                row.modal_slice_file
            )
        )

        with np.load(
            path,
            allow_pickle=False,
        ) as z:

            y = np.asarray(
                z["y"],
                dtype=float,
            )

            gids = np.atleast_1d(
                np.asarray(
                    z["global_index"],
                    dtype=int,
                )
            ).reshape(-1)

            pr = np.asarray(
                z["p_real"],
                dtype=float,
            )

            pi = np.asarray(
                z["p_imag"],
                dtype=float,
            )

        if pr.ndim == 1:
            pr = pr[None, :]

        if pi.ndim == 1:
            pi = pi[None, :]

        if yref is None:
            yref = y.copy()

        k = np.flatnonzero(
            gids
            == int(
                row.global_index
            )
        )

        if len(k) != 1:
            raise RuntimeError(
                f"gid={row.global_index}: "
                f"{len(k)} matches"
            )

        k = int(k[0])

        modes.append(
            pr[k]
            + 1j * pi[k]
        )

    P = np.asarray(
        modes,
        dtype=np.complex128,
    )

    ig = int(
        np.argmin(
            np.abs(
                yref - 1.0
            )
        )
    )

    P = (
        P
        / P[:, ig][:, None]
    )

    return (
        yref,
        P,
    )


def evaluate(
    *,
    model,
    anchors,
    y,
    Pref,
    device,
):

    rows = []

    ny = len(y)

    for i, row in enumerate(
        anchors.itertuples(
            index=False
        )
    ):

        M = torch.full(
            (ny, 1),
            float(row.Mach),
            dtype=DTYPE,
            device=device,
        )

        alpha = torch.full(
            (ny, 1),
            float(row.alpha),
            dtype=DTYPE,
            device=device,
        )

        yt = torch.as_tensor(
            y[:, None],
            dtype=DTYPE,
            device=device,
        )

        with torch.no_grad():

            pr, pi = model.mode(
                M,
                alpha,
                yt,
            )

        pred = (
            pr.cpu()
            .numpy()
            .reshape(-1)
            +
            1j
            * pi.cpu()
            .numpy()
            .reshape(-1)
        )

        ref = Pref[i]

        cross = np.sum(
            np.conj(ref)
            * pred
        )

        phase = np.angle(
            cross
        )

        pred_aligned = (
            pred
            * np.exp(
                -1j * phase
            )
        )

        rel = (
            np.linalg.norm(
                pred_aligned - ref
            )
            /
            np.linalg.norm(ref)
        )

        overlap = (
            abs(cross)
            /
            (
                np.linalg.norm(ref)
                * np.linalg.norm(pred)
            )
        )

        rows.append(
            {
                "global_index":
                    int(
                        row.global_index
                    ),

                "Mach":
                    float(
                        row.Mach
                    ),

                "alpha":
                    float(
                        row.alpha
                    ),

                "p_rel_l2":
                    float(
                        rel
                    ),

                "overlap":
                    float(
                        overlap
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    all_rows = []

    summaries = []

    for run in RUNS:

        budget = run[
            "budget"
        ]

        checkpoint = run[
            "checkpoint"
        ]

        if not checkpoint.exists():

            raise FileNotFoundError(
                checkpoint
            )

        anchors = pd.read_csv(
            ANCHOR_DIR
            / (
                f"C12D_ANCHORS_"
                f"A_N{budget:03d}.csv"
            ),
            low_memory=False,
        )

        y, Pref = load_reference(
            anchors
        )

        ckpt = torch.load(
            checkpoint,
            map_location=device,
        )

        model = GlobalKHPINN(
            branch="A",
            **ckpt["config"],
        ).to(
            device=device,
            dtype=DTYPE,
        )

        model.load_state_dict(
            ckpt["model"],
            strict=True,
        )

        model.eval()

        df = evaluate(
            model=model,
            anchors=anchors,
            y=y,
            Pref=Pref,
            device=device,
        )

        df[
            "budget"
        ] = budget

        all_rows.append(
            df
        )

        summaries.append(
            {
                "budget":
                    budget,

                "n_anchors":
                    len(df),

                "p_mean":
                    float(
                        df[
                            "p_rel_l2"
                        ].mean()
                    ),

                "p_p50":
                    float(
                        df[
                            "p_rel_l2"
                        ].quantile(
                            0.50
                        )
                    ),

                "p_p90":
                    float(
                        df[
                            "p_rel_l2"
                        ].quantile(
                            0.90
                        )
                    ),

                "p_max":
                    float(
                        df[
                            "p_rel_l2"
                        ].max()
                    ),

                "overlap_mean":
                    float(
                        df[
                            "overlap"
                        ].mean()
                    ),

                "overlap_min":
                    float(
                        df[
                            "overlap"
                        ].min()
                    ),
            }
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pointwise = pd.concat(
        all_rows,
        ignore_index=True,
    )

    pointwise.to_csv(
        OUTDIR
        / "C14E_A_ANCHOR_MODE_POINTWISE.csv",
        index=False,
    )

    summary = pd.DataFrame(
        summaries
    )

    summary.to_csv(
        OUTDIR
        / "C14E_A_ANCHOR_MODE_SUMMARY.csv",
        index=False,
    )

    worst = (
        pointwise
        .sort_values(
            "p_rel_l2",
            ascending=False,
        )
        .groupby(
            "budget",
            group_keys=False,
        )
        .head(15)
    )

    worst.to_csv(
        OUTDIR
        / "C14E_A_ANCHOR_MODE_WORST.csv",
        index=False,
    )

    status = {
        "stage":
            "C14e_A_anchor_modal_bottleneck",

        "status":
            "PASS",

        "budgets":
            [
                16,
                32,
                48,
            ],

        "seed":
            12345,
    }

    (
        OUTDIR
        / "C14E_STATUS.json"
    ).write_text(
        json.dumps(
            status,
            indent=2,
        )
        + "\n"
    )

    print()
    print(
        "========== SUMMARY =========="
    )

    print(
        summary.to_string(
            index=False
        )
    )

    print()
    print(
        "========== WORST =========="
    )

    print(
        worst[
            [
                "budget",
                "global_index",
                "Mach",
                "alpha",
                "p_rel_l2",
                "overlap",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print(
        json.dumps(
            status,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
