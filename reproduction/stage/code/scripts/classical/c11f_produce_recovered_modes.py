#!/usr/bin/env python3

import argparse
from pathlib import Path

import pandas as pd

import c11a_produce_pressure_modes as core


ROOT = Path(__file__).resolve().parents[3]

SPECTRUM = (
    ROOT
    / "results/classical/global_v1/"
    / "augmented_reference/"
    / "C11E_spectrum_all.csv"
)

MANIFEST = (
    ROOT
    / "assets/manifests/"
    / "classical_global_v1/"
    / "C11F_RECOVERED_MODAL_SLICE_MANIFEST.csv"
)

INDEX = (
    ROOT
    / "assets/manifests/"
    / "classical_global_v1/"
    / "C11F_RECOVERED_MODAL_INDEX.csv"
)

OUTDIR = (
    ROOT
    / "results/classical/global_v1/"
    / "modal_recovery/slices"
)


def parse_args():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--task",
        type=int,
        required=True,
    )

    p.add_argument(
        "--slices-per-task",
        type=int,
        default=2,
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    return p.parse_args()


def main():

    args = parse_args()

    spectrum = pd.read_csv(
        SPECTRUM
    )

    manifest = pd.read_csv(
        MANIFEST
    )

    index = pd.read_csv(
        INDEX
    )

    start = (
        args.task
        * args.slices_per_task
    )

    stop = min(
        start
        + args.slices_per_task,
        len(manifest),
    )

    if start >= len(manifest):
        raise RuntimeError(
            "Task outside manifest."
        )

    OUTDIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Reuse the fully tested C11a implementation,
    # only redirect its output folder.
    core.OUTDIR = OUTDIR

    for _, slice_info in (
        manifest.iloc[
            start:stop
        ].iterrows()
    ):

        core.produce_slice(
            slice_info,
            spectrum,
            index,
            args.resume,
        )


if __name__ == "__main__":
    main()
