#!/usr/bin/env python3

"""Budget specialization of the frozen C31 B42-C2 trainers.

No training and no REF2000 access during template generation.
"""

from pathlib import Path
import ast
import copy
import hashlib
import json
import difflib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

DATA = ROOT / (
    "assets/anchors/C31_B42/"
    "C31_B42_C2_N_ABLATION_V1"
)

FREEZE = ROOT / (
    "results/analysis/"
    "C31_B42_C2_N042_FINAL_3SEEDS_V1"
)

OUT = ROOT / (
    "results/learning/global_pinn/"
    "C31_B_C2_N_ABLATION_PREPARATION_V1"
)

L = ROOT / "code/scripts/learning"
A = ROOT / "code/scripts/analysis"

SOURCES = {
    "pretrain": L / "c26_train_v1.py",
    "strict": L / "c31_b42_strict_joint_v1.py",
    "sup": L / "c31_b42_supervised_curriculum_v1.py",
    "lbfgs": L / "c31_b42_lbfgs_capacity_v1.py",
    "feas": L / "c31_b42_feasibility_v1.py",
    "local": L / "c31_b42_atlas_c2_local_v1.py",
    "physics": L / "c31_b42_atlas_c2_physics_v1.py",
    "ref": A / "c31_b42_c2_direct_ref2000_v2.py",
    "modal": L / "c31_b42_c2_modal_refinement_v1.py",
}

BUDGETS = (38, 34, 30, 26, 22)
SEEDS = (34567, 12345, 54321)

EXPECTED_ABLATION_SHA = (
    "087549963fae26f2875e02280313a9b77"
    "c5d39fe3008524d4a0e6f7a908fa226"
)


def need(ok, msg):

    if not bool(ok):

        raise RuntimeError(
            "N_ADAPTER_STOP: " + msg
        )


def sha(p):

    h = hashlib.sha256()

    with Path(p).open("rb") as f:

        for block in iter(
            lambda: f.read(1 << 20), b""
        ):

            h.update(block)

    return h.hexdigest()


def read(p):

    return json.loads(Path(p).read_text())


def write(p, record):

    with Path(p).open("x") as f:

        json.dump(
            record, f,
            indent=2, allow_nan=False
        )

        f.write("\n")


def rel(p):

    return str(Path(p).relative_to(ROOT))


def expr(text):

    return ast.parse(text, mode="eval").body


def get_subset(N):

    mp = DATA / f"N{N:03d}/SUBSET_MANIFEST.json"

    m = read(mp)

    need(
        m["status"]
        == "PAIRED_SUBSET_FROZEN_NOT_TRAINED",
        "subset not frozen"
    )

    need(
        m["n_unique_anchors"]
        == m["n_spectral_anchors"]
        == m["n_modal_anchors"]
        == N,
        "incorrect paired budget"
    )

    need(
        m["n_spectral_only_anchors"] == 0,
        "forbidden spectral supervision"
    )

    need(
        m["historical_model_weights_allowed"]
        is False,
        "historical model weights forbidden"
    )

    for name, digest in m["artifact_sha256"].items():

        need(
            sha(mp.parent / name) == digest,
            "subset artifact changed"
        )

    npre = m["pretrain_budget"]

    need(
        len(set(m["pretrain_gids"])) == npre,
        "incorrect pretrain IDs"
    )

    need(
        set(m["pretrain_gids"])
        .issubset(m["anchor_gids"]),
        "pretrain outside final budget"
    )

    with np.load(
        mp.parent / "ATLAS_PARTITION.npz",
        allow_pickle=False
    ) as z:

        a0 = z["anchor_mask_0"]
        a1 = z["anchor_mask_1"]

        local = [
            int(a0.sum()),
            int(a1.sum()),
        ]

        shared = int((a0 & a1).sum())

        need(
            int((a0 | a1).sum()) == N,
            "incorrect anchor union"
        )

        need(
            len(z["physics_xy"]) == 4201,
            "physics pool changed"
        )

    need(
        sum(local) - shared == N,
        "local count inconsistency"
    )

    return m, npre, local, shared


class Dimensions(ast.NodeTransformer):

    def __init__(
        self, stage, N, npre,
        local, shared
    ):

        self.stage = stage
        self.N = N
        self.npre = npre
        self.local = local
        self.shared = shared
        self.changes = []

    def visit_Constant(self, node):

        if type(node.value) is int:

            old = node.value
            new = old

            # Global anchor dimensions.
            if old == 42:
                new = self.N

            # Three concatenated TRAIN objectives.
            elif (
                old == 126
                and self.stage in ("lbfgs", "feas")
            ):
                new = 3*self.N

            # Only local-budget-aware trainers.
            elif self.stage in (
                "local", "physics", "modal", "ref"
            ):

                if old == 21:
                    new = self.local[0]

                elif old == 27:
                    new = self.local[1]

            if new != old:

                self.changes.append({
                    "line": node.lineno,
                    "old": old,
                    "new": new,
                    "kind": "dimension",
                })

                return ast.copy_location(
                    ast.Constant(new),
                    node
                )

        if isinstance(node.value, str):

            old = node.value

            new = old.replace(
                "TRAIN_B_42_MODES.npz",
                f"TRAIN_B_{self.N}_MODES.npz"
            ).replace(
                "TRAIN_B_42.csv",
                f"TRAIN_B_{self.N}.csv"
            )

            if new != old:

                self.changes.append({
                    "line": node.lineno,
                    "old": old,
                    "new": new,
                    "kind": "dataset_filename",
                })

                return ast.copy_location(
                    ast.Constant(new), node
                )

        return node


def specialize(stage, source, N):

    m, npre, local, shared = get_subset(N)

    tree = ast.parse(source)

    changes = []

    if stage == "pretrain":

        # Preserve C26 optimizer, architecture,
        # schedule, physics sampling and losses.
        #
        # Only extend the CLI budget domain.

        hits = []

        for node in ast.walk(tree):

            if not isinstance(node, ast.Call):
                continue

            if not (
                isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                continue

            if any(
                isinstance(a, ast.Constant)
                and a.value == "--budget"
                for a in node.args
            ):

                hits.append(node)

        need(
            len(hits) == 1,
            "unexpected pretraining CLI"
        )

        kw = [
            k for k in hits[0].keywords
            if k.arg == "choices"
        ]

        need(
            len(kw) == 1,
            "missing budget choices"
        )

        kw[0].value = expr(repr([npre]))

        changes.append({
            "kind": "pretrain_budget",
            "new": npre,
        })

        # Remove C11 holdout label evaluation
        # from the reduced-budget trainer.
        # It was diagnostic only and occurred after
        # the optimizer loop.

        main = next(
            n for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "main"
        )

        def assignment_index(name):

            indices = []

            for i, node in enumerate(main.body):

                if isinstance(node, ast.Assign):

                    if any(
                        isinstance(t, ast.Name)
                        and t.id == name
                        for t in node.targets
                    ):

                        indices.append(i)

            need(
                len(indices) == 1,
                "unexpected assignment: " + name
            )

            return indices[0]

        i = assignment_index("eval_df")
        j = assignment_index("holdout_spectral")

        need(i <= j, "holdout block order changed")

        removed = main.body[i:j+1]

        removed_text = "\n".join(
            ast.unparse(n) for n in removed
        )

        need(
            "optimizer.step" not in removed_text,
            "attempt to remove training code"
        )

        main.body[i:j+1] = ast.parse(
            "holdout_spectral = {"
            "'evaluated': False, "
            "'reason': 'STRICT_PAIRED_BUDGET'}"
        ).body

        changes.append({
            "kind": "remove_post_training_holdout",
            "removed_statement_count": len(removed),
        })

    else:

        adapter = Dimensions(
            stage, N, npre, local, shared
        )

        tree = adapter.visit(tree)

        changes.extend(adapter.changes)

    if stage == "strict":

        # Replace only the original B34 checkpoint
        # budget guard, not unrelated integers.

        hits = []

        for node in ast.walk(tree):

            if not isinstance(node, ast.Compare):
                continue

            if ast.unparse(node.left) != "ck['budget']":
                continue

            if (
                len(node.comparators) == 1
                and isinstance(
                    node.comparators[0],
                    ast.Constant
                )
                and node.comparators[0].value == 34
            ):

                hits.append(node)

        need(
            len(hits) == 1,
            "pretrain budget guard not unique"
        )

        hits[0].comparators[0] = ast.Constant(npre)

        changes.append({
            "kind": "parent_budget_guard",
            "new": npre,
        })

        # Preserve historical metric keys for trainer
        # compatibility, but evaluate by anchor ID.
        # This also works when J.audit sees a local
        # subset, rather than the full training set.

        expected = {
            "old34_joint_positive": (
                "int(joint_pos[np.isin(gids, "
                + repr(m["pretrain_gids"])
                + ")].sum())"
            ),
            "new8_joint_positive": (
                "int(joint_pos[~np.isin(gids, "
                + repr(m["pretrain_gids"])
                + ")].sum())"
            ),
        }

        found = set()

        for node in ast.walk(tree):

            if not isinstance(node, ast.Dict):
                continue

            for i, key in enumerate(node.keys):

                if (
                    isinstance(key, ast.Constant)
                    and key.value in expected
                ):

                    node.values[i] = expr(
                        expected[key.value]
                    )

                    found.add(key.value)

        need(
            found == set(expected),
            "TRAIN cohort counters not found"
        )

        changes.append({
            "kind": "identity_based_cohort_metrics",
            "pretrain": npre,
            "added": N-npre,
        })

    if stage == "local":

        # Locate the shared-anchor count assertion
        # without replacing unrelated constants 6.

        hits = []

        for node in ast.walk(tree):

            if not isinstance(node, ast.Call):
                continue

            if not (
                isinstance(node.func, ast.Name)
                and node.func.id == "need"
                and len(node.args) >= 2
            ):
                continue

            condition = ast.unparse(node.args[0])

            if (
                "a0 & a1" in condition
                and isinstance(
                    node.args[0], ast.Compare
                )
            ):

                hits.append(node.args[0])

        need(
            len(hits) == 1,
            "shared-anchor guard not unique"
        )

        guard = hits[0]

        need(
            len(guard.comparators) == 1
            and isinstance(
                guard.comparators[0], ast.Constant
            )
            and guard.comparators[0].value == 6,
            "unexpected shared-anchor guard"
        )

        guard.comparators[0] = ast.Constant(shared)

        changes.append({
            "kind": "shared_anchor_guard",
            "new": shared,
        })

        # Also update the shared-anchor diagnostic
        # displayed by C2_INPUTS_PASS.

        for node in ast.walk(tree):

            if not isinstance(node, ast.Call):
                continue

            if not (
                isinstance(node.func, ast.Name)
                and node.func.id == "print"
            ):
                continue

            for i, arg in enumerate(node.args[:-1]):

                if (
                    isinstance(arg, ast.Constant)
                    and arg.value == "SHARED"
                ):

                    value = node.args[i+1]

                    if (
                        isinstance(value, ast.Constant)
                        and value.value == 6
                    ):

                        node.args[i+1] = (
                            ast.Constant(shared)
                        )

    ast.fix_missing_locations(tree)

    text = ast.unparse(tree) + "\n"

    compile(
        text,
        f"{stage}_N{N:03d}.py",
        "exec"
    )

    return text, changes


def function_dump(source, name):

    tree = ast.parse(source)

    hits = [
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == name
    ]

    need(
        len(hits) == 1,
        "function missing: " + name
    )

    return ast.dump(
        hits[0],
        include_attributes=False
    )


def main():

    need(not OUT.exists(),
         "preparation already exists")

    am = DATA / "ABLATION_MANIFEST.json"

    need(
        sha(am) == EXPECTED_ABLATION_SHA,
        "wrong frozen subset family"
    )

    freeze = read(
        FREEZE / "FINAL_BASELINE_MANIFEST.json"
    )

    for p in SOURCES.values():

        name = rel(p)

        need(
            name in freeze["source_sha256"],
            "source not in canonical freeze: " + name
        )

        need(
            sha(p) == freeze["source_sha256"][name],
            "historical trainer changed: " + name
        )

    # Reproduce the historical C26 coordinate
    # support, but remove all classical labels.

    c11 = ROOT / (
        "classical_ref/spectral/C11/"
        "reference_jet_all_full.csv"
    )

    support = pd.read_csv(
        c11,
        usecols=["branch", "Mach", "alpha"]
    )

    support = support.loc[
        support.branch == "B",
        ["branch", "Mach", "alpha"]
    ].reset_index(drop=True)

    need(len(support) > 0,
         "empty pretraining physics pool")

    # Prepare all templates in memory before
    # creating any result directory.

    prepared = {}

    for N in BUDGETS:

        m, npre, local, shared = get_subset(N)

        print(
            "\nN_CONFIGURATION",
            N,
            "PRE", npre,
            "LOCAL", local,
            "SHARED", shared
        )

        prepared[N] = {}

        for stage, source_path in SOURCES.items():

            original = source_path.read_text()

            adapted, changes = specialize(
                stage, original, N
            )

            # Check that reusable numerical kernels
            # are structurally unchanged.

            protected = {
                "pretrain": [
                    "modal_loss",
                    "full_anchor_mode_metrics",
                ],
                "strict": [
                    "physics_terms",
                    "predict_modes",
                    "supervised_terms",
                    "sample_physics",
                    "lr_at",
                ],
                "sup": ["lr_at"],
                "ref": ["evaluate", "predict"],
            }.get(stage, [])

            for name in protected:

                need(
                    function_dump(original, name)
                    == function_dump(adapted, name),
                    "numerical kernel changed: "
                    + stage + "/" + name
                )

            prepared[N][stage] = (
                original,
                adapted,
                changes,
            )

            print(
                "TEMPLATE_COMPILED",
                N, stage,
                "N_CHANGES", len(changes)
            )

    OUT.mkdir(parents=True, exist_ok=False)

    support_path = (
        OUT / "C26_B_PHYSICS_COORDINATES_ONLY.csv"
    )

    support.to_csv(
        support_path,
        index=False,
        mode="x"
    )

    records = {}

    for N, stages in prepared.items():

        d = OUT / f"N{N:03d}"

        d.mkdir()

        records[str(N)] = {}

        for stage, values in stages.items():

            original, adapted, changes = values

            source_path = d / SOURCES[stage].name

            with source_path.open("x") as f:
                f.write(adapted)

            diff_path = d / f"{stage}.diff"

            # Compare normalized AST text to avoid
            # reporting formatting-only changes.

            normalized_original = (
                ast.unparse(ast.parse(original))
                + "\n"
            )

            diff = difflib.unified_diff(
                normalized_original.splitlines(True),
                adapted.splitlines(True),
                fromfile="historical",
                tofile=f"N{N:03d}",
            )

            with diff_path.open("x") as f:
                f.writelines(diff)

            records[str(N)][stage] = {
                "source": rel(source_path),
                "sha256": sha(source_path),
                "historical_sha256": sha(SOURCES[stage]),
                "diff_sha256": sha(diff_path),
                "changes": changes,
            }

    manifest = {
        "status": "DIMENSION_TEMPLATES_PREPARED",
        "budgets": list(BUDGETS),
        "seeds": list(SEEDS),
        "training_performed": False,
        "historical_weights_loaded": False,
        "reference_labels_loaded": False,
        "ablation_manifest_sha256": sha(am),
        "adapter_sha256": sha(__file__),
        "pretraining_physics_count": len(support),
        "pretraining_physics_sha256": sha(support_path),
        "templates": records,
        "runtime_path_binding_complete": False,
        "end_to_end_smoke_complete": False,
    }

    write(
        OUT / "PREPARATION_MANIFEST.json",
        manifest
    )

    files = sorted(
        p for p in OUT.rglob("*")
        if p.is_file()
    )

    with (OUT / "SOURCES.sha256").open("x") as f:

        for p in files:

            f.write(
                f"{sha(p)}  {rel(p)}\n"
            )

        f.write(
            f"{sha(__file__)}  {rel(__file__)}\n"
        )

    print("\n========== PREPARATION ==========")

    print("N_BUDGETS", len(BUDGETS))
    print("N_TEMPLATES", len(BUDGETS)*len(SOURCES))
    print("PHYSICS_ONLY_SUPPORT", len(support))

    print(
        "PREPARATION_MANIFEST_SHA256",
        sha(OUT / "PREPARATION_MANIFEST.json")
    )

    print("N_DIMENSION_TEMPLATES_PASS")
    print("NUMERICAL_KERNELS_UNCHANGED")
    print("NO_REF2000_EVALUATION")
    print("NO_TRAINING_PERFORMED")


if __name__ == "__main__":
    main()

