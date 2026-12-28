#!/usr/bin/env python3

"""Full independent B34 -> B42 -> C2 -> REF2000 pipeline.

Historical trainers are adapted in isolated seed directories.
No historical model weights enter the new training chains.
Exactly 42 unique paired classical references.
"""

from pathlib import Path
import argparse
import ast
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

BASE = ROOT / "results/learning/global_pinn"
AN = ROOT / "results/analysis"

RUN = BASE / "C31_B42_C2_FULL_SEED_ROBUSTNESS_V1"

FREEZE = AN / "C31_B42_C2_BASELINE_V55_FREEZE_V1"

FREEZE_SHA = (
    "153948be2e01c97327d8cd2d4868fa94bd"
    "3c99780dd70bf83d191511aacbd2c1"
)

OLD_B34_SHA = (
    "b2e3dd84fc87d323463e05f2c2fb3fc645"
    "a2a0eba36d52f35f86a9bbc5ae3509"
)

OLD_B34_CSV_SHA = (
    "9a62744095dc9adafbc31315568e4192db"
    "0d4321bb434cd89f16c023eacbb449"
)

SEEDS = (12345, 54321)

LEARN = ROOT / "code/scripts/learning"

C26_SOURCE = LEARN / "c26_train_v1.py"

SOURCES = {
    "strict": LEARN / "c31_b42_strict_joint_v1.py",
    "sup": LEARN / "c31_b42_supervised_curriculum_v1.py",
    "lbfgs": LEARN / "c31_b42_lbfgs_capacity_v1.py",
    "feas": LEARN / "c31_b42_feasibility_v1.py",
    "local": LEARN / "c31_b42_atlas_c2_local_v1.py",
    "physics": LEARN / "c31_b42_atlas_c2_physics_v1.py",
    "ref": ROOT / (
        "code/scripts/analysis/"
        "c31_b42_c2_direct_ref2000_v2.py"
    ),
}

CAMPAIGNS = {
    "strict": "C31_B42_STRICT_JOINT_V1",
    "sup": "C31_B42_SUPERVISED_CURRICULUM_V1",
    "lbfgs": "C31_B42_LBFGS_CAPACITY_V1",
    "feas": "C31_B42_FEASIBILITY_V1",
    "local": "C31_B42_ATLAS_C2_V1",
    "physics": "C31_B42_ATLAS_C2_PHYSICS_V1",
}

BUDGET = {
    "spectral": 42,
    "modal": 42,
    "unique_coordinates": 42,
    "spectral_only": 0,
}

COUNT_KEYS = (
    "train_spectral",
    "train_modal",
    "train_positive",
    "train_joint",
    "train_joint_positive",
)


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError("FULL_SEED_STOP: " + msg)


def sha(p):
    h = hashlib.sha256()

    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)

    return h.hexdigest()


def read(p):
    return json.loads(Path(p).read_text())


def write(p, data):

    with Path(p).open("x") as f:

        json.dump(
            data, f, indent=2,
            allow_nan=False
        )

        f.write("\n")


def rel(p):
    return str(Path(p).relative_to(ROOT))


def load(p, name):

    spec = importlib.util.spec_from_file_location(
        name, str(p)
    )

    m = importlib.util.module_from_spec(spec)

    sys.modules[name] = m

    spec.loader.exec_module(m)

    return m


def verify_freeze():

    need(
        sha(FREEZE / "BASELINE_MANIFEST.json")
        == FREEZE_SHA,
        "baseline manifest changed"
    )

    m = read(FREEZE / "BASELINE_MANIFEST.json")

    need(
        m["status"] == "B42_C2_V55_BASELINE_FROZEN",
        "baseline not frozen"
    )

    need(m["unique_paired_anchors"] == 42,
         "wrong frozen budget")

    need(m["spectral_only_anchors"] == 0,
         "forbidden spectral labels")

    for p, digest in m["source_sha256"].items():

        need(
            sha(ROOT / p) == digest,
            "frozen source changed: " + p
        )

    return m


def history(directory, status=None):

    directory = Path(directory)

    m = read(directory / "RUN_MANIFEST.json")

    if status is not None:
        need(m["status"] == status,
             "incomplete campaign: " + str(directory))

    h = [
        json.loads(line)
        for line in (
            directory / "HISTORY.jsonl"
        ).read_text().splitlines()
        if line.strip()
    ]

    need(h == m["history"],
         "history mismatch")

    need(len(h) > 0, "empty history")

    for r in h:

        if "checkpoint" in r:

            need(
                sha(directory / r["checkpoint"])
                == r["checkpoint_sha256"],
                "checkpoint digest mismatch"
            )

    return m, h


def train_rank(r):

    return (
        -r["train_joint_positive"],
        -r["train_spectral"],
        r["spectral_max"],
        r["modal_max"],
    )


def feasibility_rank(r):

    return (
        -int(r["margin_pass"]),
        *train_rank(r),
    )


def physics_eligible(r):

    return (
        r["accepted"]
        and r["all_local_pass"]
        and all(
            d["phys_negative"] == 0
            for d in r["local"]
        )
        and r["routed_nonpositive"] == 0
        and r["overlap_sign_disagreement"] == 0
        and all(
            v <= 1.
            for v in
            r["routed_physics_ratio_B34"].values()
        )
        and r["exact_cut_spectral"]["max"] < .02
        and r["overlap_modal_aligned"]["max"] < .05
    )


def physics_rank(r):

    # Used only when multiple eligible candidates
    # are available, or for a clearly marked fallback.

    violations = [
        r["routed_nonpositive"] > 0,
        r["overlap_sign_disagreement"] > 0,
        any(d["phys_negative"] > 0 for d in r["local"]),
        r["routed_physics_ratio_B34"]["pde"] > 1.,
        r["routed_physics_ratio_B34"]["robin"] > 1.,
        r["exact_cut_spectral"]["max"] >= .02,
        r["overlap_modal_aligned"]["max"] >= .05,
    ]

    return (
        sum(violations),
        r["routed_nonpositive"],
        r["overlap_sign_disagreement"],
        r["overlap_spectral"]["p95"],
        r["overlap_modal_aligned"]["max"],
        r["routed_physics_ratio_B34"]["pde"],
        r["routed_physics_ratio_B34"]["robin"],
        r["block"],
    )


def select_historical():

    expected = [
        ("sup", "SUP_STANDARD_steps4000",
         train_rank, "checkpoint_step0900.pt"),

        ("lbfgs", "LBFGS_STANDARD",
         train_rank, "checkpoint_outer022.pt"),

        ("lbfgs", "LBFGS_THRESHOLD",
         train_rank, "checkpoint_outer030.pt"),

        ("feas", "FROM_THRESHOLD",
         feasibility_rank, "checkpoint_outer025.pt"),
    ]

    for stage, variant, rank, filename in expected:

        directory = BASE / CAMPAIGNS[stage] / variant

        _, h = history(directory)

        best = min(h, key=rank)

        need(
            best["checkpoint"] == filename,
            "historical ranking replay failed: "
            + stage + "/" + variant
        )

        print(
            "HISTORICAL_SELECTION_PASS",
            stage, variant, filename,
            flush=True
        )

    _, h = history(
        BASE / CAMPAIGNS["physics"] / "joint"
    )

    eligible = [
        r for r in h if physics_eligible(r)
    ]

    need(
        [r["block"] for r in eligible] == [17],
        "historical physical selection mismatch"
    )

    print("HISTORICAL_BLOCK17_SELECTION_PASS")


# ============================================================
# SOURCE ADAPTATION
# ============================================================

def expression(code):
    return ast.parse(code, mode="eval").body


def replace_assignment(tree, name, code, scope=None):

    if scope is None:
        candidates = tree.body
    else:
        functions = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef)
            and n.name == scope
        ]

        need(
            len(functions) == 1,
            "function not uniquely identified: " + scope
        )

        candidates = list(ast.walk(functions[0]))

    hits = []

    for n in candidates:

        if not isinstance(n, ast.Assign):
            continue

        if any(
            isinstance(t, ast.Name) and t.id == name
            for t in n.targets
        ):
            hits.append(n)

    need(
        len(hits) == 1,
        f"assignment {name}: found {len(hits)}"
    )

    hits[0].value = expression(code)


def replace_guard(tree, message, condition):

    hits = []

    for n in ast.walk(tree):

        if not isinstance(n, ast.Call):
            continue

        if not isinstance(n.func, ast.Name):
            continue

        if n.func.id != "need" or len(n.args) < 2:
            continue

        msg = n.args[1]

        if (
            isinstance(msg, ast.Constant)
            and msg.value == message
        ):
            hits.append(n)

    need(
        len(hits) == 1,
        f"guard {message!r}: found {len(hits)}"
    )

    hits[0].args[0] = expression(condition)


def adapt(
    stage, work, seed,
    parent34, parent34_sha,
    replay34=None,
    parents_feas=None,
    geometry_sha=None,
    global_parent_sha=None,
    local_replay=None,
    local_parents=None,
    physics_replay=None,
    selected_block=None,
    dry=False,
):

    original = SOURCES[stage]

    tree = ast.parse(original.read_text())

    scripts = work / "scripts"

    destination = scripts / original.name

    path_map = {
        rel(p): rel(scripts / p.name)
        for p in SOURCES.values()
    }

    for campaign in CAMPAIGNS.values():

        old = "results/learning/global_pinn/" + campaign

        path_map[old] = rel(work / campaign)

    class Paths(ast.NodeTransformer):

        def visit_Constant(self, node):

            if isinstance(node.value, str):

                v = node.value

                for old, new in path_map.items():

                    v = v.replace(old, new)

                node.value = v

            return node

    tree = Paths().visit(tree)

    replace_assignment(
        tree, "ROOT",
        f"Path({str(ROOT)!r})"
    )

    top_names = {
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }

    if "BASE" in top_names:

        replace_assignment(
            tree, "BASE",
            f"Path({str(work)!r})"
        )

    if "SEED" in top_names:

        replace_assignment(
            tree, "SEED", repr(seed)
        )

    if stage == "strict":

        replace_assignment(
            tree, "PARENT_SHA",
            repr(parent34_sha)
        )

        replace_assignment(
            tree, "parent",
            f"Path({str(parent34)!r})",
            scope="load_inputs"
        )

        replace_assignment(
            tree, "expected",
            repr(replay34),
            scope="main"
        )

    elif stage == "sup":

        replace_assignment(
            tree, "expected",
            repr(replay34),
            scope="main"
        )

    elif stage == "lbfgs":

        # A new seed may already reach 42/42.
        # Do not abort a successful replication.

        class ContinueOnSuccess(ast.NodeTransformer):

            def __init__(self):
                self.count = 0

            def visit_Raise(self, node):

                if "ALL42_ALREADY_FOUND:" in ast.unparse(node):

                    self.count += 1

                    return ast.parse(
                        'print("ALL42_ALREADY_FOUND_CONTINUE")'
                    ).body[0]

                return node

        patch = ContinueOnSuccess()

        tree = patch.visit(tree)

        need(patch.count == 1,
             "unexpected ALL42 guard structure")

    elif stage == "feas":

        replace_assignment(
            tree, "PARENTS",
            repr(parents_feas)
        )

    elif stage == "local":

        replace_assignment(
            tree, "GEOMETRY_SHA",
            repr(geometry_sha)
        )

        replace_assignment(
            tree, "PARENT_SHA",
            repr(global_parent_sha)
        )

        replace_assignment(
            tree, "expected_initial",
            f"{local_replay!r}[e]['train_joint_positive']",
            scope="main"
        )

        replace_guard(
            tree,
            "local parent mode/positivity mismatch",
            (
                f"initial['train_modal'] == "
                f"{local_replay!r}[e]['train_modal']"
                f" and initial['train_positive'] == "
                f"{local_replay!r}[e]['train_positive']"
            )
        )

    elif stage == "physics":

        replace_assignment(
            tree, "PARENT_SHA",
            repr(tuple(
                r["checkpoint_sha256"]
                for r in local_parents
            ))
        )

        replace_assignment(
            tree, "PARENT_FILES",
            repr(tuple(
                r["checkpoint"]
                for r in local_parents
            ))
        )

        replace_guard(
            tree,
            "local parent replay mismatch",
            (
                f"initial['routed_negative'] == "
                f"{physics_replay['routed_negative']!r}"
                f" and initial['overlap_sign_disagreement'] == "
                f"{physics_replay['overlap_sign_disagreement']!r}"
                " and [r['train_joint_positive'] "
                "for r in initial['local']] == [21, 27]"
            )
        )

    elif stage == "ref":

        replace_assignment(
            tree, "OUT",
            f"Path({str(work / '09_REF2000')!r})"
        )

        replace_guard(
            tree, "wrong selected block",
            f"s['selected_block'] == {selected_block!r}"
        )

        replace_guard(
            tree, "wrong block",
            f"ck['block'] == {selected_block!r}"
        )

        # Historical B34 is loaded for comparison
        # only after the new atlas candidate is frozen.

        old_parent = BASE / (
            "C26_B34_wcr08_v1_train/"
            "B_N034_seed34567_steps10000/checkpoint.pt"
        )

        replace_assignment(
            tree, "b34",
            f"J.make_model(Path({str(old_parent)!r}), device)"
        )

        replace_guard(
            tree, "V57 checkpoint is not B34",
            f"old['checkpoint_sha256'] == {OLD_B34_SHA!r}"
        )

    ast.fix_missing_locations(tree)

    source = ast.unparse(tree) + "\n"

    compile(
        source,
        str(destination),
        "exec"
    )

    if not dry:

        with destination.open("x") as f:
            f.write(source)

        print(
            "ADAPTED_SOURCE",
            stage,
            sha(original),
            sha(destination),
            flush=True
        )

    return destination


def historical_feas_parents():

    tree = ast.parse(
        SOURCES["feas"].read_text()
    )

    hits = [
        n for n in tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name)
            and t.id == "PARENTS"
            for t in n.targets
        )
    ]

    need(len(hits) == 1,
         "feasibility parent mapping missing")

    value = ast.literal_eval(hits[0].value)

    need(
        set(value) == {
            "FROM_STANDARD",
            "FROM_THRESHOLD",
        },
        "unexpected feasibility variants"
    )

    return value


# ============================================================
# PRETRAINING VALIDATION
# ============================================================

def validate_inputs():

    C26 = load(C26_SOURCE, "historical_c26")

    J = load(
        SOURCES["strict"],
        "historical_strict"
    )

    A, C, P, y, gids, X, old_parent = J.load_inputs()

    need(sha(old_parent) == OLD_B34_SHA,
         "old B34 checkpoint changed")

    anchor_csv = (
        C26.ANCHOR_DIR
        / "C12D_ANCHORS_B_N034.csv"
    )

    need(
        sha(anchor_csv) == OLD_B34_CSV_SHA,
        "B34 reference CSV changed"
    )

    a, y34, P34 = C26.load_anchors("B", 34)

    need(len(a) == 34, "wrong B34 budget")
    need(a.global_index.nunique() == 34,
         "duplicate B34 IDs")

    index = {
        int(g): i
        for i, g in enumerate(gids)
    }

    need(
        set(a.global_index).issubset(index),
        "B34 not a subset of B42"
    )

    idx = np.array([
        index[int(g)]
        for g in a.global_index
    ])

    need(
        np.allclose(
            A[idx],
            a[["Mach", "alpha"]].to_numpy(),
            rtol=0, atol=1e-12
        ),
        "B34 coordinates changed"
    )

    need(
        np.allclose(
            C[idx],
            a.cr_ref.to_numpy()
            + 1j*a.ci_ref.to_numpy(),
            rtol=0, atol=1e-12
        ),
        "B34 spectral labels changed"
    )

    need(
        y34.shape == y.shape
        and np.allclose(
            y34, y, rtol=0, atol=1e-10
        ),
        "B34 modal grid mismatch"
    )

    need(P34.shape == P[idx].shape,
         "B34 modal shape mismatch")

    delta = (
        np.linalg.norm(P34-P[idx], axis=1)
        / np.linalg.norm(P[idx], axis=1)
    )

    need(
        delta.max() < 1e-8,
        "B34 historical modal mismatch"
    )

    # Only coordinate columns are used here.

    from scipy.spatial import cKDTree

    ref_csv = AN / (
        "C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1/"
        "CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv"
    )

    ref = pd.read_csv(
        ref_csv,
        usecols=["branch", "Mach", "alpha"]
    )

    ref = ref.loc[
        ref.branch == "B",
        ["Mach", "alpha"]
    ].to_numpy()

    support = pd.read_csv(
        C26.SPECTRUM,
        usecols=["branch", "Mach", "alpha"]
    )

    support = support.loc[
        support.branch == "B",
        ["Mach", "alpha"]
    ].to_numpy()

    need(len(ref) == 2000, "wrong REF geometry")

    distance, _ = cKDTree(support).query(
        ref, p=np.inf
    )

    need(
        np.all(distance > 1e-10),
        "historical physics support overlaps REF2000"
    )

    print("B34_SUBSET_OF_B42_PASS")

    print(
        "C26_REF_COORDINATE_EXCLUSION_PASS",
        float(distance.min())
    )

    files = [
        C26_SOURCE,
        Path(__file__),
        C26.WEIGHTS_FILE,
        C26.SPECTRUM,
        anchor_csv,
        C26.ANCHOR_DIR / "C12D_EVAL_B_N034.csv",
        *SOURCES.values(),
    ]

    files.extend(
        C26.MODAL_DIR / str(name)
        for name in a.modal_slice_file.unique()
    )

    return C26, J, {
        rel(p): sha(p)
        for p in sorted(set(files))
    }


def pretrain(C26, work, seed):

    C26.OUTROOT = work / "01_B34_PRETRAIN"

    output = C26.OUTROOT / (
        f"B_N034_seed{seed}_steps10000"
    )

    need(not output.exists(),
         "pretraining output already exists")

    add_argument = argparse._ActionsContainer.add_argument

    def patched(self, *names, **kwargs):

        if "--budget" in names:
            kwargs["choices"] = [34]

        return add_argument(self, *names, **kwargs)

    old_argv = sys.argv.copy()

    argparse._ActionsContainer.add_argument = patched

    sys.argv = [
        str(C26_SOURCE),
        "--branch", "B",
        "--budget", "34",
        "--seed", str(seed),
        "--steps", "10000",
    ]

    try:
        C26.main()

    finally:

        argparse._ActionsContainer.add_argument = (
            add_argument
        )

        sys.argv = old_argv

    cp = output / "checkpoint.pt"

    status = read(output / "status.json")

    need(status["status"] == "PASS",
         "C26 training failed")

    ck = torch.load(
        cp,
        map_location="cpu",
        weights_only=False
    )

    need(ck["seed"] == seed, "wrong new seed")
    need(ck["steps"] == 10000, "wrong pretrain steps")
    need(ck["budget"] == 34, "wrong pretrain budget")
    need(ck["branch"] == "B", "wrong branch")
    need(ck["config"] == C26.CONFIGS["B"],
         "wrong architecture")

    need(
        all(
            torch.isfinite(v).all().item()
            for v in ck["model"].values()
        ),
        "nonfinite pretrain weights"
    )

    need(
        sha(cp) != OLD_B34_SHA,
        "historical B34 unexpectedly reused"
    )

    write(
        output / "PRETRAIN_MANIFEST.json",
        {
            "seed": seed,
            "initialization": "FROM_SCRATCH",
            "parent_checkpoint": None,
            "budget": 34,
            "spectral_only_anchors": 0,
            "checkpoint_sha256": sha(cp),
        }
    )

    del ck

    torch.cuda.empty_cache()

    return cp


# ============================================================
# EXECUTION
# ============================================================

def execute(script, *args):

    print(
        "EXECUTE",
        script.name,
        *map(str, args),
        flush=True
    )

    subprocess.run(
        [
            sys.executable,
            "-B",
            str(script),
            *map(str, args),
        ],
        cwd=ROOT,
        check=True
    )


def best(directory, status, rank):

    m, h = history(directory, status)

    need(m["supervision"] == BUDGET,
         "paired supervision changed")

    need(
        m["validation_labels_used"] is False
        and m["reference_test_labels_used"] is False,
        "forbidden reference supervision"
    )

    return min(h, key=rank)


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--preflight", action="store_true"
    )

    ap.add_argument(
        "--seed", type=int, choices=SEEDS
    )

    args = ap.parse_args()

    torch.set_num_threads(1)

    verify_freeze()

    C26, J, sources = validate_inputs()

    if args.preflight:

        need(not RUN.exists(),
             "campaign already exists")

        select_historical()

        # Validate all AST adaptations before
        # committing any GPU training.

        dummy = RUN / "seed12345"

        old = J.load_inputs()[-1]

        replay = {
            k: 0 for k in COUNT_KEYS
        }

        local = [
            {
                "train_joint_positive": 20,
                "train_modal": 21,
                "train_positive": 21,
            },
            {
                "train_joint_positive": 27,
                "train_modal": 27,
                "train_positive": 27,
            },
        ]

        local_parents = [
            {
                "checkpoint": f"checkpoint_outer{i:03d}.pt",
                "checkpoint_sha256": "0"*64,
            }
            for i in (14, 11)
        ]

        for stage in SOURCES:

            adapt(
                stage, dummy, 12345,
                old, OLD_B34_SHA,
                replay34=replay,
                parents_feas=historical_feas_parents(),
                geometry_sha="0"*64,
                global_parent_sha="0"*64,
                local_replay=local,
                local_parents=local_parents,
                physics_replay={
                    "routed_negative": 25,
                    "overlap_sign_disagreement": 387,
                },
                selected_block=17,
                dry=True
            )

            print("AST_PREFLIGHT_PASS", stage)

        RUN.mkdir(
            parents=True, exist_ok=False
        )

        write(
            RUN / "PROTOCOL_MANIFEST.json",
            {
                "status": "FULL_PIPELINE_PREPARED",
                "seeds": list(SEEDS),
                "historical_seed": 34567,
                "initialization": "FROM_SCRATCH",
                "budget": BUDGET,
                "n_experts": 2,
                "routing_cut": .1,
                "global_parent_variant": "FROM_THRESHOLD",
                "supervised_parent_variant": "SUP_STANDARD",
                "selection_uses_REF_labels": False,
                "strict_ref_success_count": 1981,
                "source_sha256": sources,
                "baseline_manifest_sha256": FREEZE_SHA,
            }
        )

        print("FULL_SEED_PIPELINE_PREFLIGHT_PASS")

        return

    need(args.seed is not None, "seed required")

    need(torch.cuda.is_available(),
         "CUDA unavailable")

    protocol = read(
        RUN / "PROTOCOL_MANIFEST.json"
    )

    need(
        protocol["source_sha256"] == sources,
        "protocol sources changed"
    )

    seed = args.seed

    work = RUN / f"seed{seed}"

    work.mkdir(exist_ok=False)

    (work / "scripts").mkdir()

    A, C, P, y, gids, X, _ = J.load_inputs()

    device = torch.device("cuda")

    # -------------------------------
    # STAGE 1: independent B34
    # -------------------------------

    print("STAGE_01_B34_START", seed, flush=True)

    parent34 = pretrain(C26, work, seed)

    parent34_sha = sha(parent34)

    print(
        "STAGE_01_B34_COMPLETE",
        seed, parent34_sha, flush=True
    )

    # Independent replay of the new parent.

    b34 = J.make_model(parent34, device)

    fixed_xy, fixed_y = J.sample_physics(
        X, np.random.default_rng(20261125)
    )

    audit34, _ = J.audit(
        b34, A, C, P, y, gids, X,
        fixed_xy, fixed_y, device
    )

    replay34 = {
        k: audit34[k]
        for k in COUNT_KEYS
    }

    del b34
    torch.cuda.empty_cache()

    kwargs = {
        "work": work,
        "seed": seed,
        "parent34": parent34,
        "parent34_sha": parent34_sha,
        "replay34": replay34,
    }

    # -------------------------------
    # STAGE 2: B42 joint diagnostics
    # -------------------------------

    joint = work / CAMPAIGNS["strict"]

    joint.mkdir()

    shutil.copytree(
        BASE / CAMPAIGNS["strict"] / "inputs",
        joint / "inputs"
    )

    strict = adapt("strict", **kwargs)

    for variant in ("W_B34", "W_A42"):

        execute(
            strict, "--variant", variant,
            "--steps", 2000
        )

        m, _ = history(
            joint / f"{variant}_steps2000",
            "TRAIN_COMPLETED_NOT_FROZEN"
        )

        need(m["parent_sha256"] == parent34_sha,
             "joint ancestry mismatch")

        need(m["supervision"] == BUDGET,
             "joint budget mismatch")

    print("STAGE_02_B42_JOINT_COMPLETE", flush=True)

    # -------------------------------
    # STAGE 3: B42 supervised
    # Same direct B34 parent.
    # -------------------------------

    sup = adapt("sup", **kwargs)

    for variant in (
        "SUP_STANDARD",
        "SUP_BALANCED_CI",
    ):

        execute(
            sup, "--variant", variant,
            "--steps", 4000
        )

    sup_root = work / CAMPAIGNS["sup"]

    sup_best = best(
        sup_root / "SUP_STANDARD_steps4000",
        "SUPERVISED_DIAGNOSTIC_COMPLETE",
        train_rank
    )

    print(
        "STAGE_03_SUP_BEST",
        sup_best["checkpoint"],
        sup_best["train_joint_positive"],
        flush=True
    )

    # -------------------------------
    # STAGE 4: both L-BFGS variants
    # -------------------------------

    lbfgs = adapt("lbfgs", **kwargs)

    lb_best = {}

    for variant in (
        "LBFGS_STANDARD",
        "LBFGS_THRESHOLD",
    ):

        execute(
            lbfgs, "--variant", variant
        )

        lb_best[variant] = best(
            work / CAMPAIGNS["lbfgs"] / variant,
            "LBFGS_DIAGNOSTIC_COMPLETE",
            train_rank
        )

    print("STAGE_04_LBFGS_COMPLETE", flush=True)

    # -------------------------------
    # STAGE 5: global feasibility
    # -------------------------------

    parents = historical_feas_parents()

    for variant, (name, _) in parents.items():

        need(
            name in lb_best,
            "unknown L-BFGS parent variant"
        )

        parents[variant] = (
            name,
            int(lb_best[name]["outer"])
        )

    feas = adapt(
        "feas",
        **kwargs,
        parents_feas=parents
    )

    for variant in (
        "FROM_STANDARD",
        "FROM_THRESHOLD",
    ):

        execute(
            feas, "--variant", variant
        )

    threshold_dir = (
        work / CAMPAIGNS["feas"]
        / "FROM_THRESHOLD"
    )

    winner = best(
        threshold_dir,
        "FEASIBILITY_COMPLETE",
        feasibility_rank
    )

    global_cp = (
        threshold_dir / winner["checkpoint"]
    )

    global_sha = sha(global_cp)

    print(
        "STAGE_05_FEASIBILITY_BEST",
        global_cp.name,
        winner["train_joint_positive"],
        global_sha,
        flush=True
    )

    # -------------------------------
    # Frozen C2 geometry
    # -------------------------------

    local_root = work / CAMPAIGNS["local"]

    local_root.mkdir()

    old_inputs = (
        BASE / CAMPAIGNS["local"] / "inputs"
    )

    new_inputs = local_root / "inputs"

    new_inputs.mkdir()

    gm = read(old_inputs / "ATLAS_MANIFEST.json")

    for name, digest in gm["artifacts"].items():

        need(
            sha(old_inputs / name) == digest,
            "frozen atlas artifact changed"
        )

        shutil.copy2(
            old_inputs / name,
            new_inputs / name
        )

        need(
            sha(new_inputs / name) == digest,
            "atlas copy mismatch"
        )

    gm["parent_checkpoint"] = rel(global_cp)

    gm["parent_checkpoint_sha256"] = global_sha

    gm["parent_manifest_sha256"] = sha(
        threshold_dir / "RUN_MANIFEST.json"
    )

    gm["original_B34_sha256"] = parent34_sha

    gm["strict_loader_sha256"] = sha(strict)

    geometry_manifest = (
        new_inputs / "ATLAS_MANIFEST.json"
    )

    write(geometry_manifest, gm)

    geometry_sha = sha(geometry_manifest)

    with np.load(
        new_inputs / "ATLAS_PARTITION.npz",
        allow_pickle=False
    ) as z:

        part = {
            k: z[k].copy()
            for k in z.files
        }

    need(
        np.array_equal(part["anchor_xy"], A),
        "atlas TRAIN coordinates changed"
    )

    need(
        np.array_equal(part["global_index"], gids),
        "atlas TRAIN identities changed"
    )

    need(
        np.array_equal(part["physics_xy"], X),
        "atlas physics coordinates changed"
    )

    # -------------------------------
    # STAGE 6: local specialization
    # -------------------------------

    model = J.make_model(parent34, device)

    ck = torch.load(
        global_cp,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        ck["model"], strict=True
    )

    del ck

    local_replay = []

    for e in (0, 1):

        mask = part[f"anchor_mask_{e}"]
        xm = part[f"physics_mask_{e}"]

        q, yy = J.sample_physics(
            X[xm],
            np.random.default_rng(20261125 + e)
        )

        r, _ = J.audit(
            model,
            A[mask], C[mask], P[mask],
            y, gids[mask], X[xm],
            q, yy, device
        )

        local_replay.append({
            k: r[k]
            for k in COUNT_KEYS
        })

    del model
    torch.cuda.empty_cache()

    local_script = adapt(
        "local",
        **kwargs,
        geometry_sha=geometry_sha,
        global_parent_sha=global_sha,
        local_replay=local_replay
    )

    local_parents = []

    for e, n in ((0, 21), (1, 27)):

        execute(
            local_script, "--expert", e
        )

        directory = local_root / f"EXPERT_{e}"

        m, h = history(
            directory,
            "LOCAL_SPECIALIZATION_COMPLETE"
        )

        need(
            m["original_B34_sha256"] == parent34_sha,
            "expert ancestry mismatch"
        )

        need(
            m["local_spectral_anchors"]
            == m["local_modal_anchors"] == n,
            "expert paired budget mismatch"
        )

        need(
            m["spectral_only_anchors"] == 0,
            "expert spectral-only labels"
        )

        r = m["best"]

        if not r["margin_pass"]:

            write(
                work / "PIPELINE_MANIFEST.json",
                {
                    "status": "LOCAL_MARGIN_GATE_FAILED",
                    "seed": seed,
                    "expert": e,
                    "best": r,
                    "ref2000_evaluated": False,
                }
            )

            raise RuntimeError(
                f"Seed {seed}: expert {e} "
                "failed local margin gate"
            )

        local_parents.append(r)

    print("STAGE_06_LOCAL_COMPLETE", flush=True)

    # Independent parent replay on full physics pool.

    c = []

    for e in (0, 1):

        cp = (
            local_root / f"EXPERT_{e}"
            / local_parents[e]["checkpoint"]
        )

        model = J.make_model(parent34, device)

        ck = torch.load(
            cp,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(
            ck["model"], strict=True
        )

        with torch.no_grad():

            _, ci = model.eigenvalue(
                J.T(X[:, 0:1], device),
                J.T(X[:, 1:2], device)
            )

            c.append(
                ci.cpu().numpy().reshape(-1)
            )

        del model, ck

    overlap = (
        part["physics_mask_0"]
        & part["physics_mask_1"]
    )

    routed = np.where(
        part["physics_owner"] == 0,
        c[0], c[1]
    )

    physics_replay = {
        "routed_negative": int(
            (routed < 0).sum()
        ),
        "overlap_sign_disagreement": int(
            (
                (c[0][overlap] > 0)
                != (c[1][overlap] > 0)
            ).sum()
        ),
    }

    torch.cuda.empty_cache()

    # -------------------------------
    # STAGE 7: joint physics
    # -------------------------------

    physics_script = adapt(
        "physics",
        **kwargs,
        local_parents=local_parents,
        physics_replay=physics_replay
    )

    execute(physics_script)

    phys_root = (
        work / CAMPAIGNS["physics"] / "joint"
    )

    pm, h = history(
        phys_root, "PHYSICS_PILOT_COMPLETE"
    )

    need(pm["supervision"] == BUDGET,
         "physics supervision changed")

    need(
        pm["original_B34_sha256"] == parent34_sha,
        "physics ancestry mismatch"
    )

    eligible = [
        r for r in h if physics_eligible(r)
    ]

    # In case the physics targets are not met,
    # still measure REF2000 generalization using
    # an explicitly marked TRAIN-only fallback.
    # Such a run cannot count as a physics-gate pass.

    physics_gate_pass = bool(eligible)

    if eligible:

        candidates = eligible

    else:

        candidates = [
            r for r in h
            if r["accepted"]
            and r["all_local_pass"]
        ]

    need(bool(candidates),
         "no TRAIN-valid atlas candidate")

    selected = min(
        candidates, key=physics_rank
    )

    cp = phys_root / selected["checkpoint"]

    need(
        sha(cp) == selected["checkpoint_sha256"],
        "selected checkpoint digest mismatch"
    )

    # -------------------------------
    # STAGE 8: pre-REF candidate lock
    # -------------------------------

    output = work / "09_REF2000"

    output.mkdir()

    selection = {
        "status": "CANDIDATE_LOCKED_BEFORE_REF2000",
        "branch": "B",
        "seed": seed,
        "budget": 42,
        "n_experts": 2,
        "spectral_only_anchors": 0,
        "selected_block": selected["block"],
        "routing_cut": .1,
        "checkpoint": rel(cp),
        "checkpoint_sha256": sha(cp),
        "physics_manifest": rel(
            phys_root / "RUN_MANIFEST.json"
        ),
        "physics_manifest_sha256": sha(
            phys_root / "RUN_MANIFEST.json"
        ),
        "geometry_sha256": geometry_sha,
        "paired_release_sha256": J.DATA_SHA,
        "selection_audit": selected,
        "selection_uses_reference_test_labels": False,
        "physics_gate_pass": physics_gate_pass,
        "fallback_used": not physics_gate_pass,
        "final_model_certified": False,
    }

    write(
        output / "CANDIDATE_SELECTION.json",
        selection
    )

    print(
        "STAGE_08_CANDIDATE_LOCKED",
        seed,
        selected["block"],
        "PHYSICS_GATE", physics_gate_pass,
        flush=True
    )

    # -------------------------------
    # STAGE 9: REF2000 inference
    # -------------------------------

    evaluator = adapt(
        "ref",
        **kwargs,
        selected_block=selected["block"]
    )

    execute(evaluator)

    res = output / "RESULTS"

    summary = read(res / "RUN_SUMMARY.json")

    need(
        summary["status"] == "DIRECT_EVALUATION_COMPLETE",
        "reference evaluation incomplete"
    )

    need(
        summary["checkpoint_sha256"] == sha(cp),
        "wrong evaluated atlas"
    )

    need(
        summary["supervision"] == BUDGET,
        "REF supervision mismatch"
    )

    need(
        summary["historical_B34_replay_pass"] is True,
        "historical metric comparison failed"
    )

    for name, digest in summary["artifacts_sha256"].items():

        need(
            sha(res / name) == digest,
            "evaluation artifact changed"
        )

    count = summary["overall"]["joint_positive_pass"]

    record = {
        "status": "FULL_PIPELINE_COMPLETE",
        "seed": seed,
        "initialization": "FROM_SCRATCH",
        "pretrain_checkpoint": rel(parent34),
        "pretrain_sha256": parent34_sha,
        "selected_checkpoint": rel(cp),
        "selected_checkpoint_sha256": sha(cp),
        "selected_block": selected["block"],
        "budget": BUDGET,
        "physics_gate_pass": physics_gate_pass,
        "joint_positive_count": count,
        "joint_positive_rate": count / 2000,
        "strict_ref_target_pass": count >= 1981,
        "full_gate_pass": (
            physics_gate_pass and count >= 1981
        ),
        "reference_summary": rel(
            res / "RUN_SUMMARY.json"
        ),
        "reference_summary_sha256": sha(
            res / "RUN_SUMMARY.json"
        ),
        "adapted_sources_sha256": {
            rel(p): sha(p)
            for p in sorted(
                (work / "scripts").glob("*.py")
            )
        },
        "original_sources_sha256": sources,
        "historical_weights_used_for_training": False,
        "reference_labels_used_for_training": False,
    }

    write(
        work / "PIPELINE_MANIFEST.json",
        record
    )

    print(
        "FULL_SEED_PIPELINE_COMPLETE",
        seed,
        "JOINT_POSITIVE", count, "/2000",
        "STRICT_TARGET", count >= 1981,
        "PHYSICS_GATE", physics_gate_pass,
        flush=True
    )


if __name__ == "__main__":
    main()

