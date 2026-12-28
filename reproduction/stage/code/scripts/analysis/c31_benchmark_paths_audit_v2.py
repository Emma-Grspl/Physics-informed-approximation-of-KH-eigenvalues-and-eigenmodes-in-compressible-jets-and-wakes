#!/usr/bin/env python3
"""C31: read-only source-path audit for four KH inference/solver methods.

No model loading, no numerical solve, no training, no mutation of historical files.
Produces a NEW report directory only; all links are source-relative line numbers.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

VERSION = "C31_BENCHMARK_PATHS_AUDIT_V1_20261016"
A42_SHA = "d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa"
EXPECTED = {
    "solver": "code/src/classical_solver/riccati_shooting.py",
    "reconstruction": "code/src/classical_solver/modal_reconstruction.py",
    "parity": "code/src/classical_solver/mode_symmetry.py",
    "c11_modes": "code/scripts/classical/c11a_produce_pressure_modes.py",
    "c30_seeded_reference": "code/scripts/classical/c30j42_solve_and_reconstruct_v1.py",
    "a42_classical_reference": "code/scripts/classical/a42test_solve_v1.py",
    "a42_continuation": "code/scripts/classical/a42test_rescue_solve_v2.py",
    "a42_inference": "code/scripts/learning/a42test_evaluate_v1.py",
    "a42_joint_model": "code/models/global_kh_pinn_A_corefactor_spectral_v1.py",
    "a42_model_loader": "code/scripts/analysis/c30j42_common_v1.py",
    "a42_offgrid_manifest": "assets/tests/A42_offgrid_v1/A42_OFFGRID_80_PRECOMMITTED.csv",
    "a42_final_freeze": "results/learning/global_pinn/C15_B08_15_campaign/C30J42_FINAL_A_ANCHOR_BUDGET.json",
    "b_final_freeze": "results/learning/global_pinn/C15_B08_15_campaign/C15_FINAL_B_ANCHOR_BUDGET.json",
    "a42_checkpoint": "results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt",
}
TRACED_CALLS = {
    "solve_with_fallbacks": "root_solve",
    "solve_once": "root_solve",
    "least_squares": "optimizer",
    "matching_residual": "root_verify",
    "reconstruct": "mode_reconstruct",
    "integrate_branch": "mode_reconstruct",
    "reconstruct_mode": "mode_reconstruct",
    "canonicalize": "mode_canonicalize",
    "symmetrize_mode_from_positive_half": "mode_canonicalize",
    "eigenvalue": "pinn_spectrum",
    "model": "pinn_forward",
    "prediction": "pinn_inference",
    "get_model": "pinn_load",
    "load_state_dict": "pinn_load",
    "torch.load": "pinn_load",
    "np.random.default_rng": "randomness",
    "numpy.random.default_rng": "randomness",
    "random.Random": "randomness",
    "random.uniform": "randomness",
    "random.random": "randomness",
    "np.random.uniform": "randomness",
    "np.random.rand": "randomness",
    "np.random.normal": "randomness",
    "torch.randn": "randomness",
    "torch.rand": "randomness",
}
SCAN_DIRS = ("code/scripts", "code/src", "code/models")
SKIP_PARTS = {".git", ".venv", "__pycache__", "node_modules", "results", "checkpoints", ".cache"}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def short(obj, limit=300):
    s = str(obj).replace("\r", " ").replace("\n", " ").strip()
    return s if len(s) <= limit else s[:limit - 3] + "..."


def rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def qualified_call(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        p = qualified_call(node.value)
        return (p + "." if p else "") + node.attr
    if isinstance(node, ast.Call):
        return qualified_call(node.func) + "(...)"
    return ""


def signature(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    p = fn.args
    result = []
    num_without_defaults = len(p.posonlyargs) + len(p.args) - len(p.defaults)
    full = list(p.posonlyargs) + list(p.args)
    for i, a in enumerate(full):
        t = a.arg + (": " + ast.unparse(a.annotation) if a.annotation else "")
        if i >= num_without_defaults:
            t += "=" + ast.unparse(p.defaults[i - num_without_defaults])
        result.append(t)
        if p.posonlyargs and i == len(p.posonlyargs) - 1:
            result.append("/")
    if p.vararg:
        result.append("*" + p.vararg.arg)
    elif p.kwonlyargs:
        result.append("*")
    for a, default in zip(p.kwonlyargs, p.kw_defaults):
        t = a.arg + (": " + ast.unparse(a.annotation) if a.annotation else "")
        if default is not None:
            t += "=" + ast.unparse(default)
        result.append(t)
    if p.kwarg:
        result.append("**" + p.kwarg.arg)
    return "(" + ", ".join(result) + ")"


class Scanner(ast.NodeVisitor):
    """Extract functions, imports, calls, and their containing lexical scope."""
    def __init__(self, path, source):
        self.path = path
        self.source = source
        self.scopes = []
        self.functions = []
        self.calls = []
        self.imports = []
        self.assignments = []

    def visit_FunctionDef(self, node):
        self.functions.append({"file": self.path, "line": node.lineno,
                               "name": ".".join(self.scopes + [node.name]),
                               "signature": signature(node)})
        self.scopes.append(node.name)
        self.generic_visit(node)
        self.scopes.pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.scopes.append(node.name)
        self.generic_visit(node)
        self.scopes.pop()

    def visit_ImportFrom(self, node):
        self.imports.append({"file": self.path, "line": node.lineno,
                             "module": node.module or "", "names": [a.name for a in node.names]})

    def visit_Import(self, node):
        self.imports.append({"file": self.path, "line": node.lineno,
                             "module": "", "names": [a.name for a in node.names]})

    def visit_Assign(self, node):
        if not self.scopes:
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {"NUM_CONFIG", "DEFAULT_FALLBACKS", "SETTINGS", "VERIFY_SETTINGS", "EXPECTED_Y", "OUTPUT_DY", "METHOD"}:
                    self.assignments.append({"file": self.path, "line": node.lineno,
                                             "name": target.id, "source": short(ast.unparse(node.value), 1400)})
        self.generic_visit(node)

    def visit_Call(self, node):
        name = qualified_call(node.func)
        atom = name.rsplit(".", 1)[-1]
        category = TRACED_CALLS.get(name, TRACED_CALLS.get(atom))
        if not category and (name.startswith(("np.random.", "numpy.random.", "random.", "rng.")) or name in {"default_rng", "Random", "randint", "rand", "uniform", "normal"}):
            category = "randomness_possible"
        if category:
            self.calls.append({"file": self.path, "line": node.lineno,
                               "scope": ".".join(self.scopes) or "<module>",
                               "category": category, "callee": name,
                               "keywords": sorted(k.arg for k in node.keywords if k.arg),
                               "expression": short(ast.get_source_segment(self.source, node) or ast.unparse(node), 400)})
        self.generic_visit(node)


def scanned_files(root: Path, limit: int):
    files = set()
    for directory in SCAN_DIRS:
        d = root / directory
        if d.is_dir():
            for p in d.rglob("*.py"):
                if any(x in SKIP_PARTS for x in p.relative_to(root).parts):
                    continue
                files.add(p)
    out = sorted(files)
    if len(out) > limit:
        raise RuntimeError(f"Found {len(out)} Python files; limit {limit} exceeded; nothing written")
    return out


def gather(root: Path, max_files: int):
    files = scanned_files(root, max_files)
    functions, calls, imports, configs, errors = [], [], [], [], []
    for file in files:
        path = rel(root, file)
        if file.stat().st_size > 3_000_000:
            errors.append({"file": path, "reason": "file too large (>3MB)"})
            continue
        try:
            source = file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=path)
        except (OSError, SyntaxError, UnicodeError) as exc:
            errors.append({"file": path, "reason": short(repr(exc))})
            continue
        x = Scanner(path, source)
        x.visit(tree)
        functions += x.functions
        calls += x.calls
        imports += x.imports
        configs += x.assignments
    return files, functions, calls, imports, configs, errors


def indexed_functions(functions):
    return defaultdict(list, {name: [x for x in functions if x["name"].split(".")[-1] == name]
                              for name in ("solve_once", "solve_with_fallbacks", "matching_residual",
                                           "fallback_settings", "reconstruct_mode", "integrate_branch",
                                           "canonicalize", "candidate_seeds", "get_model", "prediction",
                                           "eigenvalue", "forward", "walk", "solve", "main")})


def manifest_status(root: Path, path: Path):
    if not path.is_file():
        return {"status": "MISSING", "path": rel(root, path)}
    result = {"status": "FOUND", "path": rel(root, path), "sha256": sha(path)}
    try:
        data = json.loads(path.read_text())
        result["top_level_keys"] = list(data.keys())[:60]
        for key in ("configuration", "name", "branch", "status", "n_anchors", "checkpoint", "checkpoint_sha256", "model", "model_checkpoint"):
            if key in data and isinstance(data[key], (str, int, float, bool, type(None))):
                result["declared_status" if key == "status" else key] = data[key]
        # Capture relative paths referenced in the B freeze without assuming its schema.
        def findpaths(obj, at="", depth=0):
            if depth > 4:
                return []
            acc = []
            if isinstance(obj, dict):
                for k, v in obj.items():
                    acc += findpaths(v, (at + "." + str(k)).strip("."), depth + 1)
            elif isinstance(obj, list):
                for j, v in enumerate(obj[:10]):
                    acc += findpaths(v, at + f"[{j}]", depth + 1)
            elif isinstance(obj, str) and (obj.endswith((".pt", ".pth", ".py", ".json")) or "checkpoint" in at.lower()):
                if len(obj) < 500:
                    acc.append({"field": at, "value": obj})
            return acc
        result["referenced_paths"] = findpaths(data)[:60]
    except (json.JSONDecodeError, OSError) as exc:
        result["status"] = "INVALID_JSON"
        result["error"] = str(exc)
    return result


def label_checkpoints(root: Path):
    a42 = root / EXPECTED["a42_checkpoint"]
    d = {"A42": {"path": EXPECTED["a42_checkpoint"], "expected_sha256": A42_SHA}}
    d["A42"]["status"] = "FOUND" if a42.is_file() else "MISSING"
    if a42.is_file():
        value = sha(a42)
        d["A42"]["actual_sha256"] = value
        d["A42"]["status"] = "MATCH" if value == A42_SHA else "CHECKSUM_MISMATCH"
    return d


def related(calls, path):
    return [c for c in calls if c["file"] == path]


def classify_paths(root: Path, calls):
    paths = {}
    template = {
        "reference_classical": (EXPECTED["a42_classical_reference"], ["root_solve", "root_verify", "mode_reconstruct"]),
        "continuation_classical": (EXPECTED["a42_continuation"], ["root_solve", "root_verify", "mode_reconstruct"]),
        "inference_A42": (EXPECTED["a42_inference"], ["pinn_spectrum", "pinn_load"]),
        "historic_C11_modal": (EXPECTED["c11_modes"], ["mode_reconstruct"]),
        "historic_C30_seeded_from_reference": (EXPECTED["c30_seeded_reference"], ["root_solve", "mode_reconstruct"]),
    }
    for label, (path, expected) in template.items():
        existing = (root / path).is_file()
        seen = sorted({c["category"] for c in related(calls, path)})
        paths[label] = {"path": path, "exists": existing, "categories_seen": seen,
                        "unseen_expected_categories": sorted(set(expected) - set(seen)),
                        "classification": "STATIC_EVIDENCE_ONLY" if existing else "SOURCE_MISSING"}
    paths["random_seeded_shooting"] = {"classification": "REQUIRES_EXPLICIT_PRODUCTION_IMPLEMENTATION_AUDIT",
                                       "note": "The solve_with_fallbacks API accepts seeds, but does not draw random seeds itself."}
    paths["PINN_seeded_shooting"] = {"classification": "REQUIRES_EXPLICIT_PRODUCTION_IMPLEMENTATION_AUDIT",
                                    "note": "PINN prediction must feed seed_cr/seed_ci on the same run, with no reference labels."}
    return paths


def script_profiles(calls):
    """Static entrypoint candidates, never claim a runtime execution proof."""
    groups = defaultdict(list)
    for c in calls:
        groups[c["file"]].append(c)
    result = []
    for path, xs in sorted(groups.items()):
        categories = {x["category"] for x in xs}
        if not (categories & {"root_solve", "pinn_spectrum", "pinn_forward", "randomness", "randomness_possible", "mode_reconstruct"}):
            continue
        has_root = "root_solve" in categories
        has_pinn = bool(categories & {"pinn_spectrum", "pinn_forward", "pinn_inference"})
        has_rng = bool(categories & {"randomness", "randomness_possible"})
        kind = (
            "POTENTIAL_PINN_SEEDED_ROOT_REVIEW" if has_root and has_pinn else
            "POTENTIAL_RANDOM_ROOT_REVIEW" if has_root and has_rng else
            "ROOT_SOLVER_CALLER" if has_root else
            "PINN_CALLER" if has_pinn else
            "OTHER_RELEVANT")
        result.append({"file": path, "kind": kind, "categories": sorted(categories),
                       "root_calls": sum(x["category"] == "root_solve" for x in xs),
                       "pinn_calls": sum(x["category"] in {"pinn_spectrum", "pinn_forward", "pinn_inference"} for x in xs),
                       "rng_calls": sum(x["category"].startswith("randomness") for x in xs),
                       "mode_calls": sum(x["category"] == "mode_reconstruct" for x in xs)})
    return result


def seed_flow_candidates(calls):
    """A root's explicit keyword seeds and nearby PINN/RNG calls in its Python scope."""
    by_scope = defaultdict(list)
    for call in calls:
        by_scope[(call["file"], call["scope"])].append(call)
    result = []
    for (path, scope), group in sorted(by_scope.items()):
        roots = [x for x in group if x["category"] == "root_solve" and
                 x["callee"].split(".")[-1] in {"solve_with_fallbacks", "solve_once"}]
        if not roots:
            continue
        other = [x for x in group if x["category"] in
                 {"randomness", "randomness_possible", "pinn_spectrum", "pinn_forward", "pinn_inference"}]
        for call in roots:
            result.append({"file": path, "scope": scope, "line": call["line"],
                           "root_api": call["callee"], "seed_keywords_present": all(
                               k in call["keywords"] for k in ("seed_cr", "seed_ci")),
                           "same_scope_seed_generators": [f"{x['callee']}:{x['line']}" for x in other],
                           "confidence": "STATIC_ONLY_NO_DATAFLOW_PROOF"})
    return result


def build_findings(root, files, functions, calls, imports, configs, errors, checks, manifest_a, manifest_b, checkpoints):
    fn = indexed_functions(functions)
    findings = []
    def add(level, key, detail, evidence=None):
        findings.append({"level": level, "id": key, "detail": detail, "evidence": evidence or []})
    solver = EXPECTED["solver"]
    sf = {x["name"]: x for x in functions if x["file"] == solver}
    necessary = ("solve_once", "solve_with_fallbacks", "matching_residual", "fallback_settings")
    missing = [x for x in necessary if x not in sf]
    if missing:
        add("BLOCKER", "solver_interface", "Solver AST missing required callables: " + repr(missing), [solver])
    else:
        add("CONFIRMED", "solver_interface", "Solver source declares solve_once, solve_with_fallbacks, matching_residual, fallback_settings.",
            [f"{solver}:{sf[x]['line']} {sf[x]['signature']}" for x in necessary])
    optimizer_calls = [c for c in calls if c["file"] == solver and c["callee"] == "least_squares"]
    add("CONFIRMED" if optimizer_calls else "REVIEW", "root_optimizer",
        "Classical root solver uses SciPy least_squares with explicit seeds; no RNG in this solver file." if optimizer_calls else "Optimizer not established.",
        [f"{x['file']}:{x['line']} {x['expression']}" for x in optimizer_calls[:2]])
    rng_solver = [c for c in calls if c["file"] == solver and c["category"].startswith("randomness")]
    if rng_solver:
        add("REVIEW", "randomness_in_solver", "Possible RNG calls in core solver: review whether they affect seed generation.",
            [f"{x['file']}:{x['line']}" for x in rng_solver])
    else:
        add("CONFIRMED", "randomness_in_solver", "No direct RNG calls detected in riccati_shooting.py; random shooting must be implemented in a caller.", [solver])
    a42 = EXPECTED["a42_classical_reference"]
    a42_calls = related(calls, a42)
    if any(c["callee"].endswith("candidate_seeds") for c in a42_calls):
        add("RISK", "reference_seeding", "A42 reference generator initializes from C11 neighboring spectral solutions; cannot be benchmark baseline without an explicit label-independent seed policy.",
            [f"{c['file']}:{c['line']}" for c in a42_calls if c['callee'].endswith('candidate_seeds')])
    if not (root / EXPECTED["b_final_freeze"]).is_file():
        add("BLOCKER", "b_manifest", "B9 frozen configuration manifest unavailable at expected path; do not guess B9 model/checkpoint interface.", [EXPECTED["b_final_freeze"]])
    elif manifest_b["status"] != "FOUND":
        add("BLOCKER", "b_manifest", "B9 manifest unreadable; inspect manually.", [EXPECTED["b_final_freeze"]])
    else:
        add("CONFIRMED", "b_manifest", "B9 manifest located; fields and paths captured for manual mapping. Model API must be separately verified.", [EXPECTED["b_final_freeze"]])
    if checkpoints["A42"]["status"] == "CHECKSUM_MISMATCH":
        add("BLOCKER", "a42_integrity", "Frozen A42 SHA256 mismatch; prohibit benchmark.", [EXPECTED["a42_checkpoint"]])
    elif checkpoints["A42"]["status"] == "MATCH":
        add("CONFIRMED", "a42_integrity", "A42 checkpoint has expected SHA256.", [EXPECTED["a42_checkpoint"]])
    else:
        add("BLOCKER", "a42_integrity", "A42 checkpoint not found.", [EXPECTED["a42_checkpoint"]])
    if manifest_a["status"] != "FOUND":
        add("REVIEW", "a42_central_manifest", "Central A42 freeze manifest missing or unreadable. Earlier A42 freeze may exist elsewhere; inspect before final benchmark.", [EXPECTED["a42_final_freeze"]])
    add("REVIEW", "pinn_seeded_pipeline", "Current sources do not establish a measured PINN->seed_cr/seed_ci->shooting pipeline for both A and B. Require explicit call-chain verification before timing.")
    add("REVIEW", "benchmark_scope", "Do not use C11 or same-map true eigenvalues to select seeds during timed methods. Include unsuccessful attempts, preprocessing, inference, correction and mode reconstruction as appropriate.")
    add("REVIEW", "cold_warm", "Separate checkpoint load/cold-start from steady-state latency. Report CPU vs GPU hardware, CUDA synchronization and batch size; reference generation is offline.")
    return findings


def summary_markdown(report):
    lines = ["# C31 — Audit statique des chemins de benchmark", "",
             "Cet audit est en **lecture seule des sources** : aucun shooting, aucune inférence et aucune modification des checkpoints n'ont été effectués.", "",
             f"- Génération UTC : `{report['generated_utc']}`",
             f"- Sources Python analysées : **{report['counts']['python_files']}**",
             f"- Appels pertinents identifiés : **{report['counts']['traced_calls']}**",
             f"- Définitions relevées : **{report['counts']['function_definitions']}**", "",
             "## Interfaces et alertes", ""]
    for f in report["findings"]:
        lines += [f"### {f['level']} — {f['id']}", "", f["detail"], ""]
        if f["evidence"]:
            lines += ["Sources : " + "; ".join("`" + e + "`" for e in f["evidence"][:8]), ""]
    lines += ["## Chemins recherchés", ""]
    for name, d in report["method_paths"].items():
        lines += [f"- **{name}** : `{d.get('path','non identifié')}` — {d['classification'] if 'classification' in d else 'n/a'}"]
    lines += ["", "## Scripts de calcul détectés", ""]
    for x in report["script_profiles"]:
        if x["root_calls"] or x["pinn_calls"]:
            lines += [f"- `{x['file']}` : {x['kind']} — appels root={x['root_calls']}, PINN={x['pinn_calls']}, RNG={x['rng_calls']}"]
    lines += ["", "## Conventions obligatoires pour le benchmark", "",
              "1. Références indépendantes calculées et validées en amont ; aucune lecture des valeurs propres de test dans les initialisations chronométrées.",
              "2. Quatre stratégies distinctes et documentées : shooting standard déterministe, PINN direct, PINN-seeded shooting, random-seeded shooting. Si le standard utilise déjà des graines aléatoires, renommer les méthodes ou fusionner les catégories.",
              "3. Un résultat spectral seul et un eigenpair complet (mode sur les mêmes 751 ordonnées) ; comparer à tâche égale.",
              "4. Même solveur, tolérances, critère d'acceptation, règles de relance, budget et parité pour toutes les variantes de shooting ; seule l'initialisation diffère.",
              "5. Mesurer les tentatives ratées, les convergences vers la mauvaise branche, le coût des seeds/continuations et, pour PINN-seeded, inférence + correction + reconstruction.",
              "6. CPU/GPU distincts, synchronisation CUDA, GPU warm-up, checkpoint cold-start séparé, mémoire et latences p50/p95, temps total et throughput pour 2000 points.",
              "7. Scripts A et B explicitement vérifiés ; ni le nom 'B9' ni son API ne sont inférés d'un modèle A.",
              "8. Identifier les chemins de référence C10/C11 (qui peuvent lire les réponses pré-calculées) et les chemins opérationnels à chronométrer.",
              "", "## Limites", "",
              "L'analyse AST repère les appels directs et leurs signatures **dans les sources disponibles** ; elle ne prouve ni le trajet de données complet, ni la correction numérique, ni l'absence d'un mécanisme dynamique d'initialisation. Confirmer les branches B et les chemins invoqués au runtime avant de lancer 2000 points.", ""]
    return "\n".join(lines)


def write_tsv(path, rows, cols):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for x in rows:
            d = dict(x)
            for k, v in d.items():
                if isinstance(v, (list, dict)):
                    d[k] = json.dumps(v, ensure_ascii=False)
            w.writerow(d)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    p.add_argument("--out", type=Path, default=None,
                   help="new directory only, default results/analysis/C31_benchmark_paths_audit_v1")
    p.add_argument("--max-files", type=int, default=5000)
    p.add_argument("--json-stdout", action="store_true", help="print key finding counts after writing")
    args = p.parse_args(argv)
    root = args.root.resolve()
    if not (root / EXPECTED["solver"]).is_file():
        p.error("Not a compatible Part_III root: " + EXPECTED["solver"] + " absent")
    out = (args.out if args.out is not None else root / "results/analysis/C31_benchmark_paths_audit_v1").resolve()
    if not out.is_relative_to(root):
        p.error("Refusing output outside project root")
    if out.exists():
        p.error("Refusing to overwrite existing output: " + str(out))
    if args.max_files < 1:
        p.error("--max-files must be positive")
    files, functions, calls, imports, configs, errors = gather(root, args.max_files)
    inventory = []
    for label, name in EXPECTED.items():
        file = root / name
        inventory.append({"key": label, "path": name, "exists": file.exists(),
                          "size_bytes": file.stat().st_size if file.is_file() else None})
    manifest_a = manifest_status(root, root / EXPECTED["a42_final_freeze"])
    manifest_b = manifest_status(root, root / EXPECTED["b_final_freeze"])
    checkpoints = label_checkpoints(root)
    paths = classify_paths(root, calls)
    profiles = script_profiles(calls)
    seed_candidates = seed_flow_candidates(calls)
    findings = build_findings(root, files, functions, calls, imports, configs, errors,
                              inventory, manifest_a, manifest_b, checkpoints)
    report = {"schema_version": VERSION, "generated_utc": datetime.now(timezone.utc).isoformat(),
              "root": str(root), "counts": {"python_files": len(files),
                  "function_definitions": len(functions), "traced_calls": len(calls),
                  "parse_warnings": len(errors)},
              "source_inventory": inventory,
              "source_hashes": {name: sha(root / name) for key, name in EXPECTED.items()
                                 if name.endswith(".py") and (root / name).is_file()},
              "checkpoints": checkpoints, "freeze_A": manifest_a, "freeze_B": manifest_b,
              "method_paths": paths, "script_profiles": profiles,
              "seed_flow_candidates": seed_candidates, "solver_assignments": configs,
              "functions_of_interest": [x for x in functions if x["name"].split(".")[-1] in {
                  "solve_once", "solve_with_fallbacks", "matching_residual", "fallback_settings",
                  "reconstruct_mode", "integrate_branch", "canonicalize", "candidate_seeds", "get_model", "prediction", "eigenvalue", "walk"}],
              "call_category_counts": dict(Counter(c["category"] for c in calls)),
              "parse_warnings": errors, "findings": findings}
    # Only write to a newly-created analysis directory. No existing file is changed.
    out.mkdir(parents=True, exist_ok=False)
    (out / "C31_PATH_AUDIT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    (out / "C31_PATH_AUDIT.md").write_text(summary_markdown(report), encoding="utf-8")
    write_tsv(out / "C31_CALLS.tsv", calls, ["file", "line", "scope", "category", "callee", "keywords", "expression"])
    write_tsv(out / "C31_FUNCTIONS.tsv", report["functions_of_interest"], ["file", "line", "name", "signature"])
    write_tsv(out / "C31_INVENTORY.tsv", inventory, ["key", "path", "exists", "size_bytes"])
    write_tsv(out / "C31_SCRIPT_PROFILES.tsv", profiles,
              ["file", "kind", "categories", "root_calls", "pinn_calls", "rng_calls", "mode_calls"])
    write_tsv(out / "C31_SEED_CALLS.tsv", seed_candidates,
              ["file", "scope", "line", "root_api", "seed_keywords_present", "same_scope_seed_generators", "confidence"])
    print("C31_PATH_AUDIT_CREATED", out)
    print("SOURCE_COUNT", len(files), "TRACED_CALLS", len(calls))
    print("A42_CHECKPOINT", checkpoints["A42"]["status"])
    print("B9_MANIFEST", manifest_b["status"])
    print("FINDINGS", dict(Counter(f["level"] for f in findings)))
    if args.json_stdout:
        print(json.dumps({"directory": str(out), "findings": findings}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
