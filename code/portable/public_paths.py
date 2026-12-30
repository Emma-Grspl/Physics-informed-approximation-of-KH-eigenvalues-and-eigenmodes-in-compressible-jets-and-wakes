#!/usr/bin/env python3
"""Resolve preserved historical absolute paths to retained public paths.

This module is deliberately standard-library only.  It is used by publication
verification, never by a scientific solver, and does not rewrite PLAN.json.
Unknown historical ``/lustre`` roots are errors in strict mode so a missing
artifact cannot be hidden by a broad or substring replacement.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

REGISTRY = Path("configs/public_path_registry.json")


def load_registry(root: Path | None = None) -> list[dict[str, Any]]:
    repo = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    data = json.loads((repo / REGISTRY).read_text(encoding="utf-8"))
    rules = data.get("rules")
    if not isinstance(rules, list) or not rules:
        raise ValueError("public path registry has no rules")
    checked: list[dict[str, Any]] = []
    for rule in rules:
        old = rule.get("historical_prefix")
        public = rule.get("public_prefix")
        if not isinstance(old, str) or not old.startswith("/"):
            raise ValueError("historical prefixes must be absolute")
        if not isinstance(public, str) or Path(public).is_absolute() or ".." in Path(public).parts:
            raise ValueError("public prefixes must be repository-relative and safe")
        checked.append(rule)
    return sorted(checked, key=lambda rule: len(rule["historical_prefix"]), reverse=True)


def _match(value: str, rules: Iterable[dict[str, Any]]) -> dict[str, Any] | None:
    for rule in rules:
        old = rule["historical_prefix"]
        if value == old or value.startswith(old + "/"):
            return rule
    return None


def relocate_string(value: str, root: Path | None = None, *, strict: bool = False) -> str:
    """Map one historical string to an absolute public path.

    Already-public relative and absolute strings are left unchanged.  Matching
    is boundary-aware and longest-prefix-first.  In strict mode an unknown
    absolute ``/lustre`` path raises instead of silently surviving.
    """
    if not isinstance(value, str):
        return value
    repo = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    rule = _match(value, load_registry(repo))
    if rule is not None:
        suffix = value[len(rule["historical_prefix"]):]
        return str((repo / rule["public_prefix"]).resolve()) + suffix
    if strict and value.startswith("/lustre/"):
        raise ValueError(f"unregistered historical path: {value}")
    return value


def relocate_json(value: Any, root: Path | None = None, *, strict: bool = False) -> Any:
    if isinstance(value, str):
        return relocate_string(value, root, strict=strict)
    if isinstance(value, list):
        return [relocate_json(v, root, strict=strict) for v in value]
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, val in value.items():
            mapped_key = relocate_string(key, root, strict=strict) if isinstance(key, str) else key
            if mapped_key in out:
                raise ValueError(f"relocation creates duplicate JSON key: {mapped_key}")
            out[mapped_key] = relocate_json(val, root, strict=strict)
        return out
    return value


def resolve_public_path(value: str, root: Path | None = None) -> Path:
    """Return a repository-local absolute path, rejecting unknown /lustre paths."""
    repo = (Path(root) if root is not None else Path(__file__).resolve().parents[2]).resolve()
    mapped = Path(relocate_string(value, repo, strict=True))
    if not mapped.is_absolute():
        mapped = (repo / mapped).resolve()
    if not mapped.is_relative_to(repo):
        raise ValueError(f"resolved path escapes repository: {value}")
    return mapped


__all__ = ["load_registry", "relocate_string", "relocate_json", "resolve_public_path"]
