#!/usr/bin/env python3
"""Path-only execution adapter for preserved scientific sources.

Default: inspect/compile only. --execute is required to run an experiment later.
Frozen source files and manifests are never rewritten. See PATH_ADAPTATIONS.md.
"""
import argparse
import ast
import importlib.machinery
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL_JSON_LOADS = json.loads


def mappings(root=ROOT):
    config = ORIGINAL_JSON_LOADS((root / 'configs/relocation.json').read_text())
    pairs = {a: str(root / b) for a, b in config['prefixes'].items()}
    # Keep historical PLAN.json files frozen while making their retained
    # public locations explicit.  The standalone public_paths module performs
    # strict validation; this adapter consumes the same registry for the
    # existing static verifier and path-only runtime wrapper.
    registry_path = root / 'configs/public_path_registry.json'
    if registry_path.is_file():
        registry = ORIGINAL_JSON_LOADS(registry_path.read_text())
        for rule in registry.get('rules', []):
            old = rule['historical_prefix']
            public = str(root / rule['public_prefix'])
            pairs.setdefault(old, public)
    return sorted(pairs.items(), key=lambda p: len(p[0]), reverse=True)


def relocate_string(value, pairs):
    for old, new in pairs:
        if value == old or value.startswith(old + '/'):
            return new + value[len(old):]
    return value


def relocate_json(value, pairs):
    if isinstance(value, str):
        return relocate_string(value, pairs)
    if isinstance(value, list):
        return [relocate_json(v, pairs) for v in value]
    if isinstance(value, dict):
        out = {}
        for key, val in value.items():
            mapped_key = relocate_string(key, pairs)
            if mapped_key in out:
                raise ValueError('Relocation creates a duplicate JSON key: ' + mapped_key)
            out[mapped_key] = relocate_json(val, pairs)
        return out
    return value


class PathConstants(ast.NodeTransformer):
    def __init__(self, pairs, filename=''):
        self.pairs = pairs
        self.changes = []
        self.filename = filename

    def visit_Call(self, node):
        # These sealed classical sources locate sibling kernels through HOME.
        # Relocate the path expression only; never change the user's HOME.
        name = Path(self.filename).name
        if (name.startswith(('c48_', 'c49_', 'c50_', 'c51_', 'c52_', 'c53_'))
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == 'Path' and node.func.attr == 'home'
                and not node.args and not node.keywords):
            target = str(ROOT / 'reproduction/stage/_release/home_sources')
            self.changes.append({'line': node.lineno, 'original': 'Path.home()',
                                 'mapped': target, 'kind': 'PATH_HOME_CALL'})
            return ast.copy_location(ast.Call(func=ast.Name(id='Path', ctx=ast.Load()),
                                             args=[ast.Constant(target)], keywords=[]), node)
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str):
            mapped = relocate_string(node.value, self.pairs)
            if mapped != node.value:
                self.changes.append({'line': node.lineno, 'original': node.value,
                                     'mapped': mapped})
                return ast.copy_location(ast.Constant(mapped), node)
        return node


def transformed(source, filename, pairs):
    tree = ast.parse(source, filename=filename)
    adapter = PathConstants(pairs, filename)
    tree = adapter.visit(tree)
    return compile(ast.fix_missing_locations(tree), filename, 'exec'), adapter.changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--cwd', default='reproduction/stage',
                        help='Directory relative to publication root')
    parser.add_argument('script', help='Python source relative to publication root')
    parser.add_argument('script_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    script = (ROOT / args.script).resolve()
    cwd = (ROOT / args.cwd).resolve()
    if not script.is_relative_to(ROOT) or not cwd.is_relative_to(ROOT):
        parser.error('script and cwd must remain inside this publication repository')
    pairs = mappings()
    code, changes = transformed(script.read_bytes(), str(script), pairs)
    if not args.execute:
        print(json.dumps({'mode': 'STATIC_ONLY_NO_EXPERIMENT_EXECUTED',
                          'script': str(script.relative_to(ROOT)),
                          'working_directory': str(cwd.relative_to(ROOT)),
                          'path_literal_changes': changes}, indent=2))
        return
    original_get_code = importlib.machinery.SourceFileLoader.get_code

    def get_code(loader, fullname):
        path = Path(loader.path).resolve()
        if path.is_relative_to(ROOT) and path.suffix == '.py':
            return transformed(path.read_bytes(), str(path), pairs)[0]
        return original_get_code(loader, fullname)

    def loads(data, *a, **kw):
        return relocate_json(ORIGINAL_JSON_LOADS(data, *a, **kw), pairs)

    importlib.machinery.SourceFileLoader.get_code = get_code
    json.loads = loads
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(script.parent), str(ROOT / 'reproduction/stage'),
                   str(ROOT / 'reproduction/stage/code/src'),
                   str(ROOT / 'reproduction/stage/code/scripts/analysis')]
    os.chdir(cwd)
    sys.argv = [str(script)] + [relocate_string(v, pairs) for v in args.script_args]
    os.environ['PARTIII_PUBLICATION_ROOT'] = str(ROOT)
    os.environ['WORK'] = str(ROOT / 'reproduction/work')
    namespace = {'__name__': '__main__', '__file__': str(script),
                 '__package__': None, '__cached__': None}
    exec(code, namespace)


if __name__ == '__main__':
    main()
