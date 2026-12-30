#!/usr/bin/env python3
"""Portable, non-destructive entry point for retained publication assets.

This wrapper does not run scientific calculations. It selects the existing frozen
figure/table generators and requires an explicit fresh output directory for
execution. Use --list or --dry-run for metadata-only inspection.
"""
from __future__ import annotations
import argparse
import os
import subprocess
import sys
from pathlib import Path

GROUPS = {
    'F01': 'generate_F01_F02.py', 'F02': 'generate_F01_F02.py',
    'F03': 'generate_F03_F04_F05.py', 'F04': 'generate_F03_F04_F05.py', 'F05': 'generate_F03_F04_F05.py',
    'F06': 'generate_F06_F07_F08.py', 'F07': 'generate_F06_F07_F08.py', 'F08': 'generate_F06_F07_F08.py',
    'S01': 'generate_F06_F07_F08.py', 'S02': 'generate_F06_F07_F08.py', 'S03': 'generate_F06_F07_F08.py',
    'S04': 'generate_F06_F07_F08.py', 'S05': 'generate_F06_F07_F08.py', 'S06': 'generate_F06_F07_F08.py',
    'S07': 'generate_F06_F07_F08.py', 'S08': 'generate_F06_F07_F08.py',
    'TABLES': 'generate_final_assets.py', 'ALL': 'generate_final_assets.py',
}

def main() -> int:
    default_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=default_root)
    parser.add_argument('--output-dir', type=Path, default=None)
    parser.add_argument('--asset', action='append', choices=sorted(GROUPS), help='repeat to select assets')
    parser.add_argument('--list', action='store_true', help='list available asset groups')
    parser.add_argument('--dry-run', action='store_true', help='print inputs and commands without executing')
    parser.add_argument('--execute', action='store_true', help='execute selected retained post-processing generators')
    parser.add_argument('--write-shared-style', action='store_true', help='allow F01/F02 to refresh shared style files')
    args = parser.parse_args()
    root = args.root.resolve()
    script_dir = root / 'assets_article/figure_generation'
    output = (args.output_dir or (root / 'assets_article/generated')).resolve()
    if args.list:
        for key in sorted(GROUPS): print(f'{key}: {GROUPS[key]}')
        return 0
    selected = args.asset or ['ALL']
    scripts = []
    for key in selected:
        script = script_dir / GROUPS[key]
        if script not in scripts: scripts.append(script)
    print(f'root={root}')
    print(f'output_dir={output}')
    for script in scripts: print(f'generator={script.relative_to(root)}')
    if args.dry_run:
        return 0
    if not args.execute:
        parser.error('execution requires --execute; use --dry-run for inspection')
    if output == (root / 'assets_article/generated').resolve():
        parser.error('refusing to overwrite the sealed generated directory; choose a fresh --output-dir')
    env = os.environ.copy()
    env['ARTICLE_JET_SILLAGE_ROOT'] = str(root)
    env['ARTICLE_JET_SILLAGE_OUTPUT'] = str(output)
    env['ARTICLE_JET_SILLAGE_WRITE_SHARED_STYLE'] = '1' if args.write_shared_style else '0'
    output.mkdir(parents=True, exist_ok=False)
    for script in scripts:
        subprocess.run([sys.executable, str(script)], cwd=script_dir, env=env, check=True)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
