#!/usr/bin/env python3
"""Validate relative Markdown links in the active publication navigation layer."""
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
FILES=[ROOT/"README.md", *sorted((ROOT/"documentation/publication").glob("*.md"))]
FILES += [p for p in (ROOT/"code/README.md",ROOT/"configs/README.md",ROOT/"data/README.md",ROOT/"assets_article/README.md",ROOT/"models/README.md",ROOT/"results/README.md",ROOT/"reproduction/README.md",ROOT/"tests/README.md",ROOT/"documentation/README.md") if p.exists()]
missing=[]
for path in FILES:
    for target in re.findall(r"\[[^]]+\]\(([^)]+)\)", path.read_text(errors="replace")):
        target=target.strip().split("#",1)[0].strip("<>")
        if not target or target.startswith(("http://","https://","mailto:","codex://","#")): continue
        if not (path.parent/target).resolve().exists(): missing.append((str(path.relative_to(ROOT)),target))
if missing:
    for path,target in missing: print(f"MISSING {path} -> {target}")
    raise SystemExit(1)
print(f"PASS active_markdown_files={len(FILES)} missing_links=0")
