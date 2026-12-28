# C31 — C9 original source discovery V1 (2026-10-19)

This package collects the missing *upstream C9 production source code* on Jean Zay. The 43-file C10/C11 archive mostly audits/refines already computed C9 values; it cannot establish an original cold-start/continuation policy by itself. This is NOT a Slurm job and performs NO numerical solving.

## On Jean Zay

```bash
cd "$WORK/Part_III"
unzip -n C31_C9_ORIGIN_DISCOVERY_V1_20261019.zip
python -m py_compile code/scripts/analysis/c31_c9_origin_audit_v1.py
python -B code/scripts/analysis/c31_c9_origin_audit_v1.py
```

Produces (refusing to overwrite either):

- `C31_C9_ORIGIN_SOURCES_V1_20261019.zip` (small Python and metadata files; no checkpoints)
- `C31_C9_ORIGIN_AUDIT_V1_20261019.json` (discovery and source SHA hashes)

Upload the sources ZIP to ChatGPT for policy verification. Even if no C9 worker scripts are found, the audit documents the limitation explicitly. No source, checkpoint, validation result or existing C31 run is modified.
