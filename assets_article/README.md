# Article assets

`generated/` contains the retained F01-F08, S01-S08 and T01-T06 assets with titled/notitle PNG, PDF and SVG variants. Each asset has a provenance file. `ASSET_MASTER_PLAN.csv` and `ASSET_GENERATION_PLAN.md` define exact sources, populations and interpretation limits.

The supported portable entry point is `figure_generation/run_publication_assets.py`. Use `--list` or `--dry-run` for inspection. Execution requires `--execute` and a fresh `--output-dir`; the sealed `generated/` directory is never overwritten by the wrapper. The wrapper reads frozen outputs only and does not train, infer, shoot, benchmark or solve.
