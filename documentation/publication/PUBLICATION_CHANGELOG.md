# Publication changelog

| Change | Before | After | Scientific impact |
|---|---|---|---|
| T01 canonical seeds | B46/B50 incorrectly listed `12345;23456;34567` | Derived from `CHECKPOINTS.json`: B46/B50 `12345;34567;54321` | Corrects metadata only; checkpoints and results unchanged |
| T02/P2 scope | P2 shooting row used 4,000 coordinates and historical evidence was implicit | Explicit P2 rows use 2,000 coordinates, 27,000 logical attempts, 26,055 physical attempts and 945 aliases | Separates current P2 from historical C52/C54 |
| Verified numerical summary | P2 shooting row stated 4,000 | States 2,000 branch-specific coordinates and current P2 source files | Corrects manuscript-facing derived documentation only |
| Figure generator roots | Four maintained generators used an author-specific absolute root | Root and output are configurable through environment variables; shared-style writes are guarded in F01/F02 | Enables portable post-processing without changing source data |
| Portable entry point | No safe public wrapper | `run_publication_assets.py` supports list, dry-run, explicit fresh output and explicit execution | No figure was regenerated |
| LaTeX table writer | Cells were written without escaping | Maintained writer includes escaping helper and LF CSV output | Prevents formatting errors in future derived tables |
| Public navigation | Several active README files were French or absent | English active READMEs and publication index added; historical records unchanged | Documentation only |
| B46/B50 lineage | Equality pattern was not documented in the publication layer | Read-only CSV/manifests review records the exact pattern and unresolved cause | No checkpoint tensor inspection or scientific run |
