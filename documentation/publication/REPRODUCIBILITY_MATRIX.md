# Reproducibility matrix

Static checks below were executed locally on 2026-12-30 (Darwin, Python 3.14.0) from the repository root at HEAD `6a026263f83461cf3c9bbf51eadc55b694b809bf`. They consume retained metadata, manifests and text/CSV outputs; they do not load checkpoints or import scientific modules.

| Level | Exact command or evidence | Status | Expected input / output | What it establishes | What it does not establish |
|---|---|---|---|---|---|---|
| Metadata consistency | `python3 -B tests/validate_publication_metadata.py` | PASS | `CHECKPOINTS.json` and retained P2 CSVs / seed and denominator JSON | Canonical seeds, P2 denominators and generator root portability | Scientific correctness or checkpoint loading |
| Active navigation | `python3 -B tests/validate_publication_links.py` | PASS (22 files, 0 missing) | Active Markdown / zero missing relative targets | Local public navigation integrity | Network URL availability |
| Maintained-source syntax | AST parse over four generators and two metadata tests | PASS | Maintained `.py` files / AST success without imports | Syntax validity without scientific execution | Runtime behavior or numerical equivalence |
| Existing static verifier | `python3 -B tests/verify_publication.py` | PASS before edits and PASS after edits | Repository manifests, links, checkpoint CRCs / verifier JSON with zero failures | Hash/link/manifest/source compilation and CRC checks | Training, inference, shooting, benchmark or numerical replay |
| Git LFS pointer inventory | `git lfs ls-files -l` | PASS for local inventory (8,799 paths) | Local Git index / pointer and OID inventory | Pointer/OID inventory | Hydrated object integrity for every LFS payload |
| Full LFS fsck | `git lfs fsck` | PASS (`Git LFS fsck OK`) | Local hydrated LFS objects / fsck receipt | Local object integrity | Remote availability or scientific reproducibility |
| Clean clone | clone and hydrate a fresh checkout | NOT_RUN; network unavailable | Remote repository / isolated checkout receipt | Portable checkout behavior | Numerical replay unless separately run |
| Figure post-processing | `python3 assets_article/figure_generation/run_publication_assets.py --asset F06 --dry-run --output-dir /tmp/article_jet_sillage_figures_check2` | PASS for command planning | Frozen generator map / fresh-output plan | Root/output selection and overwrite guard | Figure byte identity or visual equivalence |
| Figure regeneration | wrapper `--execute` in fresh output | NOT_RUN by task scope | Frozen results / derived assets | Rebuild from retained outputs | Training or numerical calculations |
| Checkpoint load/inference | explicit approved canary | NOT_RUN | Trusted checkpoint / canary receipt | Model loading/replay | Full experiment replication |
| Classical solve/shooting/training | scientific campaign commands | NOT_RUN by constraint | Scientific inputs / numerical outputs | None in this task | All numerical claims |

The prior release report is a historical receipt, not a current clean-clone receipt. No status in this matrix is a claim of end-to-end numerical reproducibility.
