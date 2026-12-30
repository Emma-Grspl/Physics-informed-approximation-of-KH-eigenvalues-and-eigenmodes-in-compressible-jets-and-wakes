# Tests and verification

- `python3 -B tests/validate_publication_metadata.py` checks canonical seeds, P2 shooting denominators and portable generator roots without importing scientific modules.
- `python3 -B tests/verify_publication.py` performs the existing read-only integrity, path, manifest, compilation and CRC checks. It does not train, infer, shoot, benchmark, solve, or deserialize checkpoints.

A passing static verifier is not a numerical reproducibility claim. Clean-clone hydration, model loading, numerical replay and full experiment replication require separate receipts and are marked in `documentation/publication/REPRODUCIBILITY_MATRIX.md`.
