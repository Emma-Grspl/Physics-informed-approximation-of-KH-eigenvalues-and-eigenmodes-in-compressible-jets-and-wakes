# C31 V39 — article export / IMPORTANT

Built 2026-11-13T13:52:19.220585+00:00 from frozen Part_III sources.

Core results: `tables/TABLE_FINAL_C31_V19.md`, `.csv`, `.tex`.
Original inputs: `sources/` preserve Part_III relative paths.
File checksums: `MANIFEST_SHA256.csv` (SHA256 of all included files, except manifest itself).
Optional source files absent: 2; see `OPTIONAL_ABSENT.txt`.

This is a paper-oriented COMPACT archive by default, not a full raw experiment backup.
- Original V19 reference TEST/MODES, model checkpoints and TRAIN anchors included.
- Scored per-point datasets and summary metrics included where available.
- V22 SQLite and V33 per-chunk raw may be omitted in compact mode. Preserve originals on Jean-Zay/STORE.
- To add raws, use --include-raw on a NEW export version; cannot overwrite this frozen package.

NO data were retrained or recomputed. The table is derived from frozen V37.
DO NOT delete/move the original campaigns on the basis of this export.

Scientific caveats:
- V19 is the truth reference; classical V9 timing is historical continuation for 1997 A/1879 B.
- Spectral relative error = abs(c-c_ref)/max(abs(c_ref),1e-12).
- Phase-aligned modal relative L2 from V20/V22/V23/V36.
- Per-point pass: spectral < 5% AND mode < 7%; global means require separate evaluation.
- Errors conditional on scorable pairs, not artificially 0 for missing.
- V33 timings do not include V36 offline modal replays.
- V22/V33 random vs PINN seeded numerical policies and budgets are not matched.
- Reference agreement V36 is not a fresh numerical independent convergence proof.

Verify locally:
  shasum -a 256 C31_V39_V19_ARTICLE_PACKAGE_V1.tar.gz
  tar -tzf C31_V39_V19_ARTICLE_PACKAGE_V1.tar.gz | head
  tar -xzf C31_V39_V19_ARTICLE_PACKAGE_V1.tar.gz
  cd C31_V39_V19_ARTICLE_PACKAGE_V1
  python3 - <<'PYVERIFY'
import csv,hashlib,pathlib
root=pathlib.Path('.')
with open('MANIFEST_SHA256.csv',newline='') as f:
    for r in csv.DictReader(f):
        p=root/r['archive_relative_path']
        h=hashlib.sha256(p.read_bytes()).hexdigest()
        assert h == r['sha256'], f'Integrity mismatch: {p}'
print('ALL ARCHIVED FILES SHA256 PASS')
PYVERIFY
