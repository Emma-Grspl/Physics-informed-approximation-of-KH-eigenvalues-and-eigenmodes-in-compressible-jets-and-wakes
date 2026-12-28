# Remote verification review

Review date: 2026-12-25

The optimized handoff reports pass all **14** listed SHA256 checks: five primary transfer containers, five local manifest files, and `ALIASES.json`, `EXPORT_MANIFEST.json`, `README.txt`, and `SOURCE_ROOTS.json`. `MISSING.txt` is empty and `STATUS.txt` is `REMOTE_HANDOFF_SHA_PASS`. The five container hashes exactly match the locally consolidated transfer hashes. No exhaustive nested archive reread was performed because the local member manifests and prior consolidation checks remain valid under identical container hashes.

The OLD-only category-G cross-match contains **82** indexed items. **7** have an identical SHA256 copy in `ARTICLE_JET_SILLAGE`. **75** have no identifiable local hash copy and no verified remote member locator in the supplied reports. The verified `05_HISTORICAL_STORE.tar` container proves container integrity, but not the presence of those 75 members because its supplied manifest does not list their paths.

A minimal complementary archive is staged at `/private/tmp/jet_sillage_old_only_20261225.tar` (1,318,730,752 bytes; SHA256 `a17e07f39dcf56381339e5b0700f4a75df5ac68106e7abb3d5040662f72f06b0b0`), with member list and manifest in `/private/tmp/jet_sillage_old_only_20261225/`. It has not been transferred to Jean Zay. Until that archive is copied and independently verified, deletion of the two old local source directories remains blocked.
