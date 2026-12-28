# Cleanup preflight report

Status: **NO DELETION PERFORMED**.

`python3 -B tests/verify_publication.py` returned PASS: 1,162 Python compilations, 306 checkpoint CRC checks, 36,439 selected originals, 92 internal links, 14,073 sealed-release entries, 130 contextual lineage entries, 422 campaign bundles, 230 result artifacts, 24 plan checkpoints, 24 evaluations and nine canonical models. No scientific execution, module import or checkpoint deserialization occurred.

The two old local directories remain untouched. Their deletion is blocked until the non-destructive Jean Zay plan is run and the OLD-only category-G items are reviewed. `ARTICLE_KH` was read-only; no dependency reference to it was detected.

The returned Jean Zay reports are currently insufficient for that review: `ENVIRONMENT.txt` identifies `jean-zay2`, `STAT.txt` covers only the cold archive directory, and `SHA256.txt` is empty. No archive hash, missing-path list, transfer-container search result, or member listing was returned. The original verification script stopped when it attempted to hash a directory; `REMOTE_VERIFY_NONDESTRUCTIVE.sh` has been corrected to record directories and continue.


The optimized remote handoff is now complete for the five transfer containers: all 14 SHA256 checks pass and `MISSING.txt` is empty. The OLD-only cross-match resolves 7 of 82 category-G items by identical local hash; 75 remain without a verified copy. Cleanup therefore remains blocked pending transfer and verification of the staged minimal archive.
