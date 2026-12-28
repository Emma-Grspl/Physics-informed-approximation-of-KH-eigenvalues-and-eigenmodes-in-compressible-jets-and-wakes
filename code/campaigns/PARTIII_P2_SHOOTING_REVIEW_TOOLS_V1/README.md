# P2 shooting: compact audit and export

Run `python3 -u -B export_review.py --work "$WORK"` on Jean Zay after completing
the P2 shooting campaign. Python standard library only. No shooting, training,
checkpoint loading or source-code import occurs.

The exporter checks the eight reported FINAL digests, frozen plan, worker,
protocol, initialization arrays, logical/physical alias mapping, all 815 chunk
JSON and binary digests, the reference bank and relevant direct-output bindings.
It checks the three pipeline views and retains every failure in denominators.

It creates `$WORK/PARTIII_P2_SHOOTING_REVIEW_V1.tar.gz` and its `.sha256` companion.
The existing run, source code and references are read only. Temporary export
copies are removed automatically. A repeated call verifies an already-created
archive rather than overwriting it.

The archive contains all FINAL files, all chunk RESULT.json files, initializations,
plans, the original kit, direct prediction tables, classical reference spectrum
and metadata. Full MODES.npz files are included only for tasks containing the
five neural failures; all other modal archives are hashed on Jean Zay and are
explicitly marked as absent from the compact copy. This is not an exhaustive
local revalidation of all modal bytes.

ANALYSIS contains the five neural failure rows, their original solver/certificate
diagnostics, failure categories for every method, and per-seed summaries of all
three pipelines with median and P95 numerical durations. Shared physical IDs
are preserved. These summaries are not an end-to-end speedup benchmark.

Export does not rescore modes, prove branch uniqueness or close the full P2
scientific audit. Upload the resulting archive for that analysis. The validation
fixture used to test this exporter is synthetic and is not included as results.
