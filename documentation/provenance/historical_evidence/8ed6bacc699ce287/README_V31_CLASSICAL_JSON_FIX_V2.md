# C31 V31 — Classical JSON serialization fix V2

V1 pilots 89278_0 and 89278_1 both reported CLASSICAL_CANDIDATE_QC_PASS, then failed with TypeError: Object of type bool_ is not JSON serializable. Their JSONs are incomplete, and associated NPZ files must NOT be treated as certified reference outputs. Original V31 source hash: `2f67ed679a777efd65b6ad18f11877bfc95998596b49d181506d229309f686de`.

This is a **serialization correction only**. `solve_point`, `classical_seeds`, `independent_modal_qc`, imported solver constants and all 4000 coordinates remain unchanged. The V2 runner is copied from V1 and adds NumPy conversion for JSON and stages NPZ+JSON before publication. It refuses overwrites. New outputs: `CLASSICAL_PILOT_V2`, `CLASSICAL_RAW_V2`. Old outputs and old Slurm jobs remain untouched.

The original failed raw array 89279 is pending `DependencyNeverSatisfied`; it may be cancelled after verifying none of its tasks executed. This kit does not cancel or reactivate it.

## Run on Jean-Zay

1. `python -B code/scripts/analysis/c31_v31_classical_candidates_v2.py --audit`
2. `bash submit_c31_v31_classical_pilot_v2.sh`
3. Inspect with `bash status_c31_v31_classical_v2.sh` and ensure 2 pilot chunks with valid JSON and QC pass.
4. Then run `bash submit_c31_v31_classical_raw_v2.sh`. This script checks Slurm outcomes AND the two QC-passed JSON/NPZ pairs before submitting 200 tasks.

`--status` checks all V2 output pairs and hashes. Outputs remain **provisional classical candidates**; a separate certification procedure is still required for the final independent validation.
