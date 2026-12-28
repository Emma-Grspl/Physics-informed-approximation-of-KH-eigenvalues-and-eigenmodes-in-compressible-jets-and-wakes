C31 V49 ADAPTIVE RECOVERY V1 (experimental / provisional)

Target: 24 unresolved B points without two matching roots. Read V46/V47/V48A/V48B in read-only mode.
Separate: two B points 3963 and 3996 failing original V46 independent L40 QC remain unaccepted; --l40-pilot is diagnostic only.

Input: existing V46 geometry/manifest and V46/V47/V48A/V48B scientific outputs.
Integrity: checks original geometry SHA256, V48B chunk hashes and modes. No data or scripts from V19/PINN read by V49.

V49 differences vs V48B: donor pool 1923 -> 1974 (51 accepted V48B), up to 16 donor paths,
forced >=3 continuation steps, max coordinate step 0.003, maxfev 160, reuses one surviving V48B donor-root as first origin (reverified).
New test roots must have two distinct original classical donor sources; same C11/donor is not counted twice.
Unchanged original V46 criteria: L15 match <1e-9 for continuation, independent L40 <1e-6,
QC mode checks and pairing tolerance <1e-6. Branch continuity/physical instability not finally certified.

PREVIEW: python -B code/scripts/analysis/c31_v49_adaptive_recovery_v1.py --audit
PILOT: submit SLURM script with final argument pilot; stdout/err on WORK. No scientific files created.
L40 PILOT: submit with final argument l40; 2 domain-sensitivity points only, never auto-accept.
PRODUCTION only after reviewing pilots: sbatch --array=0-3%2 script (4 lots of 6).
STATUS: python -B code/scripts/analysis/c31_v49_adaptive_recovery_v1.py --status

NO OVERWRITES. 2 scientific files per lot; 2 log files per array task. Logs should be directed to WORK, not STORE.
The code was compiled, syntax checked, and archive integrity checked locally. Its scientific routines
must be validated by the V49 pilot on Jean-Zay before production.
