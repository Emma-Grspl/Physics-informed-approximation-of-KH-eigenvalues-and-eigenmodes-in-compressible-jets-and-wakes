C31 V18 / Part III / B23 classical-only recertification

Install on Jean-Zay, into $WORK/Part_III, without modifying existing scripts:
  tar -xzf C31_V18_B23_KIT.tar.gz --strip-components=1 --keep-old-files -C "$WORK/Part_III"

Prepare V18, new independent candidate TEST_B_2000, 23 tasks (no Slurm here):
  python -B code/scripts/analysis/c31_prepare_b23_v18.py

Verify and submit:
  python -B code/scripts/analysis/c31_oracle_certify_v18.py --preflight
  bash submit_c31_v18.sh

Monitor:
  bash status_c31_v18.sh

The original TEST_A/TEST_B, V16 SQLite, C11 and checkpoints remain unchanged.
The V18 directory contains provisional coordinate proposals and new classical results.
No V18 result is a certified reference until independent spectral+modal QC passes.
Conserves all 1977 existing B references and all 2000 existing A references.
It moves 19 difficult B terminal M approximately 1.49 to M 1.470..1.486;
THIS CHANGES the terminal-M distribution and must be reported in benchmark methodology.
