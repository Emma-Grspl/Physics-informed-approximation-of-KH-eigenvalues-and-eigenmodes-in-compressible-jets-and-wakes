C31 V56B — RÉPARATION MODE L40 SANS RECALCUL DES RACINES
==========================================================

Symptôme V56 : 4000/4000 L15_H02 et L15_H01 reconstruits, et 4000/4000
exceptions L40_H02 : 'Expected 751 y points, got 2001.'
Cause : canonicalize() de C11 attend y dans [-15,15] à dy=.04, soit 751
points. Le mode L40 existe sur [-40,40] et contient 2001 points.

Correction V56B : garder l'intégration L40 et les valeurs propres L40 déjà
refinées dans V56. Pour reconstruire le profil canonique, symétriser le mode
L40 complet, conserver uniquement y dans [-15,15], puis appliquer le
canonicalize() C11 non modifié. Comparer ensuite les profils sur y=[0,15]
(376 points), en utilisant les modes L15 préexistants des NPZ V56.

Aucune ancienne donnée V55/V56, référence classique, TRAIN, TEST ou
checkpoint n'est écrasée. Les résultats V56B sont distincts. Aucune
nouvelle optimisation spectrale n'est lancée par V56B.

INSTALLATION depuis Jean Zay, dans Part_III :
  cd "$WORK/Part_III" || exit 1
  unzip -n "$HOME/C31_V56B_L40_MODAL_FIX_KIT_V1.zip" -d .
  python -B code/scripts/analysis/c31_v56b_recover_l40_modes_v1.py --audit

PILOTE 6 points (diagnostic sans fichiers scientifiques) :
  LOGDIR="$PWD/results/analysis/C31_V56B_L40_MODAL_GRID_FIX_V1"
  mkdir -p "$LOGDIR"
  sbatch --output="$LOGDIR/PILOT_%j.out" --error="$LOGDIR/PILOT_%j.err" \
    code/scripts/hpc/C31_V56B_L40_MODE_ONLY.slurm pilot

Lecture PILOTE sans numéro :
  cat "$(ls -t "$LOGDIR"/PILOT_*.out | head -1)"
  cat "$(ls -t "$LOGDIR"/PILOT_*.err | head -1)"

SI (ET SEULEMENT SI) le pilote retrouve correctement le profil L40 :
  sbatch --array=0-79%4 \
    --output="$LOGDIR/L40_%A_%a.out" --error="$LOGDIR/L40_%A_%a.err" \
    code/scripts/hpc/C31_V56B_L40_MODE_ONLY.slurm chunk

Etat sans numéro de job :
  squeue -u "$USER" -n C31V56BMODE
  python -B code/scripts/analysis/c31_v56b_recover_l40_modes_v1.py --status

Après 80/80 lots :
  python -B code/scripts/analysis/c31_v56b_recover_l40_modes_v1.py --finalize

Sorties :
 results/analysis/C31_V56B_L40_MODAL_GRID_FIX_V1/
   L40_MODAL_RAW_V1/chunk_000..079.json + .npz
   NUMERIC_CONVERGENCE_ALL_4000_CORRECTED.csv
   NUMERIC_SUMMARY_CORRECTED.json

Les 4 000 points passent le preflight racine L40 existante, mais des échecs de
reconstruction modale L40 restent possibles. Les métriques finales portent
uniquement sur les points où les trois profils sont effectivement comparables.
Une analyse explicite des écarts et de la continuité des branches demeure
nécessaire avant toute certification de l'article ou benchmark PINN.

Teste localement : syntaxe Python/SLURM, reproduction et correction de
l'erreur 751 vs 2001 via le canonicalize C11 authentique, traitement de
mode avec dépendances simulées et fusion 4000 points sur données synthétiques.
Non exécuté sur les vrais fichiers V56 de Jean Zay ; pilote obligatoire.
