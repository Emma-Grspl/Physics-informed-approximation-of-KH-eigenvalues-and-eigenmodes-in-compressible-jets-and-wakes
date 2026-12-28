# C31 — V21 erreurs recalculées / V22 shooting aléatoire

**Projet:** `$WORK/Part_III`. Installation: extraire les fichiers du ZIP depuis `C31_V21_V22_KIT/` dans la racine Part_III, sans écraser les fichiers existants différents.

## V21 (ne lance aucun modèle)

```
python -B code/scripts/analysis/c31_finalize_errors_v21.py --preflight
python -B code/scripts/analysis/c31_finalize_errors_v21.py --write
```

Livrables immuables (création exclusive) :
`results/analysis/C31_V21_FINAL_ERRORS_AB_V1/FINAL_ERRORS_AB_4000.csv`,
`FINAL_ERRORS_A_2000.csv`, `FINAL_ERRORS_B_2000.csv`, `SUMMARY_V21.json`.

V21 recalcule les erreurs spectrales **par composante**, complexes (absolues et relatives), sur le taux de croissance et modales (alignement de phase et de forme) directement à partir des prédictions V20, des références et des modes V19. Le programme vérifie numériquement l'égalité avec les valeurs stockées dans V20 et les SHA256 des sources.

Critères d'acceptation globaux retenus **pour chaque branche** : moyenne spectrale complexe relative <2 %, maximum spectrale complexe relative <5 %, moyenne modale phase-L2 <5 %, maximum modale phase-L2 <7 %. Les 2 %/5 % *de moyenne* ne sont PAS des seuils applicables à chaque point. Les seuils par point sont informatifs et indiqués séparément dans le tableau.

## V22 (shooting aléatoire, sans PINN)

```
python -B code/scripts/analysis/c31_random_shooting_v22.py --prepare
python -B code/scripts/analysis/c31_random_shooting_v22.py --preflight
bash submit_c31_random_v22.sh pilot
bash status_c31_random_v22.sh
# Après job pilote COMPLETED/0:0 :
python -B code/scripts/analysis/c31_random_shooting_v22.py --pilot-check
bash submit_c31_random_v22.sh full
bash status_c31_random_v22.sh
```

La géométrie V22 a uniquement `sample_id,branch,Mach,alpha`; les références classiques n'entrent pas dans l'espace mémoire du processus de timing. Le solveur réutilise **strictement** `code/scripts/analysis/c31_cold40_run_v8.py` (sans le modifier). 4 démarrages aléatoires max/point : `cr ~ U(-0.3,1.3)` et `ci ~ U(0.001,0.4)`, `seed = 20261019 + 100000*(branch B) + 9973*sample_id`. Arrêt à la première racine acceptée par V8 **sans regarder la référence**. Les tentatives infructueuses sont incluses dans le temps total et la trace des tentatives est sauvegardée.

Un pilote de 8 points (toutes les grandes strates) précède le lancement complet. Le lancement complet contient **200 lots de 20 points** répartis au maximum sur 4 CPU concurrents, avec sortie **SQLite par lot** reprenable. Le timeout de chaque lot est 10 h, à vérifier en pratique sur Jean-Zay. La phase de scoring A/B attend automatiquement la réussite de TOUS les lots. Aucun modèle PINN n'est chargé dans V22.

Seuil de réussite cible au scoring (distinct du QC numérique du shooting) : `|c_shoot - c_ref| < 1e-5` ET erreur modale phase-L2 < 7 %. Le scoring est fait *après* le chronométrage et utilise des reconstructions modales **non chronométrées**. Le critère « 4 critères globaux PINN » ne s'applique pas individuellement au shooting.

Sorties (après fin) : `.../C31_V22_RANDOM_SHOOTING_AB_4000_V1/scores/RANDOM_SHOOTING_A_2000.csv`, `RANDOM_SHOOTING_B_2000.csv`, `SUMMARY_V22.json`; raw détail des essais dans `raw/chunks/chunk_000.sqlite` ... `chunk_199.sqlite`. Toutes les variantes V19/V20/V21 restent inchangées.

Les fichiers Python et Slurm ont été compilés/syntaxiquement contrôlés; les chemins V19/V20/V21/V22, les recalculs et le scoring complet ont été testés sur données synthétiques avec solveur simulé. Les exécutions réelles Jean-Zay du V8 doivent être vérifiées via le pilote.
