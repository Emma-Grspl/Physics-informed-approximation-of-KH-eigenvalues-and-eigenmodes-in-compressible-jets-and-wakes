# A42 test indépendant — sauvetage ciblé V2, 16 octobre 2026

## Constat
Le job array V1 `1128087` s'est terminé pour 76 des 80 ID ; les ID 003,005,027,029 ne disposent pas de deux racines indépendamment validées après 14 graines C11. Leurs valeurs propres et modes **n'ont pas** été acceptés. Ces quatre couples sont dans la cohorte primaire subsonique, pour alpha entre 0.162 et 0.339. Dans l'index C11, les graines à ces faibles Mach ne couvrent que alpha<=0.05; le saut en alpha dépasse la demi-largeur initiale en cr (0.075). C'est une hypothèse de cause, pas une preuve mathématique.

## Stratégie scientifique V2

- **Aucun recalcul ni modification** des 76 références valides V1 ; ni changement de l'échantillon de 80 points, ni modification des critères d'audit, ni de la métrique d'erreur, ni du checkpoint A42.
- Pour les quatre ID, partir de racines C11 distinctes à alpha=0.05, résoudre au Mach cible puis continuer le shooting en alpha, pas initial ~0.025 réduit adaptativement jusqu'à 0.0015625 si besoin. Utiliser `solve_with_fallbacks` de C11/Part III, `reconstruct` de C30-J42, `matching_residual` indépendant. Toujours deux graines C11 différentes devant aboutir à la **même racine** (écart <1e-6), et mêmes contrôles de matching, de parité impaire, de jauge et de décroissance. En cas de deux racines vérifiées incompatibles : BLOQUER, ne pas sélectionner arbitrairement.
- Les quatre références V2 sont enregistrées sous `results/classical/A42_offgrid_rescue_v2/`. Les 76 modes de V1 restent sous `results/classical/A42_offgrid_v1/` et sont relus tels quels.
- Nouvel audit combiné 76+4 sous `results/classical/A42_offgrid_rescue_v2/audit.json`, incluant pour chaque point un champ `source_version`.
- Inférence GPU du même checkpoint figé A42 sous `results/learning/global_pinn/A42_offgrid_rescue_v2/`, recalibrage historique de la métrique modale et verdicts **PRIMARY**/STRESS distincts. Ne lire aucune prédiction A42 pour résoudre les références classiques.
- Tout ancien fichier V1 (diagnostics d'échec, logs, IDs) et le manifeste de gel A42 sont conservés. Sorties V2 exclusivement nouvelles et écrites avec anti-écrasement.

## Déploiement

Sur le Mac, après avoir téléchargé cette archive dans Downloads :

```bash
scp ~/Downloads/A42TEST_CLASSICAL_RESCUE_V2_20261016.zip \
  jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

Sur Jean Zay :

```bash
cd "$WORK/Part_III"
unzip -l A42TEST_CLASSICAL_RESCUE_V2_20261016.zip
unzip -n A42TEST_CLASSICAL_RESCUE_V2_20261016.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/a42test_rescue_preflight_v2.py
bash code/scripts/hpc/A42TEST_RESCUE_SUBMIT_v2.sh
```

Ancienne chaîne V1 (inexécutable après l'échec du shooting) : seulement si encore `PENDING` et si ses ID sont les mêmes :

```bash
squeue -j 1128088,1128089,1128090
scancel 1128088 1128089 1128090
```

Suivi immédiatement après `sbatch` :

```bash
cd "$WORK/Part_III"
bash code/scripts/hpc/A42TEST_RESCUE_CHECK_v2.sh
cat results/learning/global_pinn/A42_offgrid_rescue_v2/A42TEST_RESCUE_job_ids_v2.tsv
```

Après confirmation que `ACCEPT` est `COMPLETED` :

```bash
python code/scripts/analysis/a42test_rescue_summary_v2.py
cat results/learning/global_pinn/A42_offgrid_rescue_v2/acceptance.json
```

## Limites

Les scripts sont vérifiés syntaxiquement, mais ni les quatre nouvelles continuations ni l'inférence GPU ne sont exécutées dans cette archive. Une continuation qui échoue malgré ces conditions ne sera pas maquillée en validation réussie. L'échantillon primaire est intact : le test reste indépendant du choix des hyperparamètres d'A42.
