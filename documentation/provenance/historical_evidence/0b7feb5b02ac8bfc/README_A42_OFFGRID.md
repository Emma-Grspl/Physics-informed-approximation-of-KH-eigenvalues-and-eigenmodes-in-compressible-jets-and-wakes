# A42 — test hors grille indépendant V1 (2026-10-15)

## Statut et méthode

**Cette archive contient un programme exécutable, pas des résultats de test calculés sur Jean Zay.** Elle ne peut pas affirmer le succès scientifique avant l'exécution du shooting et des audits sur le cluster.

Checkpoint A42 figé obligatoire :
`results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt`
SHA256 exact : `d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa`.
Manifeste de gel obligatoire : `results/learning/global_pinn/C30J42_joint_v1/A42_FREEZE_MANIFEST_20261015.json`.

**Échantillon préengagé** : `assets/tests/A42_offgrid_v1/A42_OFFGRID_80_PRECOMMITTED.csv` (SHA256 et méthode dans `A42_OFFGRID_PRECOMMITMENT.json`). Il comporte 64 points principaux indépendants (32 Mach 0.026–0.974, 32 Mach 1.026–1.874, Sobol brouillé, seeds figées ; alpha respectivement 0.032–1.855 et 0.061–1.065), et 16 points de stress (8 haut Mach, 8 faible alpha) *choisis selon les difficultés historiques* et donc rapportés séparément. Les 80 paires sont disjointes des **42 ancres d'entraînement** et de la **grille d'audit historique de 3 809 points** ; le préflight le vérifie contre les vrais CSV, pas uniquement contre les hypothèses de génération.

À chaque point, la référence \\(c_r,c_i,p_r(y),p_i(y)\\) est **recalculée par shooting** avec les signatures vérifiées de `c30j42_solve_and_reconstruct_v1.py` et les outils C11 de reconstruction. Deux graines spectrales distinctes doivent produire des racines concordantes (écart < 1e-6), sinon la référence échoue. Contrôles indépendants à extent 40, matching, parité impaire, condition centrale, jauge, grillage y[-15,15] 751 points, positivité ci, résidus, champ fini. L'amplitude au bord est tracée ; son plafond est `max(0.01, 1.3 * exp(-10*alpha))` pour prendre en compte une queue évanescente longue aux petits alpha ; ce critère n'est **pas** une mesure du résidu Robin. Aucun point à convergence insuffisante ne sera remplacé, interpolé ou écarté a posteriori. **Si un seul point échoue, l'évaluation s'arrête**. Diagnostiquer et produire une nouvelle version de protocole avant de poursuivre ; conserver la version préengagée pour traçabilité.

**PINN : inférence seule** (`model.eval()`, `torch.no_grad()`). Aucun optimizer, aucun gradient, aucune écriture dans le checkpoint ni ses scripts historiques. Les prédictions de valeurs propres et modes sont comparées aux 80 solutions classiques inédites après validation de toutes les références.

**Comparabilité métrique modale** : avant lecture des nouveaux labels, l'évaluateur compare trois formulations L2 (`phase_only`, `optimal_complex_scale`, `gauge_direct`) à `p_rel_l2` de l'audit historique C30-J42 pour quatre points de calibration connus, avec modes réels provenant de C11. Il retient uniquement la formule reproduisant l'auditeur historique à moins de 5e-4 en absolu. Sinon il s'arrête avec une erreur explicite plutôt que d'attribuer abusivement le seuil de 7 % à une autre métrique. L'overlap est rapporté indépendamment.

**Seuils du jeu primaire (n=64)** : erreur spectrale complexe relative moyenne < 2 %, erreur spectrale max < 5 %, erreur modale max < 7 %, aucun ci négatif. Cohorte stress (n=16) : mêmes tests, mais *secondaires* et verdict séparé. `COMPLETED` (Slurm) != `INDEPENDENT_PRIMARY_PASS` (scientifique). Pas de remise à zéro des hyperparamètres après ouverture du test.

## Déploiement sur Jean Zay

1. Vérifier sur Jean Zay `cd "$WORK/Part_III" && pwd -P`. Si le chemin obtenu est `/lustre/fswork/projects/rech/fdb/usv13rn/Part_III`, lancer **sur le Mac** :

```bash
scp ~/Downloads/A42_OFFGRID_INDEPENDENT_TEST_V1_20261015.zip \
  jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

2. **Sur Jean Zay** :

```bash
cd "$WORK/Part_III"
unzip -l A42_OFFGRID_INDEPENDENT_TEST_V1_20261015.zip
unzip -n A42_OFFGRID_INDEPENDENT_TEST_V1_20261015.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/a42test_preflight_v1.py
bash code/scripts/hpc/A42TEST_SUBMIT_v1.sh
```

3. Suivi des jobs (shooting array 0–79, QC, évaluation GPU, verdict CPU) :

```bash
cd "$WORK/Part_III"
bash code/scripts/hpc/A42TEST_CHECK_v1.sh
cat results/learning/global_pinn/A42_offgrid_v1/A42TEST_job_ids.tsv
```

Le contrôle de suivi affiche les nouveaux IDs, `sacct`, `squeue`, les `.err` pertinents et le statut des deux rapports. Les jobs chaînés utilisent `afterok`. Si une tâche classique échoue, l'audit et l'évaluation ne démarrent **pas**. Pour inspecter le rapport une fois la chaîne terminée :

```bash
cat results/learning/global_pinn/A42_offgrid_v1/acceptance.json
python code/scripts/analysis/a42test_summary_v1.py
```

## Fichiers de sortie nouveaux (anti-écrasement)

- `results/classical/A42_offgrid_v1/modes/A42TEST_000.npz` … `079.npz` : références spectrales et modales
- `results/classical/A42_offgrid_v1/diagnostics/A42TEST_000.json` … `079.json` : graines, racines, résidus et diagnostics
- `results/classical/A42_offgrid_v1/audit.json` : QC classique `ALL_80_CLASSICAL_PASS`
- `results/learning/global_pinn/A42_offgrid_v1/pointwise.csv` : 80 erreurs point à point
- `results/learning/global_pinn/A42_offgrid_v1/evaluation_status.json` : provenance et calibrage métrique
- `results/learning/global_pinn/A42_offgrid_v1/acceptance.json` : verdict scientifique primaire/stress
- `results/learning/global_pinn/A42_offgrid_v1/slurm_logs/` : nouveaux logs, hors C30-J42

Le ZIP contient **uniquement** des fichiers nouveaux sous `assets/tests/A42_offgrid_v1/`, `code/scripts/.../a42test_*.py`, `code/scripts/hpc/A42TEST_*.sh/.slurm` et ce README ; il ne remplace rien de C11, C28, C30 ou B9. 

## Limitations méthodologiques

Le jeu primaire est stratifié et n'est pas un tirage uniforme sur le domaine rectangulaire total ; il explore seulement la portion couverte par les références classiques fiables, avec des plages Mach et alpha préfixées. Il mesure la performance sur ces 64 nouveaux points, pas une borne analytique sur toute la région de paramètres. Un éventuel échec du shooting peut refléter la difficulté de la référence classique : il doit être déclaré et traité indépendamment, sans le présenter comme erreur PINN ni supprimer silencieusement le point. Le rapport final de comparaison A/B devra conserver la provenance, les effectifs, et les définitions des métriques.
