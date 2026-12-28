# C31 Oracle V14 — Tranches de 500 points sur WORK

Une tranche contient **au maximum 500 identifiants oracle absents de SQLite**, déterminés au moment du lancement. Le contrôleur soumet automatiquement les points de la tranche en arrays Slurm de **50 tâches maximum, `%2`**, avec une dépendance `afterany` pour le lot suivant. Il **s'arrête après cette tranche**; l'utilisateur décide quand lancer la suivante. Aucun STORE, aucun changement des scripts V9/V11/V12/V13 figés.

Les 41 anciens points `UNKNOWN` (1560–1599 et 2131) sont sélectionnables s'ils sont toujours absents de SQLite et qu'**aucun job C31 n'est présent dans `squeue`**. `UNKNOWN` ne prouve pas que les anciennes tâches ont échoué; la relance est fondée sur le constat que leurs résultats ne sont pas dans SQLite et qu'aucune tâche C31 n'est active/attente. Chaque tâche utilise le script compact V12 existant; SQLite protège contre les duplications de lignes.

## Installer

Depuis le Mac (adapter uniquement le chemin Downloads si nécessaire) :

```bash
scp ~/Downloads/C31_ORACLE_500_V14_20261102.zip \
  jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

Sur Jean Zay :

```bash
cd "$WORK/Part_III"
unzip -n C31_ORACLE_500_V14_20261102.zip
module load pytorch-gpu/py3/2.1.1
python -m unittest discover -s tests -p 'test_c31_oracle_500_v14.py' -v
python -B code/scripts/analysis/c31_oracle_500_v14.py --start
```

`--start` crée **la tranche 1** puis soumet un seul contrôleur Slurm. Le contrôleur sélectionne un array de 50 points max, 2 simultanément, et programme le contrôleur suivant. La connexion SSH peut être fermée.

## Suivi pendant la tranche

```bash
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_oracle_500_v14.py --status
squeue -h -u "$USER" -o '%i %j %T %R' | grep -E 'C31Q14_o|P3O500' || true
sacct -X -n -P -S 2026-11-02 -u "$USER" --format=JobID,JobName%20,State%25,ExitCode | grep -E 'C31Q14_o|P3O500' | tail -30
BASE=results/analysis/C31_independent4000_COMPACT_v1
tail -30 "$BASE/C31_ORACLE_500_V14_events.log"
tail -20 "$BASE/C31_ORACLE_500_V14_controller.err" 2>/dev/null
```

En cas de `JobHeldUser` ou `launch failed requeued held`, débloquer/diagnostiquer la tâche concernée : le contrôleur suivant attend que **tout l'array** soit terminal.

## Lancer la tranche 2, puis les suivantes

Lorsque `--status` affiche `STATUS: COMPLETE` :

```bash
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_oracle_500_v14.py --start
```

Le même script recommence **une nouvelle tranche avec au plus 500 identifiants encore manquants**. Après la première tranche de 500, les 389 autres du dernier audit feront l'objet de la deuxième. Chaque tranche exige une nouvelle commande explicite; il n'y a pas de relance sans fin.

## Incidents

Si le statut est `HALTED`, consulter le journal et les raisons Slurm, puis utiliser `--resume` si la cause est résolue et que `squeue` ne montre plus de jobs C31. Si un résultat manque encore après deux essais, la tranche s'arrête avec la liste des identifiants en anomalie (les autres calculs sont préservés).

```bash
python -B code/scripts/analysis/c31_oracle_500_v14.py --status
python -B code/scripts/analysis/c31_oracle_500_v14.py --resume
```

La commande `--stop` empêche uniquement les soumissions futures; elle ne tue pas les calculs en cours.

## Vérifications de sécurité

- Enregistre les résultats **directement dans** `$WORK/Part_III/results/analysis/C31_independent4000_COMPACT_v1/c31_results.sqlite`.
- Les checkpoints A/B et les données oracle, benchmark, score et continuation déjà calculées ne sont pas touchés.
- Exécute le préflight V9 pour contrôler les coordonnées et empreintes.
- N'utilise ni STORE, ni `--mem`, ni suppressions/archivages.
- Refuse `--start` s'il existe des travaux `C31` ou des contrôleurs `P3WCTRL`/`P3O500` actifs ou en attente.
- Ne planifie jamais plus d'un array de 50 tâches à la fois. Les retries portent sur les mêmes identifiants, jamais sur de nouveaux points au-delà des 500 ciblés.
- Tests locaux : `python -m unittest discover -s tests -p 'test_c31_oracle_500_v14.py' -v`.
