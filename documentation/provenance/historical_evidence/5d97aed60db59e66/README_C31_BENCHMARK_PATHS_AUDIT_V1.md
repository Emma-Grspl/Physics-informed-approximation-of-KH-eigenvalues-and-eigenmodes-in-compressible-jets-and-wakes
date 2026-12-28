# C31 — Pré-benchmark KH A42 / B9 : audit des chemins de calcul (V1)

**Objet.** Vérifier les chemins réels des quatre stratégies *shooting standard*, *PINN*, *PINN-seeded shooting*, *random-seeded shooting*, **avant** d'écrire le benchmark (point unique et cartes de 2 000 points par branche). Le shooting classique de haute précision produira des références indépendantes ; il n'est pas automatiquement le shooting opérationnel à chronométrer.

**Périmètre strict.** Cette archive n'effectue **aucun entraînement, aucune inférence, aucun calcul de racine, aucun benchmark**. Le script analyse les fichiers Python du dépôt à l'aide de `ast`, lit uniquement les manifestes A/B et calcule le SHA256 du checkpoint A42. Il ne modifie aucun script, checkpoint, jeu de données, ni campagne antérieure. Il écrit **exclusivement** dans un dossier d'audit nouveau et refuse d'écraser ce dossier.

## Installation (Mac → Jean Zay)

Depuis le terminal du Mac (adapter seulement si `cd "$WORK/Part_III"; pwd -P` révèle un autre chemin) :

```bash
scp ~/Downloads/C31_BENCHMARK_PATHS_AUDIT_V1_20261016.zip \
  jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

Sur Jean Zay :

```bash
cd "$WORK/Part_III"
unzip -l C31_BENCHMARK_PATHS_AUDIT_V1_20261016.zip
unzip -n C31_BENCHMARK_PATHS_AUDIT_V1_20261016.zip
module load pytorch-gpu/py3/2.1.1
python code/scripts/analysis/c31_benchmark_paths_audit_v1.py
```

L'analyse statique n'utilise que la bibliothèque standard Python ; elle peut être exécutée directement sur le nœud de connexion. Pour préférer une soumission CPU Slurm, utiliser `sbatch code/scripts/hpc/C31_BENCHMARK_PATHS_AUDIT_v1.slurm` (voir ci-dessous). **Ne pas lancer les deux**, puisque le répertoire de sortie est exclusif.

## Contenu des résultats

Répertoire créé : `results/analysis/C31_benchmark_paths_audit_v1/`

- `C31_PATH_AUDIT.md` : synthèse lisible, preuves fichier + ligne et alertes.
- `C31_PATH_AUDIT.json` : sorties structurées, signatures, champs de manifestes, hachages et pistes d'audit.
- `C31_CALLS.tsv` : chaque appel détecté vers shooting, PINN, reconstruction, générateurs RNG.
- `C31_FUNCTIONS.tsv` : signatures réelles des fonctions pertinentes.
- `C31_SCRIPT_PROFILES.tsv` : scripts appelants, catégories et indices de chemins hybrides / aléatoires.
- `C31_SEED_CALLS.tsv` : appels de solveur `seed_cr`, `seed_ci` et éventuelles inférences dans le même scope.
- `C31_INVENTORY.tsv` : fichiers attendus présents/manquants.

Pour vérifier :

```bash
cd "$WORK/Part_III"
DIR=results/analysis/C31_benchmark_paths_audit_v1
sed -n '1,220p' "$DIR/C31_PATH_AUDIT.md"
head -n 25 "$DIR/C31_SCRIPT_PROFILES.tsv"
head -n 30 "$DIR/C31_SEED_CALLS.tsv"
```

Pour créer **une archive unique de retour**, sans écrasement :

```bash
cd "$WORK/Part_III"
python - <<'PY'
from pathlib import Path
import zipfile
root=Path('results/analysis/C31_benchmark_paths_audit_v1')
out=Path('C31_BENCHMARK_PATHS_REPORT_V1_20261016.zip')
if not root.is_dir() or out.exists():
    raise RuntimeError('Audit folder missing or report ZIP already exists')
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.iterdir()):
        if p.is_file(): z.write(p, arcname=p.name)
print('CREATED',out)
PY
```

Puis sur le Mac :

```bash
scp jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/C31_BENCHMARK_PATHS_REPORT_V1_20261016.zip ~/Downloads/
```

Joindre ce rapport au chat pour **confronter les interfaces B9, le chemin classique historique C10/C11 et la politique de seeds standard**. Les chemins PINN-seeded et random-seeded seront programmés de façon explicite dans une campagne ultérieure s'ils n'existent pas encore. L'audit ne prétend pas prouver un graphe d'exécution dynamique ou vérifier des timings : il signale précisément les limites de l'analyse statique.

## Slurm facultatif

```bash
cd "$WORK/Part_III"
JOB=$(sbatch --parsable code/scripts/hpc/C31_BENCHMARK_PATHS_AUDIT_v1.slurm)
echo "AUDIT JOB=$JOB"
squeue -j "$JOB" -o '%.18i %.22j %.2t %.10M %.35R'
sacct -j "$JOB" -X -P --format=JobID,State,ExitCode,Elapsed,MaxRSS
ls -lh results/analysis/C31_benchmark_paths_audit_v1/ 2>/dev/null || true
```

Le script Slurm place ses logs à la racine de `Part_III`, sous les nouveaux noms `C31_PATH_AUDIT_<jobid>.out/.err`. Après exécution :

```bash
ls -ltr C31_PATH_AUDIT_*.out C31_PATH_AUDIT_*.err
tail -n 80 C31_PATH_AUDIT_*.out
tail -n 80 C31_PATH_AUDIT_*.err
```

## Points de méthode non négociables

- Pas de lecture des **valeurs propres du test** pour construire une graine benchmark ; ces labels sont destinés uniquement aux métriques.
- A42 et B9 : checkpoints figés ; aucune mise à jour des poids.
- Shooting classique, PINN-seeded et random-seeded : même solveur, mêmes tolérances, mêmes budgets et mêmes critères de mauvaise branche ; seule l'initialisation varie.
- Temps PINN : seulement **inférence + opérations nécessaires pour livrer la sortie**, jamais entraînement. Temps de chargement checkpoint et cold-start rapportés séparément.
- Deux tâches : `(cr,ci)` et eigenpair `(cr,ci,p(y))`; reconstruire/interpréter les modes de la même manière et sur la même grille.
- Point unique : répétitions contrôlées, p50/p95, warm-up, nombre d'itérations/fonctions évaluées.
- 2 000 points par branche : temps wall-clock global (y compris échecs), throughput, couverture et taux de bonne branche, erreurs sur réussites **accompagnées de la couverture** ; CPU/GPU distincts.

**Important :** ce bundle est uniquement l'audit préparatoire ; il ne prétend pas contenir le benchmark lui-même.
