# C31 — pilote ponctuel, branches A42 et B9 (CPU only)

**Objectif** : vérifier les interfaces réelles et mesurer pour **un point fixe par branche** les quatre chemins : shooting avec une graine déterministe fixe, PINN direct, shooting initialisé par le PINN, et shooting initialisé aléatoirement. Il s'agit d'un **pilote d'implémentation**, pas encore du benchmark final publiable. Aucun modèle n'est réentraîné et aucun fichier d'une campagne antérieure n'est réécrit.

## Sources et définition des configurations

- **A42** : `GlobalKHPINNACoreFactorSpectralV1`, checkpoint `results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt`, SHA256 `d96c4de8f13bbe527963b363ad91d091bf5eef4de700c73b56e15918b2e3adaa`.
- **B9** : le manifeste `C15_FINAL_B_ANCHOR_BUDGET.json` **fige un budget de 9 ancres, pas un checkpoint individuel**. La campagne a **3 seeds** (12345, 23456, 34567). Le pilote emploie **explicitement `B_N009_seed12345_steps10000`**, avec `GlobalKHPINN(branch='B', **ckpt['config'])`; les deux autres seeds devront être traitées dans le benchmark final. Le manifeste ne contient pas de SHA du checkpoint B ; le pilote calcule et trace son SHA à l'exécution.
- Référence *non chronométrée* : index et mode classiques **C11** au point `(Mach,alpha)=(0.6,0.65)` pour chaque branche. Les graines de référence C11 ne sont **jamais** utilisées par les solveurs chronométrés. Le préflight exige que les deux points existent et que leurs fichiers de modes soient présents.
- Côté shooting : `solve_with_fallbacks(Mach,alpha,seed_cr,seed_ci,config,base_flow)` (SciPy `least_squares`, `trf`, pas de RNG interne), puis contrôle indépendant `matching_residual`, `integrate_branch`, `reconstruct_mode`, symétrisation selon parité et `canonicalize` C11.

## Protocole du pilote

- Tout est réalisé sur **CPU** avec PyTorch float64, un seul thread numérique. Ce test **n'est pas** une comparaison GPU ; un pilote GPU séparé précédera les cartes denses.
- Le point est **préfixé**, identique aux deux branches, et non sélectionné selon la précision du PINN.
- PINN pur : 50 répétitions d'inférence spectrale et d'eigenpair complet **après 5 warm-ups**. Temps d'entraînement et de chargement du checkpoint exclus, comme convenu ; temps `p50/p95` mesurés séparément.
- Shooting déterministe **de référence opérationnelle expérimentale** : une graine fixe `(cr,ci)=(0.5,0.1)`. **Ce n'est pas une affirmation que C10/C11 utilisait cette politique**. À distinguer du solveur de référence C11 hors chronométrage.
- PINN-seeded : **même solveur, même tolérances et QC**, graine calculée par `model.eigenvalue`; temps d'inférence des valeurs propres **ajouté** au temps de correction et reconstruction. Si `ci_pred<=0`, le run échoue explicitement (pas de clipping silencieux).
- Random-seeded : 4 essais **indépendants** avec générateur reproductible, `cr ~ U[-0.3,1.3]`, `ci ~ U[0.001,0.4]`. Les essais en échec sont conservés dans le rapport, pas supprimés ni sélectionnés selon la précision.
- Pour les trois shootings : validation par résidu Racine + résidu indépendant + parité + matching + symétrie + phase + amplitude aux bords ; temps `root+reconstruction+QC` compté, même en cas d'échec.
- Précision : valeur propre complexe relative, MAE cr et ci, erreur modale relative L2 invariante par phase et overlap sur `y=0:0.04:15` normalisé en `p(y=1)=1`. Même définition modale que l'audit calibré A42.
- Le rapport distingue réussite numérique et bonne parité. Un shooting convergé sur le **mauvais mode de même parité** peut néanmoins exister : un second filtre comparant aux références **hors chronométrage** sera nécessaire dans l'analyse finale. Le pilote calcule donc séparément `target_eigenpair_match` par comparaison **hors chronométrage** avec la référence C11, sans prétendre que la seule parité suffit à identifier la racine cible.
- **Limite majeure** : une seule graine déterministe contre 4 random trials décrit la variabilité, pas un budget équivalent global. Les cartes de 2 000 points utiliseront des budgets d'évaluations homogènes et incluront les coûts de multi-start/continuation.

## Installation / vérification

Sur le Mac après téléchargement du ZIP :

```bash
scp ~/Downloads/C31_ONEPOINT_BENCHMARK_PILOT_V1_20261016.zip jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

Sur Jean Zay (le chemin absolu se confirme d'abord avec `cd "$WORK/Part_III" && pwd -P`) :

```bash
cd "$WORK/Part_III"
unzip -l C31_ONEPOINT_BENCHMARK_PILOT_V1_20261016.zip
unzip -n C31_ONEPOINT_BENCHMARK_PILOT_V1_20261016.zip
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c31_onepoint_preflight_v1.py --branch both
bash code/scripts/hpc/C31_ONEPOINT_SUBMIT_v1.sh
bash code/scripts/hpc/C31_ONEPOINT_CHECK_v1.sh
```

Les deux jobs sont en partition `cpu_p1` et `fdb@cpu`, avec un walltime de 8 h maximum chacun ; la durée réelle dépend des cas d'échec du shooting. Le script `SUBMIT` effectue un second préflight, protège contre les doubles soumissions et fournit directement les ID et journaux. Il n'est pas nécessaire de demander un GPU pour cette première comparaison *CPU-only*.

Sorties nouvelles : `results/analysis/C31_onepoint_v1/A_seed12345_M0600_a0650.json` et `B_seed12345_M0600_a0650.json`, jamais des chemins anciens. Les fichiers sources originaux A42/B9 et les checkpoints ne sont pas modifiés. La présence d'un résultat de même nom arrête l'opération.

## Diagnostics et collecte

```bash
cd "$WORK/Part_III"
bash code/scripts/hpc/C31_ONEPOINT_CHECK_v1.sh
squeue -u "$USER" | grep -E 'C31_1PT|JOBID' || true
python - <<'PY'
import json
from pathlib import Path
for p in sorted(Path('results/analysis/C31_onepoint_v1').glob('*_M0600_a0650.json')):
 d=json.loads(p.read_text())
 print('\n',d['branch'],d['seed'])
 for name,method in d['methods'].items():
  print(name, 'trials=',method.get('n_trials',method.get('n_repetitions')),
        'success=',method.get('n_success',method.get('success')),
        't50=',method.get('full_time_p50_s'),
        'accuracy=',method.get('accuracy'))
PY
```

**Important** : les résultats qui échouent aux contrôles numériques ne doivent pas être traités comme des prédictions valides dans un tableau de précision. Il faut ensuite décider des politiques de relance, de l'analyse de la mauvaise branche spectrale et du GPU batché avant la campagne dense.

Synthèse compacte après les deux jobs :

```bash
python code/scripts/analysis/c31_onepoint_summary_v1.py
```

Le résultat comporte aussi un champ `target_eigenpair_match` déterminé **après le chronométrage**, en comparant à la référence C11 (`|c-c_ref|<1e-5` et L2 modal `<7%`). Ceci distingue numériquement une racine admissible de la **bonne valeur propre cible**, y compris si deux racines partagent la même parité. Les chiffres du pilote ne seront pas transformés en résultats d'article tant que les budgets de multi-start et les chemins de carte ne sont pas fixés.
