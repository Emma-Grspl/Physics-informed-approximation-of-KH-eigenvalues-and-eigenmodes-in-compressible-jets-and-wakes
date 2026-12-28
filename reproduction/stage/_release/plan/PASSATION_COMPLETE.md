# PASSATION SCIENTIFIQUE ET TECHNIQUE — PART III / KELVIN–HELMHOLTZ

**État au 14 décembre 2026, fin de conversation.** Document destiné à être joint à un nouveau chat. Les sections 1–17 priment sur l'annexe historique du 24 novembre. Les chiffres définitifs sont ceux de C54 V2, pas ceux des anciennes banques V55 ou des benchmarks provisoires.

## 1. Point de reprise immédiat — impératif

Je suis doctorante et je travaille sur les PINNs pour les instabilités hydrodynamiques compressibles. Cette conversation concerne **exclusivement Part III, les branches A et B du jet de Bickley/wake**. Ne pas traiter CGL ni les atlas KH subsoniques/supersoniques des autres parties, même si leurs noms apparaissent dans le prompt du terminal.

**La phase de calcul scientifique est terminée.** Les entraînements des modèles principaux A27 et B46, le replay canonique B50, les campagnes de shooting sur trois seeds, la banque de référence C52, la certification C53 et le scoring C54 V2 ont été exécutés. Aucun nouvel entraînement, aucun nouveau shooting et aucune modification des labels ne sont demandés. Il ne faut pas rouvrir les expériences anciennes simplement pour atteindre un seuil plus avantageux.

Résultats directs définitifs sur C52 :

| Modèle | Ancres classiques complètes | Réussites sur 6000 | Moyenne | Écart-type inter-seeds (pp) | Toutes seeds ≥99 % ? |
|---|---:|---:|---:|---:|---|
| A27 | 27 | 5999 | 99,983333 % | 0,028868 | Oui |
| B46 | 46 | 5962 | 99,366667 % | 0,450925 | Non |
| B50 | 50 | 5969 | 99,483333 % | 0,678847 | Non |

B46 est le choix recommandé comme modèle principal B (budget inférieur, meilleure performance minimale et moindre dispersion que B50). B50 reste une comparaison d'ablation et doit conserver la qualification DEVELOPMENT_NOT_BLIND. Ne pas présenter B46/B50 comme des modèles ayant tous leurs seeds au-dessus de 99 %.

**Nous sommes dans la phase de rangement et de validation pré-freeze, pas dans la phase d'optimisation.** L'ordre demandé par l'utilisatrice est : vérifier toutes les dépendances et l'intégrité, ranger correctement Jean Zay, réaliser un gros nettoyage, puis ranger le dépôt local et générer les assets de l'article.

Dernière étape réalisée : le fichier `PartIII_FULL_AUDIT_20261214_153714.tar.gz` a été fourni et examiné. Il contient l'inventaire cryptographique complet de WORK et la réconciliation. Les 130 blocages canoniques CORE_MODEL ont tous été retrouvés par contenu SHA256 exact (109 empreintes distinctes). Il reste à vérifier les archives historiques existantes et à prouver la reproductibilité du futur dépôt autonome. **Aucune suppression n'est encore autorisée par cet audit.** Le dernier script proposé est `partiii_archive_reconciliation_v1.py` ; le rapport de son exécution n'a pas encore été examiné dans cette conversation. Si l'utilisatrice joint le rapport d'audit des archives, commencer par le lire et non par lui faire répéter l'audit de 56 minutes.

Contrainte explicite : l'utilisatrice ne veut pas transférer massivement de nouvelles archives sur STORE ; elle veut supprimer ce qui ne sert pas directement à l'article après validation. Les archives historiques déjà présentes peuvent être lues/vérifiées sans les extraire sur WORK. Ne pas confondre preuve d'une copie identique et autorisation de suppression.

## 2. Environnement informatique et conventions

Sur Jean Zay :

```bash
cd "$WORK/Part_III"
# racine absolue historique :
# /lustre/fswork/projects/rech/fdb/usv13rn/Part_III
ROOT="$WORK/Part_III"
RUN="$ROOT/results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1"
LEARN="$ROOT/results/learning/global_pinn"
ANA="$ROOT/results/analysis"
```

Mac : alias SSH `jeanzay`, fichiers téléchargés dans `~/Downloads`, dossiers de travail dans `~/Documents`. Terminal macOS généralement zsh ; utiliser `bash <<'BASH' ... BASH` pour les blocs Bash complexes. Sur JZ, les commandes doivent être exactes et directement copiables. Pour les gros scripts, fournir un fichier versionné téléchargeable, son SHA256, puis `scp` et un bloc de lancement.

Environnement de calcul historique : `module load pytorch-gpu/py3/2.1.1` (Python 3.11.5, CUDA 11.8.0). Pour CPU : `CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONDONTWRITEBYTECODE=1`. Respecter le PYTHONPATH requis par le worker : certains workers isolés demandent `unset PYTHONPATH` et `python -I -B`, d'autres explicitement `PYTHONPATH="$PWD:$PWD/code/src"`. Ne pas changer leur configuration par habitude.

Slurm CPU : `--partition=cpu_p1 --account=fdb@cpu --nodes=1 --ntasks=1 --cpus-per-task=1 --hint=nomultithread`. Jean Zay a déjà rejeté les options `--mem`, `--mem-per-cpu`, `--mem-per-gpu` : ne pas les ajouter. Récupérer les job IDs dans les fichiers de logs plutôt que les inventer. Les scripts doivent s'arrêter proprement si une empreinte, une dépendance ou un préflight échoue. Utiliser `set -euo pipefail` et chemins explicites ; ne jamais employer une variable Bash `RANDOM` pour un chemin, car c'est une variable spéciale du shell. `squeue -j JOB` peut renvoyer `Invalid job id specified` quand le job est terminé ; ne pas interpréter automatiquement cela comme un échec ni interrompre un script de reprise pour cette seule raison. Vérifier également `sacct`, les chunks effectivement validés, les manifestes et les fichiers de sortie.

Principales familles de dossiers existantes : `Branche_A`, `Branche_B`, `Commun`, `assets/anchors`, `assets/configs`, `assets/manifests`, `classical_ref/{spectral,modal,validation}`, `code/{models,src,scripts}`, `results/learning/global_pinn`, `results/analysis`, `docs/experiments/legacy_readmes`, `operations/{submit,status}`, `housekeeping/inventories`. Une partie du code de lancement canonique C47–C54 est dans `$HOME` et non dans le dépôt. Le futur dépôt autonome devra les inclure et résoudre les chemins historiques correctement.

## 3. Problème scientifique et règles de budget

Part III : jet de Bickley `U_J(y)=sech²(y)` et profil complémentaire wake `U_W(y)=1−sech²(y)`. Paramètres `M` (Mach) et `alpha` (nombre d'onde), vitesse de phase complexe `c=cr+i ci`, croissance temporelle `omega_i=alpha ci`. Nomenclature historique du dépôt : A impaire, B paire, pour la pression. Les réseaux prédisent le spectre et les modes complexes de pression `p(y)` ainsi que leur dérivée `q=dp/dy` (directement par autodifférentiation pour les PINNs ; intégration classique pour les sorties certifiées). Vérifier les conventions exactes dans les sources, notamment parité, normalisation et profil utilisé ; ne pas déduire une formulation d'une autre partie de l'article.

L'utilisatrice impose un budget de supervision classique strict : chaque ancre est une coordonnée `(M,alpha)` associée à une valeur propre complexe complète et un mode complet. EXACTEMENT les mêmes coordonnées pour la supervision spectrale et modale. Aucune ancre exclusivement spectrale ajoutée dans les gradients, distillations ou garde-fous de mise à jour. Collocations physiques sans labels autorisées. Les anciens essais B35–B40 ont utilisé 128 références spectrales TRAIN supplémentaires ; ils ne peuvent pas servir de preuve d'une chaîne strictement à budget égal sans qualification. Vérifier la filiation complète des poids parents, y compris les pretrains, pas seulement la configuration finale. Pas de labels REF2000 dans les gradients ni dans un choix de racine à l'aveugle.

L'objectif d'origine était ≥99 % de réussite conjointe spectrale et modale pour chaque seed. Cela correspond à 1980/2000 ; strictement >99 % correspond à 1981/2000. Le critère principal final est `fd4_exactref_joint` sur la banque native C52. Les variantes historiques, natives, native32, grid241 et storedq exactref sont des diagnostics distincts. Ne pas mélanger le critère spectral relatif complexe historique de 2 %, les anciennes métriques modales et les seuils harmonisés finaux : reprendre les fonctions exactes de `c54_final_scoring_v2.py` et `code/scripts/analysis/c31_harmonized_metrics_fix1.py` avant rédaction des équations. L'audit A27 a notamment contrôlé les métriques `p_rel`, `p_overlap`, `q_overlap_fd4`, `q_overlap_ad`, `q_rel_ad` et les seuils modaux p_rel≤0,35, p_overlap≥0,9, q_overlap≥0,8. Ne pas inventer les détails de normalisation et les critères spectraux du code final.

**Point crucial de méthodologie** : indépendance du solveur de référence ≠ indépendance statistique vis-à-vis du développement des modèles. V55 et les mêmes géométries ont servi à des décisions de développement. C52 valide de manière plus rigoureuse les références, mais ne rend pas rétroactivement ces coordonnées un test aveugle. Le raccord de B autour de M=1–1,25 est renseigné par les références de développement (`development_ref_informed=true`, `MACH_SMOOTHSTEP_CI_ONLY`). Documenter cette limite. B50 est explicitement `DEVELOPMENT_NOT_BLIND` ; vérifier l'étiquette exacte des autres modèles et ne pas revendiquer une généralisation aveugle que les preuves ne supportent pas.

## 4. Historique des modèles — de C30/J42 à C46

L'annexe contient la passation du 24 novembre et les campagnes V46–V68/B35–B38. À cette époque A42 atteignait 1997/2000 (99,85 %) sur V55 et B34 1545/2000 (77,25 %). A42 provenait de 30 ancres augmentées de 12, avec 2000 étapes conjointes. B34 souffrait surtout d'imprécision spectrale malgré des modes bien reconstruits. Les audits V61/V62 ont montré des échecs même aux ancres. B35–B38 ont testé les corrections spectrales, PCGrad, distillation et garde-fous ; B38 FIX1 n'a accepté aucune mise à jour après le checkpoint B37-V3, notamment à cause de la protection des 128 points extra spectraux. Ne pas repartir de ces modèles : ce sont des états historiques.

Après ce diagnostic, le protocole a évolué vers des ancres complètes et des experts locaux. B42 est parti d'une chaîne stricte B34 + 8 nouvelles ancres classiques complètes (ne pas utiliser B39/B40 comme parents stricts). Campagnes : `C31_B42_CLASSICAL_8_NEW_ANCHORS_V1`, `C31_B42_CLASSICAL_REFINEMENT_V2`, `C31_B42_STRICT_JOINT_V1`, `C31_B42_SUPERVISED_CURRICULUM_V1`, `C31_B42_LBFGS_CAPACITY_V1`, `C31_B42_FEASIBILITY_V1`, `C31_B42_ATLAS_C2_V1`, `C31_B42_ATLAS_C2_PHYSICS_V1`, `C31_B42_C2_FULL_SEED_ROBUSTNESS_V1`, `C31_B42_C2_MODAL_REFINEMENT_V1`. Le split C2 B42 avec cut 0,10 utilisait 19 et 23 ancres possédées par les experts et 6 partagées (GIDs 8981, 9124, 9157, 4530, 4537, 8503), sur 42 coordonnées uniques ; audit spectral=42, modal=42, EXTRA_SPECTRAL=0, PHYS=4201. Conserver les définitions de partition et le traitement des ancres partagées. Une ancre partagée ne compte pas deux fois dans le budget physique de références uniques.

Les premières ablations B à budget réduit sont `C31_B_C2_N_ABLATION_V1` et `C31_B_C2_N_ABLATION_FINE_V1`. Elles ont été archivées historiquement sur STORE, à ne pas confondre avec l'ablation canonique C46. Les essais C32 ont harmonisé la base modale, les métriques et exploré les têtes spectrales, SVD, modèles joints et contraintes physiques. C33 a construit la famille A stricte, finalement A27 sur 3 seeds. C34 a densifié l'atlas B à 46/50 ancres et certifié de nouvelles ancres. C35/C36 : têtes contraintes et hard trust ; C37 : curriculum B0 from scratch, linear/log ; C38 : diagnostic scratch rejeté ; C39 : residual tail ; C40 : tail diagnostic ; C41 : refinements B0/B1, spatial adapter, trust radius, sensibilité, overlap et local ci. Les essais non retenus sont des diagnostics, pas des modèles finaux. C42/C43 : ablations et récupération stricte. Les numéros internes et l'ordre exact des sous-phases doivent être lus dans les scripts et manifests, non reconstruits par intuition.

B50 canonique a été rejoué avec trois seeds dans `B_CANONICAL_N050_REPLAY_V1`, indépendamment des homonymes expérimentaux à la racine. C46 a évalué les budgets N042 à N046, avec essais N030/N050 et étapes de pretrain, reconstruction des parents, replay local isolé, évaluation. L'assemblage est `C46_B_CANONICAL_BUDGET_ABLATION_V1` à la fois dans learning et analysis. Les parents sont propres à chaque seed et au budget. Les campagnes N42–N44 ont des échecs de garde-fous pour seed34567 ; N45 et N46 ont trois évaluations. N43 par exemple : seed12345 1979/2000 (98,95 %), seed54321 1986/2000 (99,3 %) sur ancien critère, seed34567 échec B0 admissibility avant overlap. Au meilleur step2000 : ratio holdout 2,163727847..., 0/9 candidats admissibles. Ce n'est pas un crash GPU à corriger en relâchant le garde-fou. N43 ne peut pas être déclaré robuste à 3 seeds. Garder les rapports des échecs et les métriques de budget, même si on retire les milliers de poids intermédiaires. Les évaluations B46/B50 finales doivent être reconsidérées à la lumière du scoring harmonisé C54, pas du taux V55.

## 5. Identité des neuf modèles directs

Seeds A27 = 12345, 23456, 34567 ; seeds B46/B50 = 12345, 34567, 54321. Les trois seeds du shooting aléatoire sont différentes : 20261126, 20261127, 20261128. Ne jamais associer arbitrairement ces seeds aux seeds de training ; comparer les coordonnées et les distributions de façon adéquate.

Chemins relatifs à `$WORK/Part_III`. Les identités ci-dessous sont extraites du rapport `DEPENDENCIES.csv` et `RESOLVED_CORE.csv` du 14 décembre (pas des noms de fichiers seuls). Pour B46/B50, `03_Nxx_ISOLATED/Part_III` est la racine d'exécution de certaines dépendances. Les candidats `C41_*` à la racine peuvent être d'autres générations.

### A27 / seed 12345

- Checkpoint : `results/learning/global_pinn/C33_A_STRICT_CURRICULUM_V2/N027_seed12345/CANDIDATE.pt`
- SHA256 : `6e62ab18ff1d1ab6b46ee235c903b47e11bb0303860ffb03b75945b710ef6b4a`

### A27 / seed 23456

- Checkpoint : `results/learning/global_pinn/C33_A_STRICT_CURRICULUM_V2/N027_seed23456/CANDIDATE.pt`
- SHA256 : `f53d7db57b87f57048fd2763632404fe766e5692f6d1118fc218786866663c31`

### A27 / seed 34567

- Checkpoint : `results/learning/global_pinn/C33_A_STRICT_CURRICULUM_V2/N027_seed34567/CANDIDATE.pt`
- SHA256 : `46c9bcd47e7cd60f2369ed4e045d407043b1a38cccc61643b3fff16f47b4c7db`

### B46 / seed 12345

- Checkpoint : `results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed12345/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed12345/CANDIDATE.pt`
- SHA256 : `6b36d7d19c9542fefbbccb734e74f916a6119a943798ae218f13a941400a2f8d`

### B46 / seed 34567

- Checkpoint : `results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed34567/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed34567/CANDIDATE.pt`
- SHA256 : `b51801389b5d38e7fcc2b67f2b25a99db92b75132009f27bc801d7c7b105cbda`

### B46 / seed 54321

- Checkpoint : `results/learning/global_pinn/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/seed54321/03_N46_ISOLATED/Part_III/results/learning/global_pinn/C41_B46_B1_LOCAL_CI_V1/N046_seed54321/CANDIDATE.pt`
- SHA256 : `062ed86f968273ad752f0912d8515ccd99e7dce629b62d678ccab7b6515965ff`

### B50 / seed 12345

- Checkpoint : `results/learning/global_pinn/B_CANONICAL_N050_REPLAY_V1/seed12345/03_N50_ISOLATED/Part_III/results/learning/global_pinn/C41_B50_B1_LOCAL_CI_V1/N050_seed12345/CANDIDATE.pt`
- SHA256 : `852bc1e5b330365eef4022b014dc99dfa959e252199641d550bb50d205e0379b`

### B50 / seed 34567

- Checkpoint : `results/learning/global_pinn/B_CANONICAL_N050_REPLAY_V1/seed34567/03_N50_ISOLATED/Part_III/results/learning/global_pinn/C41_B50_B1_LOCAL_CI_V1/N050_seed34567/CANDIDATE.pt`
- SHA256 : `37b38f432c31adff9d1b0b7e26cc99d3accb5d1ac9159d2572b071ee73a70ef1`

### B50 / seed 54321

- Checkpoint : `results/learning/global_pinn/B_CANONICAL_N050_REPLAY_V1/seed54321/03_N50_ISOLATED/Part_III/results/learning/global_pinn/C41_B50_B1_LOCAL_CI_V1/N050_seed54321/CANDIDATE.pt`
- SHA256 : `7135192e666ccd16db7db02a31d6eb99a5f833c50e882a45a7c2cdbae76e4a13`

Les évaluations A27 se trouvent dans `results/analysis/C33_A_STRICT_CURRICULUM_V2/N027_seed*/`; B46 dans `results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed*/`; B50 dans `results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1/N050_seed*/`. Conserver rapports `_REPORT.json`, manifestes et fichiers d'évaluation. Les A27 ont aussi des `PRE_C32.pt` et des parents historiques C18 ; les symlinks `C18_checkpoint_stage` pointent vers `C18_strict_train`. La liste finale des neuf checkpoints ci-dessus ne suffit donc PAS pour reproduire les entraînements : conserver les parents, partitions, ancres, configurations, scripts et provenance nécessaires, ou une preuve démontrant qu'ils ne sont plus requis pour le périmètre choisi. Pour les chemins historiques, la table de réconciliation donne les empreintes exactes ; ne pas écraser les fichiers homonymes ni réécrire les manifestes historiques.

## 6. C47 : benchmarks complets de shooting

Base : `$RUN`.

Trois méthodes de shooting, chacune 2 branches × 3 seeds × 2000 points = 12000 tentatives. Chaque campagne a 240 chunks (40 × 50 points pour chacune des 6 configurations). Pilot : tâches 0,40,80,120,160,200 ; full : 234 chunks complémentaires ; inclure les pilots dans la couverture totale. Trois campagnes = 36000 tentatives distinctes. Les sorties historiques ne sont pas modifiées par la certification ultérieure. Aucun choix de racine ne doit utiliser les labels de la banque d'évaluation.

- `RANDOM/` + `RANDOM_LOGS/` : shooting initialisation uniforme. Jobs pilot 1547921 (6/6), full 1553903 (234/234). Résultats bruts 240/240.
- `PINN_SEEDED/` + `PINN_LOGS/` : shooting initialisé par les prédictions spectrales des PINNs A27 et B46 figés. Pilot 1554236 (6/6), full 1609265 (233 terminés, tâche 89 failed), retry 1612593_89 COMPLETED. Les 240 chunks sont finalement présents et validés, pas de recalcul des 239 réussis.
- `RANDOM_LOGUNIFORM_V1/` + `RANDOM_LOGUNIFORM_LOGS/` : variante log-uniforme ajoutée pour comparer le choix de l'initialisation. Pilot 1619570 (6/6), full 1622348. Incident quota/launch : tâche 33 held, puis reprise réussie ; 60 autres tâches relancées. Dernier état 240/240, 12000 points. Le faible taux de convergence du pilote n'était pas un motif de rejet, le pilote vérifiait structure et RNG, pas un taux minimal de réussite.

Les trois méthodes disposent de `PROTOCOL.json`, `PILOT_GATE.json`, `inputs/`, `chunks/*/MANIFEST.json` et données brutes par chunk. Ne pas supprimer les chunks avant de disposer d'une représentation compacte qui conserve exactement les résultats, modes, décisions, paramètres, temps et provenance (et permette leur reconstruction). Les logs `ROOTS`, `MODES`, `QC` étaient des diagnostics numériques, pas le taux final de succès physique.

Résultats bruts avant certification/scoring (roots / QC numérique, 2000 points par seed) :

| Méthode | A seed1 | A seed2 | A seed3 | B seed1 | B seed2 | B seed3 |
|---|---|---|---|---|---|---|
| Random uniforme | 179/141 | 177/140 | 180/145 | 174/8 | 184/4 | 148/3 |
| PINN-seeded | 2000/1913 | 1999/1912 | 2000/1913 | 1990/312 | 1988/307 | 1991/305 |
| Random log-uniforme | 101/73 | 106/76 | 91/70 | 150/21 | 152/17 | 143/23 |

Les modes reconstruits étaient en nombre égal aux roots dans ces rapports. La faible QC B ancienne a motivé l'harmonisation, non la conclusion que presque tous les shootings B sont physiquement faux.

`FINAL_SCORE_V1` est l'ancien scoring historique ; `DIRECT_TIMING_V1` est le benchmark d'inférence CPU A27/B46, job 1615927 COMPLETED, 2min43, 12000 prédictions. Mesure ponctuelle, même grille native demi-domaine que le shooting, pression normalisée à y=1, chargement, warmup, validation, écritures et scoring FD4 exclus. CPU Intel Xeon Gold 6248 2,50GHz, 1 thread Torch et 1 interop, affinité [4,44]. Pas de benchmark dédié B50. Le fichier `SHOOTING_TO_DIRECT_RATIOS.csv` compare des temps par tentative. `RANDOM_LOGUNIFORM_SCORE_V1` conserve le scoring historique de la variante log-uniforme.

## 7. Pourquoi C48–C52 ont été nécessaires : validation classique

Lors de la comparaison avec la littérature sur le profil `U(y)=tanh(y)`, l'utilisatrice a demandé de vérifier la cohérence des méthodes numériques, non de confondre les profils physiques. La référence V55 était une banque QC provisoire, pas une preuve globale de suivi de branche. Il fallait distinguer convergence de Newton, bon mode/parité, continuité paramétrique, précision de racine, précision modale et convergence en taille de domaine/tolérances.

C48 : `C48_HARMONIZATION_V1` a recalculé des métriques communes (36000 enregistrements + 12000 replay direct) sans entraînement/shooting. Pilotes pression indépendante et matching : `C48_INDEPENDENT_PRESSURE_PILOT_V1`, `C48_PRESSURE_MATCHING_PILOT_V2`. `C48_REFERENCE_MATCHING_AUDIT_V1` vérifie les 4000 références V55 par matching de pression. Le job 1627726 avait 195 chunks attendus ; il a été finalisé. Les résultats distinguent ORIGINAL_AND_SMALL_REFINEMENT, SMALL_REFINEMENT_ONLY, MATERIAL_REFINEMENT, et les cas nécessitant revue. `C48_REFERENCE_NEUTRAL_CONTOUR_V1` et `C48_REFERENCE_REAL_AXIS_V1` ont examiné les 50 cas difficiles ; sur real-axis, 50/50 tight real PASS, D40/R40 base 27/21 seulement, D40/R40 tight 50/50, D60/D80 tight 50/50 ; 8 CONTOUR_AND_REAL_PASS et 42 CONTOUR_ONLY, tous finalement tight-real. Ce sont des contrôles locaux, pas une certification globale de branche.

C49 : continuation pilote à deux chemins sur 50 cas (A 6 pass + 2 review ; B 42 pass). `C49_CONTINUATION_REPAIR_V2` a réparé les deux cas A `sample_id=266,567`, job 1688440, 2/2 pass. Drifts inter-chemins respectifs 4,3811e−14 et 3,6950e−15. Status `CONDITIONAL_REPAIR_NOT_GLOBAL_BRANCH_CERTIFICATION`. Pas de suppression des cas difficiles ou des échecs de première tentative.

C50 : `C50_INDEPENDENT_ROOT_AUDIT_V1`, 46 cas : 32 cold A et 12 cold B `INDEPENDENT_LOCAL_PASS`, 1 neutral A et 1 neutral B `NEUTRAL_LIMIT_TREND_PASS`. Vérifie les racines locales indépendantes et la tendance vers la limite analytique neutre, plutôt que de présumer que toute racine obtenue par V55 est la bonne branche. Provenance : archives C9 `C31_C9_ORIGIN_SOURCES_V1_20261019.zip`, `C31_C9_ORIGIN_AUDIT_V1_20261019.json`, C10E/C11, géométrie et routes V9, base classique SQLite compact. Chemins à préserver : `results/analysis/C31_independent4000_v9/FROZEN_OFFGRID_COORDINATES_V9.csv`, `FROZEN_OFFGRID_MANIFEST_V9.json`, `FROZEN_CONTINUATION_ROUTES_V9.csv` ; `results/analysis/C31_independent4000_COMPACT_v1/c31_results.sqlite`. Ne pas inventer les seeds classiques ; les lire dans le worker historique.

C51 : `C51_ROOTED_CONTINUATION_V1`, continuation enracinée en vagues dépendantes. 17 vagues W0–W16, 343 chunks, 4042 cas (4000 références + 42 waypoints : 31 A, 11 B). Un incident de quota a fait échouer `1691574_37` et bloqué W2 `1691576` via DependencyNeverSatisfied. Après validation scientifique des 48 chunks W0/W1 (y compris les fichiers du task Slurm failed), la dépendance W2 a été retirée sans nouvelle soumission et sans recomputation. Résultat final : 343/343 chunks, 2000 A + 2000 B + 42 waypoints `ROOTED_TWO_PATH_PASS`, `C51_REVIEW []`, `C51_COMPLETE 4042`. Les deux chemins ne sont pas toujours deux parents distincts : pour A, 1930/2000 distincts et 70 non distincts (rapport exhaustif). Ne pas surinterpréter la notion de certification comme une preuve mathématique absolue ou une preuve d'exhaustivité de toutes les racines possibles. Les labels sont validés numériquement sur les coordonnées retenues. Source : log `Markdown collé(20261212-103229).md`.

C52 : `C52_NATIVE_REFERENCE_BANK_V1`, génération de modes natifs sur racines C51 figées, 160 chunks, 4000/4000 `FIXED_C51_NATIVE_PASS`, `C52_REVIEW []`. Projection au centre uniquement de la composante interdite par parité après validation du résidu brut. C52 est désormais la banque de scoring définitive. Les références V55 restent utiles pour la provenance et le replay historique, pas comme labels finaux. Sous-dossier `$RUN/C52_NATIVE_REFERENCE_BANK_V1/BANK/` :

| Fichier | SHA256 |
|---|---|
| `MANIFEST.json` | `b17b3c0ab51a7c53c6c5efa1c539b4bf4153b1d66be0994c2cdc5d67f79cc46d` |
| `DIAGNOSTICS.json` | `02953de596c680313728f143baefca862d0dc6762d0c5294ca92461741c59765` |
| `MODES_A_2000.npz` | `175706402ebd3849e4f845ca041bde1198d2ec183acbf9ff942bb409835b1665` |
| `MODES_B_2000.npz` | `87eba510cbd1912a03afb3be45e38580d15b04d2996db966ea1dc2601b14d394` |
| `SPECTRUM.csv` | `d240a75d0275c78d17a84d13b01bc8678deaa63013c54802ef42de7a49b0ef93` |

Limite historique importante : 15 points extrêmement difficiles avaient été remplacés dans V54 avant assemblage V55. Les coordonnées sont documentées et conservées dans la géométrie finale. Ne pas cacher cette opération ni présenter les 4000 points comme un échantillon entièrement inchangé depuis V46.

## 8. C53 : certification label-blind des 36000 shootings

`$RUN/C53_SHOOTING_CERTIFICATION_V1/FINAL/` ; 360/360 chunks, 36000 tentatives. `reference_labels_read=false`, statut `LABEL_BLIND_SHOOTING_CERTIFICATION_NOT_REFERENCE_SCORING`. Ce n'est pas un rescore C52 et ce n'est pas une nouvelle campagne de root search aléatoire. La certification intervient sur les racines historiques, avec raffinement local lorsque nécessaire et documenté ; les cas sans racine historique ou mauvaise parité restent des échecs. Les cas non certifiés restent visibles. Trois pipelines comparés ensuite par C54 : `original` (sortie historique), `original_certified` (uniquement sorties originales passant la certification sans correction), `augmented` (originaux certifiés + corrections certifiées). Pour le temps augmenté, inclure le coût de certification et de raffinement.

| Méthode / branche | NO_HISTORICAL_ROOT | HISTORICAL_PARITY_REJECT | ORIGINAL_CERTIFIED | REFINED_CERTIFIED | REVIEW_CONTOUR |
|---|---:|---:|---:|---:|---:|
| PINN_SEEDED A | 1 | 0 | 5996 | 3 | 0 |
| PINN_SEEDED B | 31 | 0 | 3639 | 2291 | 39 |
| RANDOM A | 5464 | 100 | 436 | 0 | 0 |
| RANDOM B | 5494 | 200 | 279 | 27 | 0 |
| RANDOM_LOGUNIFORM_V1 A | 5702 | 73 | 225 | 0 | 0 |
| RANDOM_LOGUNIFORM_V1 B | 5555 | 83 | 257 | 103 | 2 |

41 cas REVIEW_CONTOUR, tous liés à des échecs Newton line search, principalement dans les zones B à Mach élevé. Les 2291 corrections B seeded ont une amplitude médiane 2,4411704e−7, p95 4,0275758e−6, max 9,6112212e−6 ; 526 ≤1e−7 et 1765 >1e−7. A seeded : 3 corrections, toutes ≈8,1788e−9. Random B : 27 corrections, médiane 1,6308e−7 ; random log B : 103 corrections, médiane 1,5911e−7. Garder les 41 échecs comme résultat scientifique ; ne pas relancer uniquement pour améliorer le taux.

SHA manifest : `67eb757f516d9af1497f8356e08af4e335dbfac94c99a113ef9b8534291c90b9`. `RESULTS.jsonl` = `c2ae9d5805d99007643027b1158a273866b709cbbb4f5b1a0d9910ac061c8fac` ; `SUMMARY.csv` = `6959ec6500fe677200bf4c2d9f5351124944d7ce8b247aa012e9a85bd8f5b3d6` ; `PLAN.json` = `2f50a1b710f49b161c00e846f28e4f4cfc633a725480bf4d976588c460960456`.

## 9. C54 : résolution A27, scoring définitif et audit

C54 V1 a été bloqué au préflight par `NO_SEALED_RAW_DIRECT_MODE` sur les trois A27. Le code historique A27 enregistrait les métriques sans sauvegarder les modes bruts scellés dans `PREDICTIONS.npz`. Les six B46/B50 avaient déjà des sorties brutes p et q validées. Il ne fallait pas réentraîner A27.

C54 V2 utilise `code/scripts/analysis/c32_anchor_audit_v1.py` et sa fonction `predict()` d'origine : replay de 6000 prédictions A27 à partir des checkpoints figés, sur les mêmes géométries. 751 points du domaine complet, p et q AD. Vérification du spectre scellé C47, du spectre dans l'ancien pointwise et le timing, des conditions de jauge et de parité. Comparaison a posteriori avec les références V55 pour reproduire les métriques anciennes, sans utiliser les labels pour générer les prédictions. Sur les trois seeds, les écarts maximaux des cinq métriques contrôlées `p_rel,p_overlap,q_overlap_fd4,q_overlap_ad,q_rel_ad` sont exactement 0.0, les classifications historiques reproduites exactement. Pas de nouvel entraînement ni de nouveau shooting. Dossier `$RUN/C54_A27_DIRECT_REPLAY_V1`, trois `A_<seed>_PREDICTIONS.npz`, manifeste `d2073915dfd909da5d9d679f4261aa61ec25ec9858136a16ccc2edbf53591d13`.

Job 1851350 `C54_FINAL_V2`, COMPLETED 0:0, 00:06:54. `C54_PREFLIGHT_PASS` sur 9 modèles × 2000. `C54_COMPLETE 126000`, `C54_PIPELINE_COMPLETE`, `NO_TRAINING`, `NO_ROOT_SEARCH`, `NO_DELETION`. Décomposition 18000 direct + 3 pipelines × 36000 shootings historiques. Il s'agit de 126000 lignes de scoring, pas de 126000 simulations indépendantes. Les 3 pipelines utilisent les mêmes tentatives. 63 groupes de 2000, pas de doublon par `(method,branch,budget,seed,pipeline,sample_id)`. L'audit final du 14 décembre a affiché `COMPLETE_COVERAGE_PASS` et `C54_FINAL_AUDIT_PASS`.

Sorties canoniques : `$RUN/C54_FINAL_SCORING_V2/{MANIFEST.json,POINTWISE.csv,PER_SEED.csv,POOLED.csv,SHOOTING_DIAGNOSTICS.csv}`. SHA du manifeste `db4346af3150748976ed90cf79fefe4f4178ceeaa5f74ad6ab93f3638575951f`. Le script de scoring V2 est `$HOME/c54_final_scoring_v2.py`, SHA `8b40f0dde1909acdfcb1e98b52d4969615b16517c0ba052b9c59d8dac639a9ac`. Le log exhaustif de l'audit final est `Markdown collé(20261214-104501).md` (fichier de cette conversation). Lire directement les CSV et les fonctions avant de publier des formules ou valeurs non reprises ici.

## 10. C54 : résultats finaux pour l'article

Critère principal : `fd4_exactref_joint`, comparabilité des trois méthodes et des deux branches, mêmes références C52. Moyennes et écarts-types sur trois seeds, écart-type en points de pourcentage (échantillonnal ddof=1). Les tentatives infructueuses restent dans le dénominateur 2000 par seed.

| Méthode | Branche/budget | Pipeline | Succès /6000 | Moyenne % | Std pp |
|---|---|---|---:|---:|---:|
| DIRECT | A27 | direct | 5999 | 99,983333 | 0,028868 |
| DIRECT | B46 | direct | 5962 | 99,366667 | 0,450925 |
| DIRECT | B50 | direct | 5969 | 99,483333 | 0,678847 |
| PINN_SEEDED | A27 | original | 5999 | 99,983333 | 0,028868 |
| PINN_SEEDED | A27 | original_certified | 5996 | 99,933333 | 0,028868 |
| PINN_SEEDED | A27 | augmented | 5999 | 99,983333 | 0,028868 |
| PINN_SEEDED | B46 | original | 5969 | 99,483333 | 0,076376 |
| PINN_SEEDED | B46 | original_certified | 3639 | 60,650000 | 0,304138 |
| PINN_SEEDED | B46 | augmented | 5930 | 98,833333 | 0,275379 |
| RANDOM | A | original | 436 | 7,266667 | 0,208167 |
| RANDOM | A | original_certified | 436 | 7,266667 | 0,208167 |
| RANDOM | A | augmented | 436 | 7,266667 | 0,208167 |
| RANDOM | B | original | 306 | 5,100000 | 0,769740 |
| RANDOM | B | original_certified | 279 | 4,650000 | 0,854400 |
| RANDOM | B | augmented | 306 | 5,100000 | 0,769740 |
| RANDOM_LOGUNIFORM_V1 | A | original | 225 | 3,750000 | 0,132288 |
| RANDOM_LOGUNIFORM_V1 | A | original_certified | 225 | 3,750000 | 0,132288 |
| RANDOM_LOGUNIFORM_V1 | A | augmented | 225 | 3,750000 | 0,132288 |
| RANDOM_LOGUNIFORM_V1 | B | original | 362 | 6,033333 | 0,189297 |
| RANDOM_LOGUNIFORM_V1 | B | original_certified | 257 | 4,283333 | 0,583809 |
| RANDOM_LOGUNIFORM_V1 | B | augmented | 360 | 6,000000 | 0,217945 |

Résultats directs par seed et changement entre historique V55 et C52 :

| Modèle | Seed | Historique | C52 | C52 % |
|---|---:|---:|---:|---:|
| A27 | 12345 | 1997 | 2000 | 100 |
| A27 | 23456 | 2000 | 2000 | 100 |
| A27 | 34567 | 1998 | 1999 | 99,95 |
| B46 | 12345 | 1981 | 1978 | 98,90 |
| B46 | 34567 | 1988 | 1988 | 99,40 |
| B46 | 54321 | 1996 | 1996 | 99,80 |
| B50 | 12345 | 1998 | 1974 | 98,70 |
| B50 | 34567 | 1997 | 1997 | 99,85 |
| B50 | 54321 | 1998 | 1998 | 99,90 |

A27 satisfait le seuil strict pour chaque seed. B46 et B50 ne le satisfont pas pour seed12345 : deux réussites manquent à B46 pour atteindre 99 %, trois pour dépasser 99 %. Ne pas optimiser sur ces erreurs post hoc. B50 apporte 7 réussites nettes sur 6000 (+0,116667 pp) par rapport à B46 ; B46 utilise 8 % d'ancres en moins que B50 et présente un meilleur pire cas. Comparaison appariée B46/B50 :

| Seed | Both pass | B46 only | B50 only | Both fail |
|---|---:|---:|---:|---:|
| 12345 | 1954 | 24 | 20 | 2 |
| 34567 | 1986 | 2 | 11 | 1 |
| 54321 | 1995 | 1 | 3 | 1 |

Comparaison appariée direct/PINN-seeded (A27 et B46) :

| Branche | Pipeline | Both pass | Direct only | Seeded only | Both fail |
|---|---|---:|---:|---:|---:|
| A | original | 5998 | 1 | 1 | 0 |
| A | original_certified | 5995 | 4 | 1 | 0 |
| A | augmented | 5998 | 1 | 1 | 0 |
| B | original | 5932 | 30 | 37 | 1 |
| B | original_certified | 3613 | 2349 | 26 | 12 |
| B | augmented | 5893 | 69 | 37 | 1 |

Le shooting original ne change pas le score global A ; pour B il apporte 7 succès nets mais coûte beaucoup plus cher. B augmenté certifié a 32 succès nets de moins que direct. Le shooting certifié apporte une garantie numérique différente, pas nécessairement un meilleur score de proximité. Il faut présenter ces définitions séparément. Le log-uniforme est moins efficace que l'uniforme pour A, un peu meilleur pour B, et ne remet pas en cause l'avantage du PINN. Il ne s'agit pas de prouver que tout solveur classique est aussi peu efficace : ces résultats concernent les politiques d'initialisation testées, pas par exemple une continuation informée.

Sensibilité aux dérivées : 9 groupes agrégés (3 directs et 6 shootings augmentés), chacun 6000 tentatives, soit 54000 classifications comparées FD4 vs stored q (AD ou q intégré), zéro changement. Attention : les groupes comprennent aussi des échecs, et égalité de classification ne signifie pas égalité numérique des champs. Les sorties historiques ne disposent pas toutes de q directement calculé ; ne pas annoncer un test AD historique là où `storedq_exactref_joint_available` est nul.

## 11. Temps de calcul et accélérations

Les mesures CPU directes et historiques utilisées dans C54 sont sur Intel Xeon Gold 6248 (2,50 GHz). Vérifier les informations de matériel dans `SHOOTING_DIAGNOSTICS.csv` lors de la rédaction. Comparer les temps par tentative, y compris les tentatives infructueuses. Les coûts d'entraînement et de construction des ancres ne sont pas inclus ; il s'agit d'une accélération à l'inférence. Les temps de certification et de raffinement sont ajoutés pour le pipeline augmenté ; ce n'est pas le même service qu'une simple approximation neuronale.

| Méthode | A moyenne (s) | B moyenne (s) |
|---|---:|---:|
| DIRECT | 0,006671989534 | 0,008341196378 |
| PINN_SEEDED original | 4,060482858 | 3,807630839 |
| PINN_SEEDED original_certified | 9,191048605 | 8,716425700 |
| PINN_SEEDED augmented | 9,191965737 | 9,110920301 |
| RANDOM original | 42,672350439 | 40,826293081 |
| RANDOM original_certified | 43,030265280 | 41,059215571 |
| RANDOM augmented | 43,030265280 | 41,063122908 |
| RANDOM_LOGUNIFORM_V1 original | 49,664448382 | 51,037056569 |
| RANDOM_LOGUNIFORM_V1 original_certified | 49,865232277 | 51,322689799 |
| RANDOM_LOGUNIFORM_V1 augmented | 49,865232277 | 51,341113760 |

Direct A : spectre/initialisation 0,457059 ms, mode 6,194361 ms, total 6,671990 ms ; médiane totale 6,671807 ms, p95 6,836637 ms. Direct B46 : spectre/initialisation 0,515779 ms, mode 7,804430 ms, total 8,341196 ms ; médiane 8,818006 ms, p95 9,091280 ms. Mesure totale comprend le calcul complet avec la grille de pression, pas seulement la sortie spectrale. **Aucune mesure dédiée pour B50**.

| Rapport des moyennes | A | B |
|---|---:|---:|
| Random uniforme original / direct | 6395,746 | 4894,537 |
| Random log-uniforme original / direct | ~7444 | ~6119 |
| PINN-seeded original / direct | 608,587 | 456,485 |
| PINN-seeded augmenté / direct | ~1378 | ~1092 |
| Random uniforme original / PINN-seeded original | ~10,51 | ~10,72 |

Rapports des médianes historiques random/direct : A 5608,612 ; B 3916,221 ; PINN-seeded/direct A 538,835 ; B 192,193. Ne pas mélanger ratio de moyennes et moyenne de ratios, ni convertir ces facteurs en accélération d'entraînement.

Temps moyen amorti par succès : somme des temps de toutes les tentatives / nombre de succès. Direct A 6,673102 ms, B 8,394361 ms ; PINN-seeded original A 4,061160 s, B 3,827406 s ; augmenté A 9,193498 s, B 9,218469 s ; random uniforme original A 587,234180 s, B 800,515551 s ; random log-uniforme original A 1324,385290 s, B 845,918065 s. L'interprétation est un coût amorti empirique sur le benchmark, pas une garantie de durée jusqu'au premier succès à un point donné.

## 12. Manifestes et scripts scientifiques à préserver

Les manifestes suivants sont relatifs à `$RUN` ; vérifier leurs SHA256 indépendamment des fichiers qu'ils décrivent. Ces engagements ont été enregistrés avant le rangement et ne doivent pas être recalculés pour masquer un changement. Les sources exactes sont dans les logs, les protocoles et `SOURCES.sha256` ; le tableau ne remplace pas leur contenu complet.

| Manifestes | SHA256 |
|---|---|
| `FINAL_SCORE_V1/MANIFEST.json` | `07e2a66ff41e1804cdb604017865edf0184a38c8037b9bba80046541b0b4ad54` |
| `DIRECT_TIMING_V1/MANIFEST.json` | `91ac84b1f8c8c06df1a51a43c2ba90195b54cdb05daad2f12d91853418032b09` |
| `C48_HARMONIZATION_V1/MANIFEST.json` | `809a54e3cbfc8dbf918ae756658e8a86393df3089746996c031ade20b1772bab` |
| `RANDOM_LOGUNIFORM_SCORE_V1/MANIFEST.json` | `ad4d485b6f1169f196a054cc584aed1bd119f9b9c9ce83561cc86c6535365d68` |
| `C48_REFERENCE_MATCHING_AUDIT_V1/MANIFEST.json` | `b90404579cfb077edff75d37ccd399cb8006a4774a5c338891b7a94e410e7cba` |
| `C48_REFERENCE_NEUTRAL_CONTOUR_V1/MANIFEST.json` | `b8ff997c400417bd4509d110fe8fc94783debcc67502b626c61feb5d671e5256` |
| `C48_REFERENCE_REAL_AXIS_V1/MANIFEST.json` | `9dfe8eaf747de25e91e51fccf97eed13dab5f282236c7b1b2cd6d53019952bf8` |
| `C49_CONTINUATION_PILOT_V1/MANIFEST.json` | `0b5361865f0ad3fc910c0274d438a66492212b89583208fa0b31087fe1539d21` |
| `C49_CONTINUATION_REPAIR_V2/MANIFEST.json` | `442b311981f23f69b05e2a35f5f5565eb5b78e9cac0bc00c6af890114e3228c5` |
| `C50_INDEPENDENT_ROOT_AUDIT_V1/MANIFEST.json` | `0a520c98de1bcf7db544de27c86f3c8c25a60dbbe638b9c478b7b26731b07705` |
| `C51_ROOTED_CONTINUATION_V1/MANIFEST.json` | `4a39613307244606fd66745e1b531edeadd65a3b8687fb38ada1cb68c4bbbb75` |
| `C52_NATIVE_REFERENCE_BANK_V1/BANK/MANIFEST.json` | `b17b3c0ab51a7c53c6c5efa1c539b4bf4153b1d66be0994c2cdc5d67f79cc46d` |
| `C53_SHOOTING_CERTIFICATION_V1/FINAL/MANIFEST.json` | `67eb757f516d9af1497f8356e08af4e335dbfac94c99a113ef9b8534291c90b9` |
| `C54_A27_DIRECT_REPLAY_V1/MANIFEST.json` | `d2073915dfd909da5d9d679f4261aa61ec25ec9858136a16ccc2edbf53591d13` |
| `C54_FINAL_SCORING_V2/MANIFEST.json` | `db4346af3150748976ed90cf79fefe4f4178ceeaa5f74ad6ab93f3638575951f` |

Protocole shooting uniforme `2800d3d98094779eded32de761610958b5e24f2a48ebb30ae57bb2cc26fa3d77`, PINN-seeded `d17d68a1064cedc3adc89eff35e66b4fc9e5b8cdbb2650984331c25b826e80db`, random log-uniforme `cf7b4f7647c4ca29afd658f258c6f74322cb42048e1eabaee75015c3d1dcd460`. Les 720 manifestes chunks sont référencés par C53 PLAN.

Sources dans HOME (empreintes déjà contrôlées par l'audit CORE ; à recouper avec les manifestes) :

| Fichier | SHA256 |
|---|---|
| `c47_ab_random_shooting_3seeds_v1.py` | `9909d76b39eb107f5b4fb2b5d21c60c4dff676f8fc8cdc748e67f278b03e05bf` |
| `c47_ab_pinn_shooting_3seeds_v1.py` | `005485d3145443977c99b54096e362fbe1d188ded61875a95beab074af3f58c1` |
| `c47_ab_final_score_v1.py` | `628efc13dea2a4cc64ab5332f407a3b7b5ad3a2ad7e4e5be9a9bbebd587b725a` |
| `c47_ab_direct_timing_v1.py` | `26b462b900f0822b0ba3c3b91b491e94ba7969bade1ad00d5324fdc6adaec8ba` |
| `c48_ab_harmonization_v1.py` | `f915c71e091125a6a12d394721c9a2a7de295db81d7724de2a81fe251308b638` |
| `c48_ab_random_loguniform_v1.py` | `33f70e8092f75798d76b58d66f716139934ce8b218eb1194ae3efc463973aeee` |
| `c48_pressure_matching_pilot_v2.py` | `3b49c59e4ae196f99564cde8c97813863ac7bef7ed7720816f83b55ae3ee13eb` |
| `c48_independent_pressure_pilot_v1.py` | `65ea2a80a476ee329a15e7d158cc58243cec73f685cd78f2f91ebfc20dcef854` |
| `c48_reference_matching_audit_v1.py` | `4ec191827dc00a1035abc58ef5463a0e8ed99937375210fb9240a7a822e86d37` |
| `c48_reference_neutral_contour_v1.py` | `00c7bdd5731349c6ab62fd1da32218f4d28bb6bce977c3b3c3f6a270bdbbe685` |
| `c48_reference_real_axis_v1.py` | `3a54bac7bfe352ad91a54729e8b43dcc0bd82bbc4e1174137ff15440349f1617` |
| `c49_continuation_pilot_v1.py` | `be50dbad1c90611d34e1856ca19b418e8d06cea6268811a3cec73b469b92234e` |
| `c49_continuation_repair_v2.py` | `f2aeac9fc66c787634babf35fb9f02374d9d824233c8cfcc99350e76f7505de1` |
| `c50_independent_root_audit_v1.py` | `85a19518f714d8c9ecd692a4043c8f75342c4a968629178e0ea34ae33cf49f5a` |
| `c51_rooted_continuation_v1.py` | `84ca5355b01269a0184e46dc5cddd16d517e012238c7eb85a8b56958840bc182` |
| `c52_native_reference_bank_v1.py` | `3080404d3cc452f96a9407f2c843d6f14b1626648650f06a21516eaaee23bad3` |
| `c53_shooting_certification_v1.py` | `9a4c2f993b3448c60ef9a2638fec266f45bd4fceb44f123addda648fc03ff1d2` |
| `c54_final_scoring_v2.py` | `8b40f0dde1909acdfcb1e98b52d4969615b16517c0ba052b9c59d8dac639a9ac` |

Code partagé dans le dépôt : `code/scripts/analysis/c32_anchor_audit_v1.py` SHA `22c32d7735e68fa1e934af01d4612273b44102bb457aa5cb49e0e072895c5820` ; `code/scripts/analysis/c31_harmonized_metrics_fix1.py` SHA `0386cde0d604e1738d84833ee48567f4369cf8e28f30545dfddeecf1271c8049`. Inclure également les dépendances Python et les sources de training de chaque modèle, les scripts Slurm et les paramètres précis. Vérifier les imports et les chemins générés dynamiquement : un inventaire de chaînes littérales ne prouve pas une fermeture transitive complète.

## 13. Transfert Mac déjà effectué

Résultats de travail récupérés dans `~/Documents/Part_III_ARTICLE_RESULTS_V1/` :

```text
Part_III_ARTICLE_RESULTS_V1/
  C51/                       # SUMMARY.csv et MANIFEST.json seulement
  C52_BANK/                  # banque native entière
  C53/                       # SUMMARY.csv et MANIFEST.json seulement
  C54_FINAL_SCORING_V2/      # scoring complet, CSV et manifeste
```

L'utilisatrice a indiqué que le transfert a fonctionné après correction du script. Premier échec : authentification SSH refusée, interruption Ctrl+C, puis `test ! -e "$DEST"` bloquait silencieusement le relancement parce que le dossier avait déjà été créé. Correction : `mkdir -p`, `rsync -avP` par dossier, sans `--delete`, reprise possible, vérification des SHA256. Test connexion en cas de difficulté : `ssh -v -o ConnectTimeout=20 jeanzay 'echo SSH_CONNECTION_PASS'`. Ne pas supprimer le dossier partiel pour recommencer. Une confirmation de l'utilisatrice n'est pas une nouvelle preuve cryptographique ; si nécessaire demander de reproduire le contrôle local des manifestes et artefacts, sans transfert supplémentaire. C51/C53 n'ont été transférés qu'en résumé : les fichiers bruts, checkpoints et scripts ne sont pas encore tous en local. **Le dossier de résultats Mac n'est pas le freeze reproductible complet.**

## 14. Quota inodes et nettoyage déjà effectué

Incident antérieur : WORK 150000/150000 inodes utilisés, bien qu'il reste beaucoup de volume. Des jobs ont échoué ou été held. Le manque d'inodes, et non le volume disponible, a causé les interruptions Slurm ; vérifier le diagnostic exact avant de réessayer un job. `df -i "$WORK" "$STORE"` et `df -h "$WORK" "$STORE"` ; réserver une marge pour le freeze, copies et écritures temporaires. C48 loguniform, C51 et d'autres jobs ont été repris à partir de chunks validés, sans repartir de zéro. Ne pas agir sur des projets hors Part III.

C46 était le principal hotspot. Premier nettoyage sélectif N042–N045 : 2564 checkpoints intermédiaires supprimés (641 par budget) en conservant les premiers/derniers et les références de métadonnées identifiées. Deuxième passe : 160 `POINTWISE_STEP/OUTER/BLOCK` intermédiaires supprimés, 40 par budget ; tous les checkpoints restants et CSV finaux conservés. N046 et N050 non touchés. Pas de nouvelle archive lors de ces suppressions. Les deux anciennes familles d'ablations C31 ont été archivées auparavant, à ne pas confondre avec ces suppressions C46. Ne pas interpréter toutes les absences historiques comme des corruptions.

Dernier quota WORK connu après l'audit : 121417/150000 utilisés, 28583 libres (~81 % utilisés). L'inventaire Part III ne correspond pas à tout le quota WORK. Ne pas fixer un nombre de suppressions avant d'avoir la liste exhaustive des fichiers conservés. Les principales familles de l'inventaire du 14 décembre : C46 budget 11246 entrées, B50 replay canonique 2599, B42 robustesse 1116 ; ensemble 41,4 % des 36141 entrées Part III. Les autres hotspots sont les chunks C53/C51, shootings historiques et anciens benchmarks. Un fichier non référencé n'est pas nécessairement supprimable ; et un fichier référencé par un historique abandonné n'est pas nécessairement indispensable pour l'article. Il faut établir le périmètre et les dépendances du release final, pas conserver indistinctement tout ce qu'un ancien log mentionne.

## 15. Audit pré-freeze et réconciliation du 14 décembre — dernier état confirmé

Scripts précédemment livrés :

- `$HOME/partiii_prefreeze_audit_v1.py`, SHA `13a4529dc8584f3c13666e34effabddaaff7a7f4505354e6152322b20c50fec1`.
- `$HOME/partiii_prior_evidence_v1.json.gz`, SHA `9804679e0bc78dbd5a67941cd3693a6ab78961b408a5bd127acd55123e39a879` : références issues des audits antérieurs, 8372 contrôles historiques, 1502 métadonnées, 24 sélections d'ablation.
- `$HOME/partiii_archive_reconciliation_v1.py`, SHA `d41bcb79066b21bade3837f25438bd3761fe8c25964d9672bde602935ee52e83` : dernier script proposé pour résoudre les archives historiques.

Audit complet CPU `--hash-all`, environ 56 min. Rapport dans HOME (pas sur WORK/STORE) :

```text
$HOME/PARTIII_PREFREEZE_REPORT_V1_20261214_142852/
$HOME/PARTIII_RECONCILIATION_V1_SBrBLv/
$HOME/PARTIII_PREFREEZE_LATEST_LOG.txt
$HOME/PARTIII_RECONCILIATION_LATEST.txt
$HOME/PARTIII_AUDIT_BUNDLE_LATEST.txt
```

Le premier audit se termine `CORE_BLOCKED`, exit 2 volontaire : cela signale des blocages de résolution, pas un crash. Fichiers : `SUMMARY.json`, `CORE_BLOCKERS.csv`, `DEPENDENCIES.csv`, `REVIEW.csv`, `INVENTORY.csv`, `PROTECTED_PATHS.csv`, `DIRECTORIES.csv`, `DIRECTORY_HOTSPOTS.csv`, `LINKS.csv`, `EXTERNAL_DEPENDENCIES.csv`, `STORE_CATALOG.csv`, `INVENTORY_READ_ERRORS.csv`. Rapport de réconciliation : `RESOLVED_CORE.csv`, `STILL_UNRESOLVED.csv`, `STORE_FRONTEND_CATALOG.csv`, `STORE_READ_ERRORS.json`, `SUMMARY.json`.

Source de vérité locale : archive jointe `PartIII_FULL_AUDIT_20261214_153714.tar.gz` (7,6 Mio). Elle contient les deux rapports complets, pas les poids ni les champs. À transmettre au nouveau chat en plus de ce document.

| Audit initial | Nombre |
|---|---:|
| Entrées de l'inventaire | 36141 |
| Répertoires | 5284 |
| Liens symboliques | 164 |
| Liens cassés | 0 |
| Erreurs de lecture inventaire | 0 |
| Chemins protégés par découverte | 20769 |
| Dépendances externes identifiées | 123 |
| CORE MATCH | 9633 |
| CORE DIRECTORY_PRESENT | 11 |
| CORE PRESENT_UNSEALED | 8 |
| CORE_MODEL MATCH | 182 |
| CORE_MODEL UNRESOLVED_PATH | 91 |
| CORE_MODEL HASH_MISMATCH | 39 |
| DISCOVERED MATCH | 40916 |
| DISCOVERED AMBIGUOUS | 4669 |
| DISCOVERED UNRESOLVED_PATH | 24347 |
| DISCOVERED HASH_MISMATCH | 1308 |
| HISTORICAL_BASELINE MATCH | 8766 |
| HISTORICAL_BASELINE MISSING | 1108 |
| HISTORICAL_SELECTION MISSING | 46 |
| MODEL_HINT MATCH / UNRESOLVED_PATH | 531 / 303 |
| STATIC_HINT AMBIGUOUS / UNRESOLVED_PATH / MISSING | 1706 / 1688 / 3 |

Ne pas additionner ces compteurs pour en déduire un nombre de fichiers manquants : ce sont des occurrences de contrôles, avec duplications et chaînes génériques. La résolution V1 cherchait principalement depuis la racine du dépôt et le répertoire du manifeste, ignorant parfois la racine des environnements isolés. Les 91 chemins non résolus et 39 divergences CORE_MODEL sont expliqués par ce défaut de contexte :

| Blocage | Compte | État après réconciliation |
|---|---:|---|
| B46 chemins non résolus | 33 | EXACT_SHA_FOUND |
| B50 chemins non résolus | 58 | EXACT_SHA_FOUND |
| B50 divergences SHA | 39 | EXACT_SHA_FOUND |
| Total | 130 | 130/130 |

109 SHA distincts, 0 restant non résolu dans CORE_MODEL, candidats retrouvés et rehashés sur JZ. Les 130 blocages sont des lignes, pas 130 poids distincts. Les 39 homonymes à la racine ne sont pas forcément des fichiers corrompus : ils peuvent être d'autres générations de modèle. Il faut conserver les véritables copies attendues, dans les bons contextes de seed. `RESOLVED_CORE.csv` lie owner, original_path, expected_sha256, previous_status, verified_candidate et snapshot_candidates ; utiliser cette table et pas uniquement la liste des checkpoints finaux.

Les 1308 divergences génériques DISCOVERED ont toutes une correspondance dans l'inventaire WORK, mais ces correspondances ne sont pas toutes revalidées à l'état actuel, contrairement aux 130 CORE_MODEL. Les autres ambiguïtés/unresolved génériques et les références dynamiques nécessitent une sélection par rôle et une vérification de fermeture du dépôt final. Les 1154 occurrences historiques MISSING appartiennent à deux familles : 736 `C31_B_C2_N_ABLATION_V1`, 418 `C31_B_C2_N_ABLATION_FINE_V1`. Il existe 930 empreintes distinctes parmi ces lignes, dont une a déjà une correspondance dans WORK ; rechercher les autres dans les archives existantes. Cela ne démontre pas à lui seul que chaque membre archivé est intact.

Le catalogue STORE du premier audit sur nœud CPU était vide ; depuis la frontale, `Part_III_ARCHIVES` accessible, 719 entrées, 0 erreur. Les trois archives ciblées par le dernier script sont :

```text
$STORE/Part_III_ARCHIVES/CLEANUP_V4_J9g8JR/C31_B_C2_N_ABLATION_V1.tar
$STORE/Part_III_ARCHIVES/CLEANUP_V4_J9g8JR/C31_B_C2_N_ABLATION_FINE_V1.tar
$STORE/Part_III_ARCHIVES/B_CANONICAL_N050_DEVELOPMENT_FREEZE_V1_20261207/B_CANONICAL_N050_DEVELOPMENT_FREEZE_V1.tar
```

Les deux premières ont des sidecars `.tar.sha256` et des fichiers `_HISTORICAL_AUDIT.json`, la troisième `ARCHIVE.sha256`. Elles totalisent environ 3 Go selon le catalogue. Le script proposé calcule SHA de l'archive, parcourt les membres réguliers en streaming sans extraction, les hache, rapproche les SHA attendus des lignes historiques/génériques, revalide les 130 CORE et quelques références absolues HOME. Il produit `ARCHIVE_00_MEMBERS.csv`, `ARCHIVE_01_MEMBERS.csv`, `ARCHIVE_02_MEMBERS.csv`, `RESOLUTION.csv`, `STILL_UNRESOLVED.csv`, `UNSEALED_PATH_HINTS.csv`, `SUMMARY.json`. Statuts distincts : `WORK_SNAPSHOT_MATCH` (pas une nouvelle vérification), `ARCHIVE_MEMBER_SHA_MATCH`, `HOME_SHA_MATCH`, `STILL_UNRESOLVED`. Ce dernier audit reste à interpréter ; ne pas annoncer un PASS de l'archive non encore lu. La présence d'un SHA dans un TAR ne démontre pas son rôle exact à l'exécution ni l'intégrité de tous les liens/manifestes d'une archive.

## 16. Commandes pour reprendre exactement au dernier point

Si le rapport de réconciliation des archives est fourni dans le nouveau chat, analyser d'abord `SUMMARY.json`, les trois catalogues de membres, les résolutions et les non-résolus. Sinon, vérifier s'il existe déjà sur JZ, sans soumettre une nouvelle campagne. Le script est censé être dans HOME après transfert depuis `~/Downloads`.

```bash
# Lecture seule : repérer un audit d'archives déjà effectué
if [[ -s "$HOME/PARTIII_ARCHIVE_AUDIT_LATEST.txt" ]]; then
    OUT=$(cat "$HOME/PARTIII_ARCHIVE_AUDIT_LATEST.txt")
    cat "$OUT/SUMMARY.json"
    head -20 "$OUT/STILL_UNRESOLVED.csv"
    ls -lh "$OUT"
else
    echo ARCHIVE_AUDIT_NOT_RECORDED
fi
```

Si non exécuté, reprendre le dernier bloc (depuis la frontale, car STORE accessible) :

```bash
(
set -euo pipefail
ROOT="$WORK/Part_III"
LOG=$(cat "$HOME/PARTIII_PREFREEZE_LATEST_LOG.txt")
REPORT=$(cat "$LOG/REPORT_PATH.txt")
RECON=$(cat "$HOME/PARTIII_RECONCILIATION_LATEST.txt")
SCRIPT="$HOME/partiii_archive_reconciliation_v1.py"
OUT="$HOME/PARTIII_ARCHIVE_AUDIT_V1_$(date +%Y%m%d_%H%M%S)"
printf '%s  %s\n' \
  'd41bcb79066b21bade3837f25438bd3761fe8c25964d9672bde602935ee52e83' \
  "$SCRIPT" | sha256sum -c -
test -d "$STORE/Part_III_ARCHIVES"
RC=0
python3 -u -B "$SCRIPT" \
    --root "$ROOT" --audit "$REPORT" --recon "$RECON" \
    --store "$STORE/Part_III_ARCHIVES" --out "$OUT" || RC=$?
test -f "$OUT/SUMMARY.json"
printf '%s\n' "$OUT" > "$HOME/PARTIII_ARCHIVE_AUDIT_LATEST.txt"
cat "$OUT/SUMMARY.json"
head -20 "$OUT/STILL_UNRESOLVED.csv"
ls -lh "$OUT"
echo "REPORT $OUT"
echo "EXIT_CODE $RC"
exit "$RC"
)
```

Si le script HOME est absent, ne pas inventer son contenu ou prétendre disposer du fichier d'une ancienne session. Récupérer le script précédemment téléchargé depuis le Mac, ou reconstruire un auditeur versionné d'après les schémas des rapports et tester localement. Pour récupérer le rapport terminé (archive de rapports seulement, pas les datasets) :

```bash
# JZ
(
set -euo pipefail
REPORT=$(cat "$HOME/PARTIII_ARCHIVE_AUDIT_LATEST.txt")
test -f "$REPORT/SUMMARY.json"
BUNDLE="$REPORT.tar.gz"
if [[ ! -e "$BUNDLE" ]]; then
    tar -czf "$BUNDLE" -C "$(dirname "$REPORT")" "$(basename "$REPORT")"
fi
sha256sum "$BUNDLE"
ls -lh "$BUNDLE"
)
```

```bash
# Mac
REMOTE_REPORT=$(ssh jeanzay 'cat "$HOME/PARTIII_ARCHIVE_AUDIT_LATEST.txt"')
scp "jeanzay:${REMOTE_REPORT}.tar.gz" ~/Downloads/
```

Ne pas faire refaire ces commandes si l'utilisatrice a déjà joint l'archive du rapport.

## 17. Étapes suivantes : rangement, validation, nettoyage, assets

Objectif : un dépôt minimal, autonome, scientifiquement reproductible, destiné à l'article, et une réduction massive d'inodes. Pas de nettoyage arbitraire, pas de nouveau STORE de masse. La structure proposée (provisoire) est `$WORK/Part_III_FINAL`, à confirmer à partir des dépendances réelles. Elle ne doit pas obliger à modifier les archives ou manifestes historiques. Préserver une table de mapping contexte/chemin ancien → chemin canonique → SHA256 (les homonymes ayant des SHA différents doivent rester distincts).

```text
Part_III_FINAL/
  00_README/              conventions, modèle physique, protocole, environnement
  01_CHECKPOINTS/         A27/B46, trois seeds chacun ; B50 pour ablation
  02_TRAINING_DATA/       ancres complètes, collocations, partitions et routeurs
  03_REFERENCE_BANK/      C52, preuves C48–C51 et provenance V9/V55/C9/C11
  04_PIPELINES/           sources, configs, scripts de reproduction, Slurm, dépendances HOME
  05_ABLATIONS/           résultats retenus, échecs documentés, sélection, parents requis
  06_BENCHMARKS/          données brutes/représentation vérifiable, temps C47, protocoles
  07_CERTIFICATION/       C53, diagnostics et modes certifiés
  08_FINAL_RESULTS/       C54 V2, replay A27, statistiques et pointwise
  09_MANIFESTS/           inventaires, locks, table des chemins, SHA, reçus de migration
  10_ARTICLE_ASSETS/      figures/tableaux définitifs, scripts de génération
```

Séquence recommandée :

1. Clore l'audit des archives existantes et identifier les vrais éléments indispensables qui seraient absents. Ne restaurer que ceux nécessaires à la reproduction et à l'article. Qualifier les autres comme historiques ou non résolus, sans faire d'inférence silencieuse.
2. À partir de `INVENTORY.csv`, `DEPENDENCIES.csv`, `RESOLVED_CORE.csv`, `LINKS.csv`, protocoles C47, manifestes C50–C54, scripts de training et évaluations, construire un plan **KEEP / COPY_OR_RELOCATE / REVIEW / CANDIDATE_DELETE**, avec justification, rôle scientifique, SHA, contexte d'origine, taille, nombre d'entrées. Protéger les parents de checkpoints sélectionnés et les dépendances transitoires. Les entrées non référencées sont en REVIEW, pas automatiquement DELETE. Respecter les liens symboliques, hardlinks et cibles hors dépôt ; ne pas détruire une cible utilisée ailleurs. Ne pas parcourir d'autres projets sans raison.
3. Vérifier le périmètre du plan et le quota avant la construction : pas de duplication intégrale des 36141 entrées. Privilégier un staging versionné et vérifié, copies ciblées ou déplacement documenté lorsque possible. Conserver les sources scellées intactes ; si un programme exige les anciens chemins absolus, adapter un nouveau wrapper et documenter le mapping, ne pas modifier silencieusement la preuve historique.
4. Constituer un manifeste release exhaustif de tous les fichiers conservés et du mapping, contrôle des SHA avant/après, aucune dépendance cachée vers un environnement supprimable. Tester la lecture des NPZ/CSV/JSON/SQLite et les shapes/IDs. Valider les 9 checkpoints par chargement réel (sources de classes correctes), les routeurs et le code associé. Tester l'inférence A27/B46/B50 à partir du dépôt autonome, cas canaris représentatifs et si nécessaire replay des évaluations directes déjà existantes ; comparer aux prédictions scellées avec tolérances justifiées. Vérifier la possibilité de reproduire C54 à partir des artefacts conservés, sans nouvel entraînement ou shooting. Pour la reproductibilité du training, documenter données, configs, seeds, parents et scripts ; ne pas prétendre avoir testé l'entraînement complet si ce n'est pas le cas.
5. Vérifier les données réellement transférées en local avant suppression des originaux irremplaçables. Un résultat C54 seul ne suffit pas pour reproduire les modes ni le training. Conserver sur Mac les fichiers utiles à la reproduction et les preuves, avec manifestes et transfert reprenable. Distinguer un dépôt de travail et une release gelée.
6. Générer une liste de suppression explicite avec dry-run, inventaire et SHA préalables, contrôle des jobs actifs, absence de liens/cibles utiles, validation de la fermeture des dépendances. **Ne lancer aucune suppression avant que le plan soit vérifié et que les contrôles du dépôt autonome soient réussis.** Ne pas supprimer `N046`, `B_CANONICAL_N050_REPLAY_V1`, `C18_strict_train`, `assets/anchors`, `code` ou les chunks scientifiques par simple motif de nom. Les vieux checkpoints intermédiaires et copies redondantes sont la cible principale, non les poids finals, preuves et ancres nécessaires.
7. Nettoyer uniquement les chemins explicitement approuvés. Refaire audit et canaris après suppression. Mesurer les inodes effectivement libérés. Conserver un reçu de suppression dans HOME ou la release, pas un nouvel archivage massif sur STORE. Une fois le nettoyage JZ terminé, organiser le dépôt Mac définitivement.
8. Générer les assets à partir des CSV/NPZ C54/C52 et des données d'ablation préservées. Priorités proposées : géométrie des ancres et partition, taux de réussite spectraux/modaux/conjoints par seed, ablation N (y compris les échecs), cartes d'erreur, cas représentatifs et difficiles, champs complexes p/q, comparaison direct vs shootings (original/certifié/augmenté), temps logarithmiques et coût par succès, sensibilité FD4 et certification C53, diagnostics de continuation/référence. Utiliser C54 exactref comme résultat principal. Vérifier toutes les unités, seuils et sources et maintenir les styles homogènes avec l'article. Pas de valeurs inventées ni de réutilisation d'anciennes figures V55 comme si elles étaient C54.

Pour la rédaction scientifique : anglais académique simple et concis, pas de noms internes Cxx/variables Python dans la prose finale si ce n'est nécessaire à la reproductibilité. Les noms de campagnes et SHA sont destinés à la documentation/supplementary materials. Ne pas inventer la formulation de la PDE, les tolérances, architectures, loss, nombres de points, durées d'entraînement ou références bibliographiques ; lire les sources exactes du modèle final avant de rédiger. Préserver la distinction entre pression, dérivée, vitesse de phase et taux de croissance. Ne pas comparer des taux historiques à des taux harmonisés sans qualifier le critère.

### Documents à joindre au prochain chat

- Ce document Markdown (passation autonome).
- `PartIII_FULL_AUDIT_20261214_153714.tar.gz` : dernier audit complet + réconciliation 130/130.
- Le rapport `PARTIII_ARCHIVE_AUDIT_V1_*.tar.gz` s'il a été produit : dernière étape à traiter. Ne pas le confondre avec le FULL_AUDIT.
- `Markdown collé(20261214-104501).md` : log final C54, résultats pointwise agrégés, audit d'intégrité et timings.
- Au besoin les anciens rapports `B_PIPELINE_EVIDENCE.tar.gz`, `Part_III_DEPENDENCY_AUDIT_FIX1_vxEXoe.tar.gz`, `Part_III_REPO_AUDIT_20261128_nR1lu2.tar.gz`, `PartIII_C54_sources.zip`. Les anciens rapports ne remplacent pas le dernier état.

### Demande à copier pour démarrer la nouvelle conversation

> Voici la passation complète de mon projet Part III Kelvin–Helmholtz. Lis-la en entier et traite les sections 1–17 comme l'état actuel, l'annexe du 24 novembre uniquement comme historique. Toutes les campagnes scientifiques sont terminées : A27, B46 et B50 ont été évalués sur 3 seeds, C52/C53/C54 sont finalisés. Je veux reprendre exactement le rangement et le nettoyage de Jean Zay. Les 130 blocages de dépendances ont tous été réconciliés par SHA256. Analyse d'abord le rapport de vérification des archives si je le joins, puis construis un plan de conservation explicite et un dépôt final autonome, vérifie ses dépendances et sa reproductibilité, et seulement ensuite supprime ce qui ne sert pas directement à l'article. Je ne veux pas de nouvel archivage massif sur STORE, ni de nouvelles campagnes d'entraînement ou shooting. Après le nettoyage de Jean Zay, nous rangerons le dossier local et produirons les assets de l'article. Ne traite que Part III, pas CGL ni les autres parties KH. Donne-moi des commandes exactes, sûres et copiables, avec préflight, SHA256, dry-run et contrôles après opération. Ne me fais pas recommencer les audits déjà validés.

---

## Annexe A — Passation du 24 novembre (historique, non opérationnelle)

Les sections suivantes sont reprises de l'ancienne passation fournie dans `Texte collé(20261124-123717).txt`, afin de préserver les détails de la première phase du projet. Les valeurs sont anciennes, les références V55 étaient provisoires, et les anciens modèles ne sont plus les modèles de publication. Les recommandations de reprise de novembre sont volontairement exclues : elles sont obsolètes. Les sections actuelles ci-dessus font autorité. Les détails d'implémentation historiques de cette annexe doivent être vérifiés avant toute citation dans l'article.

### Historique — 1. PROBLÈME PHYSIQUE ET MÉTHODOLOGIE

Le système étudié concerne les instabilités hydrodynamiques compressibles.

Pour le jet de Bickley :

[\
U_J(y)=\operatorname{sech}^2(y)\
]

et pour son profil complémentaire :

[\
U_W(y)=1-\operatorname{sech}^2(y).\
]

Les paramètres sont :

- (M) : nombre de Mach ;
- (\alpha) : nombre d'onde ;
- (c=c_r+ic_i) : vitesse de phase complexe.

Le taux de croissance temporelle est :

[\
\omega_i=\alpha c_i.\
]

Deux branches sont suivies selon la nomenclature du dépôt :

- **A : branche impaire** ;
- **B : branche paire**.

Les réseaux prédisent les valeurs propres complexes et les modes de pression.

On compare plusieurs approches :

1. Inférence PINN directe, sans shooting.
2. Shooting classique initialisé par la prédiction du PINN.
3. Shooting classique initialisé aléatoirement.
4. Calcul classique des références, avec contrôles numériques indépendants.

Il est essentiel de distinguer la convergence d'un solveur, la localisation de la bonne branche, la précision spectrale et la précision modale.

Un programme Slurm `COMPLETED` ne signifie pas qu'un point passe les critères scientifiques.

---

### Historique — 2. STRUCTURE DU DÉPÔT JEAN-ZAY

Racine :

`/lustre/fswork/projects/rech/fdb/usv13rn/Part_III`

Le dépôt est organisé fonctionnellement autour des éléments suivants :

| Dossier                            | Contenu                                                        |
| ---------------------------------- | -------------------------------------------------------------- |
| `Branche_A/`                       | Scripts, configurations, modèles, ancres, TRAIN et TEST pour A |
| `Branche_B/`                       | Éléments correspondants de B                                   |
| `Commun/`                          | Ressources communes aux branches                               |
| `code/src/`                        | Implémentations scientifiques                                  |
| `code/scripts/analysis/`           | Audits numériques, benchmarking et diagnostics                 |
| `code/scripts/learning/`           | Entraînement et évaluation des PINNs                           |
| `code/scripts/hpc/`                | Scripts Slurm                                                  |
| `assets/anchors/`                  | Géométries des ancres A42 et B34                               |
| `assets/manifests/`                | Provenance et intégrité des données                            |
| `classical_ref/`                   | Références et méthodes classiques                              |
| `results/learning/global_pinn/`    | Checkpoints, historiques et métriques d'entraînement           |
| `results/analysis/`                | Campagnes C31 Vxx et Bxx                                       |
| `docs/experiments/legacy_readmes/` | Documentation des anciennes campagnes                          |
| `operations/submit/`               | Scripts de soumission organisés                                |
| `operations/status/`               | Scripts de suivi organisés                                     |
| `housekeeping/inventories/`        | Inventaires, audits, dépendances et déplacements               |

Le dépôt comporte également des dossiers et fichiers historiques qu'il faut conserver tant que leurs dépendances scientifiques ne sont pas complètement auditées.

#### Nettoyage et archivage déjà entrepris

Un travail important a été réalisé sur l'organisation de `Part_III` :

- Inventaire des campagnes historiques.
- Vérification des checkpoints A42 et B34 par SHA-256.
- Identification des scripts, résultats, configurations et manifests nécessaires à l'article.
- Classement de READMEs historiques lorsque leurs dépendances le permettaient.
- Déplacement documenté de six scripts de soumission ou de statut vers `operations/`.
- Conservation des fichiers encore référencés à leur emplacement initial.
- Analyse des candidats à l'archivage sur STORE pour réduire les inodes WORK.

Fichiers importants :

`housekeeping/inventories/C31_V40_ARTICLE_SCOPE.txt`

`housekeeping/inventories/ROOT_OPERATIONS_MOVES_V1.tsv`

`housekeeping/inventories/ROOT_README_MOVES_V1.tsv`

Les anciennes campagnes potentiellement archivables doivent être vérifiées avant toute suppression. Un inventaire avait identifié 67 campagnes candidates à examiner ; cela ne signifie pas qu'elles ont toutes été supprimées ou transférées.

**Ne jamais faire de nettoyage destructif sans preuve d'intégrité et vérification des dépendances.**

---

### Historique — 3. BASELINES FIGÉES : A42 ET B34

#### Branche A — A42

Le programme C30→J42 a ajouté douze nouvelles ancres classiques complètes aux trente ancres existantes.

Le modèle final possède **42 ancres spectrales et modales**, et a subi un entraînement conjoint de 2000 étapes.

Checkpoint :

`results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt`

Seed : `12345`.

La campagne a été figée après validation de ses critères propres.

Sur V57, le modèle atteint 99,85 % de réussite conjointe sur les 2000 points TEST A.

#### Branche B — B34

Checkpoint :

`results/learning/global_pinn/C26_B34_wcr08_v1_train/B_N034_seed34567_steps10000/checkpoint.pt`

SHA-256 :

`b2e3dd84fc87d323463e05f2c2fb3fc645a2a0eba36d52f35f86a9bbc5ae3509`

Entraînement :

- 34 ancres ;
- seed 34567 ;
- 10 000 étapes ;
- float64 ;
- learning rate décroissant : 0,001, puis 0,0003, puis 0,0001, puis 0,00003.

Pondération de la loss :

| Composante       | Poids |
| ---------------- | ----- |
| PDE              | 100   |
| Robin            | 3     |
| Ancre (c_r)      | 8     |
| Ancre (c_i)      | 6     |
| Mode             | 0,6   |
| Pénalité (c_i<0) | 100   |

Le modèle a terminé son entraînement techniquement, mais il n'atteint pas les critères scientifiques visés.

**Ces checkpoints sont des références historiques et ne doivent pas être modifiés.**

---

### Historique — 4. CONSTRUCTION DES 4000 RÉFÉRENCES CLASSIQUES

Les campagnes V46 à V55 ont permis de construire un nouvel ensemble de 4000 références classiques, comprenant 2000 points A et 2000 points B.

#### V46 — Calcul initial

200 lots de 20 points, 4000 au total.

Résultat :

- A : 1999/2000 candidats QC.
- B : 1729/2000 candidats QC.
- Total : 3728/4000.
- Restants : 272.

Les difficultés provenaient principalement des contrôles indépendants de matching et de reconstruction modale, ainsi que de certaines zones paramétriques très sensibles.

#### V47 — Raffinement des racines

263 points avec paires candidates ont été traités.

Résultat : 174 nouveaux PASS provisoires ; 89 restaient non certifiés.

#### V48A — Réconciliation des critères

21 points supplémentaires ont passé le contrôle QC équivalent à V46.

Total provisoire : 3923/4000.

#### V48B — Continuation locale

77 points traités.

51 nouveaux PASS.

Total provisoire : 3974/4000.

#### V49 à V52 — Diagnostics numériques complémentaires

Plusieurs méthodes ont été étudiées :

- Continuation locale et adaptative.
- Recherche de racines depuis différents donneurs.
- Newton amorti.
- Raffinement local.
- Comparaisons des résidus L15, L40 et L60.
- Réconciliation des paires.
- Contrôles modaux indépendants.

Certains points possédaient des racines très précises pour L15, mais échouaient aux contrôles indépendants L40.

Il a été décidé de ne pas forcer artificiellement les validations.

#### V51 — Recovery ciblé

11 points supplémentaires récupérés.

Total : 3985/4000.

#### V54 — Remplacement de 15 points

Les 15 coordonnées restantes étaient particulièrement difficiles à certifier.

L'utilisateur a décidé de remplacer ces points plutôt que d'accumuler indéfiniment les calculs.

Répartition :

- 7 points dans une région à petit Mach et petit alpha.
- 8 points dans une région à Mach et alpha intermédiaires.

Les 15 nouvelles références passent le QC candidat classique.

Cette modification est scientifiquement documentée et doit rester explicite, notamment pour interpréter la couverture du domaine de TEST.

#### V55 — Assemblage final provisoire

| Source    | Références |
| --------- | ---------- |
| V46       | 3728       |
| V47       | 174        |
| V48A      | 21         |
| V48B      | 51         |
| V51       | 11         |
| V54       | 15         |
| **Total** | **4000**   |

Emplacement :

`results/analysis/C31_V55_CONSOLIDATED_QC_PROVISIONAL_V1/`

Fichiers :

- `CLASSICAL_REF_AB_4000_QC_PROVISIONAL.csv`
- `MODES_A_2000_QC_PROVISIONAL.npz`
- `MODES_B_2000_QC_PROVISIONAL.npz`
- `MANIFEST_V55_QC_PROVISIONAL.json`

SHA-256 géométrie finale :

`2b4ec3f3fa2810b63ec45a414927b773c9113f2a7f055bd60173827c86f93d57`

**Attention : 4000/4000 candidats QC ne signifie pas certification indépendante définitive de l'ensemble des propriétés de continuité et de branche.**

---

### Historique — 5. TEMPS DE CALCUL CLASSIQUE

Les allocations Slurm des campagnes classiques de production ont été reconstituées.

| Campagne  | Durée cumulée        |
| --------- | -------------------- |
| V46       | 13 h 58 min 06 s     |
| V47       | 45 min 50 s          |
| V48A      | 1 min 15 s           |
| V48B      | 28 min               |
| V51       | 16 min 21 s          |
| V54       | 38 s                 |
| **Total** | **15 h 30 min 10 s** |

Total : **31,0056 CPU-heures allouées**.

Soit en moyenne **27,905 secondes CPU allouées par point final**.

Ces statistiques portent sur les allocations de production et n'incluent pas les pilotes exploratoires.

Elles ne doivent pas être présentées comme la latence wall-clock d'une exécution parallèle de 4000 points.

---

### Historique — 6. V56 — CONVERGENCE NUMÉRIQUE ET CONTINUITÉ

V56 devait contrôler les références classiques à travers des changements de résolution et de grille.

Un premier calcul a renvoyé 4000 erreurs L40 :

`Expected 751 y points, got 2001`

Il s'agissait d'une erreur de dimension de grille, pas d'un échec physique des 4000 références.

V56B a corrigé le problème.

Résultats :

- 4000/4000 modes L40 reconstruits.
- Médiane (|\Delta c|) L15/L40 : environ (1,61\times10^{-13}).
- P99 (|\Delta c|) : environ (2,48\times10^{-8}).
- Maximum (|\Delta c|) : environ (2,88\times10^{-7}).
- Médiane erreur modale L2 : environ (1,05\times10^{-8}).
- Maximum erreur modale : environ (3,12\times10^{-4}).

Les contrôles de continuité V56 ont identifié :

- A : 32 points à examiner.
- B : 48 points à examiner.
- B : 15 voisinages insuffisants.

Ces flags nécessitent une interprétation scientifique ; ils ne sont pas tous synonymes d'échec de branche.

---

### Historique — 7. V57 — INFÉRENCES PINN DIRECTES

Dossier :

`results/analysis/C31_V57_PINN_DIRECT_AB_V1/`

Les 4000 prédictions ont été calculées.

Résultats scientifiques :

| Métrique              | A42           | B34           |
| --------------------- | ------------- | ------------- |
| Spectral < 2 %        | 2000/2000     | 1545/2000     |
| Modal < 5 %           | 1997/2000     | 2000/2000     |
| Conjoint              | **1997/2000** | **1545/2000** |
| Conjoint + (c_i\geq0) | 1997/2000     | 1544/2000     |

La conclusion est fondamentale :

**Le fait qu'un PINN produise une prédiction pour 100 % des points ne signifie pas qu'il réussit scientifiquement sur 100 % des points.**

A42 satisfait l'objectif des 99 %.

B34 est loin de l'objectif.

Il manque 435 réussites à B34 pour atteindre 1980/2000.

---

### Historique — 8. V58 ET V59 — BENCHMARKS DE SHOOTING

Deux campagnes ont été exécutées sur les 4000 points.

#### V58 — PINN-seeded shooting

Résultats :

- 4000/4000 calculs techniquement terminés.
- 2011/4000 réussites `NUMERIC_QC_PASS`.
- A : 1710/2000.
- B : 301/2000.

Les échecs proviennent largement des contrôles modaux, notamment des bords et du matching.

De nombreuses racines sont trouvées et proches de V55 sans passer les critères de certification modale imposés au shooting.

Il faut donc distinguer précision de la localisation spectrale et qualité de la reconstruction classique.

#### V59 — Random shooting

Résultats :

- 4000/4000 calculs exécutés.
- 147/4000 `NUMERIC_QC_PASS`.
- A : 143/2000.
- B : 4/2000.
- 3610 points sans racine acceptée.

Le shooting aléatoire est beaucoup moins robuste dans ce protocole.

Cependant, il faut conserver une définition de réussite strictement identique pour toute comparaison scientifique.

**Décision actuelle : ne pas relancer de nouvelle campagne de shooting avant d'avoir amélioré la branche B et vérifié l'équivalence des critères numériques.**

---

### Historique — 9. POURQUOI B34 ÉCHOUE — V61 ET V62

V61 a étudié les 455 échecs spectrals B34.

Répartition :

- 254 dominés par une erreur sur (c_r).
- 142 dominés par une erreur sur (c_i).
- 59 mixtes.

L'hypothèse selon laquelle l'erreur relative est amplifiée uniquement parce que (c_i) devient très petit a été examinée.

Ce n'est pas l'explication générale : la métrique est relative au module complexe (|c\_{\mathrm{ref}}|), et des erreurs absolues sur (c_r) ou (c_i) peuvent toutes deux entraîner l'échec.

Des régions très difficiles ont été identifiées :

- (M) proche de 0,9–1,0 avec (\alpha) très petit.
- (M) proche de 1,45–1,49 avec petit (\alpha).
- Certaines frontières entre régimes spectraux.

Le réseau manque aussi de supervision sur ces zones.

Parmi les 34 ancres initiales :

- 3 seulement ont (\alpha<0,0044252).
- Aucune dans (0,0044252\leq\alpha<0,007839).
- Une seule dans une région particulièrement délicate à Mach relativement élevé et alpha très faible.

V62 a confirmé que le problème existe déjà sur les ancres TRAIN : **23/34** seulement réussissent le critère spectral de 2 %.

Sur le holdout C11 historique : **3864/5369 = 71,97 %**.

Des audits de gradient ont également identifié une compétition entre les différentes composantes de la loss.

Les termes PDE, Robin, modes et valeurs propres ne tirent pas nécessairement les paramètres neuronaux dans les mêmes directions.

---

### Historique — 10. B35 ET B36 — PREMIÈRES CORRECTIONS DU PINN B

Pour éviter d'utiliser le TEST V55 dans l'optimisation, un protocole de développement C11 distinct a été préparé.

Il contient :

- 34 ancres initiales.
- 128 références spectrales supplémentaires réservées à TRAIN.
- 1074 points de validation C11.
- 229 points de validation modale.
- 4329 coordonnées nonvalidation destinées aux collocations physiques.

Les partitions sont figées et identifiées par des empreintes SHA-256.

#### B35-A

Entraînement de 3000 étapes, learning rate (2\times10^{-5}), avec les 34 ancres originales.

Checkpoint :

`results/learning/global_pinn/C31_B35_JOINT_V1/joint34_steps3000_lr2e-05/`

SHA :

`8f84cb4e5d5d126aac822467566b6f526a37ed771ff6a61d6740984874a5bf51`

Résultats C11 :

- Spectral : **867/1074 = 80,73 %**.
- Modal aligné en phase : 229/229.
- Conjoint positif : 147/229.
- 16 prédictions (c_i<0).

#### B35-B

Même protocole général, mais avec 128 références TRAIN supplémentaires.

Résultats :

- Spectral : 792/1074 = 73,74 %.
- Modal : 229/229.
- Conjoint positif : 127/229.
- Aucun (c_i<0).

La supervision supplémentaire n'a donc pas garanti une amélioration.

B35-A a été retenu pour la suite.

#### B36

Deux entraînements de 3000 étapes ont été menés avec learning rate (5\times10^{-6}) :

- `stable34`
- `balanced162`

Ils sont terminés techniquement, mais aucun checkpoint n'a satisfait l'ensemble des critères de sélection.

Scores spectraux finaux :

- stable34 : 744/1074.
- balanced162 : 700/1074.

**B36 ne fournit pas de remplacement validé pour B35-A.**

---

### Historique — 11. B37 — PCGrad, Adam ET CONFLITS DE GRADIENT

Les audits V65/V66 ont étudié la géométrie des gradients.

Certains gradients associés à la précision spectrale sont en conflit avec ceux des contraintes physiques.

PCGrad a été testé pour réduire ces conflits.

Une première campagne depuis B34 n'a pas amélioré durablement les résultats.

Une nouvelle campagne B37-V2 est repartie de B35-A.

Résultat important :

**PCGrad améliore la validation dès l'étape 1, mais la dégrade fortement à partir de l'étape 2.**

Pour préserver ce résultat, la V3 a reproduit une seule étape et sauvegardé deux checkpoints :

| Modèle         | Spectral C11 | Conjoint + (c_i\geq0) |
| -------------- | ------------ | --------------------- |
| B35-A initial  | 867/1074     | 147/229               |
| PCGrad étape 1 | **887/1074** | **160/229**           |
| Adam étape 1   | 879/1074     | 156/229               |

Les deux checkpoints V3 ont été vérifiés par SHA-256.

PCGrad étape 1 est meilleur que le témoin Adam sur ces critères de développement.

Cependant, cette différence à une étape ne suffit pas à démontrer qu'une méthode d'optimisation est globalement supérieure.

---

### Historique — 12. V67 ET V68 — EXPLICATION DE LA DÉGRADATION

#### V67 — Audit pointwise

La comparaison de B35-A et de PCGrad étape 1 a montré :

- 24 points récupérés.
- 4 points perdus.
- Gain net : 20 réussites.

Les 24 récupérations et les 4 pertes concernent des points initialement très proches du seuil spectral de 2 %.

Sur les 24 récupérations :

- 22 concernent (0,01\leq\alpha<0,05).
- 23 concernent (1,3\leq M<1,51).

Mais l'erreur médiane passe de 1,355 % à 1,489 %.

Cela montre que l'amélioration du nombre de points passant un seuil ne représente pas nécessairement une diminution globale de l'erreur.

#### V68 — Rejeu des étapes 0 à 5

V68 a reproduit les premières étapes de PCGrad et d'Adam en mesurant :

- Les pertes spectrales et physiques sur les minibatchs.
- Les prédictions point par point.
- Les points récupérés/perdus.
- Les déplacements de (c_r) et (c_i).
- Les résultats par région.
- La convergence modale.
- Les résidus physiques.

Pour PCGrad :

| Étape | Réussites spectrales C11 |
| ----- | ------------------------ |
| 0     | 867/1074                 |
| 1     | **887/1074**             |
| 2     | 806/1074                 |
| 3     | 756/1074                 |
| 4     | 728/1074                 |
| 5     | 706/1074                 |

L'étape 2 provoque immédiatement une perte de 81 réussites nettes.

Pendant que les losses TRAIN sur les minibatchs diminuent, les performances C11 se détériorent.

Le phénomène est très régional :

- Région (0,01\leq\alpha<0,05) : amélioration.
- Région (0,05\leq\alpha<0,15) : dégradation majeure.

Dans cette deuxième région, PCGrad passe de **634/639 à 454/639** entre les étapes 1 et 5.

**Conclusion : l'optimisation améliore certaines régions mais détruit une précision auparavant acquise dans d'autres.**

Le problème n'est pas fondamentalement modal : les 229 modes restent réussis.

Ce diagnostic a motivé B38.

---

### Historique — 13. B38 — GARDE-FOUS ET PROTECTION SPECTRALE

L'idée B38 consistait à empêcher une mise à jour Adam de dégrader les régions déjà correctement apprises.

Deux méthodes ont été développées.

#### B38-A : `guard`

PCGrad avec recherche de pas.

Fractions testées :

[\
1,\ \frac12,\ \frac14,\ \frac18,\ \frac1{16},\ \frac1{32}.\
]

Une mise à jour est acceptée uniquement si elle respecte les garde-fous sur les 34 ancres TRAIN, les 128 références supplémentaires, les modes, la positivité et les résidus PDE/Robin.

En cas d'échec, les paramètres et l'état d'Adam sont restaurés.

#### B38-B : `protected`

Même méthode, avec une protection spectrale supplémentaire.

Le modèle PCGrad à l'étape 1 sert de référence pour les prédictions sur 512 coordonnées nonvalidation.

Une pénalité de distillation et une limite sur le déplacement spectral sont ajoutées.

Le programme conserve les garde-fous physiques et spectraux.

#### Premier problème technique

Jobs initiaux :

- 628038
- 628039

Les deux ont échoué à cause d'un test de reproductibilité exigeant une égalité numérique exactement nulle.

Écart observé :

[\
1,3877787807814457\times10^{-17}.\
]

Un correctif FIX1 a remplacé l'égalité stricte par une tolérance absolue de (10^{-14}).

Les scripts originaux sont conservés.

#### B38-FIX1 — DERNIERS RÉSULTATS

Jobs :

| Variante  | Job    | Statut        |
| --------- | ------ | ------------- |
| guard     | 629121 | COMPLETED 0:0 |
| protected | 629122 | COMPLETED 0:0 |

Le rejeu initial reproduit B37-V3.

État de départ des garde-fous :

| Métrique TRAIN                           | Valeur  |
| ---------------------------------------- | ------- |
| Ancres spectrales                        | 26/34   |
| 128 références supplémentaires           | 110/128 |
| Modes sur les ancres                     | 34/34   |
| (c_i<0) sur les 128 TRAIN                | 0       |
| (c_i<0) sur les 512 points de protection | 0       |

Puis les quatre étapes supplémentaires ont donné :

| Étape | guard           | protected       |
| ----- | --------------- | --------------- |
| 2     | REJECT_ROLLBACK | REJECT_ROLLBACK |
| 3     | REJECT_ROLLBACK | REJECT_ROLLBACK |
| 4     | REJECT_ROLLBACK | REJECT_ROLLBACK |
| 5     | REJECT_ROLLBACK | REJECT_ROLLBACK |

Les six fractions de pas ont été rejetées à chacune de ces étapes.

**La raison principale est `extra128_not_worse`.**

Même au pas réduit à 1/32, une dégradation du critère sur les 128 références supplémentaires bloque l'acceptation.

Pour les fractions plus importantes, d'autres contrôles échouent également, notamment les performances par région alpha et parfois les ancres originales.

Pour la variante protégée, le garde-fou sur le déplacement des prédictions intervient aussi sur les plus grands pas.

**Bilan final :**

- guard : 0 étape supplémentaire acceptée ;
- protected : 0 étape supplémentaire acceptée ;
- performances C11 finales inchangées ;
- aucun nouveau checkpoint ;
- résultats diagnostiques et manifests sauvegardés.

Dossier :

`results/analysis/C31_B38_GUARDED_SPECTRAL_PILOT_V1/`

Sous-dossiers :

`guard/`

`protected/`

Scripts :

`code/scripts/analysis/c31_b38_guarded_spectral_pilot_fix1.py`

`code/scripts/hpc/C31_B38_GUARDED_SPECTRAL_FIX1.slurm`

**Conclusion : B38 protège effectivement le modèle contre les mises à jour jugées nuisibles, mais ne produit aucune amélioration.**

Il serait incorrect de conclure que la distillation est inutile, puisque le garde-fou TRAIN commun bloque les deux méthodes.

---

### Historique — 14. DÉFIS DÉJÀ RELEVÉS

Nous avons déjà :

1. Construit les 4000 références classiques et conservé la provenance de toutes les corrections.
2. Résolu des difficultés complexes de racines multiples, convergence du shooting et matching indépendant.
3. Corrigé la reconstruction des modes L40.
4. Vérifié les convergences spectrales et modales sur différentes résolutions.
5. Reconstitué les coûts CPU des références classiques.
6. Calculé les inférences directes des deux PINNs sur 4000 points.
7. Identifié que B34 n'atteignait pas l'objectif malgré ses très bons modes.
8. Comparé les approches PINN-seeded et random shooting.
9. Identifié les régions du domaine difficiles à apprendre.
10. Étudié les différentes contributions de la loss et les conflits de gradients.
11. Testé des enrichissements en supervision classique et des fine-tunings.
12. Comparé PCGrad et Adam.
13. Reproduit et sauvegardé un meilleur état intermédiaire après une seule étape.
14. Démontré que l'amélioration du seuil de réussite peut masquer une dégradation de la précision médiane.
15. Identifié la redistribution régionale de l'erreur pendant l'entraînement.
16. Développé et vérifié le retour arrière des mises à jour B38.
17. Commencé à organiser et sécuriser le dépôt pour la future exploitation scientifique et publication.

---


---

**FIN DE PASSATION — 14 décembre 2026. Reprendre à la section 1.**
