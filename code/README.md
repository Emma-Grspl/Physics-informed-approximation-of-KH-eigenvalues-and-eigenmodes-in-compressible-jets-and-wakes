# Sources et points d'entrée

Les scripts scientifiques originaux sont conservés sans modification d'octets. `campaigns/` contient les kits figés ; `historical` est un lien interne vers la collection de sources scellée. Le tableau indique les workflows retenus, leurs entrées et leurs sorties figées. Il n'est pas une instruction de lancer les calculs.

| Fonction | Point d'entrée / source | Entrées et résultats |
|---|---|---|
| Référence classique P2 | `campaigns/PARTIII_P2_CLASSICAL_FULL_V1/full.py`, `p2.py`, noyaux C48–C52 | géométrie figée ; `results/classical_references` |
| Entraînement canonique et filiation | `reproduction/stage/code/scripts/learning`, scripts Slurm originaux ; `CORE_CONTEXT_MAPPING.csv` | ancres `assets`, parents et racines isolées de `results/learning/global_pinn` ; ne pas substituer des homonymes racine |
| Inférence A27/B46/B50 | `campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/predict.py` | `--stage` configurable, références P2, CHECKPOINTS.json et runtime scellé ; `results/direct_predictions` |
| Shooting | `campaigns/PARTIII_P2_SHOOTING_V1/shoot.py` | initialisations directes, références et plan figé ; `results/shooting` |
| Mesures CPU | `campaigns/PARTIII_P3_CPU_BENCHMARK_V1/bench.py` | `--work`, plan, panel et sorties P2 ; `results/benchmarks` ; matériel attendu par le protocole |
| Évaluation historique harmonisée | `reproduction/stage/_release/home_sources/c54_final_scoring_v2.py` | C52, C53 et prédictions scellées ; métriques historiques séparées |
| Post-traitement | `campaigns/PARTIII_P4_P5_P6_POSTPROCESS_V1/post.py` | P1/P2/P10, `--work` configurable ; `results/robustness` |
| Ablation appariée | `campaigns/PARTIII_P9_MATCHED_ABLATION_V1/{control,train,evaluate}.py` | préparation figée `data/matched_ablation_inputs`, protocole et bras appariés ; `results/ablations` |
| Interfaces | `campaigns/PARTIII_P10_INTERFACE_V1/p10.py` | géométrie/probes scellées et modèles P2 ; `results/interface` |
| Coûts | `campaigns/PARTIII_P11_COST_AUDIT_V1/cost.py` | collecte historique et pièces de coûts déjà conservées ; `results/computational_cost` |
| Figures anciennes | `assets_article/historical_proposals/08_generation_scripts` | propositions historiques, nécessitant adaptation éditoriale ; voir `assets_article/README.md` |

`reproduction/work` restitue l'espace WORK par liens relatifs internes. `reproduction/stage` est la racine Part_III de la release. Pour les entraînements B46/B50 isolés, respecter la racine `03_Nxx_ISOLATED/Part_III` indiquée par la filiation, ainsi que les parents propres à chaque seed ; l'adaptateur générique ne choisit pas ce contexte automatiquement. Les scripts d'orchestration qui démarrent un autre interpréteur Python ne transmettent pas automatiquement la transformation en mémoire : invoquer chaque point d'entrée via l'adaptateur avec ses arguments et son contexte. Les sources et lanceurs sont conservés pour une reproduction future sur un environnement compatible ; leur exécution numérique n'a pas été testée ici.

Les collecteurs PREP/EXCEPTION P2 et STORE/Slurm P11 sont des outils de collecte de provenance. Leur fonctionnement historique peut demander les archives distantes ; les inputs finaux et rapports nécessaires sont déjà matérialisés. Ne pas considérer les anciens exemples de tests ou les collecteurs comme des étapes obligatoires de l'exploitation des résultats figés.
