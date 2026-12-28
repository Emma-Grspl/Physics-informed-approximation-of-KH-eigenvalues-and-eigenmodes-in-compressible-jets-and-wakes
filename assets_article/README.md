# Données pour les figures et le supplément

Aucune nouvelle figure scientifique ni aucun nouveau résultat n'a été calculé pendant la consolidation. Les tables et champs nécessaires sont conservés avec les scripts de scoring. Les figures finales devront citer les manifestes ci-dessous et préserver seeds, dénominateurs, pipelines et échecs.

| Usage | Sources locales |
|---|---|
| Précision directe et cartes d'erreur | `results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/POINTWISE.csv`, chunks/PREDICTIONS.npz, références P2 |
| Initialisation et résolution | `results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL`, chunks, alias et diagnostics |
| Temps et distributions | `results/benchmarks/PARTIII_P3_CPU_BENCHMARK_RUN_V1_20261220/FINAL`, timings bruts et panel |
| Sensibilité des seuils et dérivées | `results/robustness/PARTIII_P4_P5_P6_POSTPROCESS_RUN_V1_20261222/FINAL` |
| Effet de la loss physique | `results/ablations/PARTIII_P9_MATCHED_ABLATION_RUN_V1_20261223/FINAL`, historiques de train appariés |
| Raccordement d'experts | `results/interface/PARTIII_P10_INTERFACE_RUN_V1_20261222/FINAL`, probes, prédictions et recouvrement P2 |
| Budgets et couverture des coûts | `results/computational_cost/PARTIII_P11_COST_AUDIT_RUN_V1_2_20261222/FINAL`, deux versions antérieures conservées |
| Histoire des budgets et échecs de garde-fous | `reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1`, synthèses de provenance |

`historical_proposals` conserve les anciennes figures PDF/PNG/SVG, données TEST_BRANCH_UNIFORM et scripts F01/F02. Ces figures ne sont pas automatiquement les figures finales de l'article : leur géométrie et leur protocole précèdent le freeze P2. Le script de génération historique comportant des dépendances non retenues est signalé dans MISSING_DEPENDENCIES ; aucune autonomie d'exécution de ces anciennes propositions n'est revendiquée.

Le manuscrit et la composition des figures finales n'ont pas encore été créés : la demande traitée porte sur leur dossier scientifique autonome. Aucun dossier article/supplementary vide n'a été ajouté.
