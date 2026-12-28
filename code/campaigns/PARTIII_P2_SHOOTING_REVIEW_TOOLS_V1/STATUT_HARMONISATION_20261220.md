# Part III — État de l’harmonisation au 20 décembre 2026

La nomenclature ci-dessous reprend les blocs complémentaires P0–P12 de la
référence couche de mélange, adaptés au jet-sillage. Les preuves et statuts
concernent uniquement Part III ; les résultats des deux projets restent distincts.

| Bloc | État Part III | Travail restant |
|---|---|---|
| P0 — Préservation, provenance et exclusions | Audits, sceaux et exclusions réalisés dans le périmètre documenté | Conserver les limites d’exhaustivité historique dans la rédaction |
| P1 — Baselines informées sur les références historiques | Campagne complète vérifiée | Intégration dans la synthèse et complément de coût des initialisations dans P3 |
| P2 — Évaluation indépendante | Références 2000/2000 certifiées ; 9000 prédictions directes ; 27000 shootings logiques terminés | Audit final des sorties et des cinq échecs neuronaux, comparaisons appariées et par région |
| P3 — Benchmark computationnel | À préparer | Chronométrages répétés sur CPU commun ; pression et dérivée, routage, initialisations, solveur et certification ; périmètres explicités |
| P4 — Sensibilité aux seuils | Seuils strict/canonique/permissif déjà calculés dans les sorties P1/P2 | Consolider les tableaux ; aucune modification des seuils après observation |
| P5 — Analyse des échecs | Diagnostics disponibles | Classifier tous les échecs et analyser notamment les cinq échecs PINN-seeded |
| P6 — Précision des dérivées | AD/FD4 et erreurs relatives mesurés en P2 direct | Analyse par région et synthèse ; contrôles physiques ciblés si nécessaires |
| P7 — Structure spectrale et branches | Continuation et cohérence locale établies pour les références P2 | Investigations classiques ciblées seulement si l’audit révèle des racines alternatives ou ambiguïtés ; aucune unicité globale revendiquée |
| P8 — Précision des références | Banque P2 certifiée et auditée aux trois niveaux | Documenter les contrôles et les limites ; pas de nouvelle campagne globale imposée |
| P9 — Ablation data-only | Non réalisée à protocole final comparable | Optionnelle si l’article ne revendique pas un gain causal de la physique sur un réseau data-only |
| P10 — Continuité entre experts | À contrôler pour B à alpha=0.1 | Évaluer les deux experts sur l’interface et le voisinage ; écarts spectraux et modaux après alignement |
| P11 — Coût de construction | À consolider à partir des traces | Références TRAIN, entraînements, héritage et coût d’amortissement ; ne pas inventer les coûts manquants |
| P12 — Consolidation éditoriale | Formulation et références classiques déjà rédigées en partie | Méthodologie finale, résultats, figures, supplément et reproductibilité ; corps de 25 pages maximum, assets compris, au plus trois sous-sections par section |

Les deux lots de calcul clairement identifiés après la clôture de P2 sont P3
(chronométrages) et P10 (interface des experts B). Le volume d’éventuels contrôles
supplémentaires P6/P7 dépend de l’analyse des fichiers. Les autres blocs demandent
surtout une exploitation des données existantes et de la documentation. Aucun
nouvel entraînement n’est prévu à ce stade ; une éventuelle ablation P9 requiert
un protocole distinct si cette revendication est retenue.

## Résultats P2 affichés par Jean Zay

815/815 tâches, 26055/26055 calculs physiques, 27000 essais logiques, 945 alias,
81000 lignes de pipeline. Statut `P2_SHOOTING_SCORED_COMPLETE`.
Le pipeline principal est le pipeline commun augmenté avec certification.

| Modèle | Direct | Après shooting certifié |
|---|---:|---:|
| A27 | 2999/3000 | 3000/3000 |
| B46 | 2734/3000 | 2995/3000 |
| B50 | 2666/3000 | 3000/3000 |

Les réalisations partagent leurs coordonnées et ne sont pas des points indépendants.
Les résultats P2 concernent le support géométrique gelé, dont la densité diffère
de REF2000. Le chronométrage actuel du shooting exclut les initialisations et
l’inférence préalable ; il ne suffit pas pour un speedup de bout en bout.

Sources : matrice d’harmonisation du 15 décembre 2026 ; protocole et revue des
références P2 du 18 décembre ; archives P1/P2 déjà vérifiées ; sortie du statut
Slurm et manifeste P2 shooting transmis le 20 décembre. La revue compacte à
exporter doit encore permettre de contrôler les fichiers effectifs du dernier run.
