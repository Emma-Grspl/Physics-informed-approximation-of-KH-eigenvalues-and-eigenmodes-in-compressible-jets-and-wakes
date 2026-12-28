# Stockage — mesure du 24 décembre 2026

Les valeurs utilisent 1 Go = 10⁹ octets. Les tailles logiques additionnent les chemins de fichiers ordinaires sans suivre les liens symboliques. Les octets uniques comptent les inodes une seule fois ; les blocs alloués viennent de `st_blocks×512`. Les nombres de membres imbriqués ne doivent pas être additionnés comme un espace disque.

## Sources et cible

| Ensemble | Taille logique | Octets uniques par inode | Blocs de fichiers alloués |
|---|---:|---:|---:|
| Part_III | 11.415 Go | 11.415 Go | 11.515 Go |
| Part_III_JEAN_ZAY_20261223 | 25.643 Go | 25.643 Go | 25.643 Go |
| ARTICLE_JET_SILLAGE | 6.262 Go | 6.002 Go | 6.110 Go |

Les deux sources représentent **37.058 Go logiques**. Le seul conteneur 05_HISTORICAL_STORE représente **21,324 Go** ; il n'est pas copié dans la cible. La release canonique décompressée occupe environ 3,220 Go avant déduplication et justifie la conservation de ses contextes et de son sceau.

Le dossier final contient 36,527 chemins ordinaires et 27,881 inodes de fichiers distincts. La sélection source représente 5.606 Go logiques et 5.346 Go de contenus SHA distincts. La différence vient de copies identiques nécessaires aux chemins des kits et contextes isolés, dédupliquées par liens physiques internes.

## Catégories scientifiques sélectionnées

| Catégorie | Octets logiques sélectionnés |
|---|---:|
| A — ARTICLE_CORE | 670,991,136 (0.671 Go) |
| B — SUPPLEMENTARY | 3,129,324,346 (3.129 Go) |
| C — REPRODUCIBILITY | 948,733,588 (0.949 Go) |
| D — SCIENTIFIC_PROVENANCE | 856,714,405 (0.857 Go) |

Ces catégories portent sur les fichiers sélectionnés. Les registres et documents créés par la consolidation s’ajoutent comme provenance D. Les comptes d’entrées A–G de RETENTION_MATRIX incluent conteneurs, membres et occurrences : ils ne représentent pas des copies supplémentaires.

## Modèles, données et résultats

| Vue sémantique | Taille logique | Taille des contenus SHA distincts |
|---|---:|---:|
| Modèles/parents/ablations (.pt/.pth/.ckpt) | 0.777 Go | 0.637 Go |
| Inputs scientifiques : assets, références historiques et P2, préparation P9 | 0.310 Go | 0.300 Go |

`results/` représente **2.024 Go** logiques ; la release `reproduction/` représente **3.220 Go**. Les modèles et données précédents sont déjà inclus dans ces dossiers : ces vues se recouvrent et ne doivent pas être additionnées. `documentation/` représente 0.993 Go, incluant preuves sources et registres de consolidation.

## Fichiers volumineux

La liste exhaustive des fichiers d’au moins 20 Mo, avec catégorie et justification individuelle, figure dans LARGE_FILES.csv. Les quinze plus gros sont :

| Fichier | Taille | Justification |
|---|---:|---|
| `reproduction/stage/_release/evidence/PARTIII_ARCHIVE_AUDIT_V1_20261214_154412/RESOLUTION.csv` | 0.155 Go | Preuve exhaustive de réconciliation/filiation : homonymes, références historiques et identité par contenu; sceau ou audit de sélection conservé. |
| `documentation/provenance/earlier_mac/PARTIII_HARMONIZATION_AUDIT_V1_20261215_141810/REVIEW/MANIFEST_REFERENCES.csv` | 0.108 Go | Preuve exhaustive de réconciliation/filiation : homonymes, références historiques et identité par contenu; sceau ou audit de sélection conservé. |
| `documentation/provenance/earlier_mac_unique/documentation/PARTIII_HARMONIZATION_AUDIT_V1_20261215_141810/REVIEW/MANIFEST_REFERENCES.csv` | 0.108 Go | Preuve exhaustive de réconciliation/filiation : homonymes, références historiques et identité par contenu; sceau ou audit de sélection conservé. |
| `documentation/consolidation/HISTORICAL_REMOTE_ARCHIVE_INDEX.csv` | 0.101 Go | Audit exhaustif demandé : inventaire, traçabilité, rétention et récupération sans conserver les archives brutes. |
| `documentation/consolidation/INVENTORY_FULL.csv` | 0.094 Go | Audit exhaustif demandé : inventaire, traçabilité, rétention et récupération sans conserver les archives brutes. |
| `documentation/consolidation/DUPLICATES_AND_CONFLICTS.csv` | 0.085 Go | Audit exhaustif demandé : inventaire, traçabilité, rétention et récupération sans conserver les archives brutes. |
| `results/historical_baselines/PARTIII_P1_V3_FULL_RUN_V1_20261215/FINAL/POINTWISE.csv` | 0.075 Go | Résultats au point : seeds, dénominateurs, pipelines et échecs nécessaires aux tableaux, comparaisons et figures. |
| `reproduction/stage/results/analysis/C31_independent4000_COMPACT_v1/c31_results.sqlite` | 0.072 Go | Banque compacte classique et état de migration : provenance des géométries, racines et diagnostics; état de migration distinct, non supposé redondant. |
| `reproduction/stage/results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1/C54_FINAL_SCORING_V2/POINTWISE.csv` | 0.071 Go | Résultats au point : seeds, dénominateurs, pipelines et échecs nécessaires aux tableaux, comparaisons et figures. |
| `results/shooting/PARTIII_P2_SHOOTING_RUN_V1_20261219/FINAL/NUMERICAL_DIAGNOSTICS.jsonl` | 0.068 Go | Diagnostics exhaustifs, certification, raffinements et échecs : empêcher une sélection favorable et permettre l’audit des pipelines. |
| `documentation/consolidation/RETENTION_MATRIX.csv` | 0.065 Go | Audit exhaustif demandé : inventaire, traçabilité, rétention et récupération sans conserver les archives brutes. |
| `reproduction/stage/results/analysis/C31_independent4000_COMPACT_v1/c31_results_at_migration.sqlite` | 0.060 Go | Banque compacte classique et état de migration : provenance des géométries, racines et diagnostics; état de migration distinct, non supposé redondant. |
| `documentation/consolidation/DEPENDENCY_MATRIX.csv` | 0.052 Go | Audit exhaustif demandé : inventaire, traçabilité, rétention et récupération sans conserver les archives brutes. |
| `reproduction/stage/_release/evidence/PARTIII_PREFREEZE_REPORT_V1_20261214_142852/DEPENDENCIES.csv` | 0.051 Go | Preuve exhaustive de réconciliation/filiation : homonymes, références historiques et identité par contenu; sceau ou audit de sélection conservé. |
| `reproduction/stage/results/analysis/C47_AB_A27_B46_SHOOTING_3SEEDS_V1/C53_SHOOTING_CERTIFICATION_V1/FINAL/RESULTS.jsonl` | 0.049 Go | Diagnostics exhaustifs, certification, raffinements et échecs : empêcher une sélection favorable et permettre l’audit des pipelines. |

Les résultats bruts P1/P2/P3 conservés permettent de vérifier certification, alias, erreurs, chronométrages et variations de replay. Les modes P2/P9/P10 permettent les futures figures sans relancer de modèle. Aucune preuve n’établissait qu’un seul tableau de synthèse suffisait à remplacer ces champs et diagnostics. Les grands tableaux d’audit garantissent la réconciliation des sources et la traçabilité des choix ; ils ne sont pas des archives historiques recopiées.

## Espace potentiellement libérable

Après validation de l’autonomie et de la garde distante des éléments historiques, retirer les deux sources éliminerait 37.058 Go de chemins logiques. La somme actuelle des blocs de fichiers des deux sources, dédupliquée par inode, est 37.158 Go. Cette valeur est une estimation de l’allocation observable, **pas une garantie de gain immédiat** : clones APFS, compression, snapshots et métadonnées peuvent changer la récupération réelle. La cible a ses propres inodes, sans liens physiques vers les sources.

Aucune suppression n’a été effectuée ni autorisée par ce rapport. Les éléments G et OLD-only sans garde distante démontrée doivent rester disponibles. Le statut de consolidation du périmètre de publication n’autorise pas à supprimer l’unique copie d’un historique non résolu.

## Espace temporaire

Le répertoire de travail `/private/tmp/jet_sillage_audit` représente actuellement 2.800 Go de blocs de fichiers (2.714 Go logiques). Il contient la base d’inventaire et les preuves textuelles mises en cache, sans extraction intégrale des archives imbriquées. Il est extérieur à la publication et n’est requis par aucun de ses workflows ; il reste disponible pour contrôle de la construction. Aucun nettoyage définitif n’a été effectué pendant cette phase.

Les valeurs exactes et les définitions de périmètre sont dans STORAGE_METRICS.json. Mesure prise après construction ; les tout derniers comptes rendus de validation ajoutent seulement quelques kilo-octets.
