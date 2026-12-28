# Rapport de consolidation — 24 décembre 2026

Le dossier `ARTICLE_JET_SILLAGE` rassemble les résultats figés, modèles, ancres, références, sources, diagnostics et preuves nécessaires au périmètre de publication décrit dans la chronologie. Le statut machine final est dans INTEGRITY_REPORT.json ; la validation locale reproductible est dans FINAL_LOCAL_VALIDATION.json. La validation est **statique et documentaire** : elle ne revendique ni une nouvelle reproduction numérique, ni une disponibilité distante vérifiée.

**Statut : ARTICLE_JET_SILLAGE_CONSOLIDATION_COMPLETE**, pour la consolidation statique du périmètre de publication retenu. Le contrôle autonome final est PASS : 36 439 fichiers ordinaires originaux, 14 073 liaisons scellées, 130 contextes de filiation, 422 liaisons de bundles et 92 liens internes vérifiés. Les 1 162 compilations incluent les chemins symboliques vers des scripts déjà comptés parmi les 1 139 sources ordinaires. Aucun calcul scientifique n’a été exécuté.

## Intégrité et provenance

Les deux transferts ont été inventoriés récursivement : **642 181 entrées**, dont 397 488 du transfert récent et 244 693 de l'ancien. **17 839 conteneurs** ont été lus, incluant les archives imbriquées et les conteneurs ZIP/NPZ (ce nombre n'est donc pas celui des seules archives TAR). Les octets des membres ordinaires ont été hachés ; les membres ZIP/NPZ ont aussi été soumis à leur contrôle CRC. Aucune erreur de lecture n'a été enregistrée.

Le SHA256 d'EXPORT_MANIFEST.json est exactement `0984b5eea556e05521f6c2dc9143b2b482100c76a2111d95c33e23b9724c1839`. Les empreintes de SHA256SUMS et d'EXPORT_MANIFEST correspondent aux fichiers transférés. Les cinq manifestes de groupes et quatre manifestes de campagnes froides correspondent à leurs membres, tailles, types, liens et empreintes. Les 24 alias et les trois racines HOME/WORK/STORE ont été vérifiés contre l'instantané transféré. Cela ne constitue pas une interrogation de Jean Zay.

La release sélectionnée comporte **14 073 liaisons scellées** ; les **130 réconciliations de contexte** des modèles sont présentes et identiques. Les douze manifestes FINAL de publication ont leurs artefacts conservés. Les neuf checkpoints canoniques sont vérifiés par SHA256 et par leur lien à CHECKPOINTS.json. Les 422 liaisons de bundles des kits sont exactes. Les archives ZIP des checkpoints sont vérifiées sans désérialisation pickle ni import Torch.

Le contrôle des sources n'a constaté aucune modification de contenu par cette opération. Un changement de blocs alloués du gros conteneur historique, sans changement de taille, inode, date de modification ni mode, a déclenché une relecture SHA256 complète : empreinte toujours identique. Ce constat est dans SOURCE_ALLOCATION_RECHECK.json.

## Sélection et organisation

**36 474 entrées sources** sont matérialisées, pour 5 605 763 475 octets logiques avant déduplication et rapports. Les copies identiques sont dédupliquées uniquement à l'intérieur du nouveau dossier. Les tables complètes indiquent pour chaque entrée source son contenu, sa catégorie et la destination ou l'équivalent conservé.

La release canonique d'environ 3,22 Go décompressés reste complète afin de préserver son sceau, ses contextes de filiation, ancres, checkpoints parents, références et diagnostics. Ce choix conservateur est distinct d'une copie de l'intégralité des archives historiques. Les bruts des campagnes froides P1/P2/P3 sont extraits sélectivement dans les campagnes retenues pour conserver certification, diagnostics, alias, replay et timings ; les enveloppes d'archives froides ne sont pas recopiées. Les 21,324 Go du conteneur 05_HISTORICAL_STORE ne figurent pas dans le dossier final.

Les informations historiques utiles à la sélection des architectures, budgets et modèles sont conservées sous forme de manifestes, rapports, scripts, synthèses et preuves. Les poids intermédiaires historiques non nécessaires sont indexés. Les données défavorables, les échecs N42–N44, les cinq échecs PINN-shooting P2, la variation de replay P3 et les limites de coût P11 sont préservés.

Les modèles canoniques sont A27 seeds 12345/23456/34567, B46 et B50 seeds 12345/34567/54321. MODEL_REGISTRY distingue ces neuf identités, leurs occurrences exactes, les parents/ablations et les 30 poids d'experts P9. Le nom seul n'a jamais servi à décider d'une identité. Les homonymes de contenu différent sont listés dans DUPLICATES_AND_CONFLICTS.

## Rétention

A : résultats principaux et données essentielles ; B : diagnostics, comparaisons, ablations et supplément ; C : sources, modèles/inputs et contexte de reproduction ; D : provenance scientifique. E : éléments historiques STORE hors périmètre des expériences retenues ; F : contenu exact déjà conservé, cache régénérable, structure ou enveloppe de transfert ; G : rôle, récupération ou garde distante encore non établis. Les critères et références sont détaillés ligne par ligne.

Une catégorie attribuée à un membre interne de NPZ/ZIP ne signifie pas une deuxième copie : `RETAINED_INSIDE_CONTAINER` indique que le membre est déjà préservé dans son conteneur. Les nombres de l'inventaire incluent les répliques et niveaux imbriqués ; ils ne doivent pas être additionnés comme un espace disque.

13 844 occurrences de fichiers de l'ancien transfert ont une empreinte absente du nouveau : 7 146 fichiers du système de fichiers et 6 698 membres imbriqués. Beaucoup sont des environnements locaux régénérables, mais d'autres sont des preuves, propositions de figures ou données historiques. Les pièces utiles identifiées ont été récupérées, dont le fichier de continuité requis par C48. Les autres restent explicitement indexées ; une copie distante de l'ancien supplément n'a pas été démontrée.

## Dépendances et portabilité

DEPENDENCY_MATRIX décrit 125 880 observations d'imports, chemins, liaisons SHA et lanceurs. Les imports externes scientifiques identifiés sont déclarés dans configs ; aucune installation n'a été effectuée. Les versions observées sur Jean Zay sont Python 3.11.6, NumPy 1.24.4, SciPy 1.11.4, pandas 2.1.3, Torch 2.1.1/CUDA 11.8. Les versions d'outils d'audit locaux, plus récents, restent séparées dans SOFTWARE_VERSION_EVIDENCE et ne sont pas des substitutions à l'environnement scientifique. La version exacte de matplotlib des figures anciennes n'est pas établie.

Les plans P2/P3, checkpoints, inputs, références et bundles sont contrôlés localement. Les liens symboliques sont relatifs, internes et résolus. Les racines des anciennes machines apparaissent uniquement dans les preuves ou dans les sources figées prises en charge par l'adaptateur ; aucune liaison de données vers les anciens dossiers Mac n'est créée. `tests/verify_publication.py` se suffit du dossier final et de la bibliothèque standard.

L'adaptateur transforme en mémoire les seuls chemins ; les sources originales et leurs empreintes sont préservées. Son test synthétique de chemins et sa compilation de 1 139 scripts ne lancent aucun code scientifique. Les 114 adaptations détectées sont consignées dans STATIC_VALIDATION. Les sous-processus, contextes d'apprentissage isolés et paramètres de site doivent être configurés explicitement pour une exécution future ; aucun succès numérique d'exécution future n'est affirmé.

MISSING_DEPENDENCIES rassemble les absences historiques relevées, avec l'impact sur le périmètre. Les anciennes collectes STORE, les poids A42 abandonnés, les ablations C31 antérieures et les tests de provenance ne sont pas des inputs obligatoires des résultats figés actuels. Les références SHA historiques non matérialisées restent dans DEPENDENCY_MATRIX ; elles ne sont pas silencieusement déclarées résolues. Le registre peut encore porter UNRESOLVED sur des sous-campagnes historiques sans bloquer la consultation des résultats sélectionnés.

## Lecture et récupération des registres

INVENTORY_FULL : une ligne par entrée, `file_id` unique. SOURCE_REGISTRY : racines OLD/NEW et conteneurs A<file_id>, avec `parent_source_id` ; remonter cette chaîne reconstitue exactement l'archive externe et chaque chemin interne. ARCHIVE_REGISTRY donne format, taille, empreinte et contrôle. PATH_MAPPING relie les copies conservées à leurs entrées d'origine. Les références aux chemins sources dans ces tables sont de la provenance, pas des dépendances d'exécution.

HISTORICAL_REMOTE_ARCHIVE_INDEX donne les localisations STORE issues du transfert, les chemins internes, les empreintes et les motifs. `TRANSFER_SNAPSHOT_ONLY` signifie emplacement déclaré dans l'instantané, disponibilité actuelle non vérifiée. `UNCONFIRMED_KEEP_SOURCE` signifie qu'aucune garde distante ne peut être présumée. La chaîne de source fournit le nom exact de l'archive à récupérer ; ne pas considérer un membre imbriqué comme un fichier déjà déployé à la racine STORE.

## Limites et suppression des sources

Aucun calcul scientifique n'a été relancé, aucun job créé, aucun checkpoint désérialisé, aucun fichier source modifié ou supprimé. ARTICLE_KH est resté un témoin méthodologique en lecture seule. La validation ne couvre pas une égalité bit à bit de nouveaux calculs sur une autre machine.

La conservation distante des éléments E et surtout G/OLD-only doit être confirmée avant une éventuelle suppression des deux transferts. Le gain potentiel chiffré dans STORAGE_REPORT n'est pas une autorisation de suppression. Les limitations scientifiques (développement non aveugle, garde-fous, coûts incomplets, distinction entre accord et exactitude) restent constitutives des résultats et ne sont pas des anomalies à corriger par une sélection favorable.
