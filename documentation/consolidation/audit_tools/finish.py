import pathlib,json,csv,os,shutil,collections,hashlib,datetime
B=pathlib.Path('/private/tmp/jet_sillage_audit');O=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE');C=O/'documentation/consolidation'
def write(p,s):
 p=O/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(s.strip()+'\n')
def link(p,t):
 p=O/p;t=O/t;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists() and not p.is_symlink():p.symlink_to(os.path.relpath(t,p.parent))
(O/'tests').mkdir(exist_ok=True);shutil.copyfile(B/'verify_publication.py',O/'tests/verify_publication.py')
for src,name in [('static_gate.json','STATIC_VALIDATION.json'),('bundle_checks.json','BUNDLE_VALIDATION.json'),('plan_path_review.json','HISTORICAL_PLAN_PATHS.json'),('allocation_recheck.json','SOURCE_ALLOCATION_RECHECK.json')]:shutil.copyfile(B/src,C/name)
# Preserve construction tools as provenance, not runtime dependencies of publication.
for n in ['audit.py','build.py','verify.py','dependencies.py','report.py']:
 (C/'audit_tools').mkdir(exist_ok=True);shutil.copyfile(B/n,C/'audit_tools'/n)
write('documentation/consolidation/audit_tools/README.md','''# Outils de construction de l'audit
Ces cinq programmes documentent la collecte, la sélection et la génération des registres. Ils utilisent les emplacements historiques et une base SQLite temporaire ; ce ne sont pas des dépendances d'exécution de la publication. Ne pas les lancer pour vérifier le dossier autonome. Utiliser `tests/verify_publication.py`, qui ne lit que ce dossier et ne requiert aucune bibliothèque scientifique. Les CSV publiés contiennent l'inventaire, les identifiants de sources, les empreintes et les décisions ; la base temporaire n'est pas nécessaire pour les consulter.
''')
link('data/independent_test/reference','results/classical_references/PARTIII_P2_CLASSICAL_FULL_RUN_V1_20261216/FINAL')
link('data/independent_test/geometry','code/campaigns/PARTIII_P2_GEOMETRY_FREEZE_V1')
link('data/matched_ablation_inputs','results/ablations/PARTIII_P9_PREP_RUN_V1_20261222')
oldfig='documentation/provenance/earlier_mac_unique/Part_III_article/article'
if (O/oldfig).exists():link('assets_article/historical_proposals',oldfig)
write('README.md','''# ARTICLE_JET_SILLAGE

Dossier de publication consacré à l'approximation neuronale des valeurs propres et modes de pression des jets et sillages compressibles. Consolidation du 24 décembre 2026 à partir de deux transferts locaux. Aucun entraînement, calcul classique, shooting, benchmark ou accès Jean Zay n'a été exécuté. Les trois dossiers sources, dont ARTICLE_KH, n'ont pas été modifiés.

Le statut détaillé et ses limites figurent dans [le rapport de consolidation](documentation/consolidation/CONSOLIDATION_REPORT.md) et [le contrôle d'intégrité](documentation/consolidation/INTEGRITY_REPORT.json). Le [rapport de stockage](documentation/consolidation/STORAGE_REPORT.md) distingue les octets logiques et les blocs alloués. La présence distante des archives n'a pas été vérifiée : **conserver les deux transferts jusqu'à validation d'une éventuelle suppression**, particulièrement les éléments OLD-only classés G.

| Besoin | Emplacement |
|---|---|
| Protocole, chronologie et limites scientifiques | [scientific_protocol](documentation/scientific_protocol/SCIENTIFIC_CHRONOLOGY.md) |
| Identités des neuf modèles A27/B46/B50 | [MODEL_REGISTRY.csv](documentation/consolidation/MODEL_REGISTRY.csv), `models/canonical` |
| Kits scientifiques et points d'entrée | [code/README.md](code/README.md), `code/campaigns` |
| Références P2 et géométrie indépendante figée | `data/independent_test` |
| Ancres, parents et contextes d'apprentissage | `reproduction/stage/assets`, `reproduction/stage/results/learning`, `data/matched_ablation_inputs` |
| Résultats figés, pointwise, échecs et diagnostics | `results/`, [carte des données de figures](assets_article/README.md) |
| Inventaire des deux transferts, archives comprises | [INVENTORY_FULL.csv](documentation/consolidation/INVENTORY_FULL.csv) et [SOURCE_REGISTRY.csv](documentation/consolidation/SOURCE_REGISTRY.csv) |
| Décisions de rétention et récupération historique | [RETENTION_MATRIX.csv](documentation/consolidation/RETENTION_MATRIX.csv), [index distant](documentation/consolidation/HISTORICAL_REMOTE_ARCHIVE_INDEX.csv) |
| Vérification locale sans calcul scientifique | `python3 -B tests/verify_publication.py` |

A27 : seeds **12345, 23456, 34567**. B46 et B50 : seeds **12345, 34567, 54321**. Les homonymes expérimentaux ne remplacent jamais ces identités SHA256. L'ablation P9 conserve ses deux bras et ses 30 poids d'experts.

La release scellée `reproduction/stage` conserve ses chemins relatifs afin de préserver ses 14 073 liaisons d'intégrité et les contextes isolés B46/B50. Les alias de navigation sont relatifs et internes au dossier. Les contenus identiques sont dédupliqués par liens physiques internes ; ils ne sont jamais liés physiquement aux transferts sources. Considérer les données figées comme immuables : pour travailler sur une variante, créer une copie indépendante plutôt qu'éditer un fichier en place.

Les chemins historiques absolus demeurent dans les sources et manifestes de provenance. L'[adaptateur de chemins](documentation/reproducibility/PATH_ADAPTATIONS.md) les résout en mémoire ; sans `--execute`, il compile seulement le script. Les scripts Slurm restent des lanceurs propres à leur site. Les anciens collecteurs STORE ne font pas partie des workflows locaux nécessaires aux résultats figés.

Les résultats C52/C54 sur les géométries historiques et les résultats P2 sur la nouvelle géométrie ne sont pas interchangeables. B50 porte une qualification de développement non aveugle ; les règles de raccordement B46/B50 utilisent de l'information de développement. Les échecs ne sont pas retirés des tableaux. Les propositions de figures anciennes restent identifiées comme historiques.
''')
write('documentation/scientific_protocol/SCIENTIFIC_CHRONOLOGY.md','''# Chronologie scientifique et périmètre de publication

Cette synthèse repose sur les protocoles, manifestes, scripts et résultats transférés. Elle n'est pas un nouveau calcul. Les dates de fichiers d'archive ne prouvent pas les dates d'expériences. Le registre CAMPAIGN_REGISTRY recense 378 désignations et conserve explicitement les champs non établis. Les références ci-dessous sont relatives à la racine du dossier de publication.

## Conventions physiques et métriques

La passation scellée (`reproduction/stage/_release/plan/PASSATION_COMPLETE.md`, sections 3–12 et annexe historique) décrit le jet de Bickley U_J=sech²(y), son profil complémentaire U_W=1−sech²(y), c=cr+i ci et omega_i=alpha ci. A/B désignent la parité **impaire/paire de la pression**, pas automatiquement jet/sillage. Les sources exactes gouvernent le profil et les conventions de chaque calcul. Aucune métrique de l'article couche de mélange n'a été importée.

Le score final C54 (`_release/home_sources/c54_final_scoring_v2.py`, fonctions `modal_exact`, `score`) utilise la grille native complète à 751 points, avec masque |y|≤12 et |p_ref|>2 % du maximum, au moins 32 points. L'alignement complexe de pression est calculé par produit hermitien sur le masque : a=<p,p_ref>/<p,p>. L'erreur relative compare a p à p_ref ; les overlaps sont les modules des produits hermitiens normalisés. Les seuils modaux canoniques sont p_rel≤0,35, p_overlap≥0,90 et q_overlap≥0,80. La dérivation FD4 précède le masquage ; `fd4_exactref` compare la dérivée prédite FD4 à la dérivée classique ODE. La dérivée AD/storedq et la grille commune 241 sont des diagnostics distincts. La parité est ordinaire, sans conjugaison.

Le score spectral harmonisé impose ci_pred>0, les erreurs absolues cr/ci≤0,01, les erreurs régularisées par max(|composante_ref|,0,05)≤0,10, et alpha×|delta ci|≤0,002. Le seuil historique de 2 % sur l'erreur relative complexe est conservé comme diagnostic, pas substitué au score final. Les critères de validité de racine, de parité et de disponibilité modale restent appliqués. La jauge de replay A27 p(y=1)=1 et le centre impair nul sont contrôlés par les sources ; l'alignement des métriques ne doit pas être confondu avec la jauge imposée au modèle. P2/P4–P6 reprennent leurs propres contrats figés et leurs nomenclatures de colonnes.

## Développement, architectures et budgets

- Les baselines historiques A42/B34, les premières banques V46–V55, les corrections V47–V54, la continuité V56, les prédictions V57 et shootings V58–V59 sont documentés dans l'annexe de la passation. V55 était une banque QC provisoire, pas une preuve globale de branche.
- Les diagnostics V61/V62 et les essais B35–B40 ont étudié les erreurs modales, conflits de gradients, contraintes spectrales et garde-fous. Les configurations avec supervision spectrale supplémentaire ne prouvent pas une comparaison à budget strict égal. Leur documentation et leurs synthèses sont gardées ; leurs poids historiques non nécessaires restent indexés.
- B42 provient de la chaîne stricte B34 + huit nouvelles ancres classiques complètes. Les essais joint, curriculum, LBFGS, capacité, atlas et physique conduisent au split C2, cut 0,10. Les 42 coordonnées uniques ont 19/23 ancres possédées et six partagées (GIDs 8981, 9124, 9157, 4530, 4537, 8503). Une ancre partagée ne compte pas deux fois dans le budget physique. Les budgets spectral/modal sont appariés, sans EXTRA_SPECTRAL dans la chaîne stricte.
- Les ablations C31_B_C2_N_ABLATION et FINE sont historiques ; elles ne sont pas l'ablation canonique C46. C32 a exploré bases modales, têtes spectrales/SVD et modèles joints ; C33 a établi A27 strict sur trois seeds ; C34 a étendu les ancres B46/B50. C35–C41 ont exploré contraintes, curriculum, tails, adapters, trust radius et refinements locaux. La provenance conservée explique ces choix, sans déclarer chaque candidat comme modèle de publication.
- B50 est le replay canonique isolé `B_CANONICAL_N050_REPLAY_V1`. B46 est l'assemblage isolé `C46_B_CANONICAL_BUDGET_ABLATION_V1/N046`. Les parents sont propres à la seed et au budget. Les contextes et les 130 réconciliations SHA de `CORE_CONTEXT_MAPPING.csv` sont préservés.
- C46 conserve les essais N042–N046, N030/N050 et les garde-fous. Les échecs de seed34567 pour N42–N44 restent documentés ; N45/N46 ont trois évaluations. La sélection ne consiste pas à garder la meilleure seed. Les scores anciens V55 ne remplacent pas le scoring harmonisé C54.
- Les routes B46/B50 et leur interpolation smoothstep de ci entre M=1 et 1,25 proviennent d'une décision informée par les références de développement. B50 conserve la mention DEVELOPMENT_NOT_BLIND. Cela doit rester explicite dans l'article.

## Validation classique puis harmonisation

C47 conserve 36 000 tentatives historiques : 12 000 par famille uniform random, PINN-seeded et loguniform random. Les durées historiques ne sont pas assimilées à des observations chronométriques indépendantes lorsqu'il s'agit d'alias.

C48 a séparé matching de pression, parité, limite neutre et convergence. C49 repair2 a corrigé la continuation A ; C50 a vérifié des racines locales indépendantes et la tendance neutre (46 cas). C51 a produit 4 042 nœuds de continuation enracinée, dont 4 000 cibles et 42 waypoints. C52 a généré la banque native sur ces racines : 4 000/4 000 FIXED_C51_NATIVE_PASS. Ces validations ne constituent pas une preuve mathématique globale d'unicité de branche.

C53 certifie sans lecture des labels de référence les 36 000 shootings historiques ; il distingue originaux, originaux certifiés et pipeline augmenté avec raffinements documentés. Les non-racines, mauvaises parités et échecs restent visibles. Le coût augmenté doit inclure certification et raffinement.

C54 V2 utilise C52 pour le scoring définitif et restaure le replay A27 à partir des modèles scellés. Les contrôles historiques de pression et dérivées sont conservés. Le fichier `CONTINUITY_ALL_4000.csv`, requis par C48 et absent du transfert récent sous cette forme, a été récupéré dans l'ancien supplément avec l'empreinte explicitement attendue `e95663eb7ebea632c3a2fa2e9d7f8670c313f11a1d397e0ca8a6558c191aaaae`.

## Campagnes P0–P11

| Étape | Entrées, rôle et sorties conservées | Portée et limites |
|---|---|---|
| P0 | Audit d'exclusions et harmonisation, pièces antérieures conservées dans `documentation/provenance/earlier_mac` | Décisions de protocole ; aucun résultat KH importé |
| P1 | Baselines et comparaison sur géométries historiques C52 ; pilote V2 puis full V3, 180 000 lignes logiques de scoring | Ce jeu n'est pas un nouveau test indépendant ; conserver les alias et dénominateurs |
| P2 géométrie | Freeze de 2 000 coordonnées supportées, 1 000 par branche ; exclusions, géométrie et manifestes | Indépendance définie par le protocole figé et l'exclusion des coordonnées de développement, pas par le nom du dossier |
| P2 références | Pilote puis full, 2 000 références certifiées ; modes, spectre, diagnostics, chunks et sources classiques | Références distinctes de la banque historique C52 |
| P2 direct | Neuf modèles canoniques, 9 000 prédictions, 6 000 initialisations nearest/IDW ; plans, canaries, poids et pointwise | Inférence sans labels ; ne pas assimiler initialisation et résolution |
| P2 shooting | 27 000 tentatives logiques, 26 055 physiques, 81 000 lignes de pipelines | Les cinq échecs du shooting initialisé par PINN restent conservés ; aliases et pipelines distinguent les dénominateurs |
| P3 | Panel géométrique de 32 points par branche, 864 tentatives appariées × sept répétitions = 6 048 mesures ; 217 warmups | Contrats natif 751 FD4/AD et commun 241 distincts ; sensibilité de replay du cas 11805 conservée ; matériel/site spécifiques |
| P4/P5/P6 | Post-traitement figé : seuils strict/canonique/permissif, attribution des échecs, dérivées ; 9 000 replays de champs et diagnostics FD4 des 2 000 références | Aucun nouveau calcul de modèle ; 601 échecs directs et 11 645 échecs parmi 27 000 lignes primaires de shooting sont explicitement gardés |
| P7/P8 | Aucune campagne jet/sillage distincte identifiée sous ces désignations | Statut non établi ; aucune déduction à partir de ARTICLE_KH |
| P9 | Entrées préparées, deux bras scratch PINN/DATA_ONLY appariés, neuf paires/18 bras/30 entraînements d'experts ; 30 poids et 18 000 prédictions | Même architecture et biais inductifs ; dernier step 14 000 Adam, pas de sélection sur test ; modèles historiques descriptifs seulement |
| P10 | Experts forcés aux interfaces : 15 900 prédictions, six groupes ; 1 248 points de grille dont 1 234 supportés, 77 recouvrements P2 | Accord d'experts distinct de précision ou continuité mathématique ; 618 lignes de couture supportées |
| P11 | Trois versions d'audit de coûts conservées, mêmes sources ; dernière version enrichie en preuves, 21 étapes et neuf couples modèle/seed | Couverture partielle : neuf étapes attribuables/neuf jobs, trois chaînes complètes ; coût complet des ancres et amortissement non établis ; scénarios hypothétiques identifiés |

Les statuts source des douze manifestes FINAL sont reportés sans les confondre avec une nouvelle validation numérique. Les dépendances P2→P3/P4–P6/P9/P10/P11 restent internes. Les archives brutes P1/P2/P3 sont sélectionnées pour préserver la certification, les variations de replay et l'analyse des échecs ; aucun retrait de résultats défavorables n'a été effectué.

## Hiérarchie des preuves

Le protocole figé et les empreintes des modèles précèdent les noms de dossiers et la date d'un fichier. La passation décrit la filiation ; les manifestes, sources et tableaux sont les preuves vérifiables. Les documents historiques non retenus intégralement restent récupérables par l'inventaire et les chaînes de conteneurs. Une campagne non entièrement caractérisée reste explicitement non établie dans le registre ; cela n'autorise pas à supprimer sa seule copie.
''')
write('code/README.md','''# Sources et points d'entrée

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
''')
write('data/README.md','''# Données et scopes

`training` donne accès aux assets de la release (ancres, partitions et coordonnées de physique). Les budgets comptent les coordonnées appariées spectral/modal uniques ; les appartenances partagées aux experts ne sont pas des références supplémentaires. `matched_ablation_inputs` contient les NPZ et manifestes P9 figés.

`classical_references` pointe vers les références historiques de la release. `independent_test/geometry` et `independent_test/reference` exposent la nouvelle géométrie P2 et ses références certifiées. Ils ne doivent pas être remplacés par la banque historique C52 ou par les premières propositions de figures.

`development` est un alias de navigation vers la collection historique complète `results/analysis` de la release : **ce dossier mélange des étapes de développement et des évaluations historiques**. Le scope de chaque fichier est donné par son manifeste et la chronologie ; le nom de cet alias ne constitue pas un classement statistique. Les plans et tableaux P2 séparent explicitement les coordonnées, les prédictions sans labels et leur scoring.
''')
write('assets_article/README.md','''# Données pour les figures et le supplément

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
''')
write('documentation/consolidation/CONSOLIDATION_REPORT.md','''# Rapport de consolidation — 24 décembre 2026

Le dossier `ARTICLE_JET_SILLAGE` rassemble les résultats figés, modèles, ancres, références, sources, diagnostics et preuves nécessaires au périmètre de publication décrit dans la chronologie. Le statut machine final est dans INTEGRITY_REPORT.json ; la validation locale reproductible est dans FINAL_LOCAL_VALIDATION.json. La validation est **statique et documentaire** : elle ne revendique ni une nouvelle reproduction numérique, ni une disponibilité distante vérifiée.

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
''')
# Complete missing-dependency inventory with relative literals and historical plan references.
deps=json.loads((B/'dependencies.json').read_text());missing=[]
for r in deps:
 if r['status'] in ['UNRESOLVED_ABSOLUTE_OR_OUTPUT','UNRESOLVED_INPUT_OR_OUTPUT','UNRESOLVED_IMPORT']:
  oldprep='c31_b_c2_n_ablation' in r['owner'] or 'c31_c2_budget_adapter' in r['owner']
  oldplot='/08_generation_scripts/' in r['owner']
  collector='/PARTIII_P2_PREP_' in r['owner'] or '/PARTIII_P2_EXCEPTION_' in r['owner']
  missing.append(dict(owner=r['owner'],kind=r['kind'],reference=r['reference'],scope='HISTORICAL_DISCOVERY' if collector else 'HISTORICAL_ABLATION_PREPARATION' if oldprep else 'HISTORICAL_FIGURE_PROPOSAL' if oldplot else 'HISTORICAL_SOURCE_OR_TEST',status='NOT_REQUIRED_BY_FROZEN_PUBLICATION_WORKFLOWS',impact='Historical executable is not claimed self-contained; frozen current inputs/results retained',essential_blocker='NO',evidence='SCIENTIFIC_CHRONOLOGY.md; DEPENDENCY_MATRIX.csv; sealed core and active kit validations'))
for r in json.loads((B/'plan_path_review.json').read_text()):missing.append(dict(owner=r['owner'],kind='historical_plan_absolute',reference=r['reference'],scope='HISTORICAL_DISCOVERY',status='REMOTE_HISTORICAL_CHECKPOINT_NOT_MATERIALIZED',impact='Collector review of old candidates; not canonical models or P9 matched weights',essential_blocker='NO',evidence=r['key']))
with (C/'MISSING_DEPENDENCIES.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(missing[0]));w.writeheader();w.writerows(missing)
write('documentation/reproducibility/VALIDATION_SCOPE.md','''# Validation et autonomie

Les contrôles disponibles vérifient les octets sélectionnés, le sceau de release, les bundles, les références de plans, les poids canoniques, les contextes de filiation et les liens internes. Ils n'importent pas les modules scientifiques et ne désérialisent pas les poids. La fermeture contrôlée est celle des inputs et sorties figés explicitement sélectionnés ; tous les anciens collecteurs et expériences abandonnées ne sont pas rendus exécutables.

Pour relancer seulement les contrôles : `python3 -B tests/verify_publication.py` depuis la racine. Le programme écrit son rapport JSON sur stdout et ne modifie aucun fichier. Le contrôle utilise exclusivement la bibliothèque standard ; il ne consulte ni les transferts sources, ni Jean Zay, ni ARTICLE_KH.

Pour une reproduction scientifique ultérieure, lire le protocole propre au kit, créer un nouveau répertoire de résultats, respecter les racines d'isolation des parents et choisir l'environnement du site. Les sources de lancement Slurm ne sont pas portables telles quelles sur macOS. Les résultats matériels de P3 et les pièces de coût P11 ne prouvent pas les temps d'un autre système. L'absence de nouvelle exécution scientifique était une contrainte explicite de la consolidation.
''')
# Placeholder describes measurement step; overwritten with exact measurements below.
write('documentation/consolidation/STORAGE_REPORT.md','# Mesure de stockage\nMesure finale en cours ; les valeurs définitives sont écrites après les contrôles.')
print('Narrative reports, validation utility, historical dependency review and internal navigation installed.')
