# Chronologie scientifique et périmètre de publication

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
