# C31 V31 — TEST final indépendant, phase d'amorçage

Ce kit amorce un **nouveau jeu V31** distinct du TEST V19 : 2 000 points A + 2 000 points B, 500 par strate et branche. Les coordonnées sont tirées dans le support géométrique de C11 (géométrie seulement), avec des perturbations hors-grille et au moins `0.0003` de distance euclidienne aux points C11 et V19 ; les performances PINN et les valeurs propres classiques ne sont jamais consultées pour les choisir. Ce n'est donc **pas** un tirage uniforme indépendant de toute information historique sur la géométrie. Les références classiques restent à calculer et à certifier séparément, sans utilisation des prédictions PINN.

L'étape d'inférence PINN utilise les checkpoints A42 `12345` et B34 `34567` strictement figés, la projection B `ci_final=max(0,ci_raw)`, le modèle de `c31_onepoint_run_v2.py`, CPU float64, 50 répétitions. Elle produit les prédictions et modes **sans label classique** et sans entraîner les réseaux. Ne pas utiliser les nouvelles données pour réentraîner, sélectionner un checkpoint ou ajuster les seuils.

## Exécution sur Jean-Zay

```
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_v31_final.py --preflight
bash submit_c31_v31_pinn.sh
bash status_c31_comparison_v31.sh
```

La soumission ne lance **pas** encore la certification classique des 4 000 nouveaux points. Elle pourra être lancée par un pipeline C11/V15/V16 adapté sur des copies versionnées, après validation du protocole de référence et de ses contrôles de convergence/branches. Ne pas appeler les simples prédictions V31 « validation finale indépendante » tant que les références indépendantes n'ont pas été certifiées.

## Comparaison quatre voies sur V19

- C11/V19 références classiques : déjà présentes, hors timing d'inférence.
- PINN direct : V20 scores 2 000 A + 2 000 B.
- PINN-seeded shooting : pilote C31 V2 au point fixe ; rechercher si un calcul exhaustif a effectivement été exécuté pour V19 ; ne pas confondre pilote et grand TEST.
- Random-seeded shooting : V22 Slurm 2185246 -> scoring 2185247/2185248 ; vérifier leur statut avant toute relance.
- V23 collecte les métriques de random shooting une fois V22 complet ; ne pas confondre coût référence classique et initialisation utilisée dans shooting.

Pour une comparaison parfaitement appariée, exiger mêmes coordonnées, mêmes contrôles de racines, mêmes métriques d'erreur et les temps root/verification/modal/QC, en comptant prédiction PINN dans le shooting PINN-seeded. Rapport des échecs et toutes les initialisations aléatoires, sans sélection rétrospective.

## Lancement séparé des références classiques candidates

Après le préengagement de géométrie V31, pour amorcer en parallèle la production classique :

```
cd "$WORK/Part_III"
bash submit_c31_v31_classical.sh
```

Cette commande soumet d'abord deux calculs pilotes sur des coordonnées nouvelles (A et B). **Seuls deux pilotes entièrement satisfaisants autorisent automatiquement l'array de 200 tâches, 20 points chacune, 4 tâches CPU en parallèle.** Les sorties sont `CLASSICAL_PILOT` et `CLASSICAL_RAW` et restent **candidates provisoires** ; les statuts d'échec et de non-certification sont enregistrés sans substitution de coordonnées. Les méthodes classiques utilisent jusqu'à huit graines de référence C11, convergences inter-graines et vérification indépendante L40; la référence n'utilise pas le PINN. Ce calcul peut être coûteux, à ne pas soumettre deux fois.

La phase ultérieure de **certification stricte, d'assemblage des références et de scoring** nécessitera un contrôle de couverture et de branche avec le protocole C11/V15/V16 ; elle n'est **pas encore implémentée** par ce kit. Les scripts empêchent ainsi de présenter une référence candidate comme un oracle certifié.
