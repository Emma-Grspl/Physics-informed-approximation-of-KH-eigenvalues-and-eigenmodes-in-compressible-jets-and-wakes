# P10 – interface entre les experts de B46/B50

Protocole complémentaire à P2/P3, gelé avant l'inférence. Aucun changement de
checkpoint, routeur, seuil de référence, aucune nouvelle résolution classique.

- 104 Mach (101 valeurs uniformes de 0 à 1,493 et les trois points 1, 1,25, 1,4).
- 12 niveaux d'alpha dans le recouvrement observé [0,095,0,15], soit 1248
  couples, dont 1234 dans le support géométrique C11; 103/104 sur la couture.
- 77 coordonnées indépendantes déjà certifiées de P2 dans le même intervalle
  (5 route basse, 72 route haute). Sélection géométrique, sans lire les labels.
- Deux experts forcés aux mêmes coordonnées, six checkpoints, 15900 prédictions.
  Le routeur utilisé en production reste e0 pour alpha<=0,1, e1 sinon.
- Quatre demi-largeurs de traversée 1e-6, 1e-4, 1e-3, 5e-3. Passage routé
  comparé aux deux contrôles sans changement d'expert.
- Pression et dérivées sur la grille native; alignement complexe symétrique,
  même multiplicateur de pression pour la dérivée, FD4 primaire, AD de contrôle.
- Les différences entre experts sont des mesures d'accord, pas des erreurs
  par rapport à une référence, ni preuve de continuité mathématique.
- Les champs réellement frais sur les 77 points sont scorés contre les références
  P2 seulement après la clôture des six commits. Les anciens résultats routés
  sur toute la branche B servent de contrôle intérieur. Aucune optimisation
  du routeur sur ces résultats.

Installation sous WORK, puis charger pytorch-gpu/py3/2.1.1 et exécuter
submit.sh. Un seul job CPU, pas de dépendance Slurm. Il valide les sources P2/P3,
les checkpoints et reproduit les prédictions routées P2 pour les 77 points de
chaque réalisation (valeurs propres et champs). Il enregistre tous les résultats
finis, même lorsque les experts diffèrent fortement; les erreurs d'inférence
forcée sont documentées, et ne sont pas assimilées à des succès. Un échec du
contrôle de reproductibilité du routeur historique reste bloquant. Si un job
est interrompu, relancer submit.sh seulement après vérification de son état;
les commits complets sont validés et réutilisés. Aucun résultat FINAL existant
n'est écrasé.

status.sh donne les compteurs et les écarts P95 à l'interface.

export_review.sh vérifie les empreintes des six archives complètes sur Jean Zay,
puis génère un paquet de revue avec les tables finales, les empreintes des
données intégrales et un sous-ensemble binaire prédéterminé : tous les points
de la couture, tous les points de recouvrement P2 et tous les niveaux d'alpha
aux Mach 0,1,1.25,1.4,1.493. Les archives de tous les champs restent sur Jean Zay.
La revue permet une analyse des tables et le recalcul local du sous-ensemble.
