# Données et scopes

`training` donne accès aux assets de la release (ancres, partitions et coordonnées de physique). Les budgets comptent les coordonnées appariées spectral/modal uniques ; les appartenances partagées aux experts ne sont pas des références supplémentaires. `matched_ablation_inputs` contient les NPZ et manifestes P9 figés.

`classical_references` pointe vers les références historiques de la release. `independent_test/geometry` et `independent_test/reference` exposent la nouvelle géométrie P2 et ses références certifiées. Ils ne doivent pas être remplacés par la banque historique C52 ou par les premières propositions de figures.

`development` est un alias de navigation vers la collection historique complète `results/analysis` de la release : **ce dossier mélange des étapes de développement et des évaluations historiques**. Le scope de chaque fichier est donné par son manifeste et la chronologie ; le nom de cet alias ne constitue pas un classement statistique. Les plans et tableaux P2 séparent explicitement les coordonnées, les prédictions sans labels et leur scoring.
