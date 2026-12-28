# Validation et autonomie

Les contrôles disponibles vérifient les octets sélectionnés, le sceau de release, les bundles, les références de plans, les poids canoniques, les contextes de filiation et les liens internes. Ils n'importent pas les modules scientifiques et ne désérialisent pas les poids. La fermeture contrôlée est celle des inputs et sorties figés explicitement sélectionnés ; tous les anciens collecteurs et expériences abandonnées ne sont pas rendus exécutables.

Pour relancer seulement les contrôles : `python3 -B tests/verify_publication.py` depuis la racine. Le programme écrit son rapport JSON sur stdout et ne modifie aucun fichier. Le contrôle utilise exclusivement la bibliothèque standard ; il ne consulte ni les transferts sources, ni Jean Zay, ni ARTICLE_KH.

Pour une reproduction scientifique ultérieure, lire le protocole propre au kit, créer un nouveau répertoire de résultats, respecter les racines d'isolation des parents et choisir l'environnement du site. Les sources de lancement Slurm ne sont pas portables telles quelles sur macOS. Les résultats matériels de P3 et les pièces de coût P11 ne prouvent pas les temps d'un autre système. L'absence de nouvelle exécution scientifique était une contrainte explicite de la consolidation.
