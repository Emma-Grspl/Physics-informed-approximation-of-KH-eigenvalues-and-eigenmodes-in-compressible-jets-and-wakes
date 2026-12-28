# Part III — Harmonisation scientifique, collecteur d'évidence V1

Python 3.9+ (bibliothèque standard, NumPy facultatif). Exécuter uniquement sur le Mac. Aucun import de code du projet, aucune désérialisation de checkpoint, aucun entraînement, aucune inférence, aucun shooting, aucune écriture dans la release ni dans l'archive historique. Les sorties sont un nouveau dossier versionné sous `~/Documents/Part_III/documentation/`. Aucun accès SSH / STORE.

## Exécution

```
python3 -B selftest.py
python3 -u -B audit.py --root "$HOME/Documents/Part_III" --article-root "$HOME/Documents/ARTICLE_KH"
```

La référence de comparaison est le prompt complet fourni, copié dans MIXING_LAYER_REFERENCE.md. Une collecte limitée des documents présents dans ARTICLE_KH sert seulement à la corroboration; elle ne certifie pas ces releases. Le script contrôle de nouveau le sceau, les fichiers de la release, l'archive historique et les preuves locales, sans les modifier. Il relit le TAR local sans extraction. Les fichiers inconnus, les formats non interprétés et les ambiguïtés sont reportés, jamais remplacés par des hypothèses. Le périmètre STORE et les reçus de nettoyage demeurés uniquement sur Jean Zay ne sont pas inclus.

## Sorties

- REVIEW.zip: SUMMARY.json, matrice préremplie uniquement côté couche de mélange, roadmap à compléter, inventaire de preuves, références de manifestes, profils CSV, coordonnées, overlaps exacts, métadonnées binaires, extraits de logs, résultats C54 par groupe, vérification des 172 checkpoints et rôles, limites explicites.
- PRIORITY_EVIDENCE.zip: code canonique et sources sélectionnées, preuves de scoring et manifestes, index SHA; priorité aux sources d'implémentation, avec plafond de 48 Mio non compressés (exclusions explicites).
- EVIDENCE.zip: preuves complètes collectées (fichiers textuels ciblés, code, manifestes, résultats sélectionnés; pas de poids tensoriels ni de gros profils modaux). Le nom `evidence/<sha256>` donne les octets exacts, la table FILE_EVIDENCE_INDEX permet de retrouver le chemin d'origine.
- SHA256SUMS: empreintes des trois ZIP.

Envoyer REVIEW.zip et PRIORITY_EVIDENCE.zip en premier. Conserver EVIDENCE.zip en local pour les demandes de preuves complémentaires.

## Interprétation et limites

La collecte n'est pas le verdict scientifique. Les rôles inférés des chemins sont des candidats à confirmer par les manifestes, les scripts exécutés, l'identité des checkpoints et les historiques. La comparaison de coordonnées est une égalité décimale sur colonnes Mach/alpha explicites, sans supposer le sens des axes des matrices non documentées. Les correspondances de SHA prouvent une identité de contenu dans le périmètre local, pas un rôle causal de supervision. Les entêtes NPZ et les chaînes de pickle sont lus sans exécuter de pickle; les poids, les nombres de paramètres entraînables, les unions transitives de supervision et les distances entre jeux de données devront être consolidés lors de l'analyse des preuves. Les résultats C54 restent descriptifs, et les flags sont ceux observés dans les CSV, non des seuils transplantés de la couche de mélange. Les fichiers et archives non disponibles ne constituent pas une preuve d'absence d'expérience.

Le collecteur vérifie les identités historiques attendues. Un arrêt d'intégrité signifie qu'il faut examiner la différence; ne pas modifier la release pour faire passer l'audit. Un échec pendant la collecte laisse un dossier partiel qui ne doit pas être pris pour un audit terminé. Un nouveau lancement choisit un nouveau répertoire horodaté. 
