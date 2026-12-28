import pathlib,json,shutil
B=pathlib.Path('/private/tmp/jet_sillage_audit');O=pathlib.Path('/Users/emma.grospellier/Documents/ARTICLE_JET_SILLAGE')
(O/'code/portable').mkdir(parents=True,exist_ok=True);shutil.copyfile(B/'portable_runner.py',O/'code/portable/run.py')
(O/'configs').mkdir(exist_ok=True)
roots=json.loads((O/'documentation/provenance/transfer/SOURCE_ROOTS.json').read_text())
prefixes={roots['WORK']+'/Part_III_FINAL_STAGING_V1':'reproduction/stage',roots['WORK']+'/Part_III':'reproduction/stage',roots['HOME']+'/Part_III':'reproduction/stage',roots['WORK']:'reproduction/work',roots['HOME']:'reproduction/stage/_release/home_sources'}
(O/'configs/relocation.json').write_text(json.dumps({'prefixes':prefixes,'policy':'Only full path prefixes; no substring, hash, threshold, checkpoint, numerical or algorithm substitution. STORE archives remain remote and are not mapped to old Mac sources.'},indent=2)+'\n')
(O/'configs/requirements-scientific.txt').write_text('# Versions observed in retained Jean Zay execution records; Python 3.11.6.\n# This records the environment; no packages were installed by consolidation.\nnumpy==1.24.4\nscipy==1.11.4\npandas==2.1.3\ntorch==2.1.1\n# Plotting requires matplotlib; its scientific-run version is not established.\n')
(O/'documentation/reproducibility').mkdir(parents=True,exist_ok=True)
(O/'documentation/reproducibility/PATH_ADAPTATIONS.md').write_text('''# Portabilité des chemins et sources figées

Les sources scientifiques, configurations, manifestes, poids et tableaux restent byte-identiques aux sources auditées. Leur arborescence relative est préservée dans `reproduction/stage` et dans les kits de `code/campaigns`. `reproduction/work` contient uniquement des liens relatifs internes vers ces éléments et les résultats retenus. Les noms historiques sont nécessaires aux scripts et aux sceaux ; ils ne désignent pas les anciens dossiers du Mac.

`code/portable/run.py` est un ajout de consolidation. Ses préfixes sont configurables dans `configs/relocation.json`. Au chargement, il remplace uniquement les constantes de chaîne commençant par une ancienne racine complète, et les chemins de même forme lus dans le JSON. Les octets des fichiers et leurs empreintes restent inchangés. Les nombres, fonctions, seuils, opérations, routes et choix des checkpoints ne sont pas modifiés. Une collision de clés JSON arrête l'adaptateur. Les imports locaux utilisent le même traitement ; aucune copie de source scientifique modifiée n'est produite.

Le mode par défaut compile et décrit le script sans l'exécuter :

```sh
python3 -B code/portable/run.py code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/predict.py
```

Pour une reproduction future, `--execute` permet l'exécution explicite avec les arguments originaux, et `--cwd` choisit une racine d'isolation relative au dépôt. Aucune expérience n'a été exécutée pendant cette consolidation. Les contrôles statiques de l'adaptateur ne constituent pas une validation numérique d'une reproduction future.

Les anciens plans décrivent les sorties figées ; un nouveau calcul doit utiliser un nouveau dossier de sortie et son propre plan via le mode `prepare` du kit. Ne pas écraser les résultats conservés. Les scripts Slurm sont des pièces de provenance et des lanceurs propres à Jean Zay : leurs comptes, partitions et commandes `module` nécessitent la configuration du site où une reproduction sera lancée. `HOME` n'est pas réaffecté. Les appels sans argument `Path.home()` des seuls noyaux C48–C53 sont remplacés en mémoire par le chemin local de `_release/home_sources`, où leurs dépendances sœurs sont conservées et vérifiées. Cette modification de résolution de chemin est également journalisée par le mode statique.

Les collecteurs P2 PREP/EXCEPTION et la collecte historique P11 peuvent consulter STORE ou Slurm pour reconstituer l'histoire. Ils ne sont pas les exécutables nécessaires à l'exploitation des résultats de publication déjà figés. Leurs archives de découverte ne sont pas artificiellement copiées pour rendre ces anciens collecteurs locaux. Leurs rapports et entrées scientifiques finales sont conservés. Aucun chemin d'exécution n'est redirigé vers `ARTICLE_KH`, `Part_III` ou `Part_III_JEAN_ZAY_20261223` du Mac.
''')
print('Utilities installed; no scientific source modified')
