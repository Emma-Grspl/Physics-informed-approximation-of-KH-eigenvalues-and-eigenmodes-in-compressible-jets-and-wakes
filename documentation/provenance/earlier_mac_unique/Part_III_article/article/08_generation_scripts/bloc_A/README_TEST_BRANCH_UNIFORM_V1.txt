TEST A/B 2 000 points par branche — proposition géométrique

1. Sur le Mac, depuis ~/Documents/Part_III_article et avec .venv activé :
   mkdir -p article/08_generation_scripts/bloc_A
   cp ~/Downloads/generer_test_branches_uniforme_v1.py article/08_generation_scripts/bloc_A/
   python article/08_generation_scripts/bloc_A/generer_test_branches_uniforme_v1.py
   open article/06_assets/figures/bloc_A/F02_support_et_TEST_uniforme_proposition.pdf

2. Aucune référence classique n'est calculée. Il s'agit uniquement d'une proposition de coordonnées (M,alpha) basée sur les courbes C11 A/B et sur ci_final > 0.
3. Les 2 x 2000 points sont répartis de manière spatialement équilibrée sur la surface approximative triangulée de la branche. Les triangles reliant des points trop éloignés sont écartés.
4. Avant de soumettre au solveur classique : valider visuellement le masque de support C11 et la couverture des points, en particulier la branche B à supports potentiellement disjoints.
5. Les sources, le TEST V19 et les checkpoints A42/B34 sont intacts.
6. Script refuse d'écraser les sorties existantes.
