# Full scientific audit

## Périmètre et méthode

L’audit croise les registres de `ARTICLE_JET_SILLAGE`, les manifests de campagnes, les rapports de consolidation, la passation scientifique et les audits de protocole de `ARTICLE_KH`. `ARTICLE_KH` est une source de comparaison méthodologique seulement ; aucun fichier n’a été modifié.

## 1. Problème physique et conventions

Le projet traite le jet de Bickley `U_J(y)=sech²(y)` et le wake complémentaire `U_W(y)=1−sech²(y)`. La vitesse de phase est `c=c_r+i c_i` et la croissance temporelle `ω_i=α c_i`. La branche A a une pression impaire et la branche B une pression paire. Les champs supervisés sont la pression complexe `p(y)` et `q=dp/dy`; l’autodifférentiation PINN et l’intégration classique sont distinguées. Cette séparation est incompatible avec un transfert direct des indicateurs KH.

## 2. Références classiques

C48–C50 testent séparément le matching de pression, les limites neutres et des racines locales. C51 produit une continuation enracinée de 4 042 cas (4 000 cibles et 42 waypoints) avec deux chemins lorsque possible ; il s’agit d’une certification numérique locale sur la banque retenue, pas d’une preuve d’exhaustivité mathématique de la branche. C52 recalcule les modes natifs sur les racines C51 et fournit 4 000 références `FIXED_C51_NATIVE_PASS`; C53/C54 certifient et scorent sans réouvrir les modèles.

## 3. Modèles et budget

A27 (27 ancres) est évalué sur seeds 12345, 23456, 34567. B46 (46 ancres) et B50 (50 ancres) utilisent seeds 12345, 34567, 54321. Les coordonnées spectrales et modales sont les mêmes ancres complètes dans le périmètre canonique. Les anciens essais avec références spectrales supplémentaires restent historiques et ne soutiennent pas la revendication de budget strict.

## 4. Évaluation et indépendance

P2 évalue 2 000 coordonnées géométriques nouvelles (1 000 A, 1 000 B), avec 9 000 prédictions directes, 6 000 initialisations nearest/IDW et une banque classique complète de 2 000 points. Les labels n’entrent pas dans les workers directs. Cette indépendance est une indépendance de calcul et de chaîne de solveur ; elle ne supprime pas l’influence du développement sur la géométrie, le raccord B ou le choix de modèle. Les chiffres doivent donc être décrits comme une évaluation gelée, non comme un test aveugle absolu.

## 5. Shooting, timing et ablation

P2 shooting contient 27 000 lignes logiques (26 055 tentatives physiques) et conserve cinq échecs PINN. P3 contient 6 048 répétitions chronométrées (864 cas × 7), plus 217 warmups ; le panel exclut un résumé agrégé pour `sample_id=11805`, qui doit rester signalé dans la figure et dans le supplément. P4–P6 sont des relectures et post-traitements, pas de nouvelles solutions scientifiques. P9 compare PINN et DATA_ONLY en paires, 30 entraînements et 18 000 prédictions figées. P10 fixe l’interface des experts mais ne certifie pas la continuité globale. P11 conserve trois versions et des scénarios de coût ; le coût complet de construction d’ancre n’est pas fermé.

## 6. Comparaison KH

Les deux dépôts partagent un noyau Riccati/DOP853/TRF et des familles de contrôles, mais les inconnues, parités, supports, masques modaux, tailles d’atlas, politiques d’arrêt et populations ne sont pas identiques. KH a des campagnes subsoniques et supersoniques propres, des atlas et des masques propres, et son `REF2000` supersonique a participé au développement. Les résultats jet/wake ne doivent pas dire que seul le Mach change, ni pooler les timings ou les taux bruts.

## 7. Reproductibilité

La consolidation est PASS : 1 162 compilations Python, 306 CRC de checkpoints ZIP, 230 artefacts de résultats, neuf modèles canoniques et aucun module scientifique importé pendant la validation. La préservation des sources est PASS. Cela démontre l’intégrité documentaire et la traçabilité ; cela ne constitue pas un rejeu numérique complet dans cet audit. Les dépendances non disponibles et les coûts Jean Zay restent déclarés.

## 8. Conclusion scientifique

Les protocoles sont suffisamment définis pour soutenir un article comparatif prudent et la préparation des figures. Les lacunes restantes sont des qualifications, des tableaux de synthèse et des garde-fous rédactionnels. Elles ne justifient pas une nouvelle campagne, à condition d’exclure toute revendication de test totalement aveugle, de continuité globale certifiée ou d’accélération end-to-end.
