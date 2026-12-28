# Audit scientifique exhaustif — Jet de Bickley / wake

## Verdict

**Décision : `READY_AFTER_MINOR_POSTPROCESSING`.** Le dossier possède un protocole classique cohérent, des modèles canoniques figés, des campagnes d’évaluation indépendantes au sens opérationnel, et une traçabilité suffisante pour écrire l’article et préparer ses figures. Aucune nouvelle campagne scientifique n’est indispensable pour les résultats principaux.

Les figures peuvent donc passer en préparation après trois contrôles de post-traitement : (i) figer dans les légendes la distinction *référence classique indépendante du solveur* / *test statistiquement développé* ; (ii) isoler explicitement la variation de rejeu P3 autour de `sample_id=11805` ; (iii) limiter les affirmations de coût à la fenêtre réellement mesurée, car P11 ne certifie pas encore un coût complet de construction d’ancre ni un speed-up de bout en bout.

## Ce qui est scientifiquement solide

- Les branches A et B ont leurs propres conventions de parité, profils et banques de références ; aucune métrique KH n’est importée comme si elle était identique.
- C48–C54 séparent matching, neutralité, racines locales, continuation enracinée, modes natifs et certification. C52 fournit la banque de scoring figée : 4 000 références, 2 000 par branche.
- Les modèles directs canoniques sont identifiés par chemins et empreintes ; A27, B46 et B50 couvrent trois seeds chacun, avec le statut de développement conservé.
- P2, P3, P4, P9, P10 et P11 sont documentés et leurs échecs restent conservés. P9 est une ablation appariée ; P10 mesure un accord d’interface, pas une certification de continuité globale.
- La consolidation locale est vérifiée par `FINAL_LOCAL_VALIDATION.json` (PASS) et la préservation des sources par `SOURCE_FINAL_CHECK.json` (PASS).

## Limites à écrire dans l’article

Le test P2 n’est pas un test aveugle rétrospectif : des géométries et sorties de développement ont informé le choix des modèles et la construction du raccord B. B50 est explicitement `DEVELOPMENT_NOT_BLIND`. Le résultat principal doit être formulé comme une évaluation sur une banque de coordonnées gelée et certifiée par un solveur classique indépendant, pas comme une généralisation statistique totalement vierge.

P7/P8 ne constituent pas une campagne jet/wake identifiée ; ils restent `INSUFFICIENT_EVIDENCE` et ne doivent soutenir aucune affirmation. P11 ne permet pas de revendiquer une accélération globale de production. Les cas difficiles, les échecs de shooting et les réserves sont conservés dans le supplément.
