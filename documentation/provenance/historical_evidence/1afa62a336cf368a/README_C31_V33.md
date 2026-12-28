# C31 V33 — Comparaison uniquement TEST V19 (2 000 A + 2 000 B)

## Périmètre

Aucun entraînement, aucune nouvelle géométrie, aucune référence classique recalculée,
aucune modification de V19/V20/V22/V23/V29/V30. PINN A42 seed12345 et B34 seed34567 figés.

### Existant

- V19: 4000 références `VALIDEE`, modes référencés et SHA256 vérifiés; ancres A42/B34 disjointes.
- V20: prédictions des deux modèles et latences CPU pour 4000 points.
- V22/V23: shooting aléatoire complet (407/2000 A et 322/2000 B, racine cible).
- V9 (historique): 606 rapports PINN-seeded, mais seulement ~601 coordonnées V19 A et ~4 B;
  pas de preuve que les budgets et critères numériques soient identiques aux scripts V22 et V33.
  Par rigueur les rapports V9 sont inventoriés, pas fusionnés avec les nouveaux résultats.

### Ce que lance V33

- 2 points de pilote, 1 A / 1 B, sur `cpu_p1`.
- Puis 200 tâches de 20 points = les mêmes 4000 IDs V19, aucun TEST supplémentaire.
- Initialisation via **valeurs propres prédites et figées par V20**, conservant la projection B34 `ci=max(0,ci_raw)`.
- Résolution via `c31_onepoint_run_v2.shooting_one`, précédemment utilisé dans les benchmarks ponctuels;
  root+independent residual+mode+parity/QC. **Une seule graine PINN par point** avec
  les fallbacks internes du solveur; le random V22 teste jusque quatre graines.
- Temps affiché = temps effectif de shooting + latence *médiane V20* d'inférence spectrale,
  mesurée séparément; ce n'est **pas** un chronomètre continu end-to-end.
- Références classiques uniquement pour *scorer après* les 200 tâches.

**Comparabilité** : les solveurs et procédures de QC historiques V22 et V33 peuvent
ne pas être identiques, car V22 utilise sa politique de shooting random V8.
Ne pas conclure à un speedup strictement contrôlé avant inspection du code V22.
La comparaison met en valeur des stratégies disponibles telles qu'implémentées;
pas nécessairement un budget identique. En particulier, les échecs random sont inclus
et PINN-seeded n'utilise qu'une seule initialisation.

### Commandes

```bash
cd "$WORK/Part_III"
python -B code/scripts/analysis/c31_v33_v19.py --preflight
python -B code/scripts/analysis/c31_v33_v19.py --legacy-and-classical-times
bash submit_c31_v33.sh pilot
bash status_c31_v33.sh
# après que les 2 pilotes sont COMPLETED (0:0) :
bash submit_c31_v33.sh all
bash status_c31_v33.sh
# après 200/200 chunks et 4000/4000 points :
python -B code/scripts/analysis/c31_v33_v19.py --score
```

### Chronométrages classiques récupérés

Les 4000 rapports V9 `kind=continuation` contiennent `end_to_end_time_s`.
Mais **V19 a 124 références V16/V18 reprises**, auxquelles le chronométrage
initial V9 ne s'applique pas directement. L'option `--legacy-and-classical-times`
filtre les cas `reference_source=V9` et les coordonnées exactement conformes.
Il affiche des p50/p95 partiels et qualifie explicitement le coût de **production
par continuation** et non de shooting autonome fresh-start. Nous ne recalculons
pas ces références pour compléter artificiellement la distribution.

### Résultats

- `results/analysis/C31_V33_V19_PINN_SEEDED_4000_V1/pilot/`
- `results/analysis/C31_V33_V19_PINN_SEEDED_4000_V1/raw/`
- `results/analysis/C31_V33_V19_PINN_SEEDED_4000_V1/scores/`
  avec `SUMMARY_V33.json`, CSV A/B et `COMPARAISON_4_METHODES_V19.md`.
- Pas de `--score` si les 200 chunks ne sont pas complets.

### Sécurité et limites

Tout l'échantillonnage, la recherche des résultats V9 et la vérification des sources
sont en lecture seule. Les nouveaux fichiers n'occupent que V33. Refus d'écraser
une destination. Ne pas lancer en doublon. Comparer les stratégies de shooting
sur les **mêmes 4000 points**, mais reporter honnêtement les différences de
budgets et de coûts, et ne jamais fournir d'erreur pour l'oracle classique.
