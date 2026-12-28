# C30-J42 — branche A — 42 ancres spectrales **et** modales

**Version :** `C30J42_CLASSICAL_SHOOTING_JOINT_TRAIN_V1_20261015`  
**Compatibilité avec le ZIP de collecte précédent :** le nouveau préflight s’appelle `c30j42_deploy_preflight_v1.py` et le nouveau manifeste s’appelle `C30J42_JOINT_CANDIDATES_A_N012_V1.csv`. Leurs noms diffèrent volontairement des deux fichiers homonymes de l’archive de collecte déjà installée.

**Périmètre :** ajout *exclusif* de fichiers `C30J42` dans `$WORK/Part_III`. Aucun checkpoint, dataset ou code historique n'est réécrit. Ne pas installer ce ZIP dans le dépôt CGL.

## Provenance

Ce programme utilise les signatures **vérifiées dans** `C30J42_SOURCE_BUNDLE_20261015.tar.gz` :

- `solve_with_fallbacks(*, Mach, alpha, seed_cr, seed_ci, config, base_flow)` → `(root|None, attempts)` ;
- `matching_residual(*, Mach, alpha, c, base_flow, settings, method)` ;
- `integrate_branch(*, side, Mach, alpha, c, settings, output_dy, method, base_flow)` ;
- `reconstruct_mode(left, right)` → `(DataFrame, diagnostics)` ;
- `classify_pressure_parity_from_center`, `symmetrize_mode_from_positive_half(..., parity='odd')`, `canonicalize(frame, 'odd')` de C11 ;
- modèle `GlobalKHPINNACoreFactorSpectralV1`, résidus physiques de C28-S, et auditeur modal historique `c13g_audit_full_modal_holdout.evaluate_modal_branch(branch, model, df, device)` (la même fonction appelée par C30-F0).

**Prudence scientifique :** ces scripts sont préparés pour Jean Zay à partir du bundle de sources, et ont été vérifiés syntaxiquement ; ils n'ont *pas* été exécutés sur l'environnement Jean Zay. Un test local avec les valeurs propres **de l'index C11 du bundle** a résolu et reconstruit les candidats 0 à 5 ; ce contrôle ne remplace pas la vérification sur les vraies références complètes et les douze calculs sur le cluster. Le stage de références peut échouer : c'est intentionnel pour interdire la formation d'ancres non convergées ou de mauvaise branche.

## Copier depuis le terminal Mac

**Vérifier sur Jean Zay au préalable** `cd "$WORK/Part_III" && pwd -P`. Si la sortie est exactement `/lustre/fswork/projects/rech/fdb/usv13rn/Part_III`, depuis le Mac :

```bash
scp ~/Downloads/C30J42_CLASSICAL_SHOOTING_JOINT_TRAIN_V1_20261015.zip \
  jeanzay:/lustre/fswork/projects/rech/fdb/usv13rn/Part_III/
```

## Sur Jean Zay — installation, préflight, soumission

Ne pas utiliser `set -e` dans le terminal interactif.

```bash
cd "$WORK/Part_III"
ZIP=C30J42_CLASSICAL_SHOOTING_JOINT_TRAIN_V1_20261015.zip
unzip -l "$ZIP"
unzip -n "$ZIP"   # n'écrase JAMAIS les anciens fichiers
module load pytorch-gpu/py3/2.1.1
export PYTHONPATH="$PWD:$PWD/code/src:${PYTHONPATH:-}"
python code/scripts/analysis/c30j42_deploy_preflight_v1.py
bash code/scripts/hpc/C30J42_SUBMIT_v1.sh
bash code/scripts/hpc/C30J42_CHECK_v1.sh
```

`C30J42_SUBMIT_v1.sh` lance **une seule chaîne** : array de 12 classiques `0-11%4` → audit numérique strict (bloquant) → manifeste 42 complet → smoke de 2 steps sur GPU → train joint 2 000 steps GPU (C30-F0 strict parent) → audit spectral 3 809 → audit modal complet 3 809 (C13g inclut modes reconstruits et récupérés) → bilan scientifique final. Dépendances `afterok`, aucun `sbatch` implicite pendant le seul préflight. Tous les jobs ont `--time` strictement inférieur à 10 h.

Le préflight compare les empreintes SHA256 des **21 sources originales** avec le bundle reçu et celle du **checkpoint C30-F0** (`c87a4616154028e723cdf12377409702ccda701b3753f6ab0a91a9d13ccd6d14`). Il vérifie la disponibilité des 30 références existantes, du solveur, du modèle, de l'auditeur modal historique et de la grille 3 809. Si les sources du dépôt ont changé, le préflight **échoue sans toucher aux anciens fichiers** ; il faut alors adapter cette version (ne pas désactiver le contrôle).

## Suivi de jobs et diagnostic en cas d'échec

```bash
cd "$WORK/Part_III"
bash code/scripts/hpc/C30J42_CHECK_v1.sh
squeue -u "$USER"
cat results/learning/global_pinn/C30J42_joint_v1/C30J42_slurm_ids.tsv
find results/learning/global_pinn/C30J42_joint_v1/slurm_logs -type f -name '*.err' -print -exec tail -n 30 {} \;
cat results/classical/C30J42_classical_v1/C30J42_classical_audit.json
cat results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/audit/acceptance.json
```

Si un classique échoue, ouvrir le fichier `results/classical/C30J42_classical_v1/diagnostics/C30J42_A_candidate_XX.json` ; les 12 `.npz` (spectre **et** `p_r,p_i`) sont rangés dans `results/classical/C30J42_classical_v1/modes/`. Le solveur essaie 14 graines spectrales C11 proches, retient une racine acceptée, compare un matching Riccati indépendant (L=40), vérifie la parité A impaire *avant* symétrisation, puis applique **exactement** la canonisation C11. L'audit exige aussi au moins deux graines convergeant à la même racine. Aucun ID `global_index` n'est inventé pour les nouveaux points ; ils ont des `candidate_id` propres.

Si le job d'entraînement dépasse 9h30 ou est interrompu : **aucune reprise n'est soumise automatiquement**. Un checkpoint progressif C30-J42 est créé tous les 250 steps. Après inspection des logs, redémarrer manuellement dans un nouveau job GPU en passant `--resume` au script `c30j42_train_joint_v1.py --steps 2000`. Ne jamais relancer aveuglément la chaîne complète, car les sorties sont anti-écrasement. La continuité de la RNG NumPy/Torch et de l'état Adam est sauvegardée. Les jobs aval `afterok` restent en dépendance si le train est interrompu ; ils devront être replanifiés après la reprise.

## Artifacts et critères

Le nouveau manifeste `assets/anchors/C30j42/C30J42_ANCHORS_A_N042_V1.csv` contient 30 lignes `C11_historical` et 12 lignes `C30J42_new` ; les anciennes conservent leur `global_index` et leur NPZ. Le chargeur recale la jauge au point `y=1` sur la demi-droite `0≤y≤15`. Les 42 références alimentent **simultanément** `Lcr`, `Lci`, `Lrelative` (wrel=0.20), `Lmode` et les pertes physiques de C28-S, avec une réduction moyenne sur les 42, documentée.

`results/learning/global_pinn/C30J42_joint_v1/A_N042_seed12345_steps2000_joint/checkpoint.pt` est un nouveau checkpoint dérivé de C30-F0, entraînant `encoder` (67 456), `spectral_head` (29 186), `mode_head` (93 282), total 189 924 paramètres. Schedule de continuation neuf : LR `3e-5` steps 1–750, `1e-5` steps 751–1 500, `3e-6` steps 1 501–2 000 ; seed 12345. Il s'agit d'une **proposition de continuation expérimentale**, sans garantie d'atteindre les seuils.

L'audit écrit `audit/pointwise.csv`, `audit/pointwise_full.csv`, `audit/worst_modal.csv`, `audit/region_summary.csv`, `audit/spectral_status.json`, `audit/modal_status.json`, `audit/acceptance.json`. Le fichier final donne séparément le spectre du **holdout 3 779**, le modal full et holdout, `ci<0`, les défaillances ≥7 %, les overlaps et les 4 points C30-F0 critiques. `AUDITS_COMPLETED` signifie réussite technique de l'audit ; `ALL_PASS` scientifique n'est annoncé que si **tous** les seuils demandés sont vérifiés : erreur spectrale moyenne holdout <2 %, max <5 %, erreur modale max full ET holdout <7 %, aucun `ci_pred<0` sur la grille complète.

**Limitation méthodologique :** les 12 ancres sont hors de la grille 3 809 mais ont été choisies selon les erreurs observées sur celle-ci. La grille 3 809 / 3 779 n'est donc plus un vrai test indépendant de sélection de modèle ; prévoir un test scellé différent après choix des hyperparamètres.

**Ne modifier ni ne supprimer** C11, C16, C27, C28-S, C28-M, C29-W, C30-F0, ni la branche B. Pour corriger cette chaîne, publier un nouveau `C30J42_*_v2` et conserver les artefacts V1 intacts.
