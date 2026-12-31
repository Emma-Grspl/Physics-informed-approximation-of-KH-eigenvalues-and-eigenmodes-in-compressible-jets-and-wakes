# B46/B50 modal lineage review

**Investigation status: `UNRESOLVED` (shared modal-path tensors proven; historical cross-model cause unresolved).**

**Decision status**

- Exact tensor identity: `VERIFIED` — expert-1 encoder, spectral trunk, and modal-head tensors match exactly across B46 and B50 for all retained seeds, while expert-0 modal-path tensors do not.
- Explanation of identical modal predictions: `RESOLVED` — the modal forward path consumes the shared encoder and modal head, which explains the 2,676 identical expert-1 modal-prediction pairs.
- Historical origin of shared parameters: `UNRESOLVED` — available manifests and lineage evidence do not establish the cross-model historical operation that created the shared state.
- Causal anchor-budget comparison: `NOT_ESTABLISHED` — the observed equality is not evidence for a controlled 46-versus-50-anchor effect.

## Retained P2 observation

The frozen P2 direct pointwise file contains 3,000 paired B46/B50
model-seed-sample observations. Exactly 2,676 pairs have identical retained
modal metric tuples (`native_p_rel`, `native_q_rel`, `native_p_overlap`,
`native_q_overlap`, `ad_p_rel`, `ad_q_rel`, `common241_p_rel`, `common241_q_rel`
and `ad_vs_fd4_rel`); all 2,676 are expert-1 rows (`alpha > 0.1`). The 324
expert-0 pairs differ. This is a frozen-result observation from
`results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/POINTWISE.csv`; no new inference was run.

## Safe tensor inspection

The six canonical checkpoints were loaded read-only on CPU with
`/opt/anaconda3/envs/project1/bin/python` (PyTorch 2.10.0) using
`torch.load(..., weights_only=True)`. Their SHA256 values match
`code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json`; the full
paths and hashes are recorded in `B46_B50_CHECKPOINT_IDENTITY_REPORT.md`.

For every retained seed, B46 and B50 have identical state-dictionary key sets,
shapes and `float64` dtypes. Expert-1 has exact equality for all eight encoder
tensors, all four spectral-trunk tensors, and all ten modal-head tensors. Its
two spectral-output tensors differ (maximum absolute differences
`0.3409124515`, `0.3017198505`, and `0.4142795706` for seeds `12345`, `34567`
and `54321`). Expert 0 differs in every encoder, spectral, modal and spatial
adapter component. The separate two-tensor `local_ci` mappings also differ.
The complete per-component table and all maximum differences are in the
checkpoint identity report.

## Lineage and routing evidence

Within each model and seed, all 24 expert-1 tensors are exactly preserved along
`B1/CANDIDATE.pt → C37/LINEAR → C39/LINEAR → C41/LINEAR → canonical final`;
each adjacent comparison has maximum difference zero. This matches the frozen
contracts in `c39_b0_residual_tail_v1.py` (expert-1 state unchanged while the
expert-0 mode head is trained) and the C41 manifests, which record frozen modal
and encoder components and zero optimizer steps for the final local-CI stage.
The local-CI code attaches an additional interpolation only to the spectral
imaginary output; it does not enter the modal forward path
(`reproduction/stage/code/scripts/learning/c41_b1_local_ci_v1.py:37-50`).

The B46 and B50 manifests retain distinct candidate hashes, anchor manifests,
training inputs and parent paths. The whole expert-1 state is therefore not a
reused checkpoint: the spectral output differs even though the modal path is
identical. No manifest identifies the historical operation that made the
encoder and modal-head tensors equal across the two model families. That
cross-model training-lineage cause remains `UNRESOLVED`.

## Mechanistic explanation of the modal equality

The implemented model separates spectral and modal evaluation. In
`reproduction/stage/code/models/global_kh_pinn.py`, `eigenvalue()` calls the
spectral head, while `mode()` computes `z = encoder(M, alpha)`, appends
`(y/y_extent)^2`, and calls only `mode_head` (`:206-265`). Consequently, exact
expert-1 equality of the encoder and modal head, together with identical
preprocessing and branch metadata, is sufficient to explain the observed
2,676 identical expert-1 modal metric tuples. The differing spectral output and
`local_ci` tensors cannot change this modal path. Expert-0 is routed for the
remaining 324 rows and has unequal modal-path tensors, consistent with the
observed differences.

This explains the output-level pattern without establishing why the two
training lineages share these tensors. It must not be used to claim a clean
causal comparison of 46 versus 50 anchors or an independent modal replication.

## Publication wording

> On the frozen P2 evaluation, the 46- and 50-anchor varicose models have
> identical retained modal metric tuples for 2,676/3,000 paired observations,
> all in expert 1, while expert-0 tuples differ. Safe tensor inspection shows
> exact equality of the expert-1 encoder, spectral feature trunk and modal head
> for all three seeds; only the spectral output layer and local spectral
> correction differ. Because the implemented modal path uses the encoder and
> modal head but not the spectral head, this shared modal-path state accounts
> for the observed expert-1 equality. The historical cross-model cause of that
> shared state is not identified by the manifests, so the equality is not a
> controlled anchor-budget or independent-replication claim.

No training, inference, shooting, benchmarking, classical solving, figure
generation, checkpoint modification, raw-result modification or ARTICLE_KH
modification was performed. The investigation remains explicitly
`UNRESOLVED` for the cross-model lineage cause.
