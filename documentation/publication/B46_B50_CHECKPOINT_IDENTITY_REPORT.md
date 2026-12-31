# B46/B50 checkpoint identity report

**Status: `UNRESOLVED` (modal-path identity proven; cross-model training-lineage cause unresolved).**

**Decision status**

- Exact tensor identity: `VERIFIED` — for every retained seed, the B46/B50 expert-1 encoder, spectral trunk, and modal-head tensors are exactly equal; expert-0 modal-path tensors are unequal, and the expert-1 spectral output remains unequal.
- Explanation of identical modal predictions: `RESOLVED` — the implemented modal forward path uses the encoder and modal head, not the spectral output or `local_ci` correction, so the measured 2,676 expert-1 modal-pair identities are accounted for by the verified shared modal-path tensors.
- Historical origin of shared parameters: `UNRESOLVED` — the retained manifests and lineage records do not identify the cross-model operation that produced the shared expert-1 tensors.
- Causal anchor-budget comparison: `NOT_ESTABLISHED` — the identity cannot be interpreted as a controlled causal comparison of 46 versus 50 anchors or as an independent modal replication.

The authorized read-only tensor inspection was completed with
`/opt/anaconda3/envs/project1/bin/python` (Python 3.10.20, PyTorch 2.10.0).
Every checkpoint was loaded on CPU with
`torch.load(path, map_location="cpu", weights_only=True)`. No project model
class, unrestricted pickle loader, inference call, optimizer, or scientific
solver was used.

## Checkpoint and manifest preflight

The six canonical files were hashed before loading and their byte SHA256 values
match `code/campaigns/PARTIII_P2_DIRECT_PREDICTIONS_V1/CHECKPOINTS.json`.

| model | seed | canonical checkpoint | SHA256 | evaluation manifest |
|---|---:|---|---|---|
| B46 | 12345 | `models/canonical/B46/seed12345.pt` | `6b36d7d19c9542fefbbccb734e74f916a6119a943798ae218f13a941400a2f8d` | `reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed12345/MANIFEST.json` |
| B46 | 34567 | `models/canonical/B46/seed34567.pt` | `b51801389b5d38e7fcc2b67f2b25a99db92b75132009f27bc801d7c7b105cbda` | `reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed34567/MANIFEST.json` |
| B46 | 54321 | `models/canonical/B46/seed54321.pt` | `062ed86f968273ad752f0912d8515ccd99e7dce629b62d678ccab7b6515965ff` | `reproduction/stage/results/analysis/C46_B_CANONICAL_BUDGET_ABLATION_V1/N046/N046_seed54321/MANIFEST.json` |
| B50 | 12345 | `models/canonical/B50/seed12345.pt` | `852bc1e5b330365eef4022b014dc99dfa959e252199641d550bb50d205e0379b` | `reproduction/stage/results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1/N050_seed12345/MANIFEST.json` |
| B50 | 34567 | `models/canonical/B50/seed34567.pt` | `37b38f432c31adff9d1b0b7e26cc99d3accb5d1ac9159d2572b071ee73a70ef1` | `reproduction/stage/results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1/N050_seed34567/MANIFEST.json` |
| B50 | 54321 | `models/canonical/B50/seed54321.pt` | `7135192e666ccd16db7db02a31d6eb99a5f833c50e882a45a7c2cdbae76e4a13` | `reproduction/stage/results/analysis/B_CANONICAL_N050_REPLAY_EVAL_V1/N050_seed54321/MANIFEST.json` |

The loaded mappings have the same model-key sets, shapes, and `torch.float64`
dtypes for the matched B46/B50 expert components. The model metadata agrees on
`atlas=C2`, `branch=B`, `b0_kind=LINEAR`, and `arm=LINEAR`; only the recorded
anchor budgets differ (`46` versus `50`).

## Tensor comparison

For each retained seed, the table compares the B46 and B50 tensors with the
same expert label. `exact` means exact `torch.equal` for every tensor in the
component. `max |Δ|` is the maximum absolute elementwise difference over that
component. All reported key sets, shapes and dtypes were equal before the
numeric comparison.

| seed | expert | component | tensors | exact | max_abs_diff |
|---:|---|---|---:|---|---:|
| 12345 | expert-0 | encoder | 8 | no | 2.0598464353e-02 |
| 12345 | expert-0 | spectral trunk (`net.0`, `net.2`) | 4 | no | 6.6463329998e-02 |
| 12345 | expert-0 | spectral output (`net.4`) | 2 | no | 2.1079778542e-02 |
| 12345 | expert-0 | modal head | 10 | no | 4.9824249655e-02 |
| 12345 | expert-0 | spatial adapter | 6 | no | 2.3350982564e-01 |
| 12345 | expert-1 | encoder | 8 | **yes** | 0 |
| 12345 | expert-1 | spectral trunk (`net.0`, `net.2`) | 4 | **yes** | 0 |
| 12345 | expert-1 | spectral output (`net.4`) | 2 | no | 3.4091245148e-01 |
| 12345 | expert-1 | modal head | 10 | **yes** | 0 |
| 34567 | expert-0 | encoder | 8 | no | 2.7345939379e-02 |
| 34567 | expert-0 | spectral trunk (`net.0`, `net.2`) | 4 | no | 6.9738795961e-02 |
| 34567 | expert-0 | spectral output (`net.4`) | 2 | no | 8.3606309968e-03 |
| 34567 | expert-0 | modal head | 10 | no | 4.7356884868e-02 |
| 34567 | expert-0 | spatial adapter | 6 | no | 2.4458013503e-01 |
| 34567 | expert-1 | encoder | 8 | **yes** | 0 |
| 34567 | expert-1 | spectral trunk (`net.0`, `net.2`) | 4 | **yes** | 0 |
| 34567 | expert-1 | spectral output (`net.4`) | 2 | no | 3.0171985046e-01 |
| 34567 | expert-1 | modal head | 10 | **yes** | 0 |
| 54321 | expert-0 | encoder | 8 | no | 2.1044280134e-02 |
| 54321 | expert-0 | spectral trunk (`net.0`, `net.2`) | 4 | no | 6.9025897321e-02 |
| 54321 | expert-0 | spectral output (`net.4`) | 2 | no | 1.4511227460e-02 |
| 54321 | expert-0 | modal head | 10 | no | 4.2791426677e-02 |
| 54321 | expert-0 | spatial adapter | 6 | no | 2.8128184662e-01 |
| 54321 | expert-1 | encoder | 8 | **yes** | 0 |
| 54321 | expert-1 | spectral trunk (`net.0`, `net.2`) | 4 | **yes** | 0 |
| 54321 | expert-1 | spectral output (`net.4`) | 2 | no | 4.1427957059e-01 |
| 54321 | expert-1 | modal head | 10 | **yes** | 0 |

The spatial adapter is present only for expert 0 and is absent from both
expert-1 state dictionaries. The separate top-level `local_ci` mapping has two
tensors (`weight`, `bias`) with matching shapes and dtypes but is not identical:
the maximum absolute differences are `0.9281328877`, `0.2297544663`, and
`0.2705236218` for seeds `12345`, `34567`, and `54321`, respectively. No
additional registered buffers were present in the canonical model mappings.

## Frozen lineage evidence

For each seed and each model, the expert-1 state was compared along the retained
lineage

`B1/CANDIDATE.pt → C37/LINEAR/CANDIDATE.pt → C39/LINEAR/CANDIDATE.pt → C41/LINEAR/CANDIDATE.pt → canonical C41_B*_B1_LOCAL_CI_V1/CANDIDATE.pt`.

All 24 expert-1 tensors are exactly equal at every adjacent step in this chain
(maximum difference zero). This agrees with the recorded implementation
contracts: C37 marks expert 1 as `preserved_exactly`; C39 trains only the mode
head of expert 0 and checks that expert 1 is unchanged
(`reproduction/stage/code/scripts/learning/c39_b0_residual_tail_v1.py:190-226`);
the C41 overlap stage records `mode_frozen=True`, `encoder_frozen=True`, and
`nonlast_spectral_layers_frozen=True` in its manifest and code
(`reproduction/stage/code/scripts/learning/c41_b1_overlap_ci_v1.py:75-94` and
`:97-130`). The final local-CI attachment modifies only the spectral
eigenvalue path (`reproduction/stage/code/scripts/learning/c41_b1_local_ci_v1.py:37-50`).

The immediate `C41/LINEAR/CANDIDATE.pt` provenance hashes are distinct as well:

| seed | B46 C41/LINEAR SHA256 | B50 C41/LINEAR SHA256 | byte-identical |
|---:|---|---|---|
| 12345 | `803da7d68752532a56f5ae0553b973756cec9bfd3eb223d4af620538381e969f` | `acf3cb2b20252546b468c2efed689a7c13425ecc3af0b412f2b3e6cbd52e0044` | no |
| 34567 | `631d086e02bf6632297a86baf795051cb7112e7fe36d20f66b98942e7cb6c804` | `8b66e2e62f1110e1b760176e94a5dad3794fc79f2ca65f3a18fd51232a3068a0` | no |
| 54321 | `f0a3000e406d66b3eb5679fe3b3d5355e5a46373d1e7eaec31a385f3f1a0d20a` | `406526efbeb3c4ba1223f5a65aa9f6bb29c41edc0bb9f7bb8af8519c3bfb3bf9` | no |

The B46 and B50 candidate hashes and parent paths are distinct in their six
manifests. The corresponding B46/B50 expert-1 states are therefore not whole
checkpoint reuses: their encoders, spectral trunks, and modal heads are equal,
but their spectral output layers differ. The manifests do not identify a
common cross-model parent or explain why these non-spectral tensors are equal.
That causal training-lineage question remains `UNRESOLVED`.

## Why the 2,676 modal tuples coincide

The implementation separates the two heads. In
`reproduction/stage/code/models/global_kh_pinn.py`, `eigenvalue()` calls the
spectral head (`:206-224`), whereas `mode()` calls `encode(M, alpha)` and then
the modal head on `[latent(M, alpha), (y/y_extent)^2]` (`:226-265`). The modal
forward path does not read the spectral head or the `local_ci` mapping. Since
the B46 and B50 expert-1 encoder and modal-head tensors are exactly equal for
all three seeds, and the model metadata and preprocessing are the same, this
provides a direct implementation-level explanation for identical expert-1
modal outputs and hence for the 2,676 identical retained modal metric tuples in
the frozen P2 `results/direct_predictions/PARTIII_P2_DIRECT_PREDICTIONS_RUN_V1_20261218/FINAL/POINTWISE.csv`. The 324 expert-0 tuples differ consistently
with the observed inequality of every expert-0 component.

This is a mechanistic explanation of the observed output pattern. It is not a
claim that B46 and B50 are an independent causal anchor-budget comparison: the
reason the two training lineages contain the same modal-path tensors is not
established by the available manifests.

## Proven findings versus unresolved questions

**Proven by direct read-only inspection:**

- all six canonical checkpoint bytes and SHA256 commitments are correct;
- B46/B50 state-dictionary keys, matched shapes and dtypes are compatible;
- expert-1 encoder, spectral trunk, and modal head are exactly equal for every
  retained seed, while the expert-1 spectral output and `local_ci` differ;
- every expert-0 component differs for every retained seed;
- the expert-1 state is preserved exactly through the documented B1→C37→C39→C41
  lineage within each model;
- the code path makes modal outputs independent of the spectral head.

**Still unresolved:**

- the cross-model historical cause of the exact shared encoder/modal tensors
  (common initialization, copied lineage, or another development operation);
- any causal interpretation of the 46-versus-50 anchor difference based on the
  P2 modal equality pattern.

## Publication-ready paragraph

> On the frozen P2 evaluation, B46 and B50 have identical retained modal metric
> tuples for 2,676 of 3,000 paired model-seed-sample observations; all such
> rows are routed to expert 1, whereas the 324 expert-0 rows differ. A safe
> CPU tensor inspection shows that, for all three seeds, the two models have
> exactly equal expert-1 encoders, spectral feature trunks, and modal heads,
> while their spectral output layers and local-ω_i correction tensors differ.
> Because the implemented modal forward path uses only the encoder and modal
> head, this shared modal-path state explains the observed expert-1 equality at
> the output level. The manifests retain distinct B46/B50 checkpoints and
> parent paths, so the historical cause of the shared modal-path tensors is
> unresolved; the pattern must not be interpreted as a controlled causal
> comparison of anchor budgets.

No training, inference, shooting, benchmarking, classical solving, figure
generation, checkpoint modification, raw-result modification, or ARTICLE_KH
modification was performed. Only safe tensor deserialization and read-only
comparisons were executed.
