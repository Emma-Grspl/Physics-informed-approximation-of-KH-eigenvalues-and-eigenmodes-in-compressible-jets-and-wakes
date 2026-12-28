# Discussion and limitations

## Demonstrated contributions

The release supports a solver-independent-at-inference evaluation on a new, classically certified P2 bank, using complete-anchor canonical surrogates A27, B46 and B50 with explicit seed provenance. It supports coordinate-wise direct spectral error maps, population-level pressure and derivative diagnostics, method-specific shooting comparisons, a matched P9 physics-informed ablation, and contract-specific P3 CPU timing. It also documents branch-B expert construction and local P10 interface behavior.

These statements are scoped to the retained supports, thresholds, masks, seeds and denominators. The release preserves failures and unfavorable rows rather than selecting only successful examples.

## Negative results and limits

P2 is not a retrospectively blind validation of the domain definition. The classical labels and direct-prediction workers are independent at inference, but geometry, support, expert partition, routing, architectures and model selection were informed by development. B50 is explicitly `DEVELOPMENT_NOT_BLIND`.

P3 has a strict replay failure for B sample_id=11805. The certified P2/P3 outputs agree at the reported diagnostic level, but raw-root, raw-pressure and certified-derivative checks fail. The failure must remain visible; only the declared leave-one-out sensitivity is used for aggregate branch-B timing statements.

P10 measures local agreement on routed interface rows. It is not a global continuity certificate, a proof of complete coverage between experts, or a replacement for independent P2 performance. Points at the interface are logical routed observations, not unique test coordinates.

P9 shows matched scratch-arm outcomes. Derivative improvement or degradation cannot be translated automatically into spectral or joint improvement. The complete paired table includes unfavorable PINN rows, especially on branch B.

P11 is partial cost accounting. P3 timing is hardware- and contract-specific; P11 does not establish anchor-creation cost, complete offline construction cost, observed end-to-end acceleration, or a measured break-even. P7 and P8 remain `INSUFFICIENT_EVIDENCE` and support no conclusion.

## Legitimate comparison with ARTICLE_KH

The projects share a broad numerical family and some provenance practices, so ARTICLE_KH can be cited for methodological context and graphical conventions. Scientific comparisons must keep separate the base-flow profiles, pressure parity definitions, reference-bank construction, masks, stopping policies, model supports, timing contracts and populations. Do not pool rates, timings or benchmark counts. The present P2 result should be called a frozen-support evaluation with solver-independent inference, not a blind test in the stronger statistical sense.

## Claims that are not authorized

The article must not claim a global stability boundary, exhaustive branch uniqueness, globally continuous B experts, blind domain validation, a universal superiority of PINN training, an end-to-end speed-up, a measured break-even, or a result from P7/P8. It must not substitute C52/C54 historical development rates for P2, count shared expert anchors twice as unique coordinates, duplicate shared random banks across models, or combine FD4, AD and stored ODE derivatives in one metric.

## Future work

Future work may construct a genuinely blind domain and model-selection protocol, certify global expert continuity, close the full training/anchor/offline cost ledger, and run explicitly independent campaigns. These are proposals, not results of the present release.
