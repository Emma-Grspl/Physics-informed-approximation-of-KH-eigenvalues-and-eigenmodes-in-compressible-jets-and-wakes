# P3 replay variation report — B `sample_id=11805`

## Identité et strict replay

The exception is `sample_id=11805`, branch B, coordinate `(Mach, alpha)=(1.4105206291954966, 0.03995257910527289)`, physical id `596`, model `B50`, training seed `12345`. P2 retained a refined certified solution. P3 repeated the replay seven times and recorded the same strict outcome each time:

`P3_STOP: raw root replay`

with strict failures `raw_root; raw_pressure; certified_derivative`. The strict check is therefore an observed failure and is not relabelled as success.

## Numerical variation

P2 certified root: `c_r=0.7079120145929481`, `c_i=0.001034549472448247`.

P3 certified root: `c_r=0.7079120213138802`, `c_i=0.0010345388056878415`.

The complex-root displacement reported by the replay is `1.260756544440165e-08`. The certified pressure relative delta is `8.01187230633347e-08`; the certified derivative relative delta is `4.184814546717812e-06`. The certified output agreement diagnostic is true. The raw replay is farther from the retained P2 certificate: raw pressure relative delta `1.322997031886485e-06` and raw root delta `2.0819347209612758e-07`.

## Interpretation

P2 and P3 agree at the level of the retained certified solution, while the strict raw replay and the derivative certificate fail. P3 therefore supplies a timing observation with a documented certification exception; it does not change the P2 scientific result, the C52 labels, the model selection, or any population denominator.

## Sensitivity policy

The complete P3 panel keeps the point in the observed timing record (`n=32` per branch-B group). The matched sensitivity removes `sample_id=11805` from all 16 branch-B groups (`n=31`). The resulting means, medians and p95 values are in `P3_TIMING_SENSITIVITY.csv`. For the article, use the exclusion sensitivity for any aggregate branch-B timing statement and report the full-panel values as a control in the supplement. The P3 strict failure must be stated in the caption or supplement.
