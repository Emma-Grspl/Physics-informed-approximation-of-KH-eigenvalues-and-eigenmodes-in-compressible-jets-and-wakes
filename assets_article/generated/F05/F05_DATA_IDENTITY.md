# F05 B46/B50 data identity check

All six B46/B50 frozen NPZ chunks were checked against `FINAL/POINTWISE.csv` by `(model, seed, sample_id)`. The NPZ model/seed/branch metadata, sample-id range, coordinate pairs, and `cr`/`ci` predictions agree exactly; the NPZ SHA256 values are retained below.

| chunk | model | seed | NPZ SHA256 | n NPZ | n POINTWISE | sample IDs | max_xy_abs_diff | max_cr_abs_diff | max_ci_abs_diff |
|---|---|---:|---|---:|---:|---|---:|---:|---:|
| 003 | B46 | 12345 | `22ec03e3bff4f5189f7da5c0105280acaacc6ec11ffd3da13dc3fcbf683d0ebe` | 1000 | 1000 | 11200–12199 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| 004 | B46 | 34567 | `03bcb7ade323ae53ce622c0d3b9f8369b679111560fb68fc1c9a01400d9daaab` | 1000 | 1000 | 11200–12199 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| 005 | B46 | 54321 | `44edd37d22e1e6cf902ea65c1ea3c8603d316aec602374b46e0b7c14ad76dd26` | 1000 | 1000 | 11200–12199 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| 006 | B50 | 12345 | `530595e2150f99672334ba53d308f2b593eb6643f17e0be67104ee5c27afc401` | 1000 | 1000 | 11200–12199 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| 007 | B50 | 34567 | `cbe5aa901398d86de31852179b2b57d1819d6fa0e3dc58edec2cb4a20b63b271` | 1000 | 1000 | 11200–12199 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| 008 | B50 | 54321 | `4bbc6d6bd9e591d9b98426795eccb544f998d7d39588c251e2b4167277db7e2e` | 1000 | 1000 | 11200–12199 | 0.0e+00 | 0.0e+00 | 0.0e+00 |

The visually similar B46/B50 traces are therefore legitimate near-agreements of distinct model outputs, not accidental reuse: the six files have distinct SHA256 values and nonzero field differences while sharing the same P2 coordinate bank and router expert labels.
