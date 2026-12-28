# ARTICLE_JET_SILLAGE figure style guide

This guide is the shared contract for the generated jet/sillage figures. ARTICLE_KH is used as a read-only visual reference; no ARTICLE_KH file is modified.

## Typography and export

- DejaVu Sans.
- Axis labels: 18 pt; tick labels: 15 pt; legends: 20 pt.
- Curves: 2.2 pt; markers: 7 pt.
- White background and English scientific annotations.
- PNG exports at 360 dpi; PDF and SVG are vector exports. PDF uses TrueType font embedding and SVG preserves text.
- Every figure and panel has a `_titled` and `_notitle` version generated from the same source and script. The `_notitle` version has no figure-level title or suptitle and is intended for the manuscript.

## Palette

| semantic role | hex | line/marker use |
|---|---|---|
| Classical reference | `#000000` | solid, no marker |
| PINN branch A | `#D94F91` | dashed, circle/diamond as needed |
| PINN branch B | `#6A4C93` | dashed, circle/diamond as needed |
| Nearest-anchor shooting | `#29934A` | dash-dot, triangle |
| IDW shooting | `#C9A000` | dash-dot, square |
| Random shooting | `#D62728` | dash-dot, cross |
| PINN-seeded branch A | `#D94F91` | dashed, diamond |
| PINN-seeded branch B | `#6A4C93` | dashed, diamond |

Continuous scalar fields use perceptually uniform scientific colormaps (`viridis` for phase-speed components and `magma` for growth-rate panels). Comparable panels share color limits within each physical quantity. P2 certified points are plotted directly; no interpolation or extrapolation is used.

## Generated asset layout

`generated/F01/` and `generated/F02/` contain composite triplets and a `panels/` subdirectory with individual panel triplets. `figure_generation/generate_F01_F02.py` is the reproducible generator and `jet_sillage_style.py` centralizes all style constants.
