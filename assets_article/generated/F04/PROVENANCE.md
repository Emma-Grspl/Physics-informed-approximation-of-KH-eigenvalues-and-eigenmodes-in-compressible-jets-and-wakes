# F04 provenance and caption

Sources: P2 `FINAL/POINTWISE.csv`, `SUMMARY.csv`, `REGIONS.csv` and the nine frozen chunk NPZ files. The nine maps show the median of the three retained seed observations at each P2 coordinate. Each metric column uses one common linear normalization across A27, B46 and B50; the plotting upper limit is the frozen-data 99.5th percentile and is printed on the colorbar. The previous per-seed CDF data remain available in `POINTWISE.csv` and the CDF helper in this generator for future S03; they are not part of F04.

Caption: *Direct spectral prediction accuracy on the independent P2 test bank. Rows correspond to A27, B46 and B50; columns show absolute errors in c_r, c_i and omega_i. Each map reports the coordinate-wise median across the three retained seeds, with a common column normalization across models. Exact per-model/per-seed spectral, joint and strict-joint rates and denominators are provided in `F04_SUCCESS_RATES.csv`.*
