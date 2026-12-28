from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt

# =========================
# PARAMETRES
# =========================
N_TOTAL = 2000
N_TOP = 700          # quota forcé dans la partie haute
N_UNIFORM = N_TOTAL - N_TOP
SEED = 12345
N_BINS = 80

ROOT = Path.home() / "Documents" / "Part_III_article"

SRC_A = ROOT / "sources_brutes" / "classical_ref" / "spectral" / "C11" / "reference_jet_branchA_full.csv"
TRAIN_A = ROOT / "sources_brutes" / "assets" / "anchors" / "C30j42" / "C30J42_ANCHORS_A_N042_V1.csv"

OUT_DATA = ROOT / "article" / "06_assets" / "data" / "TEST_BRANCH_UNIFORM_V2"
OUT_FIG = ROOT / "article" / "06_assets" / "figures" / "bloc_A"

OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DATA / "TEST_A_2000_UNIFORM_V2.csv"
OUT_PNG = OUT_FIG / "F02A_TEST_A_uniforme_V2.png"
OUT_PDF = OUT_FIG / "F02A_TEST_A_uniforme_V2.pdf"


# =========================
# OUTILS
# =========================
def read_csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def find_col(fieldnames, candidates):
    low = {c.lower(): c for c in fieldnames}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    raise ValueError(f"Colonne introuvable parmi {candidates}. Colonnes présentes : {fieldnames}")

def load_branchA_reference(path):
    rows = read_csv_rows(path)
    cols = rows[0].keys()

    cM = find_col(cols, ["Mach", "M", "mach", "m"])
    ca = find_col(cols, ["alpha", "Alpha"])
    cci = find_col(cols, ["ci_final", "ci", "c_i", "omega_i_final", "omega_i"])

    M = np.array([float(r[cM]) for r in rows], dtype=float)
    a = np.array([float(r[ca]) for r in rows], dtype=float)
    ci = np.array([float(r[cci]) for r in rows], dtype=float)

    mask = np.isfinite(M) & np.isfinite(a) & np.isfinite(ci) & (ci > 0.0)
    return M[mask], a[mask], ci[mask]

def load_train_points(path):
    rows = read_csv_rows(path)
    cols = rows[0].keys()

    cM = find_col(cols, ["Mach", "M", "mach", "m"])
    ca = find_col(cols, ["alpha", "Alpha"])

    M = np.array([float(r[cM]) for r in rows], dtype=float)
    a = np.array([float(r[ca]) for r in rows], dtype=float)
    return M, a

def upper_envelope(M, a, n_bins=80):
    mmin, mmax = float(M.min()), float(M.max())
    edges = np.linspace(mmin, mmax, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    amax = np.full(n_bins, np.nan)
    amin = np.full(n_bins, np.nan)

    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (M >= edges[i]) & (M < edges[i+1])
        else:
            mask = (M >= edges[i]) & (M <= edges[i+1])
        if np.any(mask):
            amax[i] = np.max(a[mask])
            amin[i] = np.min(a[mask])

    valid = np.isfinite(amax)
    if valid.sum() < 2:
        raise RuntimeError("Pas assez de bins valides pour construire l'enveloppe.")

    # interpolation linéaire des trous
    amax_interp = np.interp(centers, centers[valid], amax[valid])
    amin_interp = np.interp(centers, centers[valid], amin[valid])

    # lissage léger par moyenne glissante
    def smooth(x, k=5):
        y = x.copy()
        r = k // 2
        for i in range(len(x)):
            lo = max(0, i-r)
            hi = min(len(x), i+r+1)
            y[i] = np.mean(x[lo:hi])
        return y

    amax_s = smooth(amax_interp, k=5)
    amin_s = smooth(amin_interp, k=5)

    # sécurité
    amax_s = np.maximum(amax_s, amin_s + 1e-6)

    return centers, amin_s, amax_s

def interp_caps(Mq, centers, amin, amax):
    lo = centers.min()
    hi = centers.max()
    Mqc = np.clip(Mq, lo, hi)
    amin_q = np.interp(Mqc, centers, amin)
    amax_q = np.interp(Mqc, centers, amax)
    return amin_q, amax_q

def sample_branch_A(M_src, a_src, n_total=2000, n_top=700, seed=12345):
    rng = np.random.default_rng(seed)

    centers, amin, amax = upper_envelope(M_src, a_src, n_bins=N_BINS)
    mmin, mmax = centers.min(), centers.max()

    # couverture uniforme en M
    u = (np.arange(n_total) + rng.random(n_total)) / n_total
    rng.shuffle(u)
    Mq = mmin + (mmax - mmin) * u

    amin_q, amax_q = interp_caps(Mq, centers, amin, amax)

    # points uniformes sur toute la colonne
    idx_uniform = np.arange(n_total)
    rng.shuffle(idx_uniform)
    idx_top = idx_uniform[:n_top]
    idx_col = idx_uniform[n_top:]

    aq = np.empty(n_total, dtype=float)

    # part "uniforme colonne"
    r1 = rng.random(len(idx_col))
    aq[idx_col] = amin_q[idx_col] + r1 * (amax_q[idx_col] - amin_q[idx_col])

    # part "zone haute" : concentrée près de l'enveloppe sup
    band_frac = 0.22
    low_top = np.maximum(amin_q[idx_top], amax_q[idx_top] - band_frac * (amax_q[idx_top] - amin_q[idx_top]))
    r2 = rng.random(len(idx_top))
    aq[idx_top] = low_top + r2 * (amax_q[idx_top] - low_top)

    return Mq, aq, centers, amin, amax

def min_distance_to_train(Mt, at, Mtrain, atrain):
    dmin = float("inf")
    for m, a in zip(Mt, at):
        d = np.hypot(Mtrain - m, atrain - a).min()
        if d < dmin:
            dmin = d
    return dmin

def write_output_csv(path, M, a):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "branch", "Mach", "alpha", "status"])
        for i, (m, aa) in enumerate(zip(M, a)):
            w.writerow([i, "A", f"{m:.10f}", f"{aa:.10f}", "PENDING_CLASSICAL"])

def make_figure(M_src, a_src, M_new, a_new, M_train, a_train, centers, amin, amax, out_png, out_pdf):
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(M_src, a_src, s=10, alpha=0.22, label="C11 instable (sources)", zorder=1)
    ax.scatter(M_new, a_new, s=14, alpha=0.75, label="Nouveau TEST A (n=2000)", zorder=2)
    ax.scatter(M_train, a_train, s=160, marker="*", edgecolors="k", linewidths=0.6,
               label=f"TRAIN A (n={len(M_train)})", zorder=3)

    ax.plot(centers, amax, linewidth=2.5, label="Enveloppe supérieure interpolée", zorder=4)
    ax.plot(centers, amin, linewidth=1.6, linestyle="--", label="Enveloppe inférieure interpolée", zorder=4)

    txt = (
        f"N TEST = {len(M_new)}\n"
        f"N zone haute = {N_TOP}\n"
        f"Mach min/max = {M_new.min():.3f} / {M_new.max():.3f}\n"
        f"alpha min/max = {a_new.min():.3f} / {a_new.max():.3f}"
    )
    ax.text(
        0.02, 0.98, txt,
        transform=ax.transAxes,
        ha="left", va="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.92)
    )

    ax.set_title("F02A | Proposition V2 du TEST uniforme — Branche A")
    ax.set_xlabel("Nombre de Mach $M$")
    ax.set_ylabel("Nombre d'onde $\\alpha$")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


# =========================
# MAIN
# =========================
M_src, a_src, _ = load_branchA_reference(SRC_A)
M_train, a_train = load_train_points(TRAIN_A)

M_new, a_new, centers, amin, amax = sample_branch_A(
    M_src, a_src,
    n_total=N_TOTAL,
    n_top=N_TOP,
    seed=SEED
)

write_output_csv(OUT_CSV, M_new, a_new)

dmin = min_distance_to_train(M_new, a_new, M_train, a_train)
make_figure(M_src, a_src, M_new, a_new, M_train, a_train, centers, amin, amax, OUT_PNG, OUT_PDF)

print("TEST A V2 créé :")
print(" -", OUT_CSV)
print(" -", OUT_PNG)
print(" -", OUT_PDF)
print(f"Distance minimale au TRAIN A : {dmin:.6f}")
