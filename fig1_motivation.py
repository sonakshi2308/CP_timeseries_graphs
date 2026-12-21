"""Fig. 1: distributions over node pairs, connected vs not connected in the graph (black and white, kernel density).
(a) residual gap = mean_t | |e_a,t| - |e_b,t| |,  (b) residual correlation (Pearson, over time).
Usage: python fig1_residuals.py <dataset>      (pemsbay | metrla | wikimath | montevideo | chickenpox)
Output: figures/fig1a_residual_gap_<dataset>.pdf/.png, figures/fig1b_residual_correlation_<dataset>.pdf/.png"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
import data as D


def residuals_for_fig1(name, frac=0.36):
    """Unscaled residuals (exactly repeated rows dropped) and the graph.
    Traffic: all saved residuals.  PyG datasets: forecaster test residuals (after the training part)."""
    if name in D.TRAFFIC:
        eps = np.load(os.path.join(D.DATA_DIR, f"residuals_{name}.npy")).astype(float)
        if eps.ndim == 3:
            eps = eps[:, 0, :]
        A = np.load(os.path.join(D.DATA_DIR, f"adj_{name}.npy"))
    else:
        Y, A, lags = D._load_pyg(name)
        e_all, ntr = D._graph_ar_residuals(Y, A, lags, frac)
        eps = e_all[ntr:]
    rep = np.r_[False, np.abs(np.diff(eps, axis=0)).max(1) == 0]
    A = np.maximum(A, A.T); np.fill_diagonal(A, 0)
    return eps[~rep], A


name = sys.argv[1]
OUT = "figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8})
W, H = 3.2, 2.8

eps, A = residuals_for_fig1(name)
N = eps.shape[1]; iu, ju = np.triu_indices(N, 1); conn = A[iu, ju] > 0
sd = eps.std(0); ok = (sd[iu] > 1e-8) & (sd[ju] > 1e-8)                 # skip constant (dead) sensors for correlation
with np.errstate(invalid="ignore", divide="ignore"):
    Rc = np.corrcoef(eps.T)[iu, ju]
M = np.abs(eps); gap = np.empty(len(iu))
for s in range(0, len(iu), 4000):
    a, b = iu[s:s + 4000], ju[s:s + 4000]
    gap[s:s + 4000] = np.mean(np.abs(M[:, a] - M[:, b]), 0)
print(name, "T", len(eps), "N", N, "connected pairs", int(conn.sum()), "not connected", int((~conn).sum()))
print("median correlation: not connected %.3f, connected %.3f" % (np.median(Rc[ok & ~conn]), np.median(Rc[ok & conn])))
print("median gap: not connected %.3f, connected %.3f" % (np.median(gap[~conn]), np.median(gap[conn])))


def panel(x, a_vals, b_vals, xlabel, fname):
    fig, ax = plt.subplots(figsize=(W, H))
    ax.plot(x, gaussian_kde(a_vals)(x), color="black", ls="-", lw=2.0, label="not connected")
    ax.plot(x, gaussian_kde(b_vals)(x), color="black", ls=(0, (4, 2)), lw=2.2, label="connected")
    ax.set_xlim(x[0], x[-1]); ax.set_xlabel(xlabel); ax.set_ylabel("density"); ax.set_ylim(0, 1.08 * ax.get_ylim()[1])
    ax.legend(loc="lower left", handlelength=2.4, borderaxespad=0.0, bbox_to_anchor=(0.0, 1.02), fontsize=9.5)
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{fname}_{name}.{ext}", dpi=200)


lo = min(-0.15, float(np.floor(np.nanpercentile(Rc[ok], 0.1) * 10) / 10))
hi = max(0.8, float(np.ceil(np.nanpercentile(Rc[ok], 99.9) * 10) / 10))
panel(np.linspace(lo, hi, 600), Rc[ok & ~conn], Rc[ok & conn], "residual correlation", "fig1b_residual_correlation")
g0, g1 = np.percentile(gap, [0.2, 98.5]); pad = 0.08 * (g1 - g0)
panel(np.linspace(max(0, g0 - pad), g1 + pad, 500), gap[~conn], gap[conn], "residual gap", "fig1a_residual_gap")