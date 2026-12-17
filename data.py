"""Residual streams and graphs.

Traffic (PEMS-BAY, METR-LA): precomputed forecaster residuals residuals_<name>.npy (T x N, or T x H x N:
horizon 0 is used) and adjacency adj_<name>.npy, both in DATA_DIR.
PyG-Temporal (WikiMaths, Montevideo, Chickenpox): JSON files in PYG_DIR; residuals come from a pooled
graph-AR ridge forecaster fitted on the first `frac` of the series.
Returns eps (T x N), ntr (length of the initial batch / burn-in), and the eigen-pairs (lam, U) of S = D^{-1/2} A D^{-1/2}.
"""
import os, json
import numpy as np

DATA_DIR = os.environ.get("GCP_DATA", "data")
PYG_DIR = os.environ.get("GCP_PYG", "pyg")
TRAFFIC = ("pemsbay", "metrla")
PYG_FILES = dict(chickenpox="chickenpox.json", wikimath="wikivital_mathematics.json", montevideo="montevideo_bus.json")


def norm_adj(A):
    A = np.maximum(np.asarray(A, float), np.asarray(A, float).T)
    np.fill_diagonal(A, 0.0)
    deg = A.sum(1)
    dis = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    S = dis[:, None] * A * dis[None, :]
    return (S + S.T) / 2


# ------------------------------------------------------------------ traffic
def load_traffic(name, frac):
    eps = np.load(os.path.join(DATA_DIR, f"residuals_{name}.npy")).astype(float)
    if eps.ndim == 3:
        eps = eps[:, 0, :]
    lam, U = np.linalg.eigh(norm_adj(np.load(os.path.join(DATA_DIR, f"adj_{name}.npy"))))
    assert eps.shape[1] == len(lam) and np.isfinite(eps).all()
    rep = np.r_[False, np.abs(np.diff(eps, axis=0)).max(1) == 0]          # drop exactly repeated rows
    eps = eps[~rep]
    ntr = int(frac * len(eps))
    sd = eps[:ntr].std(0)                                                  # node-wise scaling by the initial batch
    return eps / np.where(sd < 1e-8, 1.0, sd), ntr, lam, U


# ------------------------------------------------------------------ PyG-Temporal
def _load_pyg(name):
    d = json.load(open(os.path.join(PYG_DIR, PYG_FILES[name])))
    if name == "chickenpox":
        Y = np.array(d["FX"], float); N = Y.shape[1]; A = np.zeros((N, N))
        for i, j in d["edges"]:
            A[i, j] = 1.0
        lags = [1, 2, 3, 4]
    elif name == "wikimath":
        Y = np.log1p(np.array([d[str(t)]["y"] for t in range(d["time_periods"])], float)); N = Y.shape[1]
        A = np.zeros((N, N))
        for i, j in d["edges"]:
            A[i, j] = 1.0
        lags = [1, 2, 3, 7, 14]
    else:  # montevideo
        ids = {n["bus_stop"]: k for k, n in enumerate(d["nodes"])}
        Y = np.array([n["y"] for n in d["nodes"]], float).T; N = Y.shape[1]; A = np.zeros((N, N))
        for l in d["links"]:
            A[ids[l["source"]], ids[l["target"]]] = 1.0
        lags = [1, 2, 3, 24, 48]
    A = np.maximum(A, A.T); np.fill_diagonal(A, 0.0)
    d = A.sum(1); dinv = np.zeros_like(d); dinv[d > 0] = 1.0 / np.sqrt(d[d > 0])
    return Y, dinv[:, None] * A * dinv[None, :], lags


def _graph_ar_residuals(Y, S, lags, frac, ridge=1.0):
    """Pooled ridge regression on lagged values and lagged graph-averaged values (+ intercept)."""
    T, N = Y.shape
    T0 = int(frac * T)
    mu, sd = Y[:T0].mean(0), Y[:T0].std(0); sd[sd < 1e-8] = 1.0
    Z = (Y - mu) / sd
    L = max(lags); SZ = Z @ S.T
    feats = []
    for l in lags:
        feats += [Z[L - l:T - l], SZ[L - l:T - l]]
    X = np.stack(feats, -1); tgt = Z[L:]; ntr = T0 - L
    Xtr = np.c_[X[:ntr].reshape(-1, X.shape[-1]), np.ones(ntr * N)]
    coef = np.linalg.solve(Xtr.T @ Xtr + ridge * np.eye(Xtr.shape[1]), Xtr.T @ tgt[:ntr].reshape(-1))
    pred = (np.c_[X.reshape(-1, X.shape[-1]), np.ones(X.shape[0] * N)] @ coef).reshape(X.shape[0], N)
    return tgt - pred, ntr


def load_pyg(name, frac):
    Y, S, lags = _load_pyg(name)
    eps, ntr = _graph_ar_residuals(Y, S, lags, frac)
    lam, U = np.linalg.eigh(S)
    return eps, ntr, lam, U


def load(name, frac):
    return load_traffic(name, frac) if name in TRAFFIC else load_pyg(name, frac)
