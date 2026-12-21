"""Shared pieces of the synthetic experiments: random geometric graph, covariance model, t_5 draws."""
import numpy as np

DF = 5.0          # degrees of freedom of the standardised t innovations


def rgg(N, r, seed):
    """Connected random geometric graph on the unit square; returns A, S = D^{-1/2} A D^{-1/2}, eig(S)."""
    rng = np.random.default_rng(seed)
    while True:
        P = rng.random((N, 2))
        D = np.linalg.norm(P[:, None] - P[None], axis=-1)
        A = ((D < r) & (D > 0)).astype(float)
        d = A.sum(1)
        if d.min() > 0 and np.sum(np.linalg.eigvalsh(np.diag(d) - A) < 1e-9) == 1:
            break
    S = A / np.sqrt(d[:, None] * d[None, :])
    lam, U = np.linalg.eigh(S)
    return A, S, lam, U


def corr(M):
    d = np.sqrt(np.diag(M))
    return M / d[:, None] / d[None, :]


def sigma_model(S, seed, g=3.0, w_lr=0.15, r=5, sv=0.75):
    """Sigma = diag(v)^{1/2} R diag(v)^{1/2},  R = corr((I + gL)^{-2} + w_lr V V^T / r),  log v ~ N(0, sv^2)."""
    N = S.shape[0]
    rng = np.random.default_rng(seed)
    G = np.linalg.inv(np.eye(N) + g * (np.eye(N) - S))
    V = rng.standard_normal((N, r))
    R = corr(G @ G + w_lr * V @ V.T / r)
    v = np.exp(sv * rng.standard_normal(N)); v = v / v.mean()
    Sig = np.sqrt(v)[:, None] * R * np.sqrt(v)[None, :]
    return 0.5 * (Sig + Sig.T)


def sqrtm(M):
    w, Q = np.linalg.eigh(M)
    return (Q * np.sqrt(np.maximum(w, 0))[None, :]) @ Q.T


def t5(rng, shape):
    """Standardised t_5 draws (unit variance)."""
    return rng.standard_t(DF, size=shape) / np.sqrt(DF / (DF - 2))


def fit_graph_ar1(Y, S):
    """Pooled graph-AR(1) forecaster yhat_t = (a I + b S) y_{t-1}, ridge lambda = 1, no intercept."""
    X = np.stack([Y[:-1], Y[:-1] @ S.T], -1).reshape(-1, 2); yv = Y[1:].reshape(-1)
    a, b = np.linalg.solve(X.T @ X + np.eye(2), X.T @ yv)
    return a * np.eye(S.shape[0]) + b * S
