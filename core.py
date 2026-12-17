"""Conformal prediction ellipsoids for graph signals: shapes, conformal quantile, sliding-window
procedure with ACI, and the online procedure. Only what the coverage / log-volume tables need.

Prediction set at time t:  { y : (y - yhat_t - c)^T K^{-1} (y - yhat_t - c) <= q }.
Score of a residual e:     s = (e - c)^T K^{-1} (e - c).
"""
import numpy as np
from scipy.special import gammaln

BETAS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)          # graph-kernel scales
RHOS = (0.05, 0.2, 0.5, 0.8, 0.95, 1.0)         # shrinkage weights


# ------------------------------------------------------------------ basic pieces
def log_unit_ball(N):
    """log volume of the unit ball in R^N."""
    return 0.5 * N * np.log(np.pi) - gammaln(0.5 * N + 1)


def conformal_quantile(scores, alpha):
    """ceil((1-alpha)(n+1))-th smallest score; +inf if that index exceeds n."""
    if alpha <= 0:
        return np.inf
    if alpha >= 1:
        return 0.0
    n = len(scores)
    k = int(np.ceil((1 - alpha) * (n + 1)))
    return np.inf if k > n else np.sort(scores)[k - 1]


class Ellipsoid:
    """Dense shape matrix K with its Cholesky factor."""

    def __init__(self, K, jitter=True):
        try:
            self.L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:                      # tiny jitter if K is numerically singular
            if not jitter:
                raise
            N = K.shape[0]
            self.L = np.linalg.cholesky(K + 1e-8 * np.trace(K) / N * np.eye(N))
        self.N = K.shape[0]
        self.logdet = 2 * np.sum(np.log(np.diag(self.L)))

    def score(self, Z):
        W = np.linalg.solve(self.L, np.atleast_2d(Z).T)
        return np.sum(W ** 2, 0)

    def log_volume(self, q):
        return log_unit_ball(self.N) + 0.5 * self.N * np.log(q) + 0.5 * self.logdet


class Box:
    """Node-wise box (sup-norm of standardised residuals)."""

    def __init__(self, sd):
        self.sd, self.N = sd, len(sd)

    def score(self, Z):
        return np.max(np.abs(np.atleast_2d(Z)) / self.sd[None, :], 1)

    def log_volume(self, q):
        return self.N * np.log(2 * q) + np.sum(np.log(self.sd))


def heat_corr(lam, U, beta, _cache={}):
    """C_beta = D^{-1/2} e^{-beta L} D^{-1/2},  L = I - S  (unit diagonal; C_0 = I)."""
    key = (lam.shape[0], float(lam.sum()), float(U[0, 0]), beta)
    if key not in _cache:
        if beta == 0:
            C = np.eye(len(lam))
        else:
            E = (U * np.exp(-beta * (1 - lam))[None, :]) @ U.T
            d = np.sqrt(np.diag(E))
            C = E / d[:, None] / d[None, :]
            C = 0.5 * (C + C.T)
        _cache[key] = C
    return _cache[key]


# ------------------------------------------------------------------ shape families K(S, par)
def _vbar(S):
    return max(np.trace(S) / S.shape[0], 1e-12)


class SampleCov:
    """K = S + ridge * vbar * I  (graph-agnostic baselines)."""
    grid = [None]

    def __init__(self, ridge=1e-2):
        self.ridge = ridge

    def K(self, S, par=None, floor=0.0):
        K = S.copy()
        K[np.diag_indices(K.shape[0])] += (self.ridge + floor) * _vbar(S)
        return K


class GraphAdd:
    """K = (1 - rho) S + rho * vbar * C_beta."""

    def __init__(self, lam, U):
        self.C = {b: heat_corr(lam, U, b) for b in BETAS}
        self.grid = [(b, r) for b in BETAS for r in RHOS]

    def K(self, S, par, floor=None):
        b, r = par
        return (1 - r) * S + (r * _vbar(S)) * self.C[b]


class GraphMult:
    """K = (1 - rho) S + rho * (C_beta o S) + floor * vbar * I."""

    def __init__(self, lam, U):
        self.C = {b: heat_corr(lam, U, b) for b in BETAS}
        self.grid = [(b, r) for b in BETAS for r in RHOS]

    def K(self, S, par, floor=1e-4):
        b, r = par
        K = (1 - r) * S + r * (self.C[b] * S)
        K[np.diag_indices(K.shape[0])] += floor * _vbar(S)
        return K


# ------------------------------------------------------------------ sliding window + ACI
def select_windowed(R, alpha, fam):
    """Smallest-volume (beta, rho): K from the first 2/3 of the estimation window, quantile from the last 1/3."""
    if len(fam.grid) == 1:
        return fam.grid[0]
    nA = int(np.ceil(2 * R.shape[0] / 3))
    RA, RB = R[:nA], R[nA:]
    cA = RA.mean(0)
    SA = np.cov((RA - cA).T, bias=True)
    best, best_lv = None, np.inf
    for par in fam.grid:
        try:
            sh = Ellipsoid(fam.K(SA, par), jitter=False)
        except np.linalg.LinAlgError:
            continue
        lv = sh.log_volume(np.quantile(sh.score(RB - cA), 1 - alpha))
        if lv < best_lv:
            best, best_lv = par, lv
    return best


def windowed_aci(eps, t_eval, alpha, w_e, w_c, fam, reselect=10, aci_gamma=0.01, refresh=500):
    """Sliding window: mean/covariance from the estimation window eps[t-w_c-w_e : t-w_c],
    calibration scores from eps[t-w_c : t], ACI on the miscoverage level (gamma = aci_gamma).
    fam = "box" or a shape family. (beta, rho) re-selected every `reselect` steps."""
    cover, logvol = [], []
    par, a_t, s1, prev = None, alpha, None, None
    for k, t in enumerate(t_eval):
        lo, hi = t - w_c - w_e, t - w_c
        if s1 is None or k % refresh == 0 or t != prev + 1:      # rolling sums, recomputed exactly now and then
            F = eps[lo:hi]; s1, s2 = F.sum(0), F.T @ F
        else:
            xa, xr = eps[hi - 1], eps[lo - 1]
            s1 = s1 + xa - xr
            s2 = s2 + np.outer(xa, xa) - np.outer(xr, xr)
        prev = t
        c = s1 / w_e
        S = s2 / w_e - np.outer(c, c); S = 0.5 * (S + S.T)
        if fam == "box":
            sh = Box(np.sqrt(np.maximum(np.diag(S), 1e-8)))
        else:
            if par is None or k % reselect == 0:
                par = select_windowed(eps[lo:hi], alpha, fam)
            sh = Ellipsoid(fam.K(S, par))
        sc = sh.score(eps[t - w_c:t] - c)
        st = sh.score(eps[t] - c)[0]
        q = conformal_quantile(sc, a_t)
        cover.append(st <= q)
        logvol.append(sh.log_volume(q) if np.isfinite(q) and q > 0 else (np.inf if not np.isfinite(q) else -np.inf))
        a_t += aci_gamma * (alpha - float(st > q))
    return dict(cover=np.array(cover), logvol=np.array(logvol))


def fixed_cov_window_aci(eps, init, t_eval, alpha, w_c, aci_gamma=0.01):
    """MultiDimSPCI: mean and covariance of the initial batch `init`, kept fixed (K = S0 + 0.01 vbar I);
    threshold from a sliding calibration window of w_c scores with ACI."""
    c = init.mean(0)
    sh = Ellipsoid(SampleCov(1e-2).K(np.cov((init - c).T, bias=True)))
    sc_all = sh.score(eps - c)
    cover, logvol, a_t = [], [], alpha
    for t in t_eval:
        sc, st = sc_all[t - w_c:t], sc_all[t]
        q = conformal_quantile(sc, a_t)
        cover.append(st <= q)
        logvol.append(sh.log_volume(q) if np.isfinite(q) and q > 0 else (np.inf if not np.isfinite(q) else -np.inf))
        a_t += aci_gamma * (alpha - float(st > q))
    return dict(cover=np.array(cover), logvol=np.array(logvol))


# ------------------------------------------------------------------ online
def ew_moments(X, lam_f, c=None, S=None, wsum=0.0):
    """Yields (t, c_{t-1}, S_{t-1}) before X[t] is seen. Running average first, then forgetting nu = 1 - lam_f."""
    N = X.shape[1]
    c = np.zeros(N) if c is None else c.copy()
    S = np.zeros((N, N)) if S is None else S.copy()
    for t in range(len(X)):
        yield t, c, S
        wsum += 1
        a = max(1.0 / wsum, 1 - lam_f)
        d0 = X[t] - c
        c = c + a * d0
        S = (1 - a) * S + a * np.outer(d0, X[t] - c)
        S = 0.5 * (S + S.T)


def select_online(burn, alpha, fam, lam_f=0.99, floor=1e-3, warm=150, stride=3):
    """(beta, rho) chosen once on the burn-in: smallest (N/2) log Q_{1-alpha} + (1/2) mean log det K."""
    if len(fam.grid) == 1:
        return fam.grid[0]
    snaps = [(c.copy(), S.copy(), burn[t]) for t, c, S in ew_moments(burn, lam_f)
             if t >= warm and (t - warm) % stride == 0]
    N = burn.shape[1]
    best, best_lv = None, np.inf
    for par in fam.grid:
        sc, ld = [], []
        for c, S, x in snaps:
            sh = Ellipsoid(fam.K(S, par, floor=floor))
            sc.append(sh.score(x - c)[0]); ld.append(sh.logdet)
        lv = 0.5 * N * np.log(np.quantile(sc, 1 - alpha)) + 0.5 * np.mean(ld)
        if lv < best_lv:
            best, best_lv = par, lv
    return best


def online(stream, alpha, fam, par, init, lam_f=0.99, gamma0=0.05, floor=1e-3, static=False):
    """Online sets. Moments start from the burn-in `init`. The threshold q_t tracks the (1-alpha)
    quantile of log(1 + s/N) with step gamma0. static=True keeps c, S at their burn-in values."""
    T, N = stream.shape
    c0 = init.mean(0)
    S0 = np.cov((init - c0).T, bias=True)
    q = np.log(2.0)
    cover, logvol = [], []
    Kst = Ellipsoid(fam.K(S0, par, floor=floor)) if static else None
    it = None if static else ew_moments(stream, lam_f, c0, S0, wsum=float(len(init)))
    for t in range(T):
        if static:
            c, sh = c0, Kst
        else:
            _, c, S = next(it)
            sh = Ellipsoid(fam.K(S, par, floor=floor))
        s = float(sh.score(stream[t] - c)[0])
        err = np.log1p(s / N) > q
        cover.append(not err)
        thr = N * np.expm1(q) if q > 0 else 0.0
        logvol.append(sh.log_volume(thr) if thr > 0 else -np.inf)
        q = q + gamma0 * (float(err) - alpha)
    return dict(cover=np.array(cover), logvol=np.array(logvol))


def summarize(r, N, skip=0):
    """Coverage and mean log-volume per node over finite sets (after dropping the first `skip` steps)."""
    cv, lv = np.asarray(r["cover"][skip:]), np.asarray(r["logvol"][skip:], float)
    fin = np.isfinite(lv)
    return dict(cov=float(cv.mean()), lv=float(lv[fin].mean() / N) if fin.any() else float("nan"),
                n_inf=int((lv == np.inf).sum()), n_empty=int((lv == -np.inf).sum()))
