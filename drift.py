"""Distribution shift (Fig. 5): variance-only settling drift, one realisation of 200 steps (120 s, dt = 0.6 s).

Drift level x_k:  x_{k+1} = x_k + (1 - exp(-dt / tau_d)) (mu_k - x_k),  tau_d = 5 s, x_0 = 0,
                  mu_k = 0, then 5 from 10.2 s, 8 from 30 s, 3 from 60 s.   s_k = x_k / 8.
Innovations:      u_t = Sigma_t^{1/2} zeta_t (standardised t_5),  Sigma_t = diag(v_t)^{1/2} R diag(v_t)^{1/2},
                  v_t = v0 * exp(s_t * phi) (node variances drift),  R fixed (correlation strength gamma = 3).
Outcomes:         y_t = u_t + Theta u_{t-1},  Theta = 0.9 exp(-0.5 L);  graph: random geometric, N = 100, radius 0.2.
Forecaster:       pooled graph-AR(1) fitted on 40,000 stationary (pre-drift) steps, frozen.  eps_t = y_t - F y_{t-1}.
Methods:          RecursiveCov, GraphMult-O (online, nu = 0.05, threshold step 0.2, (beta, rho) from the first 20 steps);
                  MultiDimSPCI (sliding-window covariance, no ACI) and GraphMult-W (ACI 0.01), w_e = w_c = 20.
The first 20 steps are start-up steps and are not plotted (plot time = (t - 20) * 0.6 s).
Usage: python drift.py   ->  results_synth/drift.json"""
import os, json, time
import numpy as np
import core as C
import synth_common as SC

ALPHA, THETA, TAU = 0.1, 0.9, 0.5
DT, TAU_D, DUR, DMAX = 0.6, 5.0, 120.0, 8.0
SCHEDULE = [(0, 0.0), (10.2, 5.0), (30, 8.0), (60, 3.0)]
TB, WE, WC = 20, 20, 20          # start-up steps, estimation and calibration windows
NU, G0 = 0.05, 0.2               # online forgetting, threshold step
OUT = "results_synth"


def drift_path():
    a = 1 - np.exp(-DT / TAU_D); changes = {round(st / DT): m for st, m in SCHEDULE}; steps = round(DUR / DT)
    x, mu, out = 0.0, 0.0, []
    for k in range(steps + 1):
        if k in changes:
            mu = changes[k]
        out.append(x)
        if k < steps:
            x = x + a * (mu - x)
    return np.array(out)


def sigmas(level, seed=0, N=100, r=0.20, lr=0.15):
    A, S, lam, U = SC.rgg(N, r, seed)
    rng = np.random.default_rng(seed + 11)
    v0 = np.exp(0.75 * rng.standard_normal(N)); phi = rng.standard_normal(N); rng.choice([-1.0, 1.0], N)
    V = rng.standard_normal((N, 5)); LR = lr * V @ V.T / 5
    Rm = SC.corr((U * (1 / (1 + 3.0 * (1 - lam)) ** 2)[None, :]) @ U.T + LR)
    out = []
    for x in level:
        sd = np.sqrt(v0 * np.exp(x / DMAX * phi)); out.append(sd[:, None] * Rm * sd[None, :])
    return np.array(out), S, lam, U


def run(seed=0):
    level = np.r_[np.zeros(TB), drift_path()]
    Sig, S, lam, U = sigmas(level, seed)
    T, N = Sig.shape[0], Sig.shape[1]
    rng_u = np.random.default_rng(seed + 12)
    u = np.stack([SC.t5(rng_u, N) @ SC.sqrtm(Sig[t]).T for t in range(T)])
    Th = THETA * (U * np.exp(-TAU * (1 - lam))[None]) @ U.T

    rng = np.random.default_rng(4321)                       # forecaster training on the stationary process
    ut = SC.t5(rng, (40001, N)) @ SC.sqrtm(Sig[0]).T; Y = ut[1:] + ut[:-1] @ Th.T
    F = SC.fit_graph_ar1(Y, S)

    y = u.copy(); y[1:] += u[:-1] @ Th.T
    E = np.zeros_like(y); E[1:] = y[1:] - y[:-1] @ F.T; E[0] = y[0]

    burn, stream = E[:TB], E[TB:]; te = np.arange(WE + WC, T)
    ridge, Km = C.SampleCov(1e-2), C.GraphMult(lam, U)
    par = C.select_online(burn, ALPHA, Km, 1 - NU, 1e-3, warm=TB // 3, stride=1)
    res = {"RecursiveCov": (TB, C.online(stream, ALPHA, ridge, None, burn, 1 - NU, gamma0=G0, floor=0.0)),
           "GraphMult-O": (TB, C.online(stream, ALPHA, Km, par, burn, 1 - NU, gamma0=G0, floor=1e-3)),
           "MultiDimSPCI": (te[0], C.windowed_aci(E, te, ALPHA, WE, WC, ridge, aci_gamma=0.0)),
           "GraphMult-W": (te[0], C.windowed_aci(E, te, ALPHA, WE, WC, Km, aci_gamma=0.01))}
    out = dict(DT=DT, TB=TB, N=N, level=level.tolist(), GraphMult_O_par=list(map(float, par)), series={})
    for k, (st, r) in res.items():
        lv = np.asarray(r["logvol"], float)
        out["series"][k] = dict(start=int(st) - TB, cover=np.asarray(r["cover"], float).tolist(),
                                lv=np.where(np.isfinite(lv), lv / N, np.nan).tolist())
        print(f"{k:13s} coverage {np.mean(r['cover']):.3f}  log-volume/node {np.nanmean(out['series'][k]['lv']):.3f}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(f"{OUT}/drift.json", "w"))


if __name__ == "__main__":
    t0 = time.time(); run(); print("done", round(time.time() - t0), "s")
