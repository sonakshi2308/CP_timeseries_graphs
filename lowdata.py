"""Low-data regime (Fig. 4): coverage and log-volume per node versus the estimation-block length w_e.

Graph: random geometric graph, N = 100 nodes, radius 0.2.
Outcomes: y_t = u_t + Theta u_{t-1},  u_t = Sigma^{1/2} zeta_t (zeta_t standardised t_5),  Theta = 0.9 exp(-0.5 L).
Forecaster: pooled graph-AR(1), fitted on an independent series of 40,000 steps, then frozen.
Residuals eps_t = y_t - F y_{t-1} are 2-dependent; gap g = 3 between the blocks.
Per trial: estimation block w_e | gap | calibration block w_c = 100 | gap | 2000 test points. 40 trials per w_e.
Methods: SampleCov-W, GraphAdd-W, GraphMult-W (no ACI: the blocks are fixed within a trial).
Usage: python lowdata.py   ->  results_synth/lowdata.json"""
import os, json, time
import numpy as np
import core as C
import synth_common as SC

ALPHA, N, THETA, TAU, GAP = 0.1, 100, 0.9, 0.5, 3
OUT = "results_synth"


def run(w_fits=(25, 50, 100, 200, 400), w_cal=100, n_test=2000, trials=40, seed=0):
    A, S, lam, U = SC.rgg(N, 0.20, seed)
    Sh = SC.sqrtm(SC.sigma_model(S, seed))
    Th = THETA * (U * np.exp(-TAU * (1 - lam))[None]) @ U.T

    def outcomes(rng, T):
        u = SC.t5(rng, (T + 1, N)) @ Sh.T
        return u[1:] + u[:-1] @ Th.T

    F = SC.fit_graph_ar1(outcomes(np.random.default_rng(1234), 40000), S)

    def residuals(rng, T):
        Y = outcomes(rng, T + 1)
        return Y[1:] - Y[:-1] @ F.T

    rng = np.random.default_rng(7)
    residuals(rng, 200000)        # long reference series (used for the oracle in the paper); kept so the random draws match
    fams = {"SampleCov-W": C.SampleCov(1e-2), "GraphAdd-W": C.GraphAdd(lam, U), "GraphMult-W": C.GraphMult(lam, U)}
    out = {k: {str(w): dict(cov=[], lv=[]) for w in w_fits} for k in fams}
    for w in w_fits:
        for _ in range(trials):
            E = residuals(rng, w + w_cal + n_test + 2 * (GAP - 1))
            Fb = E[:w]; Cb = E[w + GAP - 1:w + GAP - 1 + w_cal]; Te = E[w + 2 * (GAP - 1) + w_cal:]
            c = Fb.mean(0); Sm = np.cov((Fb - c).T, bias=True)
            for k, fam in fams.items():
                par = C.select_windowed(Fb, ALPHA, fam)
                sh = C.Ellipsoid(fam.K(Sm, par))
                q = C.conformal_quantile(sh.score(Cb - c), ALPHA)
                out[k][str(w)]["cov"].append(float(np.mean(sh.score(Te - c) <= q)))
                out[k][str(w)]["lv"].append(float(sh.log_volume(q) / N))
        print("w_e", w, {k: (round(np.mean(out[k][str(w)]["cov"]), 3), round(np.mean(out[k][str(w)]["lv"]), 3)) for k in fams}, flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(out=out, w_fits=list(w_fits), N=N, w_cal=w_cal, trials=trials), open(f"{OUT}/lowdata.json", "w"))


if __name__ == "__main__":
    t0 = time.time(); run(); print("done", round(time.time() - t0), "s")
