"""One run = one dataset, one alpha, one split (fraction of the stream used as the initial batch / burn-in).
Runs the nine methods of the tables and writes <out>/run_<dataset>_<alpha>_<split>.json.

Sliding window (ACI, gamma = 0.01):  Box, MultiDimSPCI (initial-batch covariance kept fixed),
                                     SampleCov-W, GraphAdd-W, GraphMult-W
Online (nu = 0.01, threshold step 0.05): MultiDimSPCI-O (burn-in covariance kept fixed), RecursiveCov,
                                     GraphAdd-O, GraphMult-O
Usage: python run_one.py <dataset> <alpha> <split> [out_dir]
"""
import sys, os, json
import numpy as np
import core as C
from data import load, TRAFFIC

LAM_F = 0.99          # online forgetting factor (nu = 0.01)
ON_FLOOR = 1e-3       # online floor for GraphAdd / GraphMult
WARM = 50            # steps dropped at the start of the stream (threshold tracker settling)


def main(name, alpha, split, out_dir="results"):
    a, frac = float(alpha), float(split)
    eps, ntr, lam, U = load(name, frac)
    N = eps.shape[1]
    if name in TRAFFIC:
        w_e, w_c = 500, 300
        t0 = max(ntr + WARM, w_e + w_c)
        sel = lambda fam: C.select_online(eps[:ntr], a, fam, LAM_F, ON_FLOOR, WARM, stride=3)
    else:
        w_e, w_c = 100, 50
        t0 = ntr + WARM
        warm = min(WARM, ntr // 3)                           # short burn-ins here
        sel = lambda fam: C.select_online(eps[:ntr], a, fam, LAM_F, ON_FLOOR, warm, stride=1 if N < 300 else 2)
    t_eval = np.arange(t0, len(eps))
    skip = t0 - ntr                                          # online results start at the same time step
    burn, stream = eps[:ntr], eps[ntr:]
    ridge = C.SampleCov(1e-2)
    fams = {"GraphAdd": C.GraphAdd(lam, U), "GraphMult": C.GraphMult(lam, U)}

    res = dict(meta=dict(dataset=name, alpha=a, split=frac, N=N, ntr=int(ntr), n_eval=len(t_eval), w_e=w_e, w_c=w_c))
    res["Box"] = C.summarize(C.windowed_aci(eps, t_eval, a, w_e, w_c, "box"), N)
    res["MultiDimSPCI"] = C.summarize(C.fixed_cov_window_aci(eps, burn, t_eval, a, w_c), N)
    res["SampleCov-W"] = C.summarize(C.windowed_aci(eps, t_eval, a, w_e, w_c, ridge), N)
    for k, fam in fams.items():
        res[f"{k}-W"] = C.summarize(C.windowed_aci(eps, t_eval, a, w_e, w_c, fam), N)
        print(name, alpha, split, f"{k}-W", res[f"{k}-W"], flush=True)
    res["MultiDimSPCI-O"] = C.summarize(C.online(stream, a, ridge, None, burn, LAM_F, floor=0.0, static=True), N, skip)
    res["RecursiveCov"] = C.summarize(C.online(stream, a, ridge, None, burn, LAM_F, floor=0.0), N, skip)
    res["pars"] = {}
    for k, fam in fams.items():
        par = sel(fam); res["pars"][f"{k}-O"] = list(par)
        res[f"{k}-O"] = C.summarize(C.online(stream, a, fam, par, burn, LAM_F, floor=ON_FLOOR), N, skip)
    os.makedirs(out_dir, exist_ok=True)
    json.dump(res, open(f"{out_dir}/run_{name}_{alpha}_{split}.json", "w"), indent=1)
    print(name, alpha, split, {k: (round(v["cov"], 3), round(v["lv"], 3)) for k, v in res.items() if "cov" in v}, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
