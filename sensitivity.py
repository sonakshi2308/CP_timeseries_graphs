"""Fig. 6: online (beta, rho) sensitivity of GraphAdd-O and GraphMult-O on PEMS-BAY, first run (initial block 5%),
1 - alpha = 0.9. Same online procedure as the tables (nu = 0.01, threshold step 0.05, floor 1e-3 for GraphMult),
evaluated from t0 = max(ntr + 150, w_e + w_c) = max(ntr + 150, 800) as in the tables.
rho = 0 is the unregularized shape K = S + 1e-3 vbar I (reference point, common to all beta).
Usage: python sensitivity.py [beta ...]   (default: all betas; one call per beta can run in parallel)
       -> results_sens/sens_pemsbay_b<beta>.json"""
import sys, os, json
import numpy as np
import core as C
from data import load

NAME, ALPHA, SPLIT = "pemsbay", 0.1, 0.05
LAM_F, ON_FLOOR, WARM, W_E, W_C = 0.99, 1e-3, 150, 500, 300
OUT = "results_sens"

eps, ntr, lam, U = load(NAME, SPLIT); N = eps.shape[1]
burn, stream = eps[:ntr], eps[ntr:]
skip = max(ntr + WARM, W_E + W_C) - ntr
fams = {"GraphAdd-O": (C.GraphAdd(lam, U), ON_FLOOR), "GraphMult-O": (C.GraphMult(lam, U), ON_FLOOR)}
if os.environ.get("FAMILY"):                                     # optional: run one family only
    fams = {k: v for k, v in fams.items() if k == os.environ["FAMILY"]}
run = lambda fam, par, fl: C.summarize(C.online(stream, ALPHA, fam, par, burn, LAM_F, floor=fl), N, skip)
os.makedirs(OUT, exist_ok=True)

if not os.path.exists(f"{OUT}/sens_pemsbay_rho0.json"):          # rho = 0 reference point
    r0 = run(fams["GraphMult-O"][0], (0.0, 0.0), ON_FLOOR)
    json.dump(r0, open(f"{OUT}/sens_pemsbay_rho0.json", "w")); print("rho0", r0, flush=True)
for b in (map(float, sys.argv[1:]) if len(sys.argv) > 1 else C.BETAS):
    path = f"{OUT}/sens_pemsbay_b{b:g}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    for k, (fam, fl) in fams.items():
        res[k] = {str(r): run(fam, (b, r), fl) for r in C.RHOS}
        print(k, "beta", b, {r: round(v["lv"], 3) for r, v in res[k].items()}, flush=True)
    json.dump(res, open(path, "w"))
