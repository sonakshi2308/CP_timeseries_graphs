
"""Low-data regime (Fig. 4): coverage and log-volume per node
versus the estimation-block length w_e.
Usage:
    python lowdata.py              # Run experiments and plot
    python lowdata.py --plot-only  # Plot existing results

Outputs:
    results_synth/lowdata.json
    figures/lowdata.pdf
    figures/lowdata.png
"""

import os
import json
import time
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import core as C
import synth_common as SC


ALPHA, N, THETA, TAU, GAP = 0.1, 100, 0.9, 0.5, 3
OUT = "results_synth"
FIG = "figures"


# ============================================================
# 1. Run experiments
# ============================================================

def run(w_fits=(25, 35, 50, 75, 100, 200, 400),
        w_cal=100, n_test=2000, trials=40, seed=0):

    A, S, lam, U = SC.rgg(N, 0.20, seed)
    Sh = SC.sqrtm(SC.sigma_model(S, seed))
    Th = THETA * (U * np.exp(-TAU * (1 - lam))[None]) @ U.T

    def outcomes(rng, T):
        u = SC.t5(rng, (T + 1, N)) @ Sh.T
        return u[1:] + u[:-1] @ Th.T

    F = SC.fit_graph_ar1(
        outcomes(np.random.default_rng(1234), 40000), S
    )

    def residuals(rng, T):
        Y = outcomes(rng, T + 1)
        return Y[1:] - Y[:-1] @ F.T

    rng = np.random.default_rng(7)

    # Long reference series (used for the oracle in the paper).
    # Retained to preserve the original sequence of random draws.
    residuals(rng, 200000)

    fams = {
        "SampleCov-W": C.SampleCov(1e-2),
        "GraphAdd-W": C.GraphAdd(lam, U),
        "GraphMult-W": C.GraphMult(lam, U)
    }

    out = {
        k: {str(w): dict(cov=[], lv=[]) for w in w_fits}
        for k in fams
    }

    for w in w_fits:
        for _ in range(trials):

            E = residuals(
                rng, w + w_cal + n_test + 2 * (GAP - 1)
            )

            Fb = E[:w]
            Cb = E[w + GAP - 1:w + GAP - 1 + w_cal]
            Te = E[w + 2 * (GAP - 1) + w_cal:]

            c = Fb.mean(0)
            Sm = np.cov((Fb - c).T, bias=True)

            for k, fam in fams.items():

                par = C.select_windowed(Fb, ALPHA, fam)
                sh = C.Ellipsoid(fam.K(Sm, par))

                q = C.conformal_quantile(
                    sh.score(Cb - c), ALPHA
                )

                out[k][str(w)]["cov"].append(
                    float(np.mean(sh.score(Te - c) <= q))
                )

                out[k][str(w)]["lv"].append(
                    float(sh.log_volume(q) / N)
                )

        print(
            "w_e", w,
            {
                k: (
                    round(np.mean(out[k][str(w)]["cov"]), 3),
                    round(np.mean(out[k][str(w)]["lv"]), 3)
                )
                for k in fams
            },
            flush=True
        )

    os.makedirs(OUT, exist_ok=True)

    with open(f"{OUT}/lowdata.json", "w") as f:
        json.dump(
            dict(
                out=out,
                w_fits=list(w_fits),
                N=N,
                w_cal=w_cal,
                trials=trials
            ),
            f
        )


# ============================================================
# 2. Plot saved experimental results
# ============================================================

def plot():

    os.makedirs(FIG, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.6,
        "axes.edgecolor": "#555",
        "legend.frameon": False,
        "lines.linewidth": 1.6
    })

    with open(f"{OUT}/lowdata.json", "r") as f:
        d = json.load(f)

    w = d["w_fits"]
    N = d["N"]

    spec = [
        ("SampleCov-W", "#00b894", "o", "--", 1.3),
        ("GraphAdd-W", "#f47230", "^", "-", 1.8),
        ("GraphMult-W", "#257de0", "*", "-", 2.2)
    ]

    fig, ax = plt.subplots(
        2, 1, figsize=(5.2, 4.6), sharex=True
    )

    for k, c, m, ls, lw in spec:
        for j, key in enumerate(("lv", "cov")):

            y = np.array([
                np.mean(d["out"][k][str(x)][key])
                for x in w
            ])

            se = np.array([
                np.std(d["out"][k][str(x)][key])
                / np.sqrt(d["trials"])
                for x in w
            ])

            ax[j].errorbar(
                w, y, yerr=se,
                color=c, marker=m,
                ms=7 if m == "*" else 5,
                ls=ls, capsize=2, lw=lw, label=k
            )

    for a in ax:
        a.set_xscale("log")
        a.set_xticks(w)
        a.set_xticklabels([str(x) for x in w])
        a.minorticks_off()

    # Log-volume subplot
    y0, y1 = ax[0].get_ylim()

    ax[0].axvline(N, color="#888", ls="--", lw=0.8)

    ax[0].text(
        N * 1.05,
        y1 - 0.06 * (y1 - y0),
        r"$w_e=N$",
        fontsize=8
    )

    ax[0].set_ylabel("log-volume per node")

    # Coverage subplot
    ax[1].axhline(0.9, color="#888", ls="--", lw=0.8)
    ax[1].set_ylim(0.85, 0.95)
    ax[1].set_yticks([0.85, 0.875, 0.90, 0.925, 0.95])

    ax[1].set_xlabel(r"estimation-block length $w_e$")
    ax[1].set_ylabel("empirical coverage")

    # Shared legend
    h, l = ax[0].get_legend_handles_labels()

    fig.legend(
        h, l,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.03)
    )

    fig.tight_layout(rect=(0, 0, 1, 0.95))

    for e in ("pdf", "png"):
        fig.savefig(
            f"{FIG}/lowdata.{e}",
            dpi=160,
            bbox_inches="tight"
        )

    plt.close(fig)
    print("Figures saved in", FIG)


# ============================================================
# 3. Main
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Plot existing results without rerunning experiments."
    )

    args = parser.parse_args()

    t0 = time.time()

    if not args.plot_only:
        run()

    plot()

    print("done", round(time.time() - t0), "s")
