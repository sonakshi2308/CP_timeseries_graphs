
"""Distribution shift (Fig. 5).

Drift level:
    x_{k+1} = x_k + (1 - exp(-dt / tau_d)) (mu_k - x_k)
    tau_d = 5 s, x_0 = 0.
    mu_k = 0, then 5 from 10.2 s, 8 from 30 s,
    and 3 from 60 s.
    s_k = x_k / 8.

Innovations:
    u_t = Sigma_t^{1/2} zeta_t (standardised t_5)
    Sigma_t = diag(v_t)^{1/2} R diag(v_t)^{1/2}
    v_t = v0 * exp(s_t * phi)
(correlation strength gamma = 3).

Usage:
    python drift.py              # Run experiments and plot
    python drift.py --plot-only  # Plot existing results
"""

import os
import json
import time
import argparse
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import core as C
import synth_common as SC


ALPHA, THETA, TAU = 0.1, 0.9, 0.5
DT, TAU_D, DUR, DMAX = 0.6, 5.0, 120.0, 8.0

SCHEDULE = [
    (0, 0.0),
    (10.2, 5.0),
    (30, 8.0),
    (60, 3.0)
]

# Start-up steps, estimation and calibration windows
TB, WE, WC = 20, 20, 20

# Online forgetting and threshold step
NU, G0 = 0.05, 0.2

OUT = "results_synth"
FIG = "figures"


# ============================================================
# 1. Drift generation
# ============================================================

def drift_path():

    a = 1 - np.exp(-DT / TAU_D)

    changes = {
        round(st / DT): m
        for st, m in SCHEDULE
    }

    steps = round(DUR / DT)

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

    v0 = np.exp(0.75 * rng.standard_normal(N))
    phi = rng.standard_normal(N)

    # Retained to preserve the original random draw sequence.
    rng.choice([-1.0, 1.0], N)

    V = rng.standard_normal((N, 5))
    LR = lr * V @ V.T / 5

    Rm = SC.corr(
        (U * (1 / (1 + 3.0 * (1 - lam)) ** 2)[None, :])
        @ U.T + LR
    )

    out = []

    for x in level:

        sd = np.sqrt(v0 * np.exp(x / DMAX * phi))

        out.append(
            sd[:, None] * Rm * sd[None, :]
        )

    return np.array(out), S, lam, U


# ============================================================
# 2. Run experiments
# ============================================================

def run(seed=0):

    level = np.r_[np.zeros(TB), drift_path()]

    Sig, S, lam, U = sigmas(level, seed)

    T, N = Sig.shape[0], Sig.shape[1]

    # Generate time-varying innovations
    rng_u = np.random.default_rng(seed + 12)

    u = np.stack([
        SC.t5(rng_u, N) @ SC.sqrtm(Sig[t]).T
        for t in range(T)
    ])

    Th = THETA * (
        U * np.exp(-TAU * (1 - lam))[None]
    ) @ U.T

    # Forecaster training on the stationary process
    rng = np.random.default_rng(4321)

    ut = SC.t5(rng, (40001, N)) @ SC.sqrtm(Sig[0]).T

    Y = ut[1:] + ut[:-1] @ Th.T

    F = SC.fit_graph_ar1(Y, S)

    # Generate outcomes and forecasting residuals
    y = u.copy()
    y[1:] += u[:-1] @ Th.T

    E = np.zeros_like(y)
    E[1:] = y[1:] - y[:-1] @ F.T
    E[0] = y[0]

    burn, stream = E[:TB], E[TB:]

    te = np.arange(WE + WC, T)

    ridge = C.SampleCov(1e-2)
    Km = C.GraphMult(lam, U)

    # Select online hyperparameters
    par = C.select_online(
        burn, ALPHA, Km, 1 - NU, 1e-3,
        warm=TB // 3, stride=1
    )

    # Run conformal prediction methods
    res = {
        "RecursiveCov": (
            TB,
            C.online(
                stream, ALPHA, ridge, None, burn,
                1 - NU, gamma0=G0, floor=0.0
            )
        ),

        "GraphMult-O": (
            TB,
            C.online(
                stream, ALPHA, Km, par, burn,
                1 - NU, gamma0=G0, floor=1e-3
            )
        ),

        "MultiDimSPCI": (
            te[0],
            C.windowed(
                E, te, ALPHA, WE, WC, ridge,
                aci_gamma=0.0
            )
        ),

        "GraphMult-W": (
            te[0],
            C.windowed(
                E, te, ALPHA, WE, WC, Km,
                aci_gamma=0.01
            )
        )
    }

    out = dict(
        DT=DT,
        TB=TB,
        N=N,
        level=level.tolist(),
        GraphMult_O_par=list(map(float, par)),
        series={}
    )

    for k, (st, r) in res.items():

        lv = np.asarray(r["logvol"], float)

        out["series"][k] = dict(
            start=int(st) - TB,
            cover=np.asarray(r["cover"], float).tolist(),
            lv=np.where(
                np.isfinite(lv), lv / N, np.nan
            ).tolist()
        )

        print(
            f"{k:13s} "
            f"coverage {np.mean(r['cover']):.3f}  "
            f"log-volume/node "
            f"{np.nanmean(out['series'][k]['lv']):.3f}",
            flush=True
        )

    os.makedirs(OUT, exist_ok=True)

    with open(f"{OUT}/drift.json", "w") as f:
        json.dump(out, f)


# ============================================================
# 3. Rolling averages
# ============================================================

def roll(x, w=20):

    x = np.asarray(x, float)

    out = np.full(len(x), np.nan)

    for t in range(len(x)):

        seg = x[max(0, t - w + 1):t + 1]
        seg = seg[np.isfinite(seg)]

        if len(seg) >= 5:
            out[t] = seg.mean()

    return out


# ============================================================
# 4. Plot saved experimental results
# ============================================================

def plot():

    os.makedirs(FIG, exist_ok=True)

    COL = dict(
        Km="#257de0",
        Ka="#f47230",
        sample="#00b894",
        static="#f2a600",
        other="#ee7fac"
    )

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
        "lines.linewidth": 1.6,
        "mathtext.fontset": "dejavuserif"
    })

    with open(f"{OUT}/drift.json", "r") as f:
        d = json.load(f)

    s = d["series"]

    # Method, label, colour, linestyle, marker, filled marker
    spec = [
        ("RecursiveCov", "RecursiveCov",
         COL["sample"], "--", None, None),

        ("GraphMult-O", "GraphMult-O",
         COL["Km"], "-", "o", True),

        ("MultiDimSPCI", "MultiDimSPCI",
         COL["other"], "-.", None, None),

        ("GraphMult-W", "GraphMult-W",
         COL["Km"], "-", "o", False)
    ]

    fig, ax0 = plt.subplots(
        3, 1,
        figsize=(5.2, 5.6),
        sharex=True,
        gridspec_kw={"height_ratios": [0.55, 1, 1]}
    )

    # --------------------------------------------------------
    # Top subplot: drift level
    # --------------------------------------------------------

    lev = np.array(d["level"])

    tt = (np.arange(len(lev)) - d["TB"]) * d["DT"]

    ax0[0].plot(tt, lev, color="#333", lw=1.6)

    ax0[0].set_ylabel("drift level")
    ax0[0].set_ylim(-0.5, 11.5)
    ax0[0].set_yticks([0, 3, 5, 8])

    for x, lab in (
        (10.2, "drift"),
        (30, "drift again"),
        (60, "reversal")
    ):
        ax0[0].text(
            x + 1, 11.2, lab,
            fontsize=7.5, va="top"
        )

    ax0[0].text(
        -1.5, 11.2, "stat.",
        ha="left", fontsize=7.5, va="top"
    )

    # --------------------------------------------------------
    # Middle and bottom subplots:
    # rolling coverage and rolling log-volume
    # --------------------------------------------------------

    ax = ax0[1:]

    for i, (k, lab, c, ls, mk, fill) in enumerate(spec):

        t = np.arange(
            s[k]["start"],
            s[k]["start"] + len(s[k]["cover"])
        ) * d["DT"]

        lw = 1.9 if mk else 1.3

        kw = dict(color=c, ls=ls, lw=lw)

        if mk:
            kw.update(
                marker=mk,
                ms=4.5,
                markevery=(3 * i % 15, 15),
                mfc=c if fill else "white",
                mec=c,
                mew=1.2
            )

        ax[0].plot(
            t, roll(s[k]["cover"]),
            label=lab, **kw
        )

        ax[1].plot(
            t, roll(s[k]["lv"]), **kw
        )

    # Drift change points
    for a in ax:
        for x in (10.2, 30, 60):
            a.axvline(
                x, color="#555", lw=0.8, ls=":"
            )

    # Nominal coverage
    ax[0].axhline(
        0.9, color="#888", ls=":", lw=0.8
    )

    ax[0].set_ylim(0.0, 1.08)
    ax[0].set_ylabel("rolling coverage")

    ax[1].set_ylabel("log-volume / node")
    ax[1].set_xlabel("time (seconds)")

    for a in ax0:
        a.set_xlim(0, 120)

    # --------------------------------------------------------
    # Shared legend
    # --------------------------------------------------------

    h_, l_ = ax[0].get_legend_handles_labels()

    blank = Line2D([], [], ls="none")

    h_ = [blank] + h_[:2] + [blank] + h_[2:]

    l_ = (
        [r"$\bf{Online}$"] + l_[:2]
        + [r"$\bf{Window}$"] + l_[2:]
    )

    fig.legend(
        h_, l_,
        loc="lower center",
        ncol=2,
        fontsize=7.5,
        bbox_to_anchor=(0.55, 0.985),
        handlelength=2.6
    )

    fig.tight_layout(h_pad=0.4)

    fig.savefig(
        f"{FIG}/drift.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        f"{FIG}/drift.png",
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Figures saved in", FIG)


# ============================================================
# 5. Main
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
