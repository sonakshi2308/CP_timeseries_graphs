"""Plot of sensitivity.py (Fig. 6): log-volume per node versus rho for each beta; top GraphAdd-O, bottom GraphMult-O.
-> figures/pems_online_sensitivity.pdf/.png"""
import os, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

RHO = [0.05, 0.2, 0.5, 0.8, 0.95, 1.0]; BETAS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
COL = {0.0: "#8a8a8a", 0.5: "#6aabf1", 1.0: "#519ced", 2.0: "#257de0", 4.0: "#1b64be", 8.0: "#0e3d7e"}
os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False})
R = {b: json.load(open(f"results_sens/sens_pemsbay_b{b:g}.json")) for b in BETAS}
r0 = json.load(open("results_sens/sens_pemsbay_rho0.json"))["lv"]
fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.3), sharex=True)
for ax, k, loc in zip(axes, ("GraphAdd-O", "GraphMult-O"), ("upper left", "upper right")):
    g = {(b, r): R[b][k][str(r)]["lv"] for b in BETAS for r in RHO}
    for b in BETAS:
        ax.plot([0.0] + RHO, [r0] + [g[b, r] for r in RHO], color=COL[b], marker="o", ms=2.2,
                lw=1.4 if b == 0 else 1.0, ls="--" if b == 0 else "-", label=fr"$\beta={b:g}$")
    (bb, br), lv = min(g.items(), key=lambda kv: kv[1])
    ax.plot(br, lv, marker="*", ms=9, color="#f47230", mec="white", mew=0.9, ls="none", zorder=6, label="min. volume")
    ax.annotate(fr"$(\beta,\rho)=({bb:g},\,{br:g})$: {lv:.3f}", xy=(br, lv), xytext=(5 if br > 0.7 else 0, -7),
                textcoords="offset points", ha="right" if br > 0.7 else "center", va="top", fontsize=6.5)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.24 * (hi - lo), hi)
    ax.yaxis.set_major_locator(MaxNLocator(5)); ax.set_ylabel("log-vol. / node")
    ax.legend(fontsize=6.5, ncol=3, handlelength=1.3, columnspacing=0.6, labelspacing=0.2, handletextpad=0.4,
              loc=loc, borderaxespad=0.2)
axes[1].set_xlabel(r"$\rho$")
fig.tight_layout(h_pad=0.3, pad=0.2)
for e in ("pdf", "png"):
    fig.savefig(f"figures/pems_online_sensitivity.{e}", dpi=170, bbox_inches="tight")
