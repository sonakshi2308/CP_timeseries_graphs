"""Plot of lowdata.py: log-volume per node (top) and coverage (bottom) versus w_e.  ->  figures/lowdata.pdf/.png"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#555",
                     "legend.frameon": False, "lines.linewidth": 1.6})
d = json.load(open("results_synth/lowdata.json")); w = d["w_fits"]; N = d["N"]
spec = [("SampleCov-W", "#00b894", "o", "--", 1.3), ("GraphAdd-W", "#f47230", "^", "-", 1.8), ("GraphMult-W", "#257de0", "*", "-", 2.2)]
fig, ax = plt.subplots(2, 1, figsize=(5.2, 4.6), sharex=True)
for k, c, m, ls, lw in spec:
    for j, key in enumerate(("lv", "cov")):
        y = np.array([np.mean(d["out"][k][str(x)][key]) for x in w])
        se = np.array([np.std(d["out"][k][str(x)][key]) / np.sqrt(d["trials"]) for x in w])
        ax[j].errorbar(w, y, yerr=se, color=c, marker=m, ms=7 if m == "*" else 5, ls=ls, capsize=2, lw=lw, label=k)
for a in ax:
    a.set_xscale("log"); a.set_xticks(w); a.set_xticklabels([str(x) for x in w]); a.minorticks_off()
y0, y1 = ax[0].get_ylim()
ax[0].axvline(N, color="#888", ls="--", lw=0.8); ax[0].text(N * 1.05, y1 - 0.06 * (y1 - y0), r"$w_e=N$", fontsize=8)
ax[0].set_ylabel("log-volume per node")
ax[1].axhline(0.9, color="#888", ls="--", lw=0.8); ax[1].set_ylim(0.85, 0.95); ax[1].set_yticks([0.85, 0.875, 0.90, 0.925, 0.95])
ax[1].set_xlabel(r"estimation-block length $w_e$"); ax[1].set_ylabel("empirical coverage")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.95))
for e in ("pdf", "png"):
    fig.savefig(f"figures/lowdata.{e}", dpi=160, bbox_inches="tight")
