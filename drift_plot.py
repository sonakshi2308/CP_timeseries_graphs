"""Plot of drift.py: drift level, rolling coverage (20 steps) and log-volume per node.  ->  figures/drift.pdf/.png"""
import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os; os.makedirs("figures", exist_ok=True)
COL = dict(Km="#257de0", Ka="#f47230", sample="#00b894", static="#f2a600", other="#ee7fac")
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#555",
                     "legend.frameon": False, "lines.linewidth": 1.6, "mathtext.fontset": "dejavuserif"})

d = json.load(open("results_synth/drift.json")); s = d["series"]


def roll(x, w=20):
    x = np.asarray(x, float); out = np.full(len(x), np.nan)
    for t in range(len(x)):
        seg = x[max(0, t - w + 1):t + 1]; seg = seg[np.isfinite(seg)]
        if len(seg) >= 5: out[t] = seg.mean()
    return out


# (key, label, colour, linestyle, marker, marker filled?) -- proposed: solid + markers; baselines: dashed/dotted, no markers
spec = [("RecursiveCov", "RecursiveCov", COL["sample"], "--", None, None),
        ("GraphMult-O", "GraphMult-O", COL["Km"], "-", "o", True),
        ("MultiDimSPCI", "MultiDimSPCI", COL["other"], "-.", None, None),
        ("GraphMult-W", "GraphMult-W", COL["Km"], "-", "o", False)]
fig, ax0 = plt.subplots(3, 1, figsize=(5.2, 5.6), sharex=True, gridspec_kw={"height_ratios": [0.55, 1, 1]})
lev = np.array(d["level"]); tt = (np.arange(len(lev)) - d["TB"]) * 0.6
ax0[0].plot(tt, lev, color="#333", lw=1.6); ax0[0].set_ylabel("drift level"); ax0[0].set_ylim(-0.5, 11.5); ax0[0].set_yticks([0, 3, 5, 8])
for x, lab in ((10.2, "drift"), (30, "drift again"), (60, "reversal")): ax0[0].text(x + 1, 11.2, lab, fontsize=7.5, va="top")
ax0[0].text(-1.5, 11.2, "stat.", ha="left", fontsize=7.5, va="top")
ax = ax0[1:]
for i, (k, lab, c, ls, mk, fill) in enumerate(spec):
    t = np.arange(s[k]["start"], s[k]["start"] + len(s[k]["cover"])) * 0.6
    lw = 1.9 if mk else 1.3
    kw = dict(color=c, ls=ls, lw=lw)
    if mk:
        kw.update(marker=mk, ms=4.5, markevery=(3 * i % 15, 15), mfc=c if fill else "white", mec=c, mew=1.2)
    ax[0].plot(t, roll(s[k]["cover"]), label=lab, **kw)
    ax[1].plot(t, roll(s[k]["lv"]), **kw)
for a in ax:
    [a.axvline(x, color="#555", lw=0.8, ls=":") for x in (10.2, 30, 60)]
ax[0].axhline(0.9, color="#888", ls=":", lw=0.8); ax[0].set_ylim(0.0, 1.2); ax[0].set_ylabel("rolling coverage")
[a.axvline(x, color="#555", lw=0.8, ls=":") for x in (10.2, 30, 60)]; [a.set_xlim(0, 120) for a in ax0]; ax[0].set_ylim(0.0, 1.08)
ax[1].set_ylabel("log-volume / node"); ax[1].set_xlabel("time (seconds)"); 
h_, l_ = ax[0].get_legend_handles_labels(); from matplotlib.lines import Line2D
blank = Line2D([], [], ls="none")
h_ = [blank] + h_[:2] + [blank] + h_[2:]; l_ = [r"$\bf{Online}$"] + l_[:2] + [r"$\bf{Window}$"] + l_[2:]
fig.legend(h_, l_, loc="lower center", ncol=2, fontsize=7.5, bbox_to_anchor=(0.55, 0.985), handlelength=2.6)
fig.tight_layout(h_pad=0.4); fig.savefig("figures/drift.pdf", bbox_inches="tight"); fig.savefig("figures/drift.png", dpi=160, bbox_inches="tight")

