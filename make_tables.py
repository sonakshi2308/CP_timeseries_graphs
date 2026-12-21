"""Averages the five runs per dataset and writes tables.tex (alpha = 0.1 and alpha = 0.05).
Bold: smallest mean log-volume within each block among methods with mean coverage >= 0.88 / 0.935.
Usage: python make_tables.py [results_dir]"""
import sys, glob, json
import numpy as np

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
DS = [("wikimath", "WikiMaths"), ("pemsbay", "PEMS-BAY"), ("montevideo", "Montevideo"),
      ("metrla", "METR-LA"), ("chickenpox", "Chickenpox")]
BLOCKS = [("Sliding window", [(r"\texttt{Box}", "Box"), (r"\texttt{MultiDimSPCI}", "MultiDimSPCI"),
                              (r"\texttt{SampleCov-W}", "SampleCov-W"),
                              (r"\texttt{GraphAdd-W} (proposed)", "GraphAdd-W"),
                              (r"\texttt{GraphMult-W} (proposed)", "GraphMult-W")]),
          ("Online", [(r"\texttt{MultidimSPCI-O}", "MultiDimSPCI-O"), (r"\texttt{RecursiveCov}", "RecursiveCov"),
                      (r"\texttt{GraphAdd-O} (proposed)", "GraphAdd-O"),
                      (r"\texttt{GraphMult-O} (proposed)", "GraphMult-O")])]
TABLES = [("0.1", 0.88, "tab:main"), ("0.05", 0.935, "tab:main-alpha05")]


def table(alpha, cmin, label):
    R = {}
    for key, _ in DS:
        files = sorted(glob.glob(f"{RES}/run_{key}_{alpha}_*.json"))
        assert len(files) == 5, f"expected 5 runs for {key}, alpha={alpha}, found {len(files)}"
        R[key] = [json.load(open(f)) for f in files]
    nc = 1 + 2 * len(DS)
    L = [r"\begin{table*}[t]", r"\centering",
         r"\caption{Coverage and per-node log-volume (lower is better) at target coverage $1-\alpha=" + f"{1 - float(alpha):.2f}" +
         r"$, averaged over five runs. Bold indicates the smallest volume within each block among methods whose empirical coverage is at least " +
         f"{cmin}" + r".}", r"\label{" + label + "}", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{",
         r"\begin{tabular}{l" + "cc" * len(DS) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for _, n in DS) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(DS))),
         "Method & " + " & ".join(["Coverage & Log-vol./node"] * len(DS)) + r" \\", r"\midrule"]
    for b, (block, rows) in enumerate(BLOCKS):
        if b:
            L.append(r"\midrule")
        L.append(rf"\multicolumn{{{nc}}}{{l}}{{{block}}} \\")
        cov = {k: [np.mean([r[k]["cov"] for r in R[d]]) for d, _ in DS] for _, k in rows}
        lv = {k: [np.mean([r[k]["lv"] for r in R[d]]) for d, _ in DS] for _, k in rows}
        best = [min((lv[k][j] for _, k in rows if cov[k][j] >= cmin - 1e-12 and np.isfinite(lv[k][j])), default=None)
                for j in range(len(DS))]
        for name, k in rows:
            cells = []
            for j in range(len(DS)):
                v = f"{lv[k][j]:.3f}" if np.isfinite(lv[k][j]) else r"$\infty$"
                cells += [f"{cov[k][j]:.3f}", rf"\textbf{{{v}}}" if best[j] is not None and lv[k][j] == best[j] else v]
            L.append(name + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table*}"]
    return "\n".join(L)


if __name__ == "__main__":
    tex = "\n\n".join(table(*t) for t in TABLES)
    open("tables.tex", "w").write(tex + "\n")
    print(tex)
