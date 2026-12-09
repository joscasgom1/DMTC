import os
# =============================================================================
# synthetic_results.py
#
# Tables and figures of the synthetic study, built from the CSV files written in the
# working directory by the experiments:
#   table_synthetic_results.tex : Scenarios S1-S5 (synthetic_scenarios.py scenario and
#                                 synthetic_baselines.py), mean over the replications
#   exp1_recovery_noise.pdf, exp1_recovery_separation.pdf : sensitivity, specificity and ARI
#                                 of MS and MB with K = 5 in Scenario S1 (synthetic_scenarios.py
#                                 noise and separation)
#   exp1_scalability.pdf, table_supp_scalability.tex : Scenario S6 (scalability.py)
#
# Usage: python synthetic_results.py
# =============================================================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "images")
os.makedirs(IMAGES, exist_ok=True)
read_all = lambda pattern: pd.concat([pd.read_csv(f) for f in sorted(Path(".").glob(pattern))])
colors = {"MS": "#0072B2", "MB": "#E69F00"}

# =============================================================================
# 1. SCENARIOS S1-S5
# =============================================================================
SCEN = ["S1", "S2", "S3", "S4", "S5"]
# global and local models, DTFLR, the methods that use the K estimated by DTFLR in the same run (synthetic_baselines.py),
# MS and MB
col_sc = [("Global", "Global"), ("Local", "Local"), ("DTFLR", "DTFLR"), ("NetLasso", "NL"), ("GraphMTL", "GMTL"), ("KMeans", "KMeans"), ("Ward-C", "Ward-C"),
          ("Spectral", "Spectral"), ("CMTL", "CMTL"),
          ("MS(BIC)", "BIC"), ("MS(Val.)", "Val."), ("MS(DTFLR K)", "DTFLR $K$"), ("MS(Ora.)", "$K=5$"),
          ("MB(BIC)", "BIC"), ("MB(Val.)", "Val."), ("MB(DTFLR K)", "DTFLR $K$"), ("MB(Ora.)", "$K=5$")]
metrics_sc = [("K", "$K$", "{:.1f}", None), ("K5", "$K=5$ (\\%)", "{:.0f}", max),
              ("beta_mse", "MSE($\\hat{\\boldsymbol{\\beta}}$) $\\times 10^{3}$", "{:.1f}", min),
              ("mse_test", "MSE$_{\\text{test}}$", "{:.3f}", min), ("sens", "Sens.", "{:.2f}", None), ("spec", "Spec.", "{:.2f}", None)]
all_sc = pd.concat([read_all("synthetic_scenario*.csv"), read_all("synthetic_baselines_scenario*.csv")])

# means only, best value of each row in bold (among the methods that do not know the true K)
with open("table_synthetic_results.tex", "w") as f:
    f.write("\\begin{tabular}{ll" + "c" * len(col_sc) + "}\n\\toprule\n")
    f.write(" & & \\multicolumn{9}{c}{Alternative methods} & \\multicolumn{4}{c}{MS} & \\multicolumn{4}{c}{MB} \\\\\n")
    f.write("\\cmidrule(lr){3-11} \\cmidrule(lr){12-15} \\cmidrule(lr){16-19}\n")
    f.write("Scenario & Metric & " + " & ".join(name for _, name in col_sc) + " \\\\\n\\midrule\n")
    for scen in SCEN:
        for j, (col, lab, form, best) in enumerate(metrics_sc):
            vals = []
            for meth, _ in col_sc:
                s = all_sc[(all_sc['level'] == scen) & (all_sc['method'] == meth)]
                if col == "K5":
                    vals.append(np.nan if meth.endswith("Ora.)") or meth in ("Global", "Local", "GraphMTL") else 100 * (s['K'] == 5).mean())
                else:
                    vals.append(s[col].mean() * (1000 if col == "beta_mse" else 1))
            vals = np.array(vals, dtype=float)
            cells = ["--" if np.isnan(v) else form.format(v) for v in vals]
            if best is not None:
                known = np.array([not m.endswith("Ora.)") for m, _ in col_sc]) & ~np.isnan(vals)
                top = form.format(best(vals[known]))
                cells = [f"\\textbf{{{c}}}" if c == top and k else c for c, k in zip(cells, known)]
            first = f"\\multirow{{{len(metrics_sc)}}}{{*}}{{{scen}}}" if j == 0 else ""
            f.write(f"{first} & {lab} & " + " & ".join(cells) + " \\\\\n")
        if scen != SCEN[-1]:
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# =============================================================================
# 2. RECOVERY CURVES: SENSITIVITY, SPECIFICITY AND ARI OF MS AND MB WITH K = 5 (Scenario S1)
# =============================================================================
for factor, xlabel in (("separation", "$s$"), ("noise", "$\\sigma$")):
    rec = read_all(f"synthetic_{factor}*.csv")
    rec["method"] = rec["method"].str.replace("(Ora.)", "", regex=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for meth in ("MS", "MB"):
        g = rec[rec["method"] == meth].groupby("level")
        for ax, cols in ((axes[0], (("sens", "-", "o", "sensitivity"), ("spec", "--", "s", "specificity"))),
                         (axes[1], (("ari", "-", "o", ""),))):
            for col, ls, mk, name in cols:
                m, sd = g[col].mean(), g[col].std()
                ax.plot(m.index, m, color=colors[meth], linestyle=ls, marker=mk, linewidth=2, markersize=5,
                        label=f"{meth} {name}".strip())
                ax.fill_between(m.index, (m - sd).clip(lower=0), (m + sd).clip(upper=1), color=colors[meth], alpha=0.12)
    axes[0].set_ylabel("Sensitivity / specificity", fontsize=12)
    axes[1].set_ylabel("ARI", fontsize=12)
    for ax in axes:
        if factor == "separation":
            ax.invert_xaxis()   # from well separated clusters (1) to a single model (0)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(linestyle="--", alpha=0.35)
        ax.legend(fontsize=9, loc="lower left", handlelength=4)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES, f"exp1_recovery_{factor}.pdf"), dpi=150, bbox_inches="tight")
    plt.close()

# =============================================================================
# 3. SCALABILITY (Scenario S6)
# =============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sc = pd.read_csv("scalability_N.csv")
ax = axes[0]
for meth in ("MS", "MB"):
    sub = sc[(sc['method'] == meth) & (sc['time_s'] == 60)]
    q = sub.groupby('N')['time_to_1pct'].quantile([0.25, 0.5, 0.75]).unstack()
    ax.plot(q.index, q[0.5], color=colors[meth], marker="o", linewidth=2, label=meth)
    ax.fill_between(q.index, q[0.25], q[0.75], color=colors[meth], alpha=0.2)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Number of nodes N", fontsize=12)
ax.set_ylabel("Time to reach 1% gap (s)", fontsize=12)
ax.legend(fontsize=11)
ax.grid(linestyle="--", alpha=0.35)

sk = pd.read_csv("scalability_K.csv")
ax = axes[1]
for meth in ("MS", "MB"):
    sub = sk[sk['method'] == meth]
    # 60 s: solid line and filled markers; 10 s: dashed line and open markers, drawn on top so that
    # it remains visible when both curves coincide
    for t, ls, mfc, z in ((60, "-", colors[meth], 2), (10, "--", "white", 3)):
        q = sub[sub['time_s'] == t].groupby('K')['gap'].median()
        ax.plot(q.index, q.values, color=colors[meth], linestyle=ls, marker="o", markerfacecolor=mfc,
                linewidth=2, markersize=7, zorder=z, label=f"{meth} ({t} s)")
ax.set_xticks(sorted(sk['K'].unique()))
ax.set_xlabel("Number of clusters K", fontsize=12)
ax.set_ylabel("Median gap (%) to the true partition", fontsize=12)
ax.legend(fontsize=10, handlelength=3.5)
ax.grid(linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES, "exp1_scalability.pdf"), dpi=300, bbox_inches="tight")
plt.close()

# time to reach 1% of the objective of the true partition (median and interquartile range over the runs that
# reach it) and median gap after 10 and 60 seconds (negative gaps reported as zero)
def t1_cell(t):
    t = t.dropna()
    if t.empty:
        return "--"
    if len(t) < n_runs:
        return f"{t.median():.2f} [{len(t)}/{n_runs}]"
    return f"{t.median():.2f} ({t.quantile(0.25):.2f}--{t.quantile(0.75):.2f})"

with open("table_supp_scalability.tex", "w") as f:
    f.write("\\begin{tabular}{llccccccc}\n\\toprule\n")
    f.write(" & & & \\multicolumn{3}{c}{MS} & \\multicolumn{3}{c}{MB} \\\\\n\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}\n")
    f.write("Parameter & Value & Edges & $t_{1\\%}$ & Gap $10$ s & Gap $60$ s & $t_{1\\%}$ & Gap $10$ s & Gap $60$ s \\\\\n\\midrule\n")
    for i, (factor, name) in enumerate((("N", "$N$"), ("degree", "$d$"), ("n_obs", "$n_i$"), ("K", "$K$"))):
        d = pd.read_csv(f"scalability_{factor}.csv")
        n_runs = d['seed'].nunique()
        if i > 0:
            f.write("\\midrule\n")
        for j, level in enumerate(d['level'].unique()):
            s = d[d['level'] == level]
            cells = [f"{s['edges'].iloc[0]}"]
            for meth in ("MS", "MB"):
                m = s[s['method'] == meth]
                cells.append(t1_cell(m[m['time_s'] == 60]['time_to_1pct']))
                cells += [f"{max(m[m['time_s'] == t]['gap'].median(), 0) + 0.0:.2f}" for t in (10, 60)]
            f.write(f"{name if j == 0 else ''} & {level} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
