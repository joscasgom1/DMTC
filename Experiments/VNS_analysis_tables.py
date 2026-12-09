"""
Tables of the analysis of the VNS (Supplementary Material)
==========================================================
Built from the CSV files written in the working directory by the experiments:
  table_supp_seeds.tex    : robustness to the seed, on every dataset, graph and predictive model of the comparison
                            (BikeSharing_cycle.py, BikeSharing_torus.py, AirQuality.py, Chickenpox.py and
                            CaliforniaHousing.py, a single data partition and 10 seeds of the VNS)
  table_supp_ablation.tex : contribution of the components of the VNS (VNS_analysis.py ablation)
  table_supp_proxy.tex    : savings of the static-model proxy (VNS_analysis.py proxy)

Usage: python VNS_analysis_tables.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import wilcoxon

def read_runs(name):
    """CSV of a run and of its partial runs over a few values of K (name_K*.csv)."""
    files = [f for f in [Path(f"{name}.csv")] if f.exists()] + sorted(Path(".").glob(f"{name}_K*.csv"))
    return pd.concat([pd.read_csv(f) for f in files])

# =============================================================================
# 1. ROBUSTNESS TO THE SEED
# =============================================================================
# relative difference (%) of the training objective of every seed with respect to the best of the 10 seeds,
# with a fixed data partition and the time limit of the experiments
def seed_rows(d, obj, k_values, methods):
    d = d[d['K'].isin(k_values) & d['method'].isin(methods)].copy()
    d['method'] = d['method'].map(methods)
    d['diff'] = 100 * (d[obj] / d.groupby(['method', 'K'])[obj].transform("min") - 1)
    g = d.groupby(['method', 'K'])['diff'].agg(["mean", "max"])
    return [(m, g.loc[m, 'mean'].mean(), g.loc[m, 'mean'].max(), g.loc[m, 'mean'].idxmax(), g.loc[m, 'max'].max())
            for m in dict.fromkeys(methods.values())]

mm = {"VNS_MS": "MS", "VNS_MB": "MB"}
CAL_K = [2, 3, 5, 8, 10, 15, 20, 30, 50]
aq = pd.read_csv("experiment_results.csv")
aq = pd.concat([pd.DataFrame({"method": m, "K": aq["K"], "seed": aq["seed"], "train": aq[f"mse_train_vns_{c}"]})
                for m, c in (("MS", "c1"), ("MB", "c2"))])
def california(graph, model):
    return read_runs(f"exp_california_N{graph}_{model}_results").drop_duplicates(["method", "K", "seed"])

# (dataset, [(graph and model, time limit, values of K, rows)]), in the order of the comparison of the main text
seeds = [("Bike Sharing", [
             ("Cycle $C_{24}$", 10, "2--4, 6, 8, 12, 16, 20",
              seed_rows(pd.read_csv("exp_ciclo24_results.csv"), "train_dev", [2, 3, 4, 6, 8, 12, 16, 20],
                        {"VNS_multitask_no_hr": "MS CB", "VNS_global_no_hr": "MB CB", "VNS_global_with_hr": "MB CA"})),
             ("3D torus", 20, "4, 12, 24, 48, 96, 150, 500",
              seed_rows(pd.read_csv("exp_toroide3D_results.csv"), "dev_train", [4, 12, 24, 48, 96, 150, 500],
                        {"VNS_multitask_no_struct": "MS CB", "VNS_global_no_struct": "MB CB",
                         "VNS_global_with_struct": "MB CA"}))]),
         ("Air Quality", [("Cycle $C_{365}$", 15, "3, 5, 8, 12, 20, 30",
                           seed_rows(aq, "train", [3, 5, 8, 12, 20, 30], {"MS": "MS", "MB": "MB"}))]),
         ("Chickenpox", [("Counties", 5, "2--10",
                          seed_rows(pd.read_csv("exp_chickenpox_results.csv"), "obj", list(range(2, 11)), mm))]),
         ("California Housing", [
             (f"{g_name}, {m_name}", 20, "2, 3, 5, 8, 10, 15, 20, 30, 50",
              seed_rows(california(graph, model), "obj", CAL_K, mm))
             for graph, g_name in (("county", "Counties"), ("county_complete", "Complete graph"))
             for model, m_name in (("ridge", "ridge"), ("tree", "CART"))])]

with open("table_supp_seeds.tex", "w") as f:
    f.write("\\begin{tabular}{lllllccc}\n\\toprule\n")
    f.write("Dataset & Graph and model & $t_{\\max}$ (s) & Values of $K$ & Method & Mean & Largest mean & Worst run \\\\\n")
    for dataset, settings in seeds:
        f.write("\\midrule\n")
        n_dataset = sum(len(rows) for _, _, _, rows in settings)
        line = 0
        for i, (setting, t_max, k_values, rows) in enumerate(settings):
            if i > 0:
                f.write("\\cmidrule(l){2-8}\n")
            n = len(rows)
            for j, (m, mean, worst_mean, k, worst) in enumerate(rows):
                worst_k = "" if round(worst_mean, 2) == 0 else f" ($K={k}$)"
                first = f"\\multirow{{{n_dataset}}}{{*}}{{{dataset}}}" if line == 0 else ""
                cells = (f"\\multirow{{{n}}}{{*}}{{{setting}}} & \\multirow{{{n}}}{{*}}{{{t_max}}} & "
                         f"\\multirow{{{n}}}{{*}}{{{k_values}}}") if j == 0 else " & &"
                f.write(f"{first} & {cells} & {m} & {mean:.2f} & {worst_mean:.2f}{worst_k} & {worst:.2f} \\\\\n")
                line += 1
    f.write("\\bottomrule\n\\end{tabular}\n")

# =============================================================================
# 2. ABLATION
# =============================================================================
# mean relative difference (%) of the training objective of every variant with respect to the full VNS with the
# same seed, with significant differences (paired Wilcoxon test over the seeds)
ab_sets = [("Synthetic (S1)", "synthetic_s1"), ("Bike Sharing ($C_{24}$)", "bike"), ("Air Quality ($C_{365}$)", ""),
           ("Chickenpox", "chickenpox"), ("California Housing (ridge)", "california"),
           ("California Housing (trees)", "california_tree"),
           ("California Housing (ridge, complete graph)", "california_complete"),
           ("California Housing (trees, complete graph)", "california_tree_complete"),
           ("Bike Sharing (3D torus)", "torus")]
main_variants = ["No N1", "No N2", "No N3", "No N4", "No shaking", "No proxy"]

def ab_cell(d, variants):
    full = d[d['variant'] == "Full"].set_index('seed')['obj']
    vals, marks = [], []
    for v in variants:
        x = d[d['variant'] == v].set_index('seed')['obj'].reindex(full.index)
        if x.isna().all():
            return "--"
        diff = 100 * (x - full) / full
        vals.append(round(diff.mean(), 2) + 0.0)
        mark = ""
        if np.any(np.abs(diff) > 1e-9) and wilcoxon(x, full).pvalue < 0.05:
            mark = "$^{\\uparrow}$" if diff.mean() > 0 else "$^{\\downarrow}$"
        marks.append(mark)
    if len(variants) == 1:
        return f"{vals[0]:.2f}{marks[0]}"
    rng = f"{min(vals):.2f}" if f"{min(vals):.2f}" == f"{max(vals):.2f}" else f"{min(vals):.2f} to {max(vals):.2f}"
    return rng + "".join(m for m in ("$^{\\uparrow}$", "$^{\\downarrow}$") if m in marks)

with open("table_supp_ablation.tex", "w") as f:
    f.write("\\begin{tabular}{lllccccccc}\n\\toprule\n")
    f.write(" & & & \\multicolumn{6}{c}{Without} & \\\\\n\\cmidrule(lr){4-9}\n")
    f.write("Dataset & Method & $K$ & $\\mathcal{N}_1$ & $\\mathcal{N}_2$ & $\\mathcal{N}_3$ & $\\mathcal{N}_4$ & Shaking & Proxy & Other orders \\\\\n\\midrule\n")
    for i, (dataset, name) in enumerate(ab_sets):
        d = read_runs("exp_vns_ablation" + (f"_{name}" if name else ""))
        if i > 0:
            f.write("\\midrule\n")
        ls_variants = sorted(v for v in d['variant'].unique() if v.startswith("LS"))
        methods = [m for m in ("MS", "MS CB", "MB", "MB CB", "MB CA") if m in set(d['method'])]
        for j, m in enumerate(methods):
            for l, k in enumerate(sorted(d['K'].unique())):
                s = d[(d['method'] == m) & (d['K'] == k)]
                cells = [ab_cell(s, [v]) for v in main_variants] + [ab_cell(s, ls_variants)]
                f.write(f"{dataset if j == l == 0 else ''} & {m if l == 0 else ''} & {k} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# =============================================================================
# 3. STATIC-MODEL PROXY (Air Quality, MB)
# =============================================================================
# one pass of Refine Boundaries from the initial solution, and whole VNS, with and without the proxy
pm = pd.read_csv("exp_vns_proxy_micro.csv")
pM = pd.read_csv("exp_vns_proxy_macro.csv")
with open("table_supp_proxy.tex", "w") as f:
    f.write("\\begin{tabular}{llccccc}\n\\toprule\n")
    f.write("$K$ & Proxy & Model fits per pass & Improvement per pass (\\%) & Time per pass (s) & Passes & Gap (\\%) \\\\\n\\midrule\n")
    for k in sorted(pm['K'].unique()):
        for prox in (True, False):
            a1 = pm[(pm['K'] == k) & (pm['proxy'] == prox)]
            a2 = pM[(pM['K'] == k) & (pM['proxy'] == prox)]
            f.write(f"{k if prox else ''} & {'Yes' if prox else 'No'} & {a1['fits'].mean():.1f} & "
                    f"{a1['improvement (%)'].mean():.2f} & {a2['time_per_refine'].mean():.3f} & {a2['refine_calls'].mean():.0f} & "
                    f"{a2['gap'].mean():.2f} \\\\\n")
        if k != sorted(pm['K'].unique())[-1]:
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
