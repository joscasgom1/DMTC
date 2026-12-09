"""
Comparison of MS and MB with the alternative methods on every real dataset, graph and predictive model:
Bike Sharing on the 24-hour cycle and on the 3D torus, Air Quality, Chickenpox, and California on the county graph
and on the complete graph with ridge regression and with regression trees. Built from the CSV files of the
experiments in the working directory (BikeSharing_cycle.py, BikeSharing_torus.py, AirQuality.py, Chickenpox.py,
CaliforniaHousing.py, Comparison_real_baselines.py and Comparison_real_K_validation.py).
Every dataset uses a single data partition (seed 42); MS and MB are solved with 10 seeds of the VNS, and the alternative
methods that depend on a random initialization or validation split are run with the same 10 seeds. The main text
reports the first seed (a single run, as each replication of the synthetic study), and the Supplementary Material the
mean and standard deviation over the 10 seeds. No choice uses the test set: MS and MB select K with the BIC and with
validation (smallest K whose validation error is within 5% of the minimum; with the 10 seeds, the training and
validation errors are averaged over them), the methods that take K as input use the K selected by MB with validation,
and the Network Lasso and DTFLR use the lambda selected by the BIC.
  comparison_real_long.csv           : one row per dataset, method, K or lambda, and seed
  comparison_real_summary.csv        : test error with the selected K (or lambda), first seed
  comparison_real_summary_seeds.csv  : mean and standard deviation over the 10 seeds
  table_comparison_real.tex          : test error (Poisson deviance in Bike Sharing and Chickenpox, MSE in the others)
                                       and number of models with the first seed, "--" if not applicable
  table_supp_comparison_real.tex     : the same with the mean and standard deviation over the 10 seeds
The BIC of the regression trees uses p = 16, the largest number of leaves of a tree of depth 4.

Usage: python Comparison_real.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

CAL_K = [2, 3, 5, 8, 10, 15, 20, 30, 50]
K_GRID = {"bike": [2, 3, 4, 6, 8, 12, 16, 20], "torus": [4, 12, 24, 48, 96, 150, 500], "airquality": [3, 5, 8, 12, 20, 30],
          "chickenpox": [2, 3, 4, 5, 6, 7, 8, 9, 10], "california": CAL_K, "california_tree": CAL_K,
          "california_complete": CAL_K, "california_complete_tree": CAL_K}
P_TREE = 16   # parameters of a regression tree in the BIC: largest number of leaves with depth 4
PATH_METHODS = ("Network Lasso", "DTFLR")   # number of clusters given by lambda
# BikeSharing_cycle.py and BikeSharing_torus.py store the partition seed, paired with the seed of the VNS (the temporal
# split does not depend on it)
VNS_SEED = dict(zip([42, 10, 2024, 99, 7, 31, 88, 200, 314, 17], range(1, 11)))

def runs(df, dataset, method, test, train=None):
    out = pd.DataFrame({"dataset": dataset, "method": method, "K": df["K"].values, "seed": df["seed"].values,
                        "lambda": df["lambda"].values if "lambda" in df else np.nan, "test_error": df[test].values})
    # a single data partition (42) in every dataset, the seeds are those of the VNS
    out["partition"] = 42
    out["train_error"] = df[train].values if train else np.nan
    out["n_models"] = df["K_obtained"].values if "K_obtained" in df else out["K"]
    out["n_disconnected"] = df["n_disconnected"].fillna(0).values if "n_disconnected" in df else 0
    out["bic_choice"] = df["bic_choice"].values if "bic_choice" in df else False
    return out

def reference(dataset, method, value, n_models):
    return pd.DataFrame([{"dataset": dataset, "method": method, "K": n_models, "seed": 0, "lambda": np.nan,
                          "test_error": value, "n_models": n_models, "n_disconnected": 0, "bic_choice": False}])

# runs of Comparison_real_baselines.py, possibly split by dataset and by seed
def read_all(pattern, case):
    d = pd.concat([pd.read_csv(f) for f in sorted(Path(".").glob(pattern))])
    return d[d.case == case]
parts = []

# ---- Bike Sharing (24-hour cycle): MS without the hour (CB), the other methods with the hour (CA) ----
b = pd.read_csv("exp_ciclo24_results.csv")
b["seed"] = b.seed.map(VNS_SEED)
parts.append(runs(b[b.method == "Global_with_hr"], "bike", "Global", "mse"))
parts.append(runs(b[b.method == "Local_with_hr"], "bike", "Local", "mse"))
parts.append(runs(b[b.method == "VNS_multitask_no_hr"], "bike", "MS", "Poisson Dev.", "train_dev"))
parts.append(runs(b[b.method == "VNS_global_with_hr"], "bike", "MB", "Poisson Dev.", "train_dev"))
bb = pd.read_csv("baselines_bike_cycle.csv")
bb = bb[bb.case == "bike_cycle_CA"]
for m in ("KMeans", "Ward-C", "Spectral"):
    parts.append(runs(bb[bb.method == m], "bike", m, "test_error"))

# ---- Bike Sharing (3D torus): MS without the season, day and hour (CB), the other methods with them (CA) ----
t = pd.read_csv("exp_toroide3D_results.csv")
t["seed"] = t.seed.map(VNS_SEED)
parts.append(runs(t[t.method == "Global_with_struct"], "torus", "Global", "dev"))
parts.append(runs(t[t.method == "Local_with_struct"], "torus", "Local", "dev"))
parts.append(runs(t[t.method == "VNS_multitask_no_struct"], "torus", "MS", "dev", "dev_train"))
parts.append(runs(t[t.method == "VNS_global_with_struct"], "torus", "MB", "dev", "dev_train"))
tb = pd.read_csv("baselines_bike_torus.csv")
tb = tb[tb.case == "bike_torus_CA"]
for m in ("KMeans", "Ward-C", "Spectral"):
    parts.append(runs(tb[tb.method == m], "torus", m, "test_error"))

# ---- Air Quality (365-day cycle) ----
a = pd.read_csv("experiment_results.csv")
parts.append(runs(a, "airquality", "MS", "mse_test_vns_c1", "mse_train_vns_c1"))
parts.append(runs(a, "airquality", "MB", "mse_test_vns_c2", "mse_train_vns_c2"))
ab = pd.read_csv("baselines_airquality.csv")
for m in ("Global", "Local", "KMeans", "Ward-C", "Spectral"):
    parts.append(runs(ab[ab.method == m], "airquality", m, "test_error"))
am = read_all("baselines_rmtl*.csv", "airquality")
parts.append(runs(am[am.method == "GraphMTL"], "airquality", "GraphMTL", "test_error"))
parts.append(runs(am[am.method == "CMTL-refit"], "airquality", "CMTL", "test_error"))
for m, pattern in (("Network Lasso", "baselines_netlasso_path*.csv"), ("DTFLR", "baselines_dtflr*.csv")):
    parts.append(runs(read_all(pattern, "airquality"), "airquality", m, "test_error"))

# ---- Chickenpox (20 counties) ----
c = pd.read_csv("exp_chickenpox_results.csv")
parts.append(reference("chickenpox", "Global", c["dev_global_baseline"].iloc[0], 1))
parts.append(reference("chickenpox", "Local", c["dev_local_baseline"].iloc[0], 20))
parts.append(runs(c[c.method == "VNS_MS"], "chickenpox", "MS", "dev_test", "dev_train"))
parts.append(runs(c[c.method == "VNS_MB"], "chickenpox", "MB", "dev_test", "dev_train"))
cb = pd.read_csv("baselines_chickenpox.csv")
for m in ("KMeans", "Ward-C", "Spectral"):
    parts.append(runs(cb[cb.method == m], "chickenpox", m, "test_error"))

# ---- California (58 counties): county graph and complete graph, ridge regression and regression trees ----
# (results of CaliforniaHousing.py, possibly split by K; the two-stage baselines need the coefficients of a linear model)
cal_b = pd.read_csv("baselines_california.csv")
for dataset, graph, model in (("california", "county", "ridge"), ("california_tree", "county", "tree"),
                              ("california_complete", "county_complete", "ridge"),
                              ("california_complete_tree", "county_complete", "tree")):
    files = [f"exp_california_N{graph}_{model}_results.csv"] + sorted(str(f) for f in Path(".").glob(f"exp_california_N{graph}_{model}_K*_results.csv"))
    r = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["method", "K", "seed"])
    parts.append(reference(dataset, "Global", r["mse_global_baseline"].iloc[0], 1))
    parts.append(reference(dataset, "Local", r["mse_local_baseline"].iloc[0], 58))
    for m, name in (("VNS_MS", "MS"), ("VNS_MB", "MB")):
        parts.append(runs(r[r.method == m], dataset, name, "mse_test", "mse_train"))
    if model == "ridge":
        for m in ("KMeans", "Ward-C", "Spectral"):
            parts.append(runs(cal_b[(cal_b.case == dataset) & (cal_b.method == m)], dataset, m, "test_error"))
        cm = read_all("baselines_rmtl*.csv", dataset)
        parts.append(runs(cm[cm.method == "GraphMTL"], dataset, "GraphMTL", "test_error"))
        parts.append(runs(cm[cm.method == "CMTL-refit"], dataset, "CMTL", "test_error"))
        parts.append(runs(read_all("baselines_netlasso_path*.csv", dataset), dataset, "Network Lasso", "test_error"))
        parts.append(runs(read_all("baselines_dtflr*.csv", dataset), dataset, "DTFLR", "test_error"))

long = pd.concat(parts, ignore_index=True)
on_grid = long.method.isin(PATH_METHODS + ("Global", "Local", "GraphMTL")) | long.apply(lambda x: x.K in K_GRID[x.dataset], axis=1)
long = long[on_grid]
long.to_csv("comparison_real_long.csv", index=False)

# ---- Summary: K of MS and MB selected with the BIC (training error) and with validation
# (Comparison_real_K_validation.py); the methods that take K as input use the K of MB with validation; the Network
# Lasso and DTFLR use the lambda selected by the BIC ----
kval = []
for f in sorted(Path(".").glob("exp_kvalidation_*.csv")):
    d = pd.read_csv(f)
    if "seed" not in d:   # older files: the rows of every K are in the order of the seeds
        d["seed"] = d.groupby("K").cumcount() + 1
    kval.append(d)
kval = pd.concat(kval)
kval = kval[kval.partition == 42]
POISSON = ("bike", "torus", "chickenpox")
TOL = 0.05   # parsimonious validation: smallest K with validation error within 5% of the minimum

def bic(d, n, p, poisson):
    if not poisson:
        return n * np.log(d.train_error) + d.K * p * np.log(n)
    # quasi-Poisson: the deviance is divided by the dispersion estimated with the largest K of the grid
    phi = n * d.train_error.iloc[-1] / (n - d.K.iloc[-1] * p)
    return n * d.train_error / phi + d.K * p * np.log(n)

def summarize(long, kval):
    selected, summary = {}, []
    for (dataset, method), d in long[long.method.isin(["MS", "MB"])].groupby(["dataset", "method"]):
        for crit in ("BIC", "Val."):
            res = []
            for part, dp in d.groupby("partition"):
                by_k = dp.groupby("K")[["test_error", "train_error"]].mean().reset_index()
                v = kval[(kval.dataset == dataset) & (kval.partition == part)].groupby("K").mean(numeric_only=True)
                if crit == "BIC":
                    p = P_TREE if dataset.endswith("tree") else v[f"p_{method}"].iloc[0]
                    k = by_k.K[bic(by_k, v.n_train.iloc[0], p, dataset in POISSON).idxmin()]
                else:
                    e = v[f"val_{method}"]
                    k = e.index[e <= (1 + TOL) * e.min()].min()
                selected[(dataset, method, crit, part)] = k
                res.append((k, by_k.set_index("K").test_error[k], dp[dp.K == k].test_error.std()))
            summary.append({"dataset": dataset, "method": f"{method} ({crit})", "test_error": np.mean([e for _, e, _ in res]),
                            "sd": np.mean([sd for _, _, sd in res]), "n_models": np.mean([k for k, _, _ in res]),
                            "n_disconnected": 0})

    for (dataset, method), d in long[~long.method.isin(["MS", "MB"])].groupby(["dataset", "method"]):
        if method in PATH_METHODS:
            d = d[d.bic_choice]
        elif method not in ("Global", "Local", "GraphMTL"):
            d = d[d.apply(lambda x: x.K == selected.get((dataset, "MB", "Val.", x.partition)), axis=1)]
        # standard deviation over the seeds only for the methods that depend on them
        summary.append({"dataset": dataset, "method": method, "test_error": d.test_error.mean(),
                        "sd": d.test_error.std() if method in ("GraphMTL", "KMeans", "Spectral", "CMTL") else np.nan,
                        "n_models": d.n_models.mean(), "n_disconnected": d.n_disconnected.mean()})
    return pd.DataFrame(summary)

# ---- LaTeX tables: one block of rows per dataset (test error, standard deviation over the seeds in the
# Supplementary Material, and number of models) and one column per method, as the table of the synthetic scenarios ----
order = ["KMeans", "Ward-C", "Spectral", "Network Lasso", "DTFLR", "CMTL", "GraphMTL", "Global", "Local",
         "MS (BIC)", "MS (Val.)", "MB (BIC)", "MB (Val.)"]
names = ["KMeans", "Ward-C", "Spectral", "NL", "DTFLR", "CMTL", "GMTL", "Global", "Local", "BIC", "Val.", "BIC", "Val."]
# (dataset, row label, decimals)
datasets = [("bike", "Bike Sharing (cycle)", 2), ("torus", "Bike Sharing (torus)", 2), ("airquality", "Air Quality", 2),
            ("chickenpox", "Chickenpox", 2), ("california", "California (county, ridge)", 4),
            ("california_tree", "California (county, CART)", 4), ("california_complete", "California (complete, ridge)", 4),
            ("california_complete_tree", "California (complete, CART)", 4)]

def write_table(summary, path, with_sd):
    rows = 3 if with_sd else 2
    with open(path, "w") as f:
        f.write("\\begin{tabular}{ll|" + "c" * 9 + "|cc|cc}\n\\toprule\n")
        f.write(" & & \\multicolumn{9}{c|}{Alternative methods} & \\multicolumn{2}{c|}{MS} & \\multicolumn{2}{c}{MB} \\\\\n")
        f.write("\\cmidrule(lr){3-11} \\cmidrule(lr){12-13} \\cmidrule(lr){14-15}\n")
        f.write("Dataset & Metric & " + " & ".join(names) + " \\\\\n\\midrule\n")
        for key, label, dec in datasets:
            d = summary[summary.dataset == key].set_index("method").reindex(order)
            top = f"{d.test_error.min():.{dec}f}"
            err = ["--" if np.isnan(v) else f"{v:.{dec}f}" for v in d.test_error]
            err = [f"\\textbf{{{c}}}" if c == top else c for c in err]   # ties at the precision shown
            sd = ["--" if np.isnan(v) else f"{v:.{dec}f}" for v in d.sd]   # the other methods are deterministic
            k = ["--" if np.isnan(v) else f"{v:.0f}" for v in d.n_models]
            cells = (("Error", err), ("SD", sd), ("$K$", k)) if with_sd else (("Error", err), ("$K$", k))
            for j, (lab, c) in enumerate(cells):
                first = f"\\multirow{{{rows}}}{{*}}{{{label}}}" if j == 0 else ""
                f.write(f"{first} & {lab} & " + " & ".join(c) + " \\\\\n")
            if key != datasets[-1][0]:
                f.write("\\midrule\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

# main text: first seed (the deterministic methods are stored with seed 0); Supplementary Material: the 10 seeds
summary = summarize(long[long.seed.isin([0, 1])], kval[kval.seed == 1])
summary.to_csv("comparison_real_summary.csv", index=False)
write_table(summary, "table_comparison_real.tex", with_sd=False)
summary_seeds = summarize(long, kval)
summary_seeds.to_csv("comparison_real_summary_seeds.csv", index=False)
write_table(summary_seeds, "table_supp_comparison_real.tex", with_sd=True)

print(summary.pivot(index="method", columns="dataset", values="test_error").round(4).reindex(order).to_string())
