import os
"""
Comparison of the VNS with the exact solutions of the DP on the two cycles, built from the CSV files of
BikeSharing_cycle.py and AirQuality.py (working directory). Both datasets use a single data partition, solved with
10 seeds of the VNS:
  exp3_gap.pdf, exp2_gap.pdf             : Bike Sharing (C24: MS CB, MB CB and MB CA) and Air Quality (C365: MS and MB),
                                           first seed (main text)
  exp3_gap_seeds.pdf, exp2_gap_seeds.pdf : the same with the mean over the 10 seeds and their minimum and maximum
                                           (Supplementary Material)
Upper panel: optimality gap on the training data. Lower panel: relative difference of the
test loss (the exact solution is not optimal on the test data, so it can be negative).
It also prints the mean (standard deviation) of both quantities and writes table_supp_gap_test_sign.tex
(Supplementary Material, the 10 seeds).

Usage: python Exact_comparison.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")

aq = pd.read_csv("experiment_results.csv")
aq["K"] = aq["K"].astype(int)
aq_long = pd.concat([pd.DataFrame({"method": name, "K": aq["K"], "seed": aq["seed"],
                                    "train": aq[f"gap_train_{c}"], "test": aq[f"gap_test_{c}"]})
                     for name, c in (("MS", "c1"), ("MB", "c2"))])
bk = pd.read_csv("exp_ciclo24_results.csv").dropna(subset=["gap_train"])
names = {"VNS_multitask_no_hr": "MS CB", "VNS_global_no_hr": "MB CB", "VNS_global_with_hr": "MB CA"}
# BikeSharing_cycle.py stores the partition seed, paired with the seed of the VNS (the temporal split does not depend on it)
vns_seed = dict(zip([42, 10, 2024, 99, 7, 31, 88, 200, 314, 17], range(1, 11)))
bk_long = pd.DataFrame({"method": bk["method"].map(names), "K": bk["K"].astype(int), "seed": bk["seed"].map(vns_seed),
                        "train": bk["gap_train"], "test": bk["gap"]})

# training gap and test difference: first seed, or mean over the seeds with their minimum and maximum
def gap_figure(df, methods, fname, figsize):
    stats = df.groupby(["method", "K"])[["train", "test"]].agg(["mean", "std", "min", "max"])
    k_values = sorted(df["K"].unique())
    x = np.arange(len(k_values))
    width = 0.8 / len(methods)
    offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2) * width
    panels = [("train", "Optimality gap (%)"), ("test", "Relative test-loss difference (%)")]
    fig, axes = plt.subplots(len(panels), 1, figsize=(figsize[0], figsize[1] * len(panels) / 2), sharex=True, squeeze=False)
    axes = axes[:, 0]   # each panel has its own vertical scale: the test differences vary much more
    for ax, (col, ylabel) in zip(axes, panels):
        for i, (meth, color) in enumerate(methods):
            s = stats.loc[meth]
            m = s[(col, "mean")]
            err = None
            if df["seed"].nunique() > 1:
                err = [(m - s[(col, "min")]).clip(lower=0), (s[(col, "max")] - m).clip(lower=0)]
            ax.bar(x + offsets[i], m, width, yerr=err, capsize=3,
                   label=meth, color=color, alpha=0.85, edgecolor="black", error_kw={"elinewidth": 1})
        ax.axhline(0, color="black", linewidth=1.2)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=11, loc="upper left", ncol=len(methods))
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels([f"K = {k}" for k in k_values], fontsize=11)
    axes[-1].set_xlabel("Number of clusters K", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES, fname), dpi=150, bbox_inches="tight")
    plt.close()
    return stats

bk_methods = [("MS CB", "#0072B2"), ("MB CB", "#E69F00"), ("MB CA", "#CC79A7")]
aq_methods = [("MS", "#0072B2"), ("MB", "#E69F00")]
gap_figure(bk_long[bk_long["seed"] == 1], bk_methods, "exp3_gap.pdf", (11, 7))
gap_figure(aq_long[aq_long["seed"] == 1], aq_methods, "exp2_gap.pdf", (10, 7))
st_bk = gap_figure(bk_long, bk_methods, "exp3_gap_seeds.pdf", (11, 7))
st_aq = gap_figure(aq_long, aq_methods, "exp2_gap_seeds.pdf", (10, 7))

for name, st in (("Bike Sharing", st_bk), ("Air Quality", st_aq)):
    print(f"\n{name}")
    for col in ("train", "test"):
        tab = st[col].apply(lambda r: f"{r['mean']:.2f} ({r['std']:.2f})", axis=1).unstack("K")
        print(f"  {col}\n" + tab.to_string())

# runs in which the VNS does not reach the optimum, and how many of them have a lower test error than the optimum
with open("table_supp_gap_test_sign.tex", "w") as f:
    f.write("\\begin{tabular}{llcc}\n\\toprule\n")
    f.write("Dataset & Method & Not optimal & Lower test error \\\\\n")
    for name, d, methods in (("Bike Sharing", bk_long, bk_methods), ("Air Quality", aq_long, aq_methods)):
        f.write("\\midrule\n")
        for i, (meth, _) in enumerate(methods):
            not_opt = d[(d["method"] == meth) & (d["train"] > 1e-6)]
            lower = (not_opt["test"] < 0).sum()
            cell = f"${lower}$ (${100 * lower / len(not_opt):.0f}\\%$)" if len(not_opt) else "--"
            first = f"\\multirow{{{len(methods)}}}{{*}}{{{name}}}" if i == 0 else ""
            f.write(f"{first} & {meth} & ${len(not_opt)}$ & {cell} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
