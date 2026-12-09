import os
"""
Experiment: effect of the graph - California Housing, county graph against complete graph
==========================================================================================
Built from the CSV files of CaliforniaHousing.py (working directory) on the county graph and on the
complete graph, with ridge regression and with regression trees. The main text uses the first seed of the VNS
(a single run), and the Supplementary Material the 10 seeds:
  exp5_california_gap_graphs.pdf         : relative difference of the training and test losses of MB on the
                                           two graphs, first seed
  exp5_california_gap_graphs_seeds.pdf   : the same, mean over the 10 seeds (paired by seed) with their minimum
                                           and maximum
  exp5_california_partitions_K8.pdf      : partition of MB with K = 8 on each graph, first seed
  exp5_california_value_vs_global_K8.pdf : value of the median block group in every region of the county graph
                                           with respect to the global model, first seed

Usage: python CaliforniaHousing_graphs.py
"""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.optimize import linear_sum_assignment
import warnings
import sys
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()

project_root = current_dir.parent
for p in (project_root, current_dir):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from C2.MT_model_building import MT_model_building as MT_C2
from C2.model_proxies import LinearProxy, DecisionTreeProxy

K_GRAPHS = [2, 3, 5, 8, 10, 15, 20]
K_MAP = 8   # K selected by MB with validation
IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
WONG_8 = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#000000']
COLORS = WONG_8[:7] + ['#999999']   # gray instead of black, so that the cluster boundaries are visible
proxies = {"ridge": lambda: LinearProxy(use_sgd=False, alpha=1.0, fit_intercept=True),
           "tree": lambda: DecisionTreeProxy(max_depth=4, min_samples_leaf=5)}

# data and county graph of CaliforniaHousing.py
src = open(current_dir / "CaliforniaHousing.py").read().split("# 3. EVALUATION FUNCTIONS")[0]
sys.argv = ["CaliforniaHousing.py", "county", "ridge"]
scope = {"__file__": str(current_dir / "CaliforniaHousing.py"), "__name__": "california_data"}
exec(src, scope)
G, shapes, names_c, features = scope["G"], scope["shapes"].to_crs(3310), scope["county_names"], scope["feature_cols"]
N = G.number_of_nodes()
os.makedirs(IMAGES, exist_ok=True)

def mb_runs(graph, learner):
    # results of CaliforniaHousing.py, possibly split by K
    files = [f"exp_california_N{graph}_{learner}_results.csv"] + sorted(str(f) for f in Path(".").glob(f"exp_california_N{graph}_{learner}_K*_results.csv"))
    r = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates(["method", "K", "seed"])
    return r[(r.method == "VNS_MB") & r.K.isin(K_GRAPHS)]

def parts(r):
    return [np.array([int(x) for x in lab.split()]) for lab in r["labels"]]

def n_disconnected(lab):
    """Clusters that are not connected in the county graph."""
    return sum(nx.number_connected_components(G.subgraph(np.where(lab == c)[0])) > 1 for c in np.unique(lab))

# =============================================================================
# 1. TRAINING AND TEST LOSS OF MB ON THE TWO GRAPHS, PAIRED BY THE SEED OF THE VNS
# =============================================================================
gaps, first = [], {}
for L in proxies:
    cty, cmp = mb_runs("county", L), mb_runs("county_complete", L)
    m = cty.merge(cmp, on=["K", "seed"], suffixes=("_county", "_complete"))
    for r in m.itertuples():
        gaps.append({"model": L, "K": r.K, "seed": r.seed,
                     "delta_train": 100 * (r.obj_county - r.obj_complete) / r.obj_complete,
                     "delta_test": 100 * (r.mse_test_county - r.mse_test_complete) / r.mse_test_complete})
    for g, r in (("county", cty), ("complete", cmp)):
        first[(L, g)] = parts(r[(r.K == K_MAP) & (r.seed == 1)])[0]
gaps = pd.DataFrame(gaps)
summary = gaps.groupby(["model", "K"]).agg(delta_train_mean=("delta_train", "mean"), delta_train_sd=("delta_train", "std"),
                                           delta_test_mean=("delta_test", "mean"), delta_test_sd=("delta_test", "std"))
summary.to_csv("california_gap_graphs_summary.csv")
print(summary.round(2).to_string(), flush=True)

# same style as the optimality gap of the VNS (Exact_comparison.py): first seed, or mean over the seeds with their
# minimum and maximum as error bars
def gap_figure(d, fname):
    stats = d.groupby(["model", "K"])[["delta_train", "delta_test"]].agg(["mean", "min", "max"])
    x = np.arange(len(K_GRAPHS))
    width = 0.8 / len(proxies)
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, col, ylabel in ((axes[0], "delta_train", "Training loss difference (%)"), (axes[1], "delta_test", "Test loss difference (%)")):
        for i, (L, color) in enumerate((("ridge", "#0072B2"), ("tree", "#E69F00"))):
            s = stats.loc[L]
            m = s[(col, "mean")]
            err = [m - s[(col, "min")], s[(col, "max")] - m] if d.seed.nunique() > 1 else None
            ax.bar(x + (i - 0.5) * width, m, width, yerr=err, capsize=3, color=color, alpha=0.85, edgecolor="black",
                   error_kw={"elinewidth": 1}, label={"ridge": "Ridge regression", "tree": "Regression trees"}[L])
        ax.axhline(0, color="black", linewidth=1.2)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=11, loc="upper right", ncol=2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"K = {k}" for k in K_GRAPHS], fontsize=11)
    axes[1].set_xlabel("Number of clusters K", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(IMAGES, fname), dpi=150, bbox_inches="tight")
    plt.close()

gap_figure(gaps[gaps.seed == 1], "exp5_california_gap_graphs.pdf")
gap_figure(gaps, "exp5_california_gap_graphs_seeds.pdf")

# =============================================================================
# 2. PARTITIONS OF MB WITH K = K_MAP ON THE TWO GRAPHS (first seed)
# =============================================================================
rows = [{"model": L, "graph": g, "disconnected clusters": n_disconnected(lab), **{names_c[n]: lab[n] for n in range(N)}}
        for (L, g), lab in first.items()]
pd.DataFrame(rows).to_csv(f"california_partitions_K{K_MAP}.csv", index=False)

# colors: clusters of the county graph with ridge regression by first county, and the other partitions matched by maximum
# overlap in the order complete graph with ridge, complete graph with trees and county graph with trees, so that the colors
# can be compared along each row and along the column of the complete graph
def colored(lab, ref=None):
    if ref is None:
        order = list(dict.fromkeys(lab))
        return np.array([order.index(l) for l in lab])
    a, b = np.unique(lab), np.unique(ref)
    overlap = np.array([[np.sum((lab == i) & (ref == j)) for j in b] for i in a])
    row, col = linear_sum_assignment(-overlap)
    match = {a[i]: b[j] for i, j in zip(row, col)}
    return np.array([match[l] for l in lab])

def draw(ax, lab, color_of):
    sh = shapes.copy()
    sh["cluster"] = lab
    sh.plot(ax=ax, color=[color_of(l) for l in lab], edgecolor="white", linewidth=0.5)
    sh.dissolve("cluster").boundary.plot(ax=ax, color="black", linewidth=1.0)
    ax.set_axis_off()

labs = {("ridge", "county"): colored(first[("ridge", "county")])}
for key, ref in ((("ridge", "complete"), ("ridge", "county")), (("tree", "complete"), ("ridge", "complete")),
                 (("tree", "county"), ("tree", "complete"))):
    labs[key] = colored(first[key], labs[ref])
fig, axes = plt.subplots(2, 2, figsize=(12, 13))
for i, L in enumerate(proxies):
    for j, g in enumerate(("county", "complete")):
        draw(axes[i, j], labs[(L, g)], lambda l: COLORS[l % len(COLORS)])
for ax, name in zip(axes[:, 0], ("Ridge regression", "Regression trees")):
    ax.text(-0.05, 0.5, name, transform=ax.transAxes, rotation=90, va="center", ha="center", fontsize=13)
for ax, name in zip(axes[0], ("County graph", "Complete graph")):
    ax.text(0.5, 1.02, name, transform=ax.transAxes, ha="center", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(IMAGES, f"exp5_california_partitions_K{K_MAP}.pdf"), dpi=300, bbox_inches="tight")
plt.close()

# =============================================================================
# 3. VALUE OF THE SAME RECORD IN EVERY REGION WITH RESPECT TO THE GLOBAL MODEL (county graph, K = K_MAP)
# =============================================================================
rows, diff = [], {}
for L in proxies:
    env = MT_C2(G, scope["variables"], scope["location_info"], model_proxy=proxies[L](), validation_strategy="train_naive",
                test_size=0.2, random_state=42)
    X_all = np.vstack([env.STORAGE_X_TRAIN[env.n_idx[n]] for n in range(N)])
    y_all = np.concatenate([env.STORAGE_y_TRAIN[env.n_idx[n]].ravel() for n in range(N)])
    record = np.median(X_all, axis=0).reshape(1, -1)   # median block group of the state (training data)
    glob = env.GLOBAL_MODEL_PROXY.clone()
    glob.fit_precise(X_all, y_all)
    v_glob = np.exp(glob.predict(record)[0])
    lab = colored(first[(L, "county")])
    diff[L] = np.zeros(N)
    for c in np.unique(lab):
        nodes = np.where(lab == c)[0]
        model = env.GLOBAL_MODEL_PROXY.clone()
        model.fit_precise(np.vstack([env.STORAGE_X_TRAIN[env.n_idx[n]] for n in nodes]),
                          np.concatenate([env.STORAGE_y_TRAIN[env.n_idx[n]].ravel() for n in nodes]))
        v = np.exp(model.predict(record)[0])
        diff[L][nodes] = 100 * (v - v_glob) / v_glob
        rows.append({"model": L, "region": c + 1, "counties": ", ".join(names_c[n] for n in nodes), "value": v,
                     "value global": v_glob, "difference (%)": diff[L][nodes[0]], **dict(zip(features, record[0]))})
regions = pd.DataFrame(rows)
regions.to_csv(f"california_value_vs_global_K{K_MAP}.csv", index=False)
print(regions[["model", "region", "value", "value global", "difference (%)"]].round(3).to_string(index=False))

lim = max(np.abs(d).max() for d in diff.values())
norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
cmap = plt.get_cmap("RdBu_r")
fig, axes = plt.subplots(1, 2, figsize=(12, 7))
for ax, L, name in zip(axes, proxies, ("Ridge regression", "Regression trees")):
    sh = shapes.copy()
    sh["cluster"] = first[(L, "county")]
    sh.plot(ax=ax, color=[cmap(norm(d)) for d in diff[L]], edgecolor="white", linewidth=0.5)
    sh.dissolve("cluster").boundary.plot(ax=ax, color="black", linewidth=1.0)
    ax.set_axis_off()
    ax.text(0.5, 1.02, name, transform=ax.transAxes, ha="center", fontsize=13)
bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, orientation="horizontal", fraction=0.04, pad=0.03)
bar.set_label("Difference with the global model (%)", fontsize=12)
plt.savefig(os.path.join(IMAGES, f"exp5_california_value_vs_global_K{K_MAP}.pdf"), dpi=300, bbox_inches="tight")
plt.close()
