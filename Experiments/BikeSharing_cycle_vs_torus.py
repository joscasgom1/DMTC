import os
"""
Experiment: 24h Cycle vs 3D Torus — Graph Structure Comparison
===============================================================
Methods:
  (A) VNS_MB_cycle  — MB with dims, graph = 24-hour Cycle
  (B) VNS_MB_torus  — MB with dims, graph = 3D Torus (4x7x24 = 672 nodes)
  - For the cycle,  K=24 is equivalent to the local model (1 node per cluster).
  - For the torus,  K=24 groups on average 28 nodes per cluster.
  → The same K lets us ask: given the same number of models,
    which graph yields lower deviance?
Baselines (shared by both, since the data is identical):
  - Global (K=1):         a single model for the entire year.
  - Local cycle  (K=24):  one model per hour.
  - Local torus  (K=672): one model per (season, day, hour).
"""

import numpy as np
import pandas as pd
import gc
import networkx as nx
import matplotlib.pyplot as plt
import time
import warnings
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from ucimlrepo import fetch_ucirepo

warnings.filterwarnings("ignore")

import sys
from pathlib import Path

try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()

project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from C2.MT_model_building import MT_model_building as MT_C2
from C2.model_proxies import PoissonRidgeProxy

# =============================================================================
# PARAMETERS
# =============================================================================

# K values ​​comparable across both graphs.
# For the cycle, K=24 is the maximum that makes sense (1 node per cluster).
K_VALUES        = [2, 3, 4, 6, 8, 12, 24]
PARTITION_SEEDS = [42, 10, 2024, 99, 7, 31, 88, 200, 314, 17]
VNS_SECONDS_T     = 20
VNS_SECONDS_C = 10
# =============================================================================
# 1. DATA LOADING AND PREPROCESSING
# =============================================================================
print("--- Step 1: Downloading Bike Sharing (UCI id=275) ---")
bike_sharing = fetch_ucirepo(id=275)
X_df = bike_sharing.data.features.copy()
y_df = bike_sharing.data.targets.copy()

hours_raw   = X_df['hr'].values
days_raw    = X_df['weekday'].values
seasons_raw = X_df['season'].values   # 1..4
y_all       = y_df['cnt'].values.flatten().astype(float)

# Features WITH all structural dimensions (one-hot encoded).
# These are identical for both graphs — only the graph changes, not the model features.
base_cols = ['mnth', 'holiday', 'workingday', 'weathersit',
             'temp', 'atemp', 'hum', 'windspeed', 'yr',
             'season', 'weekday', 'hr']
X_proc = X_df[base_cols].copy()
X_with_dims = pd.get_dummies(
    X_proc,
    columns=['season', 'mnth', 'weathersit', 'weekday', 'hr', 'yr'],
    drop_first=True
).values.astype(float)

print(f"  Features with dims : {X_with_dims.shape[1]} columns")
print(f"  Total records      : {len(y_all)}")

# =============================================================================
# 2. GRAPH CONSTRUCTION AND NODE VARIABLES
# =============================================================================
print("\n--- Step 2: Building graphs ---")

# ---- Graph A: 24-hour Cycle ----
H = 24
G_cycle = nx.cycle_graph(H)   # nodes 0..23
pos_cycle = nx.circular_layout(G_cycle)
location_cycle = {i: tuple(pos_cycle[i]) for i in range(H)}
nx.set_node_attributes(G_cycle, location_cycle, 'location')

variables_cycle = {}
for h in range(H):
    mask = (hours_raw == h)
    variables_cycle[h] = {"X": X_with_dims[mask], "y": y_all[mask]}

counts_cycle = [len(variables_cycle[h]['y']) for h in range(H)]
print(f"  Cycle — nodes: {H} | records/node: min={min(counts_cycle)} max={max(counts_cycle)} mean={np.mean(counts_cycle):.0f}")

# ---- Graph B: 3D Torus (4x7x24 = 672 nodes) ----
S, D = 4, 7
G_torus = nx.Graph()
location_torus = {}

for s in range(S):
    for d in range(D):
        for h in range(H):
            node = (s, d, h)
            G_torus.add_node(node)
            G_torus.add_edge(node, (s, d, (h - 1) % H))       # hour cycle
            G_torus.add_edge(node, (s, (d - 1) % D, h))       # day cycle
            G_torus.add_edge(node, ((s - 1) % S, d, h))       # season cycle
            location_torus[node] = (h + s * 30, -d + s * 10)

nx.set_node_attributes(G_torus, location_torus, 'location')

variables_torus = {}
nodes_low_data = 0
for s in range(S):
    for d in range(D):
        for h in range(H):
            mask = (seasons_raw == (s + 1)) & (days_raw == d) & (hours_raw == h)
            node = (s, d, h)
            variables_torus[node] = {"X": X_with_dims[mask], "y": y_all[mask]}
            if mask.sum() < 10:
                nodes_low_data += 1

counts_torus = [len(variables_torus[n]['y']) for n in G_torus.nodes()]
print(f"  Torus — nodes: {len(G_torus.nodes())} | records/node: min={min(counts_torus)} max={max(counts_torus)} mean={np.mean(counts_torus):.0f}")
print(f"  Torus — nodes with <10 records: {nodes_low_data}")

# =============================================================================
# 3. EVALUATION FUNCTIONS
# =============================================================================

def poisson_deviance(y_true, y_pred):
    y_s = np.maximum(y_true, 1e-6)
    p_s = np.maximum(y_pred, 1e-6)
    return 2.0 * np.sum(y_s * np.log(y_s / p_s) - (y_s - p_s))


def test_deviance_mb(env_c2, solution):
    """Test Poisson deviance for MT_model_building, refitting with fit_precise."""
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes = list(data['nodes'])
        if not nodes:
            continue
        X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes
                          if len(env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]]) > 0])
        y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes
                                if len(env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]]) > 0])
        X_te = np.vstack([env_c2.STORAGE_X_TEST[env_c2.n_idx[n]] for n in nodes
                          if len(env_c2.STORAGE_X_TEST[env_c2.n_idx[n]]) > 0])
        y_te = np.concatenate([env_c2.STORAGE_y_TEST[env_c2.n_idx[n]].ravel() for n in nodes
                                if len(env_c2.STORAGE_y_TEST[env_c2.n_idx[n]]) > 0])
        if len(X_tr) == 0 or len(X_te) == 0:
            continue
        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        y_pred = proxy.predict(X_te)
        total_dev += poisson_deviance(y_te, y_pred)
        total_n   += len(y_te)
    return total_dev / total_n if total_n > 0 else float('inf')


def train_deviance_mb(env_c2, solution):
    """Train Poisson deviance for MT_model_building, refitting with fit_precise on train."""
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes = list(data['nodes'])
        if not nodes:
            continue
        X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes
                          if len(env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]]) > 0])
        y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes
                                if len(env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]]) > 0])
        if len(X_tr) == 0:
            continue
        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        y_pred = proxy.predict(X_tr)
        total_dev += poisson_deviance(y_tr, y_pred)
        total_n   += len(y_tr)
    return total_dev / total_n if total_n > 0 else float('inf')


def baseline_global(env_c2):
    """K=1: single model trained on all nodes."""
    nodes = list(env_c2.G.nodes())
    X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes
                      if len(env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]]) > 0])
    y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes
                            if len(env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]]) > 0])
    X_te = np.vstack([env_c2.STORAGE_X_TEST[env_c2.n_idx[n]] for n in nodes
                      if len(env_c2.STORAGE_X_TEST[env_c2.n_idx[n]]) > 0])
    y_te = np.concatenate([env_c2.STORAGE_y_TEST[env_c2.n_idx[n]].ravel() for n in nodes
                            if len(env_c2.STORAGE_y_TEST[env_c2.n_idx[n]]) > 0])
    proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
    proxy.fit_precise(X_tr, y_tr)
    return poisson_deviance(y_te, proxy.predict(X_te)) / len(y_te)


def baseline_local(env_c2):
    """K=N: independent model per node."""
    total_dev, total_n = 0.0, 0
    for n in env_c2.G.nodes():
        idx  = env_c2.n_idx[n]
        X_tr = env_c2.STORAGE_X_TRAIN[idx]
        y_tr = env_c2.STORAGE_y_TRAIN[idx].ravel()
        X_te = env_c2.STORAGE_X_TEST[idx]
        y_te = env_c2.STORAGE_y_TEST[idx].ravel()
        if len(X_tr) < 5 or len(X_te) == 0:
            continue
        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        total_dev += poisson_deviance(y_te, proxy.predict(X_te))
        total_n   += len(y_te)
    return total_dev / total_n if total_n > 0 else float('inf')

# =============================================================================
# 4. MAIN LOOP
# =============================================================================
results = []

print(f"\n Starting experiment ({len(PARTITION_SEEDS)} seeds x {len(K_VALUES)} K values x 2 graphs)\n")

for p_idx, p_seed in enumerate(PARTITION_SEEDS):
    print(f"\n{'='*70}")
    print(f"  SEED {p_idx+1}/{len(PARTITION_SEEDS)}  |  seed={p_seed}")
    print(f"{'='*70}")

    # --- Instantiate environments ---
    proxy_cycle = PoissonRidgeProxy(alpha=1.0)
    proxy_torus = PoissonRidgeProxy(alpha=1.0)

    env_cycle = MT_C2(
        G_cycle, variables_cycle, location_cycle,
        model_proxy=proxy_cycle,
        validation_strategy="train_naive",
        random_state=p_seed
    )
    env_torus = MT_C2(
        G_torus, variables_torus, location_torus,
        model_proxy=proxy_torus,
        validation_strategy="train_naive",
        random_state=p_seed
    )

    # --- Baselines (computed once per seed) ---
    # Both environments use the same total data, so the global baseline
    # should be identical. Computed from env_cycle as reference.
    dev_global  = baseline_global(env_cycle)
    dev_local_c = baseline_local(env_cycle)   # K=24
    dev_local_t = baseline_local(env_torus)   # K=672

    results.append({"seed": p_seed, "K": 1,   "graph": "cycle", "dev_test": dev_global,  "dev_train": None, "method": "Global"})
    results.append({"seed": p_seed, "K": 24,  "graph": "cycle", "dev_test": dev_local_c, "dev_train": None, "method": "Local_cycle"})
    results.append({"seed": p_seed, "K": 672, "graph": "torus", "dev_test": dev_local_t, "dev_train": None, "method": "Local_torus"})

    print(f"  Baselines → Global: {dev_global:.2f} | Local cycle (K=24): {dev_local_c:.2f} | Local torus (K=672): {dev_local_t:.2f}")

    # --- K loop ---
    for k in K_VALUES:
        print(f"\n  --- K={k} ---")

        # ---- (A) MB + Cycle ----
        t0       = time.time()
        init_A   = env_cycle.generate_dfs_cut_initial_solution(k_clusters=k, seed=p_seed)
        sol_A    = env_cycle.VNS(init_A, max_seconds=VNS_SECONDS_C, random_state=p_seed)
        t_A      = time.time() - t0
        dev_A    = test_deviance_mb(env_cycle, sol_A)
        dev_A_tr = train_deviance_mb(env_cycle, sol_A)
        print(f"    (A) MB + Cycle : Test={dev_A:.2f}  Train={dev_A_tr:.2f}  ({t_A:.1f}s)")

        # ---- (B) MB + Torus (DFS init) ----
        t0       = time.time()
        init_B   = env_torus.generate_dfs_cut_initial_solution(k_clusters=k, seed=p_seed)
        sol_B    = env_torus.VNS(init_B, max_seconds=VNS_SECONDS_T, random_state=p_seed)
        t_B      = time.time() - t0
        dev_B    = test_deviance_mb(env_torus, sol_B)
        dev_B_tr = train_deviance_mb(env_torus, sol_B)
        print(f"    (B) MB + Torus : Test={dev_B:.2f}  Train={dev_B_tr:.2f}  ({t_B:.1f}s)")

        results += [
            {"seed": p_seed, "K": k, "graph": "cycle", "dev_test": dev_A,    "dev_train": dev_A_tr, "time": t_A, "method": "VNS_MB_cycle"},
            {"seed": p_seed, "K": k, "graph": "torus",  "dev_test": dev_B,   "dev_train": dev_B_tr, "time": t_B, "method": "VNS_MB_torus"},
        ]

    del env_cycle, env_torus, sol_A, sol_B
    gc.collect()

# =============================================================================
# 5. SAVE RESULTS
# =============================================================================
df_res = pd.DataFrame(results)
df_res.to_csv("exp_cycle_vs_torus_results.csv", index=False)
print("\n Results saved to exp_cycle_vs_torus_results.csv")


    # =============================================================================
    # 6. VISUALIZATIONS (Embedded from graphs_experiment3_3.py)
    # =============================================================================
def plot_full_results():
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    
    df = pd.read_csv("exp_cycle_vs_torus_results.csv")
    
    K_VALUES = [2, 3, 4, 6, 8, 12, 24]
    
    method_style = {
        "VNS_MB_cycle": ("MB CA + 24h Cycle",      "#0072B2", "--", "s"),
        "VNS_MB_torus": ("MB CA + 3D Torus ", "#009E73", "--", "X"),
    }
    
    df_vns = df[df['method'].isin(['VNS_MB_cycle', 'VNS_MB_torus'])]
    
    # Baselines
    mean_global    = df[df['method'] == 'Global']['dev_test'].mean()
    mean_local_cyc = df[df['method'] == 'Local_cycle']['dev_test'].mean()
    mean_local_tor = df[df['method'] == 'Local_torus']['dev_test'].mean()
    
    # =============================================================================
    # SUMMARY TABLE
    # =============================================================================
    print("--- SUMMARY — TEST deviance (means per K) ---")
    piv_test  = df_vns.groupby(['method', 'K'])['dev_test'].mean().unstack('K')
    print(piv_test.round(2).to_string())
    
    print("\n--- SUMMARY — TRAIN deviance (means per K) ---")
    piv_train = df_vns.groupby(['method', 'K'])['dev_train'].mean().unstack('K')
    print(piv_train.round(2).to_string())
    
    # For figures we need long format
    summary_test  = df_vns.groupby(['method', 'K'])['dev_test'].mean().reset_index()
    summary_train = df_vns.groupby(['method', 'K'])['dev_train'].mean().reset_index()
    
    # =============================================================================
    # FIGURE 1 — Mean Test Deviance vs K
    # =============================================================================
    fig, ax = plt.subplots(figsize=(11, 6))
    
    for method, (label, color, ls, marker) in method_style.items():
        sub = summary_test[summary_test['method'] == method].sort_values('K')
        if not sub.empty:
            ax.plot(sub['K'], sub['dev_test'], label=label, color=color,
                    linestyle=ls, marker=marker, linewidth=2, markersize=7)
    
    ax.axhline(mean_global,    color='black',   linestyle=':',  linewidth=1.5, label="Baseline Global (K=1)")
    ax.axhline(mean_local_cyc, color='#D55E00', linestyle='--', linewidth=1.5, label="Baseline Local Cycle (K=24)")
    ax.axhline(mean_local_tor, color='gray',    linestyle='-.', linewidth=1.5, label="Baseline Local Torus (K=672)")
    
    ax.set_xlabel("Number of clusters K", fontsize=12)
    ax.set_ylabel("Mean Test Deviance (Poisson)", fontsize=12)
    ax.set_title("24h Cycle vs 3D Torus — MB with dims\n(10 seeds, mean)", fontsize=13)
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.show()
    
    # =============================================================================
    # FIGURE 2 — Boxplots per K (test deviance)
    # =============================================================================
    vns_methods = ['VNS_MB_cycle', 'VNS_MB_torus']
    colors      = ["#0072B2", "#009E73"]
    box_labels  = ["Cycle", "Torus\n"]
    
    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(16, 5), sharey=False)
    
    for ax, k in zip(axes, K_VALUES):
        data_boxes = [
            df_vns[(df_vns['K'] == k) & (df_vns['method'] == m)]['dev_test'].dropna().values
            for m in vns_methods
        ]
        bp = ax.boxplot(data_boxes, patch_artist=True, widths=0.5,
                        medianprops=dict(color="black", linewidth=2))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax.set_title(f"K={k}", fontsize=11)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(box_labels, fontsize=9)
        if ax == axes[0]:
            ax.set_ylabel("Test Poisson Dev.")
        ax.grid(axis='y', linestyle='--', alpha=0.4)
    
    fig.suptitle("24h Cycle vs 3D Torus — Test Deviance Distribution per K\n(10 seeds, MB with dims)", fontsize=13)
    plt.tight_layout()
    plt.show()
    
    # =============================================================================
    # FIGURE 3 — Relative difference torus vs cycle (test, means)
    # =============================================================================
    piv_test_wide = summary_test.pivot(index='K', columns='method', values='dev_test')
    piv_test_wide['diff_dfs'] = (
        (piv_test_wide['VNS_MB_torus'] - piv_test_wide['VNS_MB_cycle'])
        / piv_test_wide['VNS_MB_cycle'] * 100
    )
    
    x     = np.arange(len(K_VALUES))
    width = 0.4
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, piv_test_wide['diff_dfs'].values, width,
                  color=['#009E73' if v <= 0 else '#E69F00'
                         for v in piv_test_wide['diff_dfs'].values],
                  alpha=0.85, edgecolor='black')
    ax.axhline(0, color='black', linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in K_VALUES])
    ax.set_ylabel("Relative difference (%) vs Cycle", fontsize=11)
    ax.set_title("Does the Torus help?\n(negative = torus better than cycle, mean over seeds)", fontsize=12)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    
    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor='#009E73', alpha=0.85, label='Torus better'),
                      Patch(facecolor='#E69F00', alpha=0.85, label='Cycle better')]
    ax.legend(handles=legend_handles, fontsize=10)
    plt.tight_layout()
    plt.show()
    
    # =============================================================================
    # FIGURE 4 — Train vs Test deviance (overfitting diagnostic)
    # =============================================================================
    piv_train_wide = summary_train.pivot(index='K', columns='method', values='dev_train')
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)  # ← esto falta
    
    for ax, split, piv, title in zip(
        axes,
        ['Train', 'Test'],
        [piv_train_wide, piv_test_wide],
        ['', '']
    ):
        for method, (label, color, ls, marker) in method_style.items():
            if method in piv.columns:
                ax.plot(K_VALUES, piv[method].values, label=label, color=color,
                        linestyle=ls, marker=marker, linewidth=2, markersize=7)
        ax.set_xlabel("Number of clusters K", fontsize=11)
        ax.set_ylabel(f"Mean Poisson Deviance ({split} Set)", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(linestyle="--", alpha=0.35)
    
    axes[0].legend(fontsize=10)
    
    plt.tight_layout()
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_6.pdf"), dpi=300, bbox_inches="tight")
    plt.show()
    
    # =============================================================================
    # FIGURE 5 — Computation time
    # =============================================================================
    time_summary = df_vns.groupby(['method', 'K'])['time'].mean().reset_index()
    
    x = np.arange(len(K_VALUES))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    
    for i, (method, (label, color, ls, marker)) in enumerate(method_style.items()):
        sub = time_summary[time_summary['method'] == method].sort_values('K')
        ax.bar(x + (i - 0.5) * width, sub['time'].values, width,
               label=label, color=color, alpha=0.85, edgecolor='black')
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in K_VALUES])
    ax.set_xlabel("Number of clusters K", fontsize=12)
    ax.set_ylabel("Mean computation time (seconds)", fontsize=12)
    ax.set_title("Computation time: Cycle vs Torus\n(mean over 10 seeds)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()
    plt.show()

plot_full_results()
