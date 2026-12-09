import os
"""
Experiment: 24h Cycle vs 3D Torus — Graph Structure Comparison
===============================================================
Methods:
  (A) VNS_MB_cycle  — MB with dims, graph = 24-hour Cycle
  (B) VNS_MB_torus  — MB with dims, graph = 3D Torus (4x7x24 = 672 nodes)
  - For the cycle,  K=24 is equivalent to the local model (1 node per cluster).
  - For the torus,  K=24 groups on average 28 nodes per cluster.
  The same K lets us ask: given the same number of models,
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

# K values comparable across both graphs, the same as in BikeSharing_cycle.py.
K_VALUES        = [int(k) for k in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2, 3, 4, 6, 8, 12, 16, 20]
RES_NAME        = f"exp_cycle_vs_torus_results_K{sys.argv[1].replace(',', '-')}.csv" if len(sys.argv) > 1 else "exp_cycle_vs_torus_results.csv"
PARTITION_SEEDS = [42, 10, 2024, 99, 7, 31, 88, 200, 314, 17]
VNS_SEEDS       = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # VNS seeds, independent of the data partition
SPLIT           = "temporal"   # "random" (original submission) or "temporal": last 20% of each node (in time) as test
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
    v_seed = VNS_SEEDS[p_idx]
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
        random_state=p_seed, split=SPLIT
    )
    env_torus = MT_C2(
        G_torus, variables_torus, location_torus,
        model_proxy=proxy_torus,
        validation_strategy="train_naive",
        random_state=p_seed, split=SPLIT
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

    print(f"  Baselines: Global: {dev_global:.2f} | Local cycle (K=24): {dev_local_c:.2f} | Local torus (K=672): {dev_local_t:.2f}")

    # --- K loop ---
    for k in K_VALUES:
        print(f"\n  --- K={k} ---")

        # ---- (A) MB + Cycle ----
        t0       = time.time()
        init_A   = env_cycle.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_A    = env_cycle.VNS(init_A, max_seconds=VNS_SECONDS_C, random_state=v_seed)
        t_A      = time.time() - t0
        dev_A    = test_deviance_mb(env_cycle, sol_A)
        dev_A_tr = train_deviance_mb(env_cycle, sol_A)
        print(f"    (A) MB + Cycle : Test={dev_A:.2f}  Train={dev_A_tr:.2f}  ({t_A:.1f}s)")

        # ---- (B) MB + Torus (DFS init) ----
        t0       = time.time()
        init_B   = env_torus.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_B    = env_torus.VNS(init_B, max_seconds=VNS_SECONDS_T, random_state=v_seed)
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
df_res.to_csv(RES_NAME, index=False)
print(f"\n Results saved to {RES_NAME}")
if len(sys.argv) > 1:   # partial runs over a few values of K are not plotted
    sys.exit()


    # =============================================================================
    # 6. VISUALIZATION
    # =============================================================================
def plot_full_results(df_vns, fname):
    """Training and test deviance of MB CA on the two graphs: a single run, or the mean over the runs with their
    minimum and maximum as error bars."""
    K_VALUES = [2, 3, 4, 6, 8, 12, 16, 20]

    method_style = {
        "VNS_MB_cycle": ("MB CA + 24h Cycle",      "#0072B2", "--", "s"),
        "VNS_MB_torus": ("MB CA + 3D Torus ", "#009E73", "--", "X"),
    }

    # =============================================================================
    # SUMMARY TABLE
    # =============================================================================
    print(f"--- {fname}: TEST deviance (means per K) ---")
    piv_test  = df_vns.groupby(['method', 'K'])['dev_test'].mean().unstack('K')
    print(piv_test.round(2).to_string())

    print(f"\n--- {fname}: TRAIN deviance (means per K) ---")
    piv_train = df_vns.groupby(['method', 'K'])['dev_train'].mean().unstack('K')
    print(piv_train.round(2).to_string())

    # =============================================================================
    # Train vs Test deviance
    # =============================================================================
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, split, col, piv in zip(axes, ['Train', 'Test'], ['dev_train', 'dev_test'], [piv_train, piv_test]):
        lo = df_vns.groupby(['method', 'K'])[col].min().unstack('K')
        hi = df_vns.groupby(['method', 'K'])[col].max().unstack('K')
        for method, (label, color, ls, marker) in method_style.items():
            if method in piv.index:
                m = piv.loc[method, K_VALUES].values
                err = None
                if df_vns['seed'].nunique() > 1:
                    err = [m - lo.loc[method, K_VALUES].values, hi.loc[method, K_VALUES].values - m]
                ax.errorbar(K_VALUES, m, yerr=err, label=label, color=color, linestyle=ls, marker=marker,
                            linewidth=2, markersize=7, capsize=3, elinewidth=1)
        ax.set_xticks(range(2, max(K_VALUES) + 1, 2))
        ax.set_xlabel("Number of clusters K", fontsize=11)
        ax.set_ylabel(f"Mean Poisson Deviance ({split} Set)", fontsize=11)
        ax.grid(linestyle="--", alpha=0.35)

    axes[0].legend(fontsize=10)

    plt.tight_layout()
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", fname), dpi=300, bbox_inches="tight")
    plt.close()


# first run (main text) and the 10 runs (Supplementary Material)
df = pd.read_csv("exp_cycle_vs_torus_results.csv")
df_vns = df[df['method'].isin(['VNS_MB_cycle', 'VNS_MB_torus'])]
plot_full_results(df_vns[df_vns['seed'] == PARTITION_SEEDS[0]], "exp3_6.pdf")
plot_full_results(df_vns, "exp3_6_seeds.pdf")
