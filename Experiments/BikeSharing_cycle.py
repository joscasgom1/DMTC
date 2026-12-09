import os
"""
Experiment: 24-Hour Cycle - Bike Sharing
=========================================
Graph: Cycle of 24 nodes (hours 0-23)
Each node h: all dataset records where hr == h
We compare 3 methods:
  (A) MT_model_selection CB
  (B) MT_model_building  CB
  (C) MT_model_building  CA
+ Their optimal DP variants to measure the optimality gap.
+ Global (K=1) and Local (K=24) baselines to anchor the scale.
"""

import numpy as np
import pandas as pd
import gc
import networkx as nx
import matplotlib.pyplot as plt
import time
import warnings
from sklearn.base import clone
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

from C1.MT_model_selection import MT_model_selection as MT_C1, SpatialDP_model_selection
from C2.MT_model_building import MT_model_building as MT_C2, SpatialDP_model_building
from C2.model_proxies import PoissonRidgeProxy

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split



# =============================================================================
# MODEL OF MS: alpha chosen on a validation split
# =============================================================================

class PoissonRidgeCV(BaseEstimator, RegressorMixin):
    """sklearn-compatible wrapper for MT_C1: searches for optimal alpha in fit()."""
    
    def __init__(self, alpha_grid=None):
        self.alpha_grid = alpha_grid or [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
        self.best_alpha_ = None
        self.model_ = None

    def fit(self, X, y):
        if len(X) < 20:
            # too few observations: largest alpha of the grid
            self.best_alpha_ = max(self.alpha_grid)
            self.model_ = make_pipeline(StandardScaler(),
                                        PoissonRegressor(alpha=self.best_alpha_))
            self.model_.fit(X, np.maximum(y, 0))
            return self

        X_t, X_v, y_t, y_v = train_test_split(X, y, test_size=0.2, random_state=42)
        best_cost, best_alpha = float('inf'), self.alpha_grid[0]

        for a in self.alpha_grid:
            m = make_pipeline(StandardScaler(), PoissonRegressor(alpha=a, max_iter=300))
            m.fit(X_t, np.maximum(y_t, 0))
            preds = np.maximum(m.predict(X_v), 1e-6)
            y_s = np.maximum(y_v, 1e-6)
            cost = 2 * np.sum(y_s * np.log(y_s / preds) - (y_s - preds))
            if cost < best_cost:
                best_cost, best_alpha = cost, a

        self.best_alpha_ = best_alpha
        self.model_ = make_pipeline(StandardScaler(),
                                    PoissonRegressor(alpha=best_alpha, max_iter=500))
        self.model_.fit(X, np.maximum(y, 0))
        return self

    def predict(self, X):
        return self.model_.predict(X)

# =============================================================================
# PARAMETERS
# =============================================================================

K_VALUES        = [int(k) for k in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2, 3, 4, 6, 8, 12, 16, 20]   # 2-12 for the comparison with the DP
RES_NAME        = f"exp_ciclo24_results_K{sys.argv[1].replace(',', '-')}.csv" if len(sys.argv) > 1 else "exp_ciclo24_results.csv"
PARTITION_SEEDS = [42, 10, 2024, 99, 7, 31, 88, 200, 314, 17]
VNS_SEEDS       = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # VNS seeds, independent of the data partition
SPLIT           = "temporal"   # "random" (original submission) or "temporal": last 20% of each node (in time) as test
VNS_SECONDS     = 10   # the 24-node cycle is small

# =============================================================================
# 1. LOAD AND PREPROCESS BIKE SHARING
# =============================================================================
print("--- Step 1: Loading Bike Sharing (UCI id=275) ---")
bike_sharing = fetch_ucirepo(id=275)
X_df = bike_sharing.data.features.copy()
y_df = bike_sharing.data.targets.copy()

hours_raw = X_df['hr'].values

# ---- Features WITHOUT hour ----
# The hour is the graph structure, no need to include it as a feature
base_cols_no_hr = ['season', 'mnth', 'holiday', 'workingday',
                   'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'weekday', 'yr']

X_proc_no_hr = X_df[base_cols_no_hr].copy()
X_no_hr = pd.get_dummies(
    X_proc_no_hr,
    columns=['season', 'mnth', 'weathersit', 'weekday', 'yr'],
    drop_first=True
).values.astype(float)

# ---- Features WITH hour (one-hot) ----
# MB CA
base_cols_with_hr = base_cols_no_hr + ['hr']
X_proc_with_hr = X_df[base_cols_with_hr].copy()
X_with_hr = pd.get_dummies(
    X_proc_with_hr,
    columns=['season', 'mnth', 'weathersit', 'weekday', 'yr', 'hr'],
    drop_first=True
).values.astype(float)

y_all = y_df['cnt'].values.flatten().astype(float)

print(f"  Features WITHOUT hour : {X_no_hr.shape[1]} columns")
print(f"  Features WITH hour    : {X_with_hr.shape[1]} columns")
print(f"  Total records         : {len(y_all)}")

# =============================================================================
# 2. GRAPH CONSTRUCTION AND VARIABLES (24-HOUR CYCLE)
# =============================================================================
print("\n--- Step 2: Building 24-hour Cycle ---")

H = 24
G = nx.cycle_graph(H)   # Nodes 0..23, edges (h, h+1 mod 24)

pos_dict     = nx.circular_layout(G)
location_info = {i: tuple(pos_dict[i]) for i in range(H)}
nx.set_node_attributes(G, location_info, 'location')

# Build two versions of 'variables': with and without hour as a feature
variables_no_hr   = {}
variables_with_hr = {}

for h in range(H):
    mask = (hours_raw == h)
    variables_no_hr[h] = {
        "X": X_no_hr[mask],
        "y": y_all[mask],
    }
    variables_with_hr[h] = {
        "X": X_with_hr[mask],
        "y": y_all[mask],
    }
    G.nodes[h]['pos'] = location_info[h]

counts = [len(variables_no_hr[h]['y']) for h in range(H)]
print(f"  Records per node: min={min(counts)}, max={max(counts)}, mean={np.mean(counts):.0f}")

# =============================================================================
# 3. TEST EVALUATION FUNCTIONS
# =============================================================================

def poisson_deviance(y_true, y_pred):
    y_s = np.maximum(y_true, 1e-6)
    p_s = np.maximum(y_pred, 1e-6)
    return 2 * np.sum(y_s * np.log(y_s / p_s) - (y_s - p_s))

def test_mse_global(env_c2, solution):
    """External test Poisson Dev. for MT_model_building."""
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes = list(data['nodes'])
        if not nodes:
            continue
        X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes])
        y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes])
        X_te = np.vstack([env_c2.STORAGE_X_TEST[env_c2.n_idx[n]] for n in nodes])
        y_te = np.concatenate([env_c2.STORAGE_y_TEST[env_c2.n_idx[n]].ravel() for n in nodes])

        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        y_pred = proxy.predict(X_te)
        total_dev += poisson_deviance(y_te, y_pred)
        total_n  += len(y_te)
    return total_dev / total_n if total_n > 0 else float('inf')


def test_mse_multitask(env_c1, solution):
    """External test Poisson Dev. for MT_model_selection"""
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes       = list(data['nodes'])
        center_node = data['model']
        center_idx  = env_c1.n_idx[center_node]

        model = clone(env_c1.GLOBAL_MODELS[center_idx])
        model.fit(env_c1.GLOBAL_X[center_idx], env_c1.GLOBAL_y[center_idx])

        for n in nodes:
            idx    = env_c1.n_idx[n]
            X_te   = env_c1.TEST_X[idx]
            y_te   = env_c1.TEST_y[idx]
            if X_te is None or len(X_te) == 0:
                continue
            y_pred = model.predict(X_te)
            total_dev += poisson_deviance(y_te, y_pred)
            total_n  += len(y_te)
    return total_dev / total_n if total_n > 0 else float('inf')


def baseline_global_mse(env_c2):
    """K=1: a single model trained on all nodes."""
    nodes = list(env_c2.G.nodes())
    X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes])
    y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes])
    X_te = np.vstack([env_c2.STORAGE_X_TEST[env_c2.n_idx[n]] for n in nodes])
    y_te = np.concatenate([env_c2.STORAGE_y_TEST[env_c2.n_idx[n]].ravel() for n in nodes])
    proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
    proxy.fit_precise(X_tr, y_tr)
    y_pred = proxy.predict(X_te)
    return poisson_deviance(y_te, y_pred) / len(y_te)


def baseline_local_mse(env_c2):
    """K=24: independent model per node."""
    total_dev, total_n = 0.0, 0
    for n in env_c2.G.nodes():
        idx  = env_c2.n_idx[n]
        X_tr = env_c2.STORAGE_X_TRAIN[idx]
        y_tr = env_c2.STORAGE_y_TRAIN[idx].ravel()
        X_te = env_c2.STORAGE_X_TEST[idx]
        y_te = env_c2.STORAGE_y_TEST[idx].ravel()
        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        y_pred = proxy.predict(X_te)
        total_dev += poisson_deviance(y_te, y_pred)
        total_n  += len(y_te)
    return total_dev / total_n if total_n > 0 else float('inf')

def train_mse_global(env_c2, solution):
    """Train Poisson Dev. for MT_model_building."""
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes = list(data['nodes'])
        if not nodes:
            continue
        X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes])
        y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes])
        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        y_pred = proxy.predict(X_tr)
        total_dev += poisson_deviance(y_tr, y_pred)
        total_n  += len(y_tr)
    return total_dev / total_n if total_n > 0 else float('inf')


def train_mse_multitask(env_c1, solution):
    """Train Poisson Dev. for MT_model_selection."""
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes       = list(data['nodes'])
        center_node = data['model']
        center_idx  = env_c1.n_idx[center_node]

        model = clone(env_c1.GLOBAL_MODELS[center_idx])
        model.fit(env_c1.GLOBAL_X[center_idx], env_c1.GLOBAL_y[center_idx])

        for n in nodes:
            idx  = env_c1.n_idx[n]
            X_tr = env_c1.GLOBAL_X[idx]
            y_tr = env_c1.GLOBAL_y[idx]
            if X_tr is None or len(X_tr) == 0:
                continue
            y_pred = model.predict(X_tr)
            total_dev += poisson_deviance(y_tr, y_pred)
            total_n  += len(y_tr)
    return total_dev / total_n if total_n > 0 else float('inf')

# =============================================================================
# 4. MAIN LOOP
# =============================================================================

def make_envs(p_seed):
    # (A) model selection without hour, (B) model building without hour, (C) model building with hour
    lin_ref_h = PoissonRidgeCV(alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
    env_A = MT_C1(G, variables_no_hr, location_info,
                  model=lin_ref_h, test_size=0.2, random_state=p_seed, split=SPLIT, loss='deviance_poisson')
    env_B = MT_C2(G, variables_no_hr, location_info,
                  model_proxy=PoissonRidgeProxy(alpha=1.0),
                  validation_strategy="train_naive",
                  random_state=p_seed, split=SPLIT)
    env_C = MT_C2(G, variables_with_hr, location_info,
                  model_proxy=PoissonRidgeProxy(alpha=1.0),
                  validation_strategy="train_naive",
                  random_state=p_seed, split=SPLIT)
    return env_A, env_B, env_C

results = []

# ------------------------------------------------------------------
# Baselines and DP, computed once: the temporal split does not depend on the partition seed,
# so all the runs have the same training and test data
# ------------------------------------------------------------------
env_A, env_B, env_C = make_envs(PARTITION_SEEDS[0])

mse_global_B = baseline_global_mse(env_B)
mse_global_C = baseline_global_mse(env_C)
mse_local_B  = baseline_local_mse(env_B)
mse_local_C  = baseline_local_mse(env_C)
print(f"  Baselines: Global without/with hour: {mse_global_B:.2f} / {mse_global_C:.2f} "
      f"| Local: {mse_local_B:.2f} / {mse_local_C:.2f}")

# the costs of MB are computed with fit_precise, as the final models, so that the DP gives the
# exact optimum of the reported training deviance
print("  Pre-computing DPs...", end=" ", flush=True)
t0 = time.time()
dp_A = SpatialDP_model_selection(env_A)
dp_A.validate_and_order()
dp_A.precompute_costs()
t_dp_A = time.time() - t0

t0 = time.time()
dp_B = SpatialDP_model_building(env_B)
dp_B.validate_and_order()
dp_B.precompute_test_costs(use_precise=True)
t_dp_B = time.time() - t0

t0 = time.time()
dp_C = SpatialDP_model_building(env_C)
dp_C.validate_and_order()
dp_C.precompute_test_costs(use_precise=True)
t_dp_C = time.time() - t0

print(f"A={t_dp_A:.1f}s  B={t_dp_B:.1f}s  C={t_dp_C:.1f}s")

dp_rows = {}
for k in K_VALUES:
    t0 = time.time()
    sol_dp_A = dp_A.solve(k_clusters=k)
    t_solve_A = time.time() - t0
    t0 = time.time()
    sol_dp_B, _ = dp_B.solve(k_clusters=k)
    t_solve_B = time.time() - t0
    t0 = time.time()
    sol_dp_C, _ = dp_C.solve(k_clusters=k)
    t_solve_C = time.time() - t0
    dp_rows[k] = [
        {"method": "DP_multitask_no_hr", "Poisson Dev.": test_mse_multitask(env_A, sol_dp_A) if sol_dp_A else float('nan'),
         "train_dev": train_mse_multitask(env_A, sol_dp_A) if sol_dp_A else float('nan'),
         "time": t_dp_A + t_solve_A, "time_precompute": t_dp_A, "time_solve": t_solve_A},
        {"method": "DP_global_no_hr", "Poisson Dev.": test_mse_global(env_B, sol_dp_B) if sol_dp_B else float('nan'),
         "train_dev": train_mse_global(env_B, sol_dp_B) if sol_dp_B else float('nan'),
         "time": t_dp_B + t_solve_B, "time_precompute": t_dp_B, "time_solve": t_solve_B},
        {"method": "DP_global_with_hr", "Poisson Dev.": test_mse_global(env_C, sol_dp_C) if sol_dp_C else float('nan'),
         "train_dev": train_mse_global(env_C, sol_dp_C) if sol_dp_C else float('nan'),
         "time": t_dp_C + t_solve_C, "time_precompute": t_dp_C, "time_solve": t_solve_C}]
    print(f"  DP K={k}: " + "  ".join(f"{r['method']} train={r['train_dev']:.4f} test={r['Poisson Dev.']:.4f}" for r in dp_rows[k]))

del env_A, env_B, env_C, dp_A, dp_B, dp_C
gc.collect()

# ------------------------------------------------------------------
# VNS: one run per seed, with new environments
# ------------------------------------------------------------------
print(f"\n Starting experiment ({len(PARTITION_SEEDS)} seeds × {len(K_VALUES)} K values × 3 methods)\n")

for p_idx, p_seed in enumerate(PARTITION_SEEDS):
    v_seed = VNS_SEEDS[p_idx]
    print(f"\n{'='*65}")
    print(f"  RUN {p_idx+1}/{len(PARTITION_SEEDS)}  |  partition seed={p_seed}  VNS seed={v_seed}")
    print(f"{'='*65}")

    env_A, env_B, env_C = make_envs(p_seed)

    results.append({"seed": p_seed, "K": 1,  "method": "Global_no_hr",   "mse": mse_global_B})
    results.append({"seed": p_seed, "K": 1,  "method": "Global_with_hr",  "mse": mse_global_C})
    results.append({"seed": p_seed, "K": 24, "method": "Local_no_hr",     "mse": mse_local_B})
    results.append({"seed": p_seed, "K": 24, "method": "Local_with_hr",   "mse": mse_local_C})

    for k in K_VALUES:
        print(f"\n  --- K={k} ---")
        dp_A_row, dp_B_row, dp_C_row = dp_rows[k]

        t0 = time.time()
        init_A    = env_A.generate_dfs_cut_initial_solution(k, seed=v_seed)
        sol_vns_A = env_A.VNS(init_A, max_seconds=VNS_SECONDS, report_test=False, random_state=v_seed)
        t_vns_A   = time.time() - t0

        t0 = time.time()
        init_B    = env_B.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_vns_B = env_B.VNS(init_B, max_seconds=VNS_SECONDS, random_state=v_seed)
        t_vns_B   = time.time() - t0

        t0 = time.time()
        init_C    = env_C.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_vns_C = env_C.VNS(init_C, max_seconds=VNS_SECONDS, random_state=v_seed)
        t_vns_C   = time.time() - t0

        vns_rows = [
            {"method": "VNS_multitask_no_hr", "Poisson Dev.": test_mse_multitask(env_A, sol_vns_A),
             "train_dev": train_mse_multitask(env_A, sol_vns_A), "time": t_vns_A},
            {"method": "VNS_global_no_hr", "Poisson Dev.": test_mse_global(env_B, sol_vns_B),
             "train_dev": train_mse_global(env_B, sol_vns_B), "time": t_vns_B},
            {"method": "VNS_global_with_hr", "Poisson Dev.": test_mse_global(env_C, sol_vns_C),
             "train_dev": train_mse_global(env_C, sol_vns_C), "time": t_vns_C}]

        for dp, vns in zip((dp_A_row, dp_B_row, dp_C_row), vns_rows):
            vns["gap"]       = (vns["Poisson Dev."] - dp["Poisson Dev."]) / dp["Poisson Dev."] * 100
            vns["gap_train"] = (vns["train_dev"] - dp["train_dev"]) / dp["train_dev"] * 100
            print(f"    {vns['method']:<20} test={vns['Poisson Dev.']:.2f}  ({vns['time']:.1f}s)  "
                  f"gap={vns['gap']:.2f}%  gap train={vns['gap_train']:.2f}%")
            results.append({"seed": p_seed, "K": k, **dp, "gap": float('nan'), "gap_train": float('nan')})
            results.append({"seed": p_seed, "K": k, **vns, "time_precompute": 0.0, "time_solve": vns["time"]})

    del env_A, env_B, env_C, sol_vns_A, sol_vns_B, sol_vns_C
    gc.collect()

# =============================================================================
# 5. SAVE AND SUMMARY
# =============================================================================
df_res = pd.DataFrame(results)
df_res.to_csv(RES_NAME, index=False)
print(f"\nResults saved to {RES_NAME}")
if len(sys.argv) > 1:   # partial runs over a few values of K are not plotted
    sys.exit()


    # =============================================================================
    # 6. COMPUTATION TIMES OF THE VNS AND THE DP
    # =============================================================================
def plot_times():
    df = pd.read_csv("exp_ciclo24_results.csv")
    
    K_VALUES = [2, 3, 4, 6, 8, 12, 16, 20]
    
    df_k = df[df['K'].isin(K_VALUES)]
    x = np.arange(len(K_VALUES))
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    titles = ["MS CB", "MB CB", "MB CA"]
    
    dp_vns_pairs = [
        ("DP_multitask_no_hr", "VNS_multitask_no_hr", "#1f4e79", "#0072B2"),
        ("DP_global_no_hr",    "VNS_global_no_hr",    "#7b2d00", "#E69F00"),
        ("DP_global_with_hr",  "VNS_global_with_hr",  "#145A32", "#CC79A7"),
    ]
    
    c_vns_solve = "#E69F00"
    c_dp_precomp = "#56B4E9"
    c_dp_solve = "#009E73"
    c_dp_total = "#0072B2"
    
    for ax, (dp_m, vns_m, _, _), title in zip(axes, dp_vns_pairs, titles):
        dp_data  = df_k[df_k['method'] == dp_m].groupby('K')[['time_precompute', 'time_solve']].mean().reindex(K_VALUES)
        vns_data = df_k[df_k['method'] == vns_m].groupby('K')['time'].mean().reindex(K_VALUES)
    
        dp_total = dp_data['time_precompute'] + dp_data['time_solve']
    
        ax.plot(x, vns_data.values, label='VNS — solving', color=c_vns_solve, linestyle='--', marker='s', linewidth=2)
        ax.plot(x, dp_data['time_precompute'].values, label='DP — precomputation', color=c_dp_precomp, linestyle=':', marker='x', linewidth=2)
        ax.plot(x, dp_data['time_solve'].values, label='DP — solving', color=c_dp_solve, linestyle='-', marker='o', linewidth=2)
        ax.plot(x, dp_total.values, label='DP — total', color=c_dp_total, linestyle='-.', marker='D', linewidth=2)
    
        ax.set_xticks(x)
        ax.set_xticklabels(K_VALUES)
        ax.set_xlabel("Number of clusters K", fontsize=11)
        ax.set_title(title, fontsize=12)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        ax.legend(fontsize=8, loc='best')
        if ax == axes[0]:
            ax.set_ylabel("Time (seconds)", fontsize=11)
    
    plt.tight_layout()
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_times.pdf"), dpi=300, bbox_inches="tight")
    plt.show()

plot_times()
