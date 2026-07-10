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
from sklearn.linear_model import Ridge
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
from C2.model_proxies import LinearProxy, PoissonRidgeProxy

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split



# =============================================================================
# MODEL FOR CHALLENGE 1
# =============================================================================

class PoissonRidgeCV(BaseEstimator, RegressorMixin):
    """sklearn-compatible wrapper for MT_C1: searches for optimal alpha in fit()."""
    
    def __init__(self, alpha_grid=None):
        self.alpha_grid = alpha_grid or [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
        self.best_alpha_ = None
        self.model_ = None

    def fit(self, X, y):
        if len(X) < 20:
            # Too few data points → use high alpha directly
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

K_VALUES        = [2, 3, 4, 6, 8, 12]   # Natural dividers of 24 → cleaner
PARTITION_SEEDS = [42, 10, 2024, 99, 7, 31, 88, 200, 314, 17]
VNS_SECONDS     = 10   # The 24-node cycle is small, 30s is more than enough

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
# For method C, which explicitly includes the hour as a feature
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

results = []

print(f"\n Starting experiment ({len(PARTITION_SEEDS)} seeds × {len(K_VALUES)} K values × 3 methods)\n")

for p_idx, p_seed in enumerate(PARTITION_SEEDS):
    print(f"\n{'='*65}")
    print(f"  PARTITION {p_idx+1}/{len(PARTITION_SEEDS)}  |  seed={p_seed}")
    print(f"{'='*65}")

    # ------------------------------------------------------------------
    # Instantiate the 3 environments with the same partition seed
    # ------------------------------------------------------------------

    # (A) Model selection — without hour
    lin_ref_h = PoissonRidgeCV(alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
    

    # (B) Model building — without hour
    proxy_no_hr = PoissonRidgeProxy(alpha=1.0)
    env_B = MT_C2(G, variables_no_hr, location_info,
                  model_proxy=proxy_no_hr,
                  validation_strategy="train_naive",
                  random_state=p_seed)

    # (C) Model — with hour
    proxy_with_hr = PoissonRidgeProxy(alpha=1.0)
    env_C = MT_C2(G, variables_with_hr, location_info,
                  model_proxy=proxy_with_hr,
                  validation_strategy="train_naive",
                  random_state=p_seed)

    # ------------------------------------------------------------------
    # Baselines (K=1 and K=24) — computed once per seed
    # ------------------------------------------------------------------
    mse_global_B = baseline_global_mse(env_B)
    mse_global_C = baseline_global_mse(env_C)
    mse_local_B  = baseline_local_mse(env_B)
    mse_local_C  = baseline_local_mse(env_C)

    results.append({"seed": p_seed, "K": 1,  "method": "Global_no_hr",   "mse": mse_global_B})
    results.append({"seed": p_seed, "K": 1,  "method": "Global_with_hr",  "mse": mse_global_C})
    results.append({"seed": p_seed, "K": 24, "method": "Local_no_hr",     "mse": mse_local_B})
    results.append({"seed": p_seed, "K": 24, "method": "Local_with_hr",   "mse": mse_local_C})

    print(f"  Baselines → Global without/with hour: {mse_global_B:.2f} / {mse_global_C:.2f} "
          f"| Local: {mse_local_B:.2f} / {mse_local_C:.2f}")

    # ------------------------------------------------------------------
    # DP pre-computation (once per seed)
    # ------------------------------------------------------------------
    print("  Pre-computing DPs...", end=" ", flush=True)
    t0 = time.time()
    env_A = MT_C1(G, variables_no_hr, location_info,
                    model=lin_ref_h, test_size=0.2, random_state=p_seed, loss='deviance_poisson')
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

    # ------------------------------------------------------------------
    # Loop over K values
    # ------------------------------------------------------------------
    for k in K_VALUES:
        print(f"\n  --- K={k} ---")
        row = {"seed": p_seed, "K": k}

        # ---- (A) DP MT model selection ----
        t0 = time.time()
        sol_dp_A = dp_A.solve(k_clusters=k)
        t_dp_solve_A = time.time() - t0
        mse_dp_A = test_mse_multitask(env_A, sol_dp_A) if sol_dp_A else float('nan')
        print(f"    DP  MT model selection  (no hr) MSE={mse_dp_A:.2f}  ({t_dp_A+t_dp_solve_A:.1f}s total)")

        # ---- (A) VNS MT model selection ----
        t0 = time.time()
        init_A     = env_A.generate_dfs_cut_initial_solution(k, seed=p_seed)
        sol_vns_A  = env_A.VNS(init_A, max_seconds=VNS_SECONDS,
                                report_test=False, random_state=p_seed)
        t_vns_A = time.time() - t0
        mse_vns_A = test_mse_multitask(env_A, sol_vns_A)
        gap_A = (mse_vns_A - mse_dp_A) / mse_dp_A * 100 if mse_dp_A > 0 else float('nan')
        print(f"    MT model building  (no hr) Poisson Dev.={mse_vns_A:.2f}  ({t_vns_A:.1f}s)  gap={gap_A:.2f}%")

        # ---- (B) DP MT model building — without hour ----
        t0 = time.time()
        sol_dp_B, _ = dp_B.solve(k_clusters=k)
        t_dp_solve_B = time.time() - t0
        mse_dp_B = test_mse_global(env_B, sol_dp_B) if sol_dp_B else float('nan')
        print(f"    DP  MT model building     (no hr) ={mse_dp_B:.2f}  ({t_dp_B+t_dp_solve_B:.1f}s total)")

        # ---- (B) MT model building — without hour ----
        t0 = time.time()
        init_B     = env_B.generate_dfs_cut_initial_solution(k_clusters=k, seed=p_seed)
        sol_vns_B  = env_B.VNS(init_B, max_seconds=VNS_SECONDS, random_state=p_seed)
        t_vns_B = time.time() - t0
        mse_vns_B = test_mse_global(env_B, sol_vns_B)
        gap_B = (mse_vns_B - mse_dp_B) / mse_dp_B * 100 if mse_dp_B > 0 else float('nan')
        print(f"    MT model building     (no hr) Poisson Dev.={mse_vns_B:.2f}  ({t_vns_B:.1f}s)  gap={gap_B:.2f}%")

        # ---- (C) DP MT model building — with hour ----
        t0 = time.time()
        sol_dp_C, _ = dp_C.solve(k_clusters=k)
        t_dp_solve_C = time.time() - t0
        mse_dp_C = test_mse_global(env_C, sol_dp_C) if sol_dp_C else float('nan')
        print(f"    DP  Global     (with hr) Poisson Dev.={mse_dp_C:.2f}  ({t_dp_C+t_dp_solve_C:.1f}s total)")

        # ---- (C) MT model building — with hour ----
        t0 = time.time()
        init_C     = env_C.generate_dfs_cut_initial_solution(k_clusters=k, seed=p_seed)
        sol_vns_C  = env_C.VNS(init_C, max_seconds=VNS_SECONDS, random_state=p_seed)
        t_vns_C = time.time() - t0
        mse_vns_C = test_mse_global(env_C, sol_vns_C)
        gap_C = (mse_vns_C - mse_dp_C) / mse_dp_C * 100 if mse_dp_C > 0 else float('nan')
        print(f"    MT model building     (with hr) Poisson Dev.={mse_vns_C:.2f}  ({t_vns_C:.1f}s)  gap={gap_C:.2f}%")

        # Train deviances
        train_dp_A  = train_mse_multitask(env_A, sol_dp_A)  if sol_dp_A  else float('nan')
        train_vns_A = train_mse_multitask(env_A, sol_vns_A)
        train_dp_B  = train_mse_global(env_B, sol_dp_B)     if sol_dp_B  else float('nan')
        train_vns_B = train_mse_global(env_B, sol_vns_B)
        train_dp_C  = train_mse_global(env_C, sol_dp_C)     if sol_dp_C  else float('nan')
        train_vns_C = train_mse_global(env_C, sol_vns_C)

        # Train gaps
        gap_train_A = (train_vns_A - train_dp_A) / train_dp_A * 100 if train_dp_A > 0 else float('nan')
        gap_train_B = (train_vns_B - train_dp_B) / train_dp_B * 100 if train_dp_B > 0 else float('nan')
        gap_train_C = (train_vns_C - train_dp_C) / train_dp_C * 100 if train_dp_C > 0 else float('nan')

        results += [
            {"seed": p_seed, "K": k, "method": "DP_multitask_no_hr",  "Poisson Dev.": mse_dp_A,  "train_dev": train_dp_A,  "gap": float('nan'), "gap_train": float('nan'), "time": t_dp_A + t_dp_solve_A, "time_precompute": t_dp_A,  "time_solve": t_dp_solve_A},
            {"seed": p_seed, "K": k, "method": "VNS_multitask_no_hr", "Poisson Dev.": mse_vns_A, "train_dev": train_vns_A, "gap": gap_A,        "gap_train": gap_train_A,  "time": t_vns_A,               "time_precompute": 0.0,      "time_solve": t_vns_A},
            {"seed": p_seed, "K": k, "method": "DP_global_no_hr",     "Poisson Dev.": mse_dp_B,  "train_dev": train_dp_B,  "gap": float('nan'), "gap_train": float('nan'), "time": t_dp_B + t_dp_solve_B, "time_precompute": t_dp_B,  "time_solve": t_dp_solve_B},
            {"seed": p_seed, "K": k, "method": "VNS_global_no_hr",    "Poisson Dev.": mse_vns_B, "train_dev": train_vns_B, "gap": gap_B,        "gap_train": gap_train_B,  "time": t_vns_B,               "time_precompute": 0.0,      "time_solve": t_vns_B},
            {"seed": p_seed, "K": k, "method": "DP_global_with_hr",   "Poisson Dev.": mse_dp_C,  "train_dev": train_dp_C,  "gap": float('nan'), "gap_train": float('nan'), "time": t_dp_C + t_dp_solve_C, "time_precompute": t_dp_C,  "time_solve": t_dp_solve_C},
            {"seed": p_seed, "K": k, "method": "VNS_global_with_hr",  "Poisson Dev.": mse_vns_C, "train_dev": train_vns_C, "gap": gap_C,        "gap_train": gap_train_C,  "time": t_vns_C,               "time_precompute": 0.0,      "time_solve": t_vns_C},
        ]

    del env_A, env_B, env_C, dp_A, dp_B, dp_C
    del sol_dp_A, sol_vns_A, sol_dp_B, sol_vns_B, sol_dp_C, sol_vns_C
    gc.collect()

# =============================================================================
# 5. SAVE AND SUMMARY
# =============================================================================
df_res = pd.DataFrame(results)
df_res.to_csv("exp_ciclo24_results.csv", index=False)
print("\nResults saved to exp_ciclo24_results.csv")


    # =============================================================================
    # 6. VISUALIZATIONS (Embedded from graphs_experiment3_1.py)
    # =============================================================================
def plot_full_results():
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    
    df = pd.read_csv("exp_ciclo24_results.csv")
    
    K_VALUES = [2, 3, 4, 6, 8, 12]
    
    method_style = {
        "DP_multitask_no_hr":  ("DP MS CB",   "#1f4e79", "-",  "o"),
        "VNS_multitask_no_hr": ("MS CB",      "#0072B2", "--", "s"),
        "DP_global_no_hr":     ("DP MB CB",   "#7b2d00", "-",  "^"),
        "VNS_global_no_hr":    ("MB CB",      "#E69F00", "--", "D"),
        "DP_global_with_hr":   ("DP MB CA", "#145A32", "-",  "P"),
        "VNS_global_with_hr":  ("MB CA",    "#CC79A7", "--", "X"),
    }
    
    df_vns_dp = df[df['K'].isin(K_VALUES)]
    
    # Baselines
    # Baselines — están en la columna 'mse', no en 'Poisson Dev.'
    mean_global_no_hr   = df[df['method'] == 'Global_no_hr']['mse'].mean()
    mean_global_with_hr = df[df['method'] == 'Global_with_hr']['mse'].mean()
    mean_local_no_hr    = df[df['method'] == 'Local_no_hr']['mse'].mean()
    mean_local_with_hr  = df[df['method'] == 'Local_with_hr']['mse'].mean()
    mean_local_with_hr  = df[df['method'] == 'Local_with_hr']['mse'].mean()
    mean_local  = df[df['method'] == 'Local_with_hr']['mse'].mean()
    
    # =============================================================================
    # 1. SUMMARY TABLE
    # =============================================================================
    print("--- SUMMARY (means over seeds) ---")
    summary_final = df_vns_dp.groupby(['method', 'K'])['Poisson Dev.'].mean().unstack('K')
    vns_only = summary_final.loc[[m for m in method_style.keys() if 'VNS' in m]]
    print(vns_only.round(2).to_string())
    
    # =============================================================================
    # 2. LINE PLOT — Mean Poisson Dev. vs K
    # =============================================================================
    # ---- Figure 1: Mean Poisson Dev. vs K ----
    summary = df_vns_dp.groupby(['method', 'K'])['Poisson Dev.'].mean().reset_index()
    
    fig, ax = plt.subplots(figsize=(11, 6))
    
    for method, (label, color, ls, marker) in method_style.items():
        sub = summary[summary['method'] == method].sort_values('K')
        if sub.empty:
            continue
        ax.plot(sub['K'], sub['Poisson Dev.'],
                label=label, color=color, linestyle=ls, marker=marker,
                linewidth=2, markersize=7)
    
    ax.axhline(mean_global_no_hr,   color='black',   linestyle=':',  linewidth=1.5,
               label="Global Baseline (CB)")
    ax.axhline(mean_global_with_hr, color='gray',    linestyle='--', linewidth=1.5,
               label="Global Baseline (CA)")
    ax.axhline(mean_local,          color='#8B0000', linestyle='-.', linewidth=1.5,
               label="Local Baseline")
    
    ax.set_xlabel("Number of clusters K", fontsize=12)
    ax.set_ylabel("Mean Poisson Deviance (Test Set)", fontsize=12)
    ax.set_title("", fontsize=13)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(linestyle="--", alpha=0.35)
    plt.tight_layout()
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_1.pdf"), dpi=300, bbox_inches="tight")
    plt.show()
    # =============================================================================
    # 3. BOXPLOTS POR K
    # =============================================================================
    
    vns_methods = ["VNS_multitask_no_hr", "VNS_global_no_hr", "VNS_global_with_hr"]
    vns_labels  = ["MS\nCB", "MB\nCB", "MB\nCA"]
    vns_colors  = ["#0072B2", "#E69F00", "#CC79A7"]
    
    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(18, 6), sharey=False)
    
    for ax, k in zip(axes, K_VALUES):
        subset = df_vns_dp[df_vns_dp['K'] == k]
        data_boxes = [subset[subset['method'] == m]['Poisson Dev.'].dropna().values for m in vns_methods]
        bp = ax.boxplot(data_boxes, patch_artist=True, widths=0.5,
                        medianprops=dict(color="black", linewidth=2))
        for patch, color in zip(bp['boxes'], vns_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.8)
        ax.set_title(f"K = {k}", fontsize=11)
        ax.set_xticks(range(1, len(vns_methods) + 1))
        ax.set_xticklabels(vns_labels, fontsize=8)
        if ax == axes[0]:
            ax.set_ylabel("Mean Poisson Deviance (Test Set)")
        ax.grid(axis='y', linestyle='--', alpha=0.4)
    
    fig.suptitle("",
                 fontsize=13)
    plt.tight_layout()
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_2.pdf"), dpi=300, bbox_inches="tight")
    plt.show()
    
    # =============================================================================
    # 4. BAR PLOT — Gap VNS vs DP (means)
    # =============================================================================
    K_VALUES = [2, 3, 4, 6, 8, 12]
    df_vns = df[df['K'].isin(K_VALUES) & df['method'].isin(
        ["VNS_multitask_no_hr", "VNS_global_no_hr", "VNS_global_with_hr"]
    )]
    
    method_labels = {
        "VNS_multitask_no_hr": "MS CB",
        "VNS_global_no_hr":    "MB CB",
        "VNS_global_with_hr":  "MB CA",
    }
    colors = {"gap": "#0072B2", "gap_train": "#E69F00"}
    
    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(18, 5), sharey=True)
    
    for ax, k in zip(axes, K_VALUES):
        subset = df_vns[df_vns['K'] == k]
        methods = list(method_labels.keys())
        n = len(methods)
        x = np.arange(n)
        width = 0.35
    
        for i, method in enumerate(methods):
            m_data = subset[subset['method'] == method]
            for j, (gap_col, label, color) in enumerate(
                [("gap", "Test gap", "#0072B2"), ("gap_train", "Train gap", "#E69F00")]
            ):
                vals = m_data[gap_col].dropna().values
                bp = ax.boxplot(vals, positions=[x[i] + (j - 0.5) * width],
                                widths=width * 0.8, patch_artist=True,
                                medianprops=dict(color="black", linewidth=1.5))
                bp['boxes'][0].set_facecolor(color)
                bp['boxes'][0].set_alpha(0.8)
    
        ax.axhline(0, color='black', linewidth=1)
        ax.set_title(f"K = {k}", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([method_labels[m] for m in methods], fontsize=8)
        if ax == axes[0]:
            ax.set_ylabel("Gap (%) relative to DP optimum", fontsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
    
    # Leyenda manual
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="#0072B2", alpha=0.8, label="Test gap"),
               Patch(facecolor="#E69F00", alpha=0.8, label="Train gap")]
    fig.legend(handles=handles, fontsize=10, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    fig.suptitle("",
                 fontsize=13)
    plt.tight_layout()
    plt.show()
    
    # Ultima figura
    K_VALUES = [2, 3, 4, 6, 8, 12]
    df_vns = df[df['K'].isin(K_VALUES) & df['method'].isin(
        ["VNS_multitask_no_hr", "VNS_global_no_hr", "VNS_global_with_hr"]
    )]
    
    method_labels = {
        "VNS_multitask_no_hr": "MS\nCB",
        "VNS_global_no_hr":    "MB\nCB",
        "VNS_global_with_hr":  "MB\nCA",
    }
    methods  = list(method_labels.keys())
    colors   = ["#0072B2", "#E69F00", "#CC79A7"]
    
    fig, axes = plt.subplots(2, len(K_VALUES), figsize=(18, 8), sharey='row')
    
    for col, k in enumerate(K_VALUES):
        subset = df_vns[df_vns['K'] == k]
    
        for row, (gap_col, row_label) in enumerate([("gap", "Test gap"), ("gap_train", "Train gap")]):
            ax = axes[row, col]
            data_boxes = [subset[subset['method'] == m][gap_col].dropna().values for m in methods]
    
            bp = ax.boxplot(data_boxes, patch_artist=True, widths=0.5,
                            medianprops=dict(color="black", linewidth=2))
            for patch, color in zip(bp['boxes'], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.8)
    
            ax.axhline(0, color='black', linewidth=1)
            ax.grid(axis='y', linestyle='--', alpha=0.4)
            ax.set_xticks(range(1, len(methods) + 1))
    
            if row == 0:
                ax.set_title(f"K = {k}", fontsize=11)
                ax.set_xticklabels([])
            else:
                ax.set_xticklabels([method_labels[m] for m in methods], fontsize=8)
    
            if col == 0:
                ax.set_ylabel(f"{row_label}\nGap (%) vs DP", fontsize=10)
    
    # Leyenda
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, alpha=0.8, label=method_labels[m])
               for m, c in zip(methods, colors)]
    fig.legend(handles=handles, fontsize=10, loc='upper right',
               bbox_to_anchor=(1.0, 1.0), bbox_transform=fig.transFigure)
    
    fig.suptitle("",
                 fontsize=13)
    plt.tight_layout(rect=[0, 0, 0.88, 1])  # deja espacio a la derecha para la leyenda
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_3.pdf"), dpi=300, bbox_inches="tight")
    plt.show()
    
    # =================================================
    # tiempos
    # =================================================
    dp_methods = {
        "DP_multitask_no_hr": ("MS CB",   "#1f4e79"),
        "DP_global_no_hr":    ("MB CB",   "#7b2d00"),
        "DP_global_with_hr":  ("MB CA", "#145A32"),
    }
    vns_methods = {
        "VNS_multitask_no_hr": ("MS CB",   "#0072B2"),
        "VNS_global_no_hr":    ("MB CB",   "#E69F00"),
        "VNS_global_with_hr":  ("MB CA", "#CC79A7"),
    }
    
    df_k = df[df['K'].isin(K_VALUES)]
    x = np.arange(len(K_VALUES))
    width = 0.13
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    titles = ["MS CB", "MB CB", "MB CA"]
    
    dp_vns_pairs = [
        ("DP_multitask_no_hr", "VNS_multitask_no_hr", "#1f4e79", "#0072B2"),
        ("DP_global_no_hr",    "VNS_global_no_hr",    "#7b2d00", "#E69F00"),
        ("DP_global_with_hr",  "VNS_global_with_hr",  "#145A32", "#CC79A7"),
    ]
    
    # Colores amigables para daltónicos
    c_vns_solve = "#E69F00"
    c_dp_precomp = "#56B4E9"
    c_dp_solve = "#009E73"
    c_dp_total = "#0072B2"
    
    for ax, (dp_m, vns_m, _, _), title in zip(axes, dp_vns_pairs, titles):
        dp_data  = df_k[df_k['method'] == dp_m].groupby('K')[['time_precompute', 'time_solve']].mean().reindex(K_VALUES)
        vns_data = df_k[df_k['method'] == vns_m].groupby('K')['time'].mean().reindex(K_VALUES)
    
        dp_total = dp_data['time_precompute'] + dp_data['time_solve']
    
        # Líneas
        ax.plot(x, vns_data.values, label='VNS — solving', color=c_vns_solve, linestyle='--', marker='s', linewidth=2)
        ax.plot(x, dp_data['time_precompute'].values, label='DP — precomputing', color=c_dp_precomp, linestyle=':', marker='x', linewidth=2)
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
    
    # ══════════════════════════════════════════════════════════════════════════════
    # FIGURA: Comparativa de Gaps Train vs Test (2 filas, 3 métodos)
    # ══════════════════════════════════════════════════════════════════════════════
    
    print("── Figura: Comparativa de Gaps (Train vs Test)")
    
    # Crear figura con 2 filas compartiendo el eje X y el eje Y (misma escala)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, sharey=True)
    
    # Definir los métodos VNS, sus etiquetas y los colores que ya usas
    vns_methods = [
        ("VNS_multitask_no_hr", "MS CB", "#0072B2"),
        ("VNS_global_no_hr",    "MB CB", "#E69F00"),
        ("VNS_global_with_hr",  "MB CA", "#CC79A7")
    ]
    
    vns_names = [m[0] for m in vns_methods]
    df_gaps = df[df['method'].isin(vns_names)]
    
    # Calculamos la mediana de los gaps por método y K
    gap_med = df_gaps.groupby(['method', 'K'])[['gap_train', 'gap']].median().reset_index()
    
    width = 0.25  # Un poco más estrechas para que quepan 3 barras
    x = np.arange(len(K_VALUES))
    offsets = [-width, 0, width] # Izquierda, Centro, Derecha
    
    # ─── FILA SUPERIOR: TRAIN ───
    ax_train = axes[0]
    for i, (meth_id, label, color) in enumerate(vns_methods):
        # Extraer los datos ordenados por K para asegurar alineación
        sub = gap_med[gap_med['method'] == meth_id].sort_values('K')
        ax_train.bar(x + offsets[i], sub['gap_train'].values, width, 
                     label=label, color=color, alpha=0.85, edgecolor="black")
    
    ax_train.axhline(0, color="black", linewidth=1.2)
    ax_train.set_ylabel("Gap (%) — Train Set", fontsize=12)
    # Leyenda con 3 columnas (ncol=3) para que quede en una sola línea horizontal
    ax_train.legend(fontsize=11, loc="upper left", ncol=3)
    ax_train.grid(axis="y", linestyle="--", alpha=0.4)
    
    # ─── FILA INFERIOR: TEST ───
    ax_test = axes[1]
    for i, (meth_id, label, color) in enumerate(vns_methods):
        sub = gap_med[gap_med['method'] == meth_id].sort_values('K')
        ax_test.bar(x + offsets[i], sub['gap'].values, width, 
                    color=color, alpha=0.85, edgecolor="black")
    
    ax_test.axhline(0, color="black", linewidth=1.2)
    ax_test.set_xticks(x)
    ax_test.set_xticklabels([f"K = {k}" for k in K_VALUES], fontsize=11)
    ax_test.set_ylabel("Gap (%) — Test Set", fontsize=12)
    ax_test.set_xlabel("Number of clusters K", fontsize=12)
    ax_test.grid(axis="y", linestyle="--", alpha=0.4)
    
    # Ajustes finales sin títulos (perfecto para LaTeX)
    plt.tight_layout()
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_gap.pdf"), dpi=150, bbox_inches="tight")
    plt.show()
    
    # =============================================================================
    # NUEVAS FIGURAS — Líneas media Poisson Dev. vs K  (Test y Train)
    # Equivalente a fig2 / fig4 del experimento 2, con 3 VNS + 3 DP por figura.
    # Los baselines no tienen Poisson Dev. en el CSV (solo mse), por lo que
    # estas figuras muestran únicamente los 6 métodos VNS/DP.
    # =============================================================================
    
    line_style_full = {
        "DP_multitask_no_hr":  ("DP MS CB",  "#1f4e79", "-",  "o"),
        "VNS_multitask_no_hr": ("MS CB",     "#0072B2", "--", "s"),
        "DP_global_no_hr":     ("DP MB CB",  "#7b2d00", "-",  "^"),
        "VNS_global_no_hr":    ("MB CB",     "#E69F00", "--", "D"),
        "DP_global_with_hr":   ("DP MB CA",  "#145A32", "-",  "P"),
        "VNS_global_with_hr":  ("MB CA",     "#CC79A7", "--", "X"),
    }
    
    def _lineplot_pd(metric_col, ylabel, fname):
        """Figura de líneas: media sobre seeds de metric_col vs K (6 métodos)."""
        summary = (df_vns_dp[df_vns_dp['method'].isin(line_style_full.keys())]
                   .groupby(['method', 'K'])[metric_col]
                   .mean()
                   .reset_index())
    
        fig, ax = plt.subplots(figsize=(11, 6))
    
        for method, (label, color, ls, marker) in line_style_full.items():
            sub = summary[summary['method'] == method].sort_values('K')
            if sub.empty:
                continue
            ax.plot(sub['K'], sub[metric_col],
                    label=label, color=color, linestyle=ls, marker=marker,
                    linewidth=2, markersize=7)
    
        ax.set_xlabel("Number of clusters K", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title("", fontsize=13)
        ax.legend(fontsize=9, loc='upper right')
        ax.grid(linestyle="--", alpha=0.35)
        plt.tight_layout()
        images_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images')
        os.makedirs(images_dir, exist_ok=True)
        path = os.path.join(images_dir, fname)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.show()
        print(f"  Guardada: {path}")
    
    print("── Nueva Fig A: Media Poisson Dev. (Test) vs K")
    _lineplot_pd(
        metric_col='Poisson Dev.',
        ylabel="Mean Poisson Deviance (Test Set)",
        fname="exp3_lineplot_test_pd.pdf",
    )
    
    print("── Nueva Fig B: Media Poisson Dev. (Train) vs K")
    _lineplot_pd(
        metric_col='train_dev',
        ylabel="Mean Poisson Deviance (Train Set)",
        fname="exp3_lineplot_train_pd.pdf",
    )
    
    # ══════════════════════════════════════════════════════════════════════════════
    # FIG COMBINADA: Train Poisson Dev (izq) y Test Poisson Dev (der)
    # ══════════════════════════════════════════════════════════════════════════════
    
    print("── Figura Combinada: Mean Train Poisson Dev. (izq) y Mean Test Poisson Dev. (der)")
    
    # Calculamos las medias agrupando por método y K para Train y Test
    summary_train = (df_vns_dp[df_vns_dp['method'].isin(line_style_full.keys())]
                     .groupby(['method', 'K'])['train_dev'].mean().reset_index())
    
    summary_test = (df_vns_dp[df_vns_dp['method'].isin(line_style_full.keys())]
                    .groupby(['method', 'K'])['Poisson Dev.'].mean().reset_index())
    
    # Creamos la figura con 1 fila y 2 columnas, compartiendo el eje Y
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=False)
    
    # ─── IZQUIERDA: Train (Antigua Fig B) ───
    for method, (label, color, ls, marker) in line_style_full.items():
        sub = summary_train[summary_train['method'] == method].sort_values('K')
        if not sub.empty:
            axes[0].plot(sub['K'], sub['train_dev'], label=label, color=color,
                         linestyle=ls, marker=marker, linewidth=2, markersize=7)
    
    axes[0].set_xlabel("Number of clusters K", fontsize=12)
    axes[0].set_ylabel("Mean Poisson Deviance (Train Set)", fontsize=12)
    axes[0].legend(fontsize=9, loc='upper right')
    axes[0].grid(linestyle="--", alpha=0.35)
    # (Sin título)
    
    # ─── DERECHA: Test (Antigua Fig A) ───
    for method, (label, color, ls, marker) in line_style_full.items():
        sub = summary_test[summary_test['method'] == method].sort_values('K')
        if not sub.empty:
            axes[1].plot(sub['K'], sub['Poisson Dev.'], label=label, color=color,
                         linestyle=ls, marker=marker, linewidth=2, markersize=7)
    
    axes[1].set_xlabel("Number of clusters K", fontsize=12)
    # Colocamos la etiqueta en el eje Y para diferenciar, aunque comparta los ticks
    axes[1].set_ylabel("Mean Poisson Deviance (Test Set)", fontsize=12)
    axes[1].legend(fontsize=9, loc='upper right')
    axes[1].grid(linestyle="--", alpha=0.35)
    # (Sin título)
    
    plt.tight_layout()
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_7.pdf"), dpi=300, bbox_inches="tight")
    plt.show()


plot_full_results()


# =============================================================================
# 7. HEATMAP OF CLUSTER ASSIGNMENT PER HOUR (Embedded from heatmap_bike.py)
# =============================================================================
target_seed = 42
target_k    = 4

print(f"\n--- Re-running solution seed={target_seed} K={target_k} for heatmap ---")
lin_ref_h = PoissonRidgeCV(alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
env_heat_A = MT_C1(G, variables_no_hr, location_info,
                   model=lin_ref_h, test_size=0.2,
                   random_state=target_seed, loss='deviance_poisson')

proxy_heat_B = PoissonRidgeProxy(alpha=1.0)
env_heat_B   = MT_C2(G, variables_no_hr, location_info,
                     model_proxy=proxy_heat_B,
                     validation_strategy="train_naive",
                     random_state=target_seed)

proxy_heat_C = PoissonRidgeProxy(alpha=1.0)
env_heat_C   = MT_C2(G, variables_with_hr, location_info,
                     model_proxy=proxy_heat_C,
                     validation_strategy="train_naive",
                     random_state=target_seed)

init_hA = env_heat_A.generate_dfs_cut_initial_solution(target_k, seed=target_seed)
sol_hA  = env_heat_A.VNS(init_hA, max_seconds=VNS_SECONDS,
                          report_test=False, random_state=target_seed)
init_hB = env_heat_B.generate_dfs_cut_initial_solution(k_clusters=target_k, seed=target_seed)
sol_hB  = env_heat_B.VNS(init_hB, max_seconds=VNS_SECONDS, random_state=target_seed)
init_hC = env_heat_C.generate_dfs_cut_initial_solution(k_clusters=target_k, seed=target_seed)
sol_hC  = env_heat_C.VNS(init_hC, max_seconds=VNS_SECONDS, random_state=target_seed)

# HEATMAP
# =============================================================================
def solution_to_hour_labels(solution, n_hours=24):
    """Remap cluster IDs canonicamente por hora mínima para consistencia de colores."""
    raw_labels = np.zeros(n_hours, dtype=int)
    for cid, data in solution.items():
        for node in data['nodes']:
            raw_labels[node] = cid
    unique_cids = sorted(set(raw_labels),
                         key=lambda c: min(h for h in range(n_hours) if raw_labels[h] == c))
    remap = {old: new for new, old in enumerate(unique_cids)}
    return np.array([remap[l] for l in raw_labels])

labels_A = solution_to_hour_labels(sol_hA)
labels_B = solution_to_hour_labels(sol_hB)
labels_C = solution_to_hour_labels(sol_hC)

print(f"\nA (MS no hr):   {labels_A.tolist()}")
print(f"B (MB no hr):   {labels_B.tolist()}")
print(f"C (MB with hr): {labels_C.tolist()}")

fig, axes = plt.subplots(3, 1, figsize=(14, 5), sharex=True)
titles = [
    f"(A) MS CB  | K={target_k}",
    f"(B) MB CB  | K={target_k}",
    f"(C) MB CA | K={target_k}",
]
for ax, labels, title in zip(axes, [labels_A, labels_B, labels_C], titles):
    WONG_8 = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#000000']
    ax.bar(range(24), np.ones(24),
           color=[WONG_8[l % len(WONG_8)] for l in labels],
           edgecolor='black', linewidth=0.6)
    ax.set_yticks([])
    ax.set_ylabel(title, fontsize=14, rotation=0, labelpad=120, va='center')
    ax.set_xlim(-0.5, 23.5)

axes[-1].set_xticks(range(24))
axes[-1].set_xlabel("Hour of the day (0–23)", fontsize=11)
fig.suptitle(f"", fontsize=13)
plt.tight_layout()
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_clusters.pdf"), dpi=150, bbox_inches="tight")
print("\nGuardado: exp3_clusters.pdf")
plt.show()