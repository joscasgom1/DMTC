"""
Experiment: 24-Hour Cycle - Bike Sharing
=========================================
Graph: Cycle of 24 nodes (hours 0-23)
Each node h: all dataset records where hr == h
We compare 3 methods:
  (A) MT_model_selection         — features WITHOUT hour
  (B) MT_model_building    — features WITHOUT hour
  (C) MT_model_building    — features WITH hour (one-hot)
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
        self.alpha_grid = alpha_grid or [0.01, 0.1, 1.0, 10.0, 100.0]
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
    lin_ref_h = PoissonRidgeCV(alpha_grid=[0.01, 0.1, 1.0, 10.0, 100.0])
    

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
# 6. VISUALIZATIONS
# =============================================================================

# ---- Color palette and labels ----
method_style = {
    "DP_multitask_no_hr":  ("DP MS (no hr)",  "#1f4e79", "-",  "o"),
    "VNS_multitask_no_hr": ("MS (no hr)",     "#4C72B0", "--", "s"),
    "DP_global_no_hr":     ("DP MB (no hr)",  "#7b2d00", "-",  "^"),
    "VNS_global_no_hr":    ("MB (no hr)",     "#DD8452", "--", "D"),
    "DP_global_with_hr":   ("DP MB (with hr)","#145A32", "-",  "P"),
    "VNS_global_with_hr":  ("MB (with hr)",   "#27AE60", "--", "X"),
}

# Baseline means for reference lines
mean_global_no_hr   = df_res[df_res['method'] == 'Global_no_hr']['Poisson Dev.'].mean()
mean_global_with_hr = df_res[df_res['method'] == 'Global_with_hr']['Poisson Dev.'].mean()
mean_local_no_hr    = df_res[df_res['method'] == 'Local_no_hr']['Poisson Dev.'].mean()
mean_local_with_hr  = df_res[df_res['method'] == 'Local_with_hr']['Poisson Dev.'].mean()

# ---- Figure 1: Median MSE vs K (all methods) ----
df_vns_dp = df_res[df_res['K'].isin(K_VALUES)]
summary = df_vns_dp.groupby(['method', 'K'])['Poisson Dev.'].median().reset_index()

fig, ax = plt.subplots(figsize=(11, 6))

for method, (label, color, ls, marker) in method_style.items():
    sub = summary[summary['method'] == method].sort_values('K')
    if sub.empty:
        continue
    ax.plot(sub['K'], sub['Poisson Dev.'],
            linestyle=ls, marker=marker, linewidth=2, markersize=7)

ax.axhline(mean_global_no_hr,   color='#4C72B0', linestyle=':', linewidth=1.2,
           label=f"Baseline Global no hr ({mean_global_no_hr:.0f})")
ax.axhline(mean_global_with_hr, color='#27AE60', linestyle=':', linewidth=1.2,
           label=f"Baseline Global with hr ({mean_global_with_hr:.0f})")
ax.axhline(mean_local_no_hr,    color='#DD8452', linestyle=':', linewidth=1.2,
           label=f"Baseline Local no hr ({mean_local_no_hr:.0f})")

ax.set_xlabel("Number of clusters K", fontsize=12)
ax.set_title("24h Cycle – Bike Sharing: Poisson Dev. vs K\n(10 seeds, Poisson Ridge)", fontsize=13)
ax.set_ylabel("Mean Test Deviance (Poisson)", fontsize=12)
ax.legend(fontsize=9, loc='upper right')
ax.grid(linestyle="--", alpha=0.35)
plt.tight_layout()
plt.savefig("fig1_pd_vs_K.pdf", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 2: Boxplots per K ----
vns_methods  = ["VNS_multitask_no_hr", "VNS_global_no_hr", "VNS_global_with_hr"]
vns_labels   = ["MS\n(no hr)", "MB\n(no hr)", "MB\n(with hr)"]
vns_colors   = ["#4C72B0", "#DD8452", "#27AE60"]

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
        ax.set_ylabel("Test Poisson Dev.")
    ax.grid(axis='y', linestyle='--', alpha=0.4)

fig.suptitle("24h Cycle – Bike Sharing: Poisson Dev. Distribution per K and VNS Method\n(10 seeds)",
             fontsize=13)
plt.tight_layout()
plt.savefig("fig2_boxplots_mse.pdf", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 3: Optimality gap VNS vs DP ----
gap_methods = [
    ("VNS_multitask_no_hr",  "MS (no hr)",     "#4C72B0"),
    ("VNS_global_no_hr",     "MB (no hr)",     "#DD8452"),
    ("VNS_global_with_hr",   "MB (with hr)",   "#27AE60"),
]

gap_summary = df_vns_dp.groupby(['method', 'K'])['gap'].median().reset_index()

x = np.arange(len(K_VALUES))
width = 0.25
fig, ax = plt.subplots(figsize=(11, 5))

for i, (method, label, color) in enumerate(gap_methods):
    sub = gap_summary[gap_summary['method'] == method].sort_values('K')
    ax.bar(x + (i - 1) * width, sub['gap'].values, width,
           label=label, color=color, alpha=0.85, edgecolor='black')

ax.axhline(0, color='black', linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels([f"K={k}" for k in K_VALUES])
ax.set_ylabel("Median gap (%) relative to optimal DP", fontsize=11)
ax.set_title("Optimality gap VNS vs DP – 24h Cycle Bike Sharing", fontsize=13)
ax.legend(fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.savefig("fig3_gap_optimalidad.pdf", dpi=150, bbox_inches="tight")
plt.show()

# ---- Figure 4: Heatmap of cluster assignment per hour (seed 42, K=6) ----
# Visually shows how each method groups the hourly cycle
target_seed = 42
target_k    = 6

print(f"\n--- Re-running solution seed={target_seed} K={target_k} for heatmap ---")
lin_ref_h = PoissonRidgeCV(alpha_grid=[0.01, 0.1, 1.0, 10.0, 100.0])
env_heat_A = MT_C1(G, variables_no_hr, location_info,
                   model=lin_ref_h, test_size=0.2,
                   random_state=target_seed, loss='deviance_poisson')

# (B) Global Learning Poisson — without hour
proxy_heat_B = PoissonRidgeProxy(alpha=1.0)
env_heat_B   = MT_C2(G, variables_no_hr, location_info,
                     model_proxy=proxy_heat_B,
                     validation_strategy="train_naive",
                     random_state=target_seed)

# (C) Global Learning Poisson — with hour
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

def solution_to_hour_labels(solution, n_hours=24):
    """Map each hour to its cluster ID, then remap IDs canonically
    (sorted by minimum hour in cluster) so colors are consistent across methods."""
    raw_labels = np.zeros(n_hours, dtype=int)
    for cid, data in solution.items():
        for node in data['nodes']:
            raw_labels[node] = cid
    # Canonical remap: cluster with smallest min-hour gets label 0, etc.
    unique_cids = sorted(set(raw_labels), key=lambda c: min(h for h in range(n_hours) if raw_labels[h] == c))
    remap = {old: new for new, old in enumerate(unique_cids)}
    return np.array([remap[l] for l in raw_labels])

labels_A = solution_to_hour_labels(sol_hA)
labels_B = solution_to_hour_labels(sol_hB)
labels_C = solution_to_hour_labels(sol_hC)

fig, axes = plt.subplots(3, 1, figsize=(14, 5), sharex=True)
titles = [
    f"(A) MS — no hour  | K={target_k}",
    f"(B) MB — no hour  | K={target_k}",
    f"(C) MB — with hour | K={target_k}",
]
for ax, labels, title in zip(axes, [labels_A, labels_B, labels_C], titles):
    ax.bar(range(24), np.ones(24), color=[plt.cm.tab10(l % 10) for l in labels],
           edgecolor='black', linewidth=0.6)
    ax.set_yticks([])
    ax.set_ylabel(title, fontsize=9, rotation=0, labelpad=200, va='center')
    ax.set_xlim(-0.5, 23.5)

axes[-1].set_xticks(range(24))
axes[-1].set_xlabel("Hour of the day (0–23)", fontsize=11)
fig.suptitle(f"Hourly groupings – 24h Cycle Bike Sharing (seed={target_seed})", fontsize=13)
plt.tight_layout()
plt.savefig("fig4_clusters_por_hora.pdf", dpi=150, bbox_inches="tight")
plt.show()

# =============================================================================
# 7. SUMMARY TABLE
# =============================================================================
print("\n--- FINAL SUMMARY (medians across seeds) ---")
all_methods = list(method_style.keys())
summary_final = df_vns_dp.groupby(['method', 'K'])['Poisson Dev.'].median().unstack('K')
# VNS only
vns_only = summary_final.loc[[m for m in all_methods if 'VNS' in m]]
print(vns_only.round(2).to_string())

