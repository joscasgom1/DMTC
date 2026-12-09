"""
Experimento: Toroide 3D (672 nodos) - Bike Sharing
==================================================
Graph: 4 Seasons x 7 Days x 24 Hours = 672 nodes.
Methods:
  (A) Model Selection (CB)
  (B) Model Building (CB)
  (C) Model Building (CA)
Baselines:
  - Global (K=1)
  - Local (K=672)
MB uses the penalized Poisson regression of the other Bike Sharing experiments (PoissonRidgeProxy).
The training deviance is also stored (BIC in Comparison_real.py).
"""

import numpy as np
import pandas as pd
import gc
import networkx as nx
import time
import warnings
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import train_test_split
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

from C1.MT_model_selection import MT_model_selection as MT_C1
from C2.MT_model_building import MT_model_building as MT_C2
from C2.model_proxies import PoissonRidgeProxy

# =============================================================================
# MODEL OF MS: alpha chosen on a validation split
# =============================================================================

class PoissonRidgeCV(BaseEstimator, RegressorMixin):
    """sklearn-compatible wrapper for MT_C1: searches for the optimal alpha in fit()."""
    def __init__(self, alpha_grid=None):
        self.alpha_grid = alpha_grid or [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
        self.best_alpha_ = None
        self.model_ = None

    def fit(self, X, y):
        if len(X) < 15:
            self.best_alpha_ = max(self.alpha_grid)
            self.model_ = make_pipeline(StandardScaler(), PoissonRegressor(alpha=self.best_alpha_))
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
        self.model_ = make_pipeline(StandardScaler(), PoissonRegressor(alpha=best_alpha, max_iter=500))
        self.model_.fit(X, np.maximum(y, 0))
        return self

    def predict(self, X):
        return self.model_.predict(X)

# =============================================================================
# PARAMETERS OF THE EXPERIMENT
# =============================================================================

K_VALUES        = [4, 12, 24, 48, 96, 150, 500]  
PARTITION_SEEDS = [42, 10, 2024, 99, 7, 31, 88, 200, 314, 17]
VNS_SEEDS       = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]   # VNS seeds, independent of the data partition
SPLIT           = "temporal"   # "random" (original submission) or "temporal": last 20% of each node (in time) as test
VNS_SECONDS     = 20                   

# =============================================================================
# 1. LOADING AND PREPROCESSING (3D MESH)
# =============================================================================
print("--- Step 1: Loading Bike Sharing (UCI id=275) ---")
bike_sharing = fetch_ucirepo(id=275) 
X_df = bike_sharing.data.features.copy()
y_df = bike_sharing.data.targets.copy()

print("--- Step 2: Preprocessing ---")
days = X_df['weekday'].values      
hours = X_df['hr'].values          
seasons_raw = X_df['season'].values 

base_cols_no_struct = ['mnth', 'holiday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'yr']
X_proc_no_struct = X_df[base_cols_no_struct].copy()
X_no_struct = pd.get_dummies(X_proc_no_struct, columns=['mnth', 'weathersit', 'yr'], drop_first=True).values.astype(float)

base_cols_with_struct = base_cols_no_struct + ['season', 'weekday', 'hr']
X_proc_with_struct = X_df[base_cols_with_struct].copy()
X_with_struct = pd.get_dummies(X_proc_with_struct, columns=['season', 'mnth', 'weathersit', 'weekday', 'hr', 'yr'], drop_first=True).values.astype(float)

y_all = y_df['cnt'].values.flatten().astype(float)

print(f"  Features without structure: {X_no_struct.shape[1]} columns")
print(f"  Features with structure   : {X_with_struct.shape[1]} columns")

# =============================================================================
# 2. CONSTRUCTION OF THE HYPER-TOROIDAL GRAPH (4x7x24)
# =============================================================================
print("\n--- Step 3: 3D torus graph (672 nodes) ---")
S, D, H = 4, 7, 24
G = nx.Graph()
location_info = {}

for s in range(S):
    for d in range(D):
        for h in range(H):
            curr_node = (s, d, h)
            G.add_node(curr_node)
            
            G.add_edge(curr_node, (s, d, (h - 1) % H))       
            G.add_edge(curr_node, (s, (d - 1) % D, h))       
            G.add_edge(curr_node, ((s - 1) % S, d, h))       

            location_info[curr_node] = (h + (s * 30), -d + (s * 10))

nx.set_node_attributes(G, location_info, 'location')

variables_no_struct = {}
variables_with_struct = {}
nodes_with_low_data = 0

for s in range(S):
    for d in range(D):
        for h in range(H):
            mask = (seasons_raw == (s + 1)) & (days == d) & (hours == h)
            node_id = (s, d, h)
            
            variables_no_struct[node_id] = {"X": X_no_struct[mask], "y": y_all[mask]}
            variables_with_struct[node_id] = {"X": X_with_struct[mask], "y": y_all[mask]}
            
            if len(y_all[mask]) < 10:
                nodes_with_low_data += 1

print(f"  Edges: {len(G.edges)}")
print(f"  Nodes with fewer than 10 observations: {nodes_with_low_data}")

# =============================================================================
# 3. EVALUATION FUNCTIONS (POISSON DEVIANCE)
# =============================================================================

def poisson_deviance(y_true, y_pred):
    y_s = np.maximum(y_true, 1e-6)
    p_s = np.maximum(y_pred, 1e-6)
    return 2 * np.sum(y_s * np.log(y_s / p_s) - (y_s - p_s))

def test_deviance_global(env_c2, solution, split='test'):
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes = list(data['nodes'])
        if not nodes: continue
        
        X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes if len(env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]]) > 0])
        y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes if len(env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]]) > 0])
        X_te = np.vstack([env_c2.STORAGE_X_TEST[env_c2.n_idx[n]] for n in nodes if len(env_c2.STORAGE_X_TEST[env_c2.n_idx[n]]) > 0])
        y_te = np.concatenate([env_c2.STORAGE_y_TEST[env_c2.n_idx[n]].ravel() for n in nodes if len(env_c2.STORAGE_y_TEST[env_c2.n_idx[n]]) > 0])

        if len(X_tr) == 0 or len(X_te) == 0: continue

        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        if split == 'train':
            X_te, y_te = X_tr, y_tr
        y_pred = proxy.predict(X_te)
        
        total_dev += poisson_deviance(y_te, y_pred)
        total_n  += len(y_te)
    return total_dev / total_n if total_n > 0 else float('inf')


def test_deviance_multitask(env_c1, solution, split='test'):
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes       = list(data['nodes'])
        center_node = data['model']
        center_idx  = env_c1.n_idx[center_node]

        model = clone(env_c1.GLOBAL_MODELS[center_idx])
        if len(env_c1.GLOBAL_X[center_idx]) > 0:
            model.fit(env_c1.GLOBAL_X[center_idx], env_c1.GLOBAL_y[center_idx])

        for n in nodes:
            idx    = env_c1.n_idx[n]
            X_te   = env_c1.TEST_X[idx] if split == 'test' else env_c1.GLOBAL_X[idx]
            y_te   = env_c1.TEST_y[idx] if split == 'test' else env_c1.GLOBAL_y[idx]
            if X_te is None or len(X_te) == 0: continue
            
            y_pred = model.predict(X_te)
            total_dev += poisson_deviance(y_te, y_pred)
            total_n  += len(y_te)
    return total_dev / total_n if total_n > 0 else float('inf')


def baseline_global_deviance(env_c2):
    nodes = list(env_c2.G.nodes())
    X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes if len(env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]]) > 0])
    y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes if len(env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]]) > 0])
    X_te = np.vstack([env_c2.STORAGE_X_TEST[env_c2.n_idx[n]] for n in nodes if len(env_c2.STORAGE_X_TEST[env_c2.n_idx[n]]) > 0])
    y_te = np.concatenate([env_c2.STORAGE_y_TEST[env_c2.n_idx[n]].ravel() for n in nodes if len(env_c2.STORAGE_y_TEST[env_c2.n_idx[n]]) > 0])
    
    proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
    proxy.fit_precise(X_tr, y_tr)
    y_pred = proxy.predict(X_te)
    return poisson_deviance(y_te, y_pred) / len(y_te)


def baseline_local_deviance(env_c2):
    total_dev, total_n = 0.0, 0
    for n in env_c2.G.nodes():
        idx  = env_c2.n_idx[n]
        X_tr = env_c2.STORAGE_X_TRAIN[idx]
        y_tr = env_c2.STORAGE_y_TRAIN[idx]
        X_te = env_c2.STORAGE_X_TEST[idx]
        y_te = env_c2.STORAGE_y_TEST[idx]
        
        if len(X_tr) < 5 or len(X_te) == 0: continue
            
        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr.ravel())
        y_pred = proxy.predict(X_te)
        
        total_dev += poisson_deviance(y_te.ravel(), y_pred)
        total_n  += len(y_te)
    return total_dev / total_n if total_n > 0 else float('inf')

# =============================================================================
# 4. MAIN LOOP (VNS)
# =============================================================================

results = []

print(f"\n3D torus: {len(PARTITION_SEEDS)} seeds x {len(K_VALUES)} values of K x 3 methods\n")

for p_idx, p_seed in enumerate(PARTITION_SEEDS):
    v_seed = VNS_SEEDS[p_idx]
    print(f"\n{'='*75}")
    print(f"  RUN {p_idx+1}/{len(PARTITION_SEEDS)}  |  seed={p_seed}")
    print(f"{'='*75}")

    # --- Environments ---
    
    # (A) MS CB
    lin_ref_A = PoissonRidgeCV(alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
    env_A = MT_C1(G, variables_no_struct, location_info, model=lin_ref_A, test_size=0.2, random_state=p_seed, split=SPLIT, loss='deviance_poisson')

    # (B) MB CB
    proxy_B = PoissonRidgeProxy(alpha=1.0)
    env_B = MT_C2(G, variables_no_struct, location_info, model_proxy=proxy_B, validation_strategy="train_naive", random_state=p_seed, split=SPLIT)

    # (C) MB CA
    proxy_C = PoissonRidgeProxy(alpha=1.0)
    env_C = MT_C2(G, variables_with_struct, location_info, model_proxy=proxy_C, validation_strategy="train_naive", random_state=p_seed, split=SPLIT)

    # --- Global and local models (once per seed) ---
    dev_global_B = baseline_global_deviance(env_B)
    dev_global_C = baseline_global_deviance(env_C)
    dev_local_B  = baseline_local_deviance(env_B)
    dev_local_C  = baseline_local_deviance(env_C)

    results.append({"seed": p_seed, "K": 1,   "method": "Global_no_struct",   "dev": dev_global_B})
    results.append({"seed": p_seed, "K": 1,   "method": "Global_with_struct", "dev": dev_global_C})
    results.append({"seed": p_seed, "K": 672, "method": "Local_no_struct",    "dev": dev_local_B})
    results.append({"seed": p_seed, "K": 672, "method": "Local_with_struct",  "dev": dev_local_C})

    print(f"  Baselines: Global CB: {dev_global_B:.2f} | Global CA: {dev_global_C:.2f} | Local: {dev_local_B:.2f}")

    # --- Loop over K ---
    for k in K_VALUES:
        print(f"\n  --- K={k} ---")
        
        # ---- (A) MS CB ----
        t0 = time.time()
        init_A = env_A.generate_dfs_cut_initial_solution(k, seed=v_seed)
        sol_A  = env_A.VNS(init_A, max_seconds=VNS_SECONDS, report_test=False, random_state=v_seed)
        t_A = time.time() - t0
        dev_A = test_deviance_multitask(env_A, sol_A)
        print(f"    (A) VNS MS CB : Dev={dev_A:.2f}  ({t_A:.1f}s)")

        # ---- (B) MB CB ----
        t0 = time.time()
        init_B = env_B.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_B  = env_B.VNS(init_B, max_seconds=VNS_SECONDS, random_state=v_seed)
        t_B = time.time() - t0
        dev_B = test_deviance_global(env_B, sol_B)
        print(f"    (B) VNS MB CB : Dev={dev_B:.2f}  ({t_B:.1f}s)")

        # ---- (C) MB CA ----
        t0 = time.time()
        init_C = env_C.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_C  = env_C.VNS(init_C, max_seconds=VNS_SECONDS, random_state=v_seed)
        t_C = time.time() - t0
        dev_C = test_deviance_global(env_C, sol_C)
        print(f"    (C) VNS MB CA : Dev={dev_C:.2f}  ({t_C:.1f}s)")

        results += [
            {"seed": p_seed, "K": k, "method": "VNS_multitask_no_struct", "dev": dev_A, "time": t_A,
             "dev_train": test_deviance_multitask(env_A, sol_A, 'train')},
            {"seed": p_seed, "K": k, "method": "VNS_global_no_struct",    "dev": dev_B, "time": t_B,
             "dev_train": test_deviance_global(env_B, sol_B, 'train')},
            {"seed": p_seed, "K": k, "method": "VNS_global_with_struct",  "dev": dev_C, "time": t_C,
             "dev_train": test_deviance_global(env_C, sol_C, 'train')},
        ]
        
    del env_A, env_B, env_C, sol_A, sol_B, sol_C
    gc.collect()

# =============================================================================
# 5. SAVE AND SUMMARY
# =============================================================================
df_res = pd.DataFrame(results)
df_res.to_csv("exp_toroide3D_results.csv", index=False)
print("\nResults saved in exp_toroide3D_results.csv")

df_vns = df_res[df_res['K'].isin(K_VALUES)]

print("\n--- RESUMEN FINAL DE MEDIANAS ---")
summary_final = df_vns.groupby(['method', 'K'])['dev'].median().unstack('K')
print(summary_final.round(2).to_string())
