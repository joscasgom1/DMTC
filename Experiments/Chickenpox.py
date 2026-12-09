"""
Experiment: Hungarian Chickenpox Cases
=======================================
Graph: 20 Hungarian counties, edges = shared border (general planar graph)
Each node c: weekly chickenpox cases of county c (2005-2014)
Task: predict weekly cases from the cases of the previous weeks + seasonality (Poisson)
We compare:
  (A) MT_model_selection  (VNS)
  (B) MT_model_building   (VNS)
+ Two-stage baselines (KMeans, Ward-C, Spectral), see baselines.py.
+ Global (K=1) and Local (K=20) baselines.
"""

import numpy as np
import pandas as pd
import networkx as nx
import time
import warnings
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split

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
from baselines import local_coefficients, baseline_partitions, n_disconnected

# =============================================================================
# PARAMETERS
# =============================================================================

K_VALUES    = [int(k) for k in sys.argv[1].split(",")] if len(sys.argv) > 1 else [2, 3, 4, 5, 6, 7, 8, 9, 10]
VNS_SEEDS   = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
VNS_SECONDS = 5        # 20 nodes, small graph
N_LAGS      = 4        # weeks used as predictors
SPLIT       = "temporal"   # last 20% of the weeks (2013-2014) as test
RES_SUFFIX  = f"_K{sys.argv[1].replace(',', '-')}" if len(sys.argv) > 1 else ""

# =============================================================================
# MODEL FOR MODEL SELECTION: alpha chosen on a validation split
# =============================================================================

class PoissonRidgeCV(BaseEstimator, RegressorMixin):
    """sklearn-compatible wrapper for MT_C1: searches for optimal alpha in fit()."""

    def __init__(self, alpha_grid=None):
        self.alpha_grid = alpha_grid or [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
        self.best_alpha_ = None
        self.model_ = None

    def fit(self, X, y):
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
# 1. LOAD DATA
# =============================================================================
print("--- Step 1: Loading Hungarian Chickenpox (UCI id=580) ---")
data_dir = current_dir / "data"
df_cases = pd.read_csv(data_dir / "hungary_chickenpox.csv")
df_edges = pd.read_csv(data_dir / "hungary_county_edges.csv")

df_cases['Date'] = pd.to_datetime(df_cases['Date'], format="%d/%m/%Y")
week = df_cases['Date'].dt.isocalendar().week.values.astype(float)

id_to_name = dict(zip(df_edges['id_1'], df_edges['name_1']))
N = len(id_to_name)

# =============================================================================
# 2. GRAPH CONSTRUCTION AND VARIABLES
# =============================================================================
print("\n--- Step 2: Building county graph ---")

G = nx.Graph()
G.add_nodes_from(range(N))
for a, b in zip(df_edges['id_1'], df_edges['id_2']):
    if a != b:
        G.add_edge(a, b)
print(f"  Nodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}  Connected: {nx.is_connected(G)}")

pos_dict      = nx.kamada_kawai_layout(G)
location_info = {i: tuple(pos_dict[i]) for i in range(N)}

variables = {}
for c in range(N):
    y_c = df_cases[id_to_name[c]].values.astype(float)
    lags = np.column_stack([np.log1p(y_c[N_LAGS - l:len(y_c) - l]) for l in range(1, N_LAGS + 1)])
    season = np.column_stack([np.sin(2 * np.pi * week[N_LAGS:] / 52.0),
                              np.cos(2 * np.pi * week[N_LAGS:] / 52.0)])
    variables[c] = {
        "X": np.hstack([lags, season]),
        "y": y_c[N_LAGS:],
    }

print(f"  Records per node: {len(variables[0]['y'])}  Features: {variables[0]['X'].shape[1]}")

# =============================================================================
# 3. EVALUATION FUNCTIONS
# =============================================================================

def labels_str(solution):
    """Cluster label of every node (in node order) as a string, to store the partition."""
    lab = {}
    for i, data in enumerate(sorted(solution.values(), key=lambda d: min(d['nodes']))):
        for n in data['nodes']:
            lab[n] = i
    return " ".join(str(lab[n]) for n in sorted(lab))

def poisson_deviance(y_true, y_pred):
    y_s = np.maximum(y_true, 1e-6)
    p_s = np.maximum(y_pred, 1e-6)
    return 2 * np.sum(y_s * np.log(y_s / p_s) - (y_s - p_s))

def dev_global(env_c2, solution, split='test'):
    """Mean Poisson Dev. for MT_model_building (cluster model refitted on train)."""
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        nodes = list(data['nodes'])
        X_tr = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes])
        y_tr = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes])
        proxy = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        if split == 'test':
            X_ev = np.vstack([env_c2.STORAGE_X_TEST[env_c2.n_idx[n]] for n in nodes])
            y_ev = np.concatenate([env_c2.STORAGE_y_TEST[env_c2.n_idx[n]].ravel() for n in nodes])
        else:
            X_ev, y_ev = X_tr, y_tr
        total_dev += poisson_deviance(y_ev, proxy.predict(X_ev))
        total_n  += len(y_ev)
    return total_dev / total_n

def dev_multitask(env_c1, solution, split='test'):
    """Mean Poisson Dev. for MT_model_selection."""
    total_dev, total_n = 0.0, 0
    for cid, data in solution.items():
        center_idx = env_c1.n_idx[data['model']]
        model = clone(env_c1.GLOBAL_MODELS[center_idx])
        model.fit(env_c1.GLOBAL_X[center_idx], env_c1.GLOBAL_y[center_idx])   # refit on the whole training set
        for n in data['nodes']:
            idx = env_c1.n_idx[n]
            if split == 'test':
                X_ev, y_ev = env_c1.TEST_X[idx], env_c1.TEST_y[idx]
            else:
                X_ev, y_ev = env_c1.GLOBAL_X[idx], env_c1.GLOBAL_y[idx]
            total_dev += poisson_deviance(y_ev, model.predict(X_ev))
            total_n  += len(y_ev)
    return total_dev / total_n

def search_cost_mb(env_c2, solution):
    """Objective of MB as optimized by the VNS (fit_fast models on the training data)."""
    return sum(env_c2.update_cluster_center(data['nodes'])[1] for data in solution.values())

# =============================================================================
# 4. ENVIRONMENTS AND BASELINES
# =============================================================================
print("\n--- Step 3: Building environments ---")

ms_model = PoissonRidgeCV()
env_A = MT_C1(G, variables, location_info, model=ms_model, test_size=0.2,
              split=SPLIT, loss='deviance_poisson')
env_B = MT_C2(G, variables, location_info, model_proxy=PoissonRidgeProxy(alpha=1.0),
              validation_strategy="train_naive", test_size=0.2, split=SPLIT)

all_nodes = list(G.nodes())
local_coefs = local_coefficients(env_B)
sol_global = env_B.sol_definition_from_dict({0: all_nodes})
sol_local  = env_B.sol_definition_from_dict({c: [c] for c in all_nodes})
dev_global_base = dev_global(env_B, sol_global)
dev_local_base  = dev_global(env_B, sol_local)
print(f"  Global baseline (K=1)  test dev: {dev_global_base:.4f}")
print(f"  Local baseline  (K={N}) test dev: {dev_local_base:.4f}")

# =============================================================================
# 5. MAIN LOOP
# =============================================================================
results = []

print(f"\n Starting experiment ({len(K_VALUES)} K values × {len(VNS_SEEDS)} VNS seeds × 2 methods)\n")

for k in K_VALUES:
    print(f"\n{'='*65}\n  K = {k}\n{'='*65}")

    # ---- Two-stage baselines ----
    for name, (assign, t_b) in baseline_partitions(env_B, k, local_coefs).items():
        sol_b = env_B.sol_definition_from_dict(assign)
        obj_b = search_cost_mb(env_B, sol_b)
        results.append({"seed": 0, "K": k, "method": name, "obj": obj_b,
                        "dev_test": dev_global(env_B, sol_b), "dev_train": dev_global(env_B, sol_b, 'train'),
                        "time": t_b, "time_solve": t_b,
                        "n_disconnected": n_disconnected(G, assign),
                        "labels": labels_str(sol_b)})

    for v_seed in VNS_SEEDS:
        # ---- (A) MS ----
        t0 = time.time()
        init_A = env_A.generate_dfs_cut_initial_solution(k, seed=v_seed)
        sol_A  = env_A.VNS(init_A, max_seconds=VNS_SECONDS, report_test=False, random_state=v_seed)
        t_A = time.time() - t0
        cost_A = sum(d['cost'] for d in sol_A.values())

        # ---- (B) MB ----
        t0 = time.time()
        init_B = env_B.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_B  = env_B.VNS(init_B, max_seconds=VNS_SECONDS, random_state=v_seed)
        t_B = time.time() - t0
        cost_B = search_cost_mb(env_B, sol_B)

        results.append({"seed": v_seed, "K": k, "method": "VNS_MS", "obj": cost_A,
                        "dev_test": dev_multitask(env_A, sol_A), "dev_train": dev_multitask(env_A, sol_A, 'train'),
                        "time": t_A, "time_solve": t_A,
                        "labels": labels_str(sol_A)})
        results.append({"seed": v_seed, "K": k, "method": "VNS_MB", "obj": cost_B,
                        "dev_test": dev_global(env_B, sol_B), "dev_train": dev_global(env_B, sol_B, 'train'),
                        "time": t_B, "time_solve": t_B,
                        "labels": labels_str(sol_B)})

    df_k = pd.DataFrame([r for r in results if r['K'] == k and r['method'].startswith('VNS')])
    print(df_k.groupby('method')[['obj', 'dev_test']].agg(['mean', 'std']).round(3).to_string())

df_res = pd.DataFrame(results)
df_res["dev_global_baseline"] = dev_global_base
df_res["dev_local_baseline"]  = dev_local_base
df_res.to_csv(f"exp_chickenpox_results{RES_SUFFIX}.csv", index=False)
print(f"\nResults saved to exp_chickenpox_results{RES_SUFFIX}.csv")
