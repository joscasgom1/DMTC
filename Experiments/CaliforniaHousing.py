"""
Experiment: California Housing
===============================
Graph: "county" -> the 58 counties of California, every census block group assigned
       to the county that contains it (Census cartographic boundary file; the few
       coastal points outside every polygon go to the closest county), edges = county
       adjacency file of the Census. Files in data/census/.
       "county_complete" -> same counties on the complete graph (no connectivity constraint).
Each node r: all block groups of region r
Task: predict log median house value from socio-economic features (Ridge or
      depth-4 decision trees, MSE)
We compare:
  (A) MT_model_selection  (VNS)
  (B) MT_model_building   (VNS)
+ Two-stage baselines (KMeans, Ward-C, Spectral), see baselines.py.
+ Global (K=1) and Local (K=N) baselines.

Usage: python CaliforniaHousing.py [county | county_complete] [ridge | tree] [K list]
"""

import numpy as np
import pandas as pd
import networkx as nx
import geopandas as gpd
import time
import warnings
from sklearn.datasets import fetch_california_housing
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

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
from C2.model_proxies import LinearProxy, DecisionTreeProxy
from baselines import local_coefficients, baseline_partitions, n_disconnected

# =============================================================================
# PARAMETERS
# =============================================================================

GRAPH       = sys.argv[1] if len(sys.argv) > 1 else "county"   # "county" or "county_complete"
MODEL       = sys.argv[2] if len(sys.argv) > 2 else "ridge"   # "ridge" or "tree"
K_VALUES    = [int(k) for k in sys.argv[3].split(",")] if len(sys.argv) > 3 else [2, 3, 5, 8, 10, 15, 20, 30, 50]
SUFFIX      = f"_K{sys.argv[3].replace(',', '-')}" if len(sys.argv) > 3 else ""
PARTITION_SEED = 42   # random train/test split
VNS_SEEDS   = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
VNS_SECONDS = 20

# =============================================================================
# 1. LOAD DATA
# =============================================================================
print("--- Step 1: Loading California Housing ---")
df = fetch_california_housing(as_frame=True).frame

df['logPopulation'] = np.log(df['Population'])
df['logAveOccup']   = np.log(df['AveOccup'])
df['logAveRooms']   = np.log(df['AveRooms'])
df['logAveBedrms']  = np.log(df['AveBedrms'])
feature_cols = ['MedInc', 'HouseAge', 'logAveRooms', 'logAveBedrms', 'logPopulation', 'logAveOccup']
y_all = np.log(df['MedHouseVal'].values)

# =============================================================================
# 2. GRAPH CONSTRUCTION AND VARIABLES
# =============================================================================
print("\n--- Step 2: Building the county graph ---")
coords = df[['Latitude', 'Longitude']].values
census = current_dir / "data" / "census"
shapes = gpd.read_file(f"zip://{census}/cb_2023_us_county_500k.zip")
shapes = shapes[shapes.STATEFP == "06"].sort_values("GEOID").reset_index(drop=True).to_crs(4326)
pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(df.Longitude, df.Latitude), crs=4326)
inside = gpd.sjoin(pts, shapes[["GEOID", "geometry"]], how="left", predicate="within")
inside = inside[~inside.index.duplicated()]
out = inside.GEOID.isna().values
near = gpd.sjoin_nearest(pts[out].to_crs(3310), shapes[["GEOID", "geometry"]].to_crs(3310), how="left")
near = near[~near.index.duplicated()]
geoid = inside.GEOID.values.copy()
geoid[out] = near.GEOID.values
print(f"  Block groups outside every county polygon (assigned to the closest county): {out.sum()}")
node_of = {g: i for i, g in enumerate(shapes.GEOID)}
county_names = list(shapes.NAME)
region = np.array([node_of[g] for g in geoid])
N_REGIONS = len(shapes)
centers = np.array([coords[region == r].mean(axis=0) for r in range(N_REGIONS)])
adj = pd.read_csv(census / "county_adjacency2023.txt", sep="|", dtype=str)
adj = adj[adj["County GEOID"].isin(node_of) & adj["Neighbor GEOID"].isin(node_of) & (adj["County GEOID"] != adj["Neighbor GEOID"])]
G = nx.Graph()
G.add_nodes_from(range(N_REGIONS))
G.add_edges_from((node_of[u], node_of[v]) for u, v in zip(adj["County GEOID"], adj["Neighbor GEOID"]))
if GRAPH == "county_complete":
    # same counties, complete graph: the connectivity constraint does not restrict the partitions
    G = nx.complete_graph(N_REGIONS)
print(f"  Nodes: {G.number_of_nodes()}  Edges: {G.number_of_edges()}  Connected: {nx.is_connected(G)}")

location_info = {r: (centers[r, 1], centers[r, 0]) for r in range(N_REGIONS)}

variables = {}
for r in range(N_REGIONS):
    mask = (region == r)
    variables[r] = {
        "X": df.loc[mask, feature_cols].values.astype(float),
        "y": y_all[mask],
    }

counts = [len(variables[r]['y']) for r in range(N_REGIONS)]
print(f"  Records per node: min={min(counts)}, max={max(counts)}, mean={np.mean(counts):.0f}")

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

def mse_global(env_c2, solution, split='test'):
    """MSE for MT_model_building (cluster model refitted on train)."""
    total_sq_err, total_obs = 0.0, 0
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
        total_sq_err += np.sum((y_ev - proxy.predict(X_ev)) ** 2)
        total_obs    += len(y_ev)
    return total_sq_err / total_obs

def mse_multitask(env_c1, solution, split='test'):
    """MSE for MT_model_selection."""
    total_sq_err, total_obs = 0.0, 0
    for cid, data in solution.items():
        model = env_c1.GLOBAL_MODELS[env_c1.n_idx[data['model']]]
        for n in data['nodes']:
            idx = env_c1.n_idx[n]
            if split == 'test':
                X_ev, y_ev = env_c1.TEST_X[idx], env_c1.TEST_y[idx]
            else:
                X_ev, y_ev = env_c1.GLOBAL_X[idx], env_c1.GLOBAL_y[idx]
            total_sq_err += np.sum((y_ev - model.predict(X_ev)) ** 2)
            total_obs    += len(y_ev)
    return total_sq_err / total_obs

# =============================================================================
# 4. ENVIRONMENTS AND BASELINES
# =============================================================================
print("\n--- Step 3: Building environments ---")

if MODEL == "tree":
    ms_model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=42)
    mb_proxy = DecisionTreeProxy(max_depth=4, min_samples_leaf=5)
else:
    ms_model = make_pipeline(StandardScaler(), Ridge(fit_intercept=True, alpha=1.0))
    mb_proxy = LinearProxy(use_sgd=False, alpha=1.0, fit_intercept=True)
env_A = MT_C1(G, variables, location_info, model=ms_model, test_size=0.2,
              random_state=PARTITION_SEED, loss='mse')
env_B = MT_C2(G, variables, location_info, model_proxy=mb_proxy,
              validation_strategy="train_naive", test_size=0.2, random_state=PARTITION_SEED)

all_nodes = list(G.nodes())
mse_global_base = mse_global(env_B, env_B.sol_definition_from_dict({0: all_nodes}))
mse_local_base  = mse_global(env_B, env_B.sol_definition_from_dict({r: [r] for r in all_nodes}))
print(f"  Global baseline (K=1)  test MSE: {mse_global_base:.4f}")
print(f"  Local baseline  (K={N_REGIONS}) test MSE: {mse_local_base:.4f}")

# =============================================================================
# 5. MAIN LOOP
# =============================================================================
results = []

print(f"\n Starting experiment ({len(K_VALUES)} K values × {len(VNS_SEEDS)} VNS seeds × 2 methods)\n")

local_coefs = local_coefficients(env_B) if MODEL == "ridge" else None

for k in K_VALUES:
    print(f"\n{'='*65}\n  K = {k}\n{'='*65}")

    # ---- Two-stage baselines (need coefficient vectors: linear model only) ----
    if local_coefs is not None:
        for name, (assign, t_b) in baseline_partitions(env_B, k, local_coefs).items():
            sol_b = env_B.sol_definition_from_dict(assign)
            results.append({"seed": 0, "K": k, "method": name,
                            "obj": sum(d['cost'] for d in sol_b.values()),
                            "mse_test": mse_global(env_B, sol_b), "mse_train": mse_global(env_B, sol_b, 'train'),
                            "time": t_b, "n_disconnected": n_disconnected(G, assign),
                            "labels": labels_str(sol_b)})
    for v_seed in VNS_SEEDS:
        # ---- (A) MS ----
        t0 = time.time()
        init_A = env_A.generate_dfs_cut_initial_solution(k, seed=v_seed)
        sol_A  = env_A.VNS(init_A, max_seconds=VNS_SECONDS, report_test=False, random_state=v_seed)
        t_A = time.time() - t0

        # ---- (B) MB ----
        t0 = time.time()
        init_B = env_B.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_B  = env_B.VNS(init_B, max_seconds=VNS_SECONDS, random_state=v_seed)
        t_B = time.time() - t0

        results.append({"seed": v_seed, "K": k, "method": "VNS_MS",
                        "obj": sum(d['cost'] for d in sol_A.values()),
                        "mse_test": mse_multitask(env_A, sol_A), "mse_train": mse_multitask(env_A, sol_A, 'train'),
                        "time": t_A, "labels": labels_str(sol_A)})
        results.append({"seed": v_seed, "K": k, "method": "VNS_MB",
                        "obj": sum(env_B.update_cluster_center(d['nodes'])[1] for d in sol_B.values()),
                        "mse_test": mse_global(env_B, sol_B), "mse_train": mse_global(env_B, sol_B, 'train'),
                        "time": t_B, "labels": labels_str(sol_B)})

    df_k = pd.DataFrame([r for r in results if r['K'] == k and r['method'].startswith('VNS')])
    print(df_k.groupby('method')[['obj', 'mse_test']].agg(['mean', 'std']).round(4).to_string())

df_res = pd.DataFrame(results)
df_res["N"] = N_REGIONS
df_res["partition"] = PARTITION_SEED
df_res["model"] = MODEL
df_res["mse_global_baseline"] = mse_global_base
df_res["mse_local_baseline"]  = mse_local_base
csv_name = f"exp_california_N{GRAPH}_{MODEL}{SUFFIX}_results.csv"
df_res.to_csv(csv_name, index=False)
print(f"\nResults saved to {csv_name}")
