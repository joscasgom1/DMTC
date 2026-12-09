import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import time
import warnings
from sklearn.base import clone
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

from C1.MT_model_selection import MT_model_selection as MT_C1, SpatialDP_model_selection as SpatialDP_Multitask
from C2.MT_model_building  import MT_model_building  as MT_C2, SpatialDP_model_building  as SpatialDP
from C2.model_proxies import LinearProxy
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

# =============================================================================
# PARAMETERS
# =============================================================================


K_VALUES        = [3, 5, 8, 12, 20, 30]
PARTITION_SEED  = 42   # a single data partition, as in the other datasets
VNS_SEEDS       = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
VNS_SECONDS     = 15
SPLIT           = "block"   # "random" (original submission) or "block": 20% of consecutive hours per day as test

# =============================================================================
# 1. DATA LOADING AND PREPARATION
# =============================================================================

print("--- Step 1: Loading Air Quality dataset (Italy) ---")
try:
    air_quality = fetch_ucirepo(id=360)
    df = pd.concat([air_quality.data.features, air_quality.data.targets], axis=1)
except Exception as e:
    print(f"Error loading dataset: {e}")
    exit()

print("--- Step 2: Filtering days with more than 20 records ---")

df = df.replace(-200, np.nan)
df['Timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
df['DayDate']   = df['Timestamp'].dt.date
df = df.dropna(subset=['C6H6(GT)', 'Timestamp'])

counts      = df.groupby('DayDate')['Timestamp'].count()
valid_days  = counts[counts > 20].index
df_filtered = df[df['DayDate'].isin(valid_days)].copy()

unique_days = sorted(df_filtered['DayDate'].unique())[:365]
df_filtered = df_filtered[df_filtered['DayDate'].isin(unique_days)].copy()

# =============================================================================
# 2. FEATURE SELECTION AND JUSTIFICATION
# =============================================================================

print("--- Step 3: Feature selection analysis ---")

candidate_cols = [
    'PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)',
    'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH', 'AH'
]
target_col = 'C6H6(GT)'

corr_with_target = (
    df_filtered[candidate_cols + [target_col]]
    .dropna()
    .corr()[target_col]
    .drop(target_col)
    .sort_values(key=abs, ascending=False)
)
print("\nPearson correlation with target (C6H6):")
print(corr_with_target.round(3).to_string())

corr_matrix = df_filtered[candidate_cols].dropna().corr()

# PT08.S2(NMHC) excluded: benzene is by definition a NMHC — correlation is tautological (r=0.982).
# RH excluded: near-zero correlation with target (r=-0.064).
feature_cols = ['PT08.S1(CO)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'AH']
print(f"\nSelected features: {feature_cols}")

# =============================================================================
# 3. GRAPH AND NODE CONSTRUCTION
# =============================================================================

print("--- Step 4: Applying one-hot encoding for hour-of-day ---")

df_filtered['hour'] = df_filtered['Timestamp'].dt.hour
df_encoded = pd.get_dummies(df_filtered, columns=['hour'], drop_first=True)

X_columns = feature_cols + [c for c in df_encoded.columns if 'hour_' in c]
df_encoded[X_columns] = df_encoded[X_columns].ffill().bfill()

print(f"--- Step 5: Building graph for {len(unique_days)} nodes ---")

K             = len(unique_days)
G             = nx.cycle_graph(K)
pos_dict      = nx.circular_layout(G)
location_info = {i: tuple(pos_dict[i]) for i in range(K)}

variables   = {}
day_to_node = {date: i for i, date in enumerate(unique_days)}
df_encoded['node_id'] = df_encoded['DayDate'].map(day_to_node)

for node_id in range(K):
    mask = (df_encoded['node_id'] == node_id).values
    variables[node_id] = {
        "X":        df_encoded.loc[mask, X_columns].values.astype(float),
        "y":        df_encoded.loc[mask, target_col].values.astype(float),
        "date":     unique_days[node_id],
        "location": location_info[node_id],
    }
    G.nodes[node_id]['pos'] = location_info[node_id]

# =============================================================================
# NODE DESCRIPTIVE STATISTICS
# =============================================================================

print("\n--- Node-level descriptive statistics ---")

obs_per_node = [len(variables[i]['y']) for i in range(K)]
obs_series   = pd.Series(obs_per_node)

print(f"  Nodes            : {K}")
print(f"  Features per node: {len(X_columns)}  ({len(feature_cols)} base + {len(X_columns)-len(feature_cols)} hour dummies)")
print(f"  Obs per node — min: {obs_series.min()}  max: {obs_series.max()}  "
      f"mean: {obs_series.mean():.1f}  median: {obs_series.median():.0f}")

# =============================================================================
# 4. EVALUATION FUNCTIONS
# =============================================================================

def test_mse_global(env_c2, solution):
    """Out-of-sample test MSE for Model Building."""
    total_sq_err, total_obs = 0.0, 0
    for cid, data in solution.items():
        nodes   = list(data['nodes'])
        X_train = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes])
        y_train = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes])
        X_test  = np.vstack([env_c2.STORAGE_X_TEST[env_c2.n_idx[n]] for n in nodes])
        y_test  = np.concatenate([env_c2.STORAGE_y_TEST[env_c2.n_idx[n]].ravel() for n in nodes])
        proxy   = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_train, y_train)
        y_pred        = proxy.predict(X_test)
        total_sq_err += np.sum((y_test - y_pred) ** 2)
        total_obs    += len(y_test)
    return total_sq_err / total_obs if total_obs > 0 else float('inf')


def train_mse_global(env_c2, solution):
    """In-sample train MSE for Model Building."""
    total_sq_err, total_obs = 0.0, 0
    for cid, data in solution.items():
        nodes   = list(data['nodes'])
        X_train = np.vstack([env_c2.STORAGE_X_TRAIN[env_c2.n_idx[n]] for n in nodes])
        y_train = np.concatenate([env_c2.STORAGE_y_TRAIN[env_c2.n_idx[n]].ravel() for n in nodes])
        proxy   = env_c2.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_train, y_train)
        y_pred        = proxy.predict(X_train)
        total_sq_err += np.sum((y_train - y_pred) ** 2)
        total_obs    += len(y_train)
    return total_sq_err / total_obs if total_obs > 0 else float('inf')


def test_mse_multitask(env_c1, solution):
    """Out-of-sample test MSE for Model Selection."""
    total_sq_err, total_obs = 0.0, 0
    for cid, data in solution.items():
        nodes       = list(data['nodes'])
        center_node = data['model']
        center_idx  = env_c1.n_idx[center_node]
        model = clone(env_c1.GLOBAL_MODELS[center_node])
        model.fit(env_c1.GLOBAL_X[center_idx], env_c1.GLOBAL_y[center_idx])
        for n in nodes:
            idx    = env_c1.n_idx[n]
            X_test = env_c1.TEST_X[idx]
            y_test = env_c1.TEST_y[idx]
            if X_test is None or len(X_test) == 0:
                continue
            y_pred        = model.predict(X_test)
            total_sq_err += np.sum((y_test - y_pred) ** 2)
            total_obs    += len(y_test)
    return total_sq_err / total_obs if total_obs > 0 else float('inf')


def train_mse_multitask(env_c1, solution):
    """In-sample train MSE for Model Selection."""
    total_sq_err, total_obs = 0.0, 0
    for cid, data in solution.items():
        nodes       = list(data['nodes'])
        center_node = data['model']
        center_idx  = env_c1.n_idx[center_node]
        model = clone(env_c1.GLOBAL_MODELS[center_node])
        model.fit(env_c1.GLOBAL_X[center_idx], env_c1.GLOBAL_y[center_idx])
        for n in nodes:
            idx     = env_c1.n_idx[n]
            X_train = env_c1.GLOBAL_X[idx]
            y_train = env_c1.GLOBAL_y[idx]
            if X_train is None or len(X_train) == 0:
                continue
            y_pred        = model.predict(X_train)
            total_sq_err += np.sum((y_train - y_pred) ** 2)
            total_obs    += len(y_train)
    return total_sq_err / total_obs if total_obs > 0 else float('inf')



# =============================================================================
# 5. EXPERIMENT DISPATCH
# =============================================================================

results = []

print(f"\n--- Starting experiment ({len(VNS_SEEDS)} VNS seeds x {len(K_VALUES)} K values) ---\n")

lin_ref = make_pipeline(StandardScaler(), Ridge(fit_intercept=True, alpha=0.01))
env_c1  = MT_C1(G, variables, location_info,
                model=lin_ref, test_size=0.2, random_state=PARTITION_SEED, split=SPLIT)

proxy_engine = LinearProxy(use_sgd=False, alpha=0.01, fit_intercept=True)
env_c2       = MT_C2(G, variables, location_info,
                     model_proxy=proxy_engine,
                     validation_strategy="train_naive",
                     random_state=PARTITION_SEED, val_size=0.2, split=SPLIT)

print("  Precomputing DP Model Selection...")
t0 = time.time()
dp_c1 = SpatialDP_Multitask(env_c1)
dp_c1.validate_and_order()
dp_c1.precompute_costs()
t_precomp_c1 = time.time() - t0
print(f"  DP Model Selection ready in {t_precomp_c1:.1f}s")

print("  Precomputing DP Model Building...")
t0 = time.time()
dp_c2 = SpatialDP(env_c2)
dp_c2.validate_and_order()
dp_c2.precompute_test_costs(use_precise=False)
t_precomp_c2 = time.time() - t0
print(f"  DP Model Building ready in {t_precomp_c2:.1f}s")

for k in K_VALUES:
    print(f"\n{'='*65}\n  K = {k}\n{'='*65}")
    dp_row = {"partition": PARTITION_SEED, "K": k,
              "time_precomp_c1": t_precomp_c1,
              "time_precomp_c2": t_precomp_c2}

    # ---- DP MODEL SELECTION (exact, the same for every seed of the VNS) ----
    t0 = time.time()
    sol_dp_c1                  = dp_c1.solve(k_clusters=k)
    dp_row["time_dp_solve_c1"] = time.time() - t0
    dp_row["time_dp_total_c1"] = dp_row["time_dp_solve_c1"] + t_precomp_c1
    dp_row["mse_test_dp_c1"]   = test_mse_multitask(env_c1, sol_dp_c1)  if sol_dp_c1 else float('nan')
    dp_row["mse_train_dp_c1"]  = train_mse_multitask(env_c1, sol_dp_c1) if sol_dp_c1 else float('nan')
    print(f"    DP  Model Selection   test={dp_row['mse_test_dp_c1']:.4f}  train={dp_row['mse_train_dp_c1']:.4f}  ({dp_row['time_dp_total_c1']:.1f}s)")

    # ---- DP MODEL BUILDING ----
    t0 = time.time()
    sol_dp_c2, _               = dp_c2.solve(k_clusters=k)
    dp_row["time_dp_solve_c2"] = time.time() - t0
    dp_row["time_dp_total_c2"] = dp_row["time_dp_solve_c2"] + t_precomp_c2
    dp_row["mse_test_dp_c2"]   = test_mse_global(env_c2, sol_dp_c2)  if sol_dp_c2 else float('nan')
    dp_row["mse_train_dp_c2"]  = train_mse_global(env_c2, sol_dp_c2) if sol_dp_c2 else float('nan')
    print(f"    DP  Model Building    test={dp_row['mse_test_dp_c2']:.4f}  train={dp_row['mse_train_dp_c2']:.4f}  ({dp_row['time_dp_total_c2']:.1f}s)")

    for v_seed in VNS_SEEDS:
        row = {"seed": v_seed, **dp_row}

        # ---- VNS MODEL SELECTION ----
        t0 = time.time()
        init_c1    = env_c1.generate_dfs_cut_initial_solution(n_clusters=k, seed=v_seed)
        sol_vns_c1 = env_c1.VNS(init_c1, max_seconds=VNS_SECONDS,
                                  report_test=False, random_state=v_seed)
        row["time_vns_c1"]      = time.time() - t0
        row["mse_test_vns_c1"]  = test_mse_multitask(env_c1, sol_vns_c1)
        row["mse_train_vns_c1"] = train_mse_multitask(env_c1, sol_vns_c1)

        # ---- VNS MODEL BUILDING ----
        t0 = time.time()
        init_c2    = env_c2.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
        sol_vns_c2 = env_c2.VNS(init_c2, max_seconds=VNS_SECONDS, random_state=v_seed)
        row["time_vns_c2"]      = time.time() - t0
        row["mse_test_vns_c2"]  = test_mse_global(env_c2, sol_vns_c2)
        row["mse_train_vns_c2"] = train_mse_global(env_c2, sol_vns_c2)

        # Gaps vs DP (test and train)
        row["gap_test_c1"]  = (row["mse_test_vns_c1"]  - row["mse_test_dp_c1"])  / row["mse_test_dp_c1"]  * 100
        row["gap_test_c2"]  = (row["mse_test_vns_c2"]  - row["mse_test_dp_c2"])  / row["mse_test_dp_c2"]  * 100
        row["gap_train_c1"] = (row["mse_train_vns_c1"] - row["mse_train_dp_c1"]) / row["mse_train_dp_c1"] * 100
        row["gap_train_c2"] = (row["mse_train_vns_c2"] - row["mse_train_dp_c2"]) / row["mse_train_dp_c2"] * 100
        print(f"    seed={v_seed:<2}  Gap (train) MS={row['gap_train_c1']:+.2f}%  MB={row['gap_train_c2']:+.2f}%"
              f"  |  Gap (test) MS={row['gap_test_c1']:+.2f}%  MB={row['gap_test_c2']:+.2f}%")

        results.append(row)

df_res = pd.DataFrame(results)
df_res.to_csv("experiment_results.csv", index=False)
print("\nResults saved to experiment_results.csv")

# =============================================================================
# 6. COMPUTATION TIMES OF THE VNS AND THE DP
# =============================================================================
COLOR_DP_C1, COLOR_VNS_C1 = "#1f4e79", "#0072B2"
COLOR_DP_C2, COLOR_VNS_C2 = "#7b2d00", "#E69F00"
df = df_res
fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
time_panels = [
    (axes[0], "MS", [
        ("VNS — solving", "time_vns_c1",     COLOR_VNS_C1, "--", "s"),
        ("DP  — precomputation", "time_precomp_c1",  "#6fa8d0",   ":",  "x"),
        ("DP  — solving", "time_dp_solve_c1", COLOR_DP_C1,  "-",  "o"),
        ("DP  — total",      "time_dp_total_c1", "#000080",   "-.", "D"),
    ]),
    (axes[1], "MB", [
        ("VNS — solving", "time_vns_c2",     COLOR_VNS_C2, "--", "s"),
        ("DP  — precomputation", "time_precomp_c2",  "#f5c99a",   ":",  "x"),
        ("DP  — solving", "time_dp_solve_c2", COLOR_DP_C2,  "-",  "o"),
        ("DP  — total",      "time_dp_total_c2", "#D55E00",   "-.", "D"),
    ]),
]
for ax, title, series in time_panels:
    for label, col, color, ls, marker in series:
        vals = df.groupby("K")[col].mean()
        ax.plot(vals.index, vals.values, label=label, color=color,
                linestyle=ls, marker=marker, linewidth=2, markersize=7)
    ax.set_xlabel("Number of clusters K", fontsize=11)
    ax.set_ylabel("Time (seconds)", fontsize=11)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", alpha=0.4)
plt.tight_layout()
images_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
os.makedirs(images_dir, exist_ok=True)
plt.savefig(os.path.join(images_dir, "exp2_times.pdf"), dpi=150, bbox_inches="tight")
plt.close()
