import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
import time
import argparse
from pathlib import Path
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import seaborn as sns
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

# RUN_MODE controls what gets executed:
# "full" → full experiment (all seeds x all K), saves CSV + figures
# "convergence" → single seed (CONVERGENCE_SEED), all K, tracks VNS convergence over time
RUN_MODE          = "convergence"
CONVERGENCE_SEED  = 42        # seed used in convergence mode
VNS_SECONDS_CONV  = 15        # longer budget for convergence plots

K_VALUES        = [3, 5, 8, 12, 20, 30]
PARTITION_SEEDS = [42, 10, 2024, 99, 7, 31, 88, 200, 314, 17]
VNS_SECONDS     = 15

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

if RUN_MODE == "convergence":

    print(f"\n--- Convergence mode: seed={CONVERGENCE_SEED}, K={K_VALUES}, budget={VNS_SECONDS_CONV}s ---\n")

    lin_ref = make_pipeline(StandardScaler(), Ridge(fit_intercept=True, alpha=0.01))
    env_c1  = MT_C1(G, variables, location_info,
                    model=lin_ref, test_size=0.2, random_state=CONVERGENCE_SEED)

    proxy_engine = LinearProxy(use_sgd=False, alpha=0.01, fit_intercept=True)
    env_c2       = MT_C2(G, variables, location_info,
                         model_proxy=proxy_engine,
                         validation_strategy="train_naive",
                         random_state=CONVERGENCE_SEED, test_size=0.2)

    print("  Precomputing DP Model Selection...")
    dp_c1 = SpatialDP_Multitask(env_c1)
    dp_c1.validate_and_order()
    dp_c1.precompute_costs()

    print("  Precomputing DP Model Building...")
    dp_c2 = SpatialDP(env_c2)
    dp_c2.validate_and_order()
    dp_c2.precompute_test_costs(use_precise=False)

    # Number of train observations (constant across partitions)
    n_obs_c1 = sum(len(env_c1.GLOBAL_X[env_c1.n_idx[n]]) for n in range(K))
    n_obs_c2 = sum(len(env_c2.ACTIVE_X_EVAL[env_c2.n_idx[n]]) for n in range(K))

    def to_steps(log, budget):
        times = [p[0] for p in log] + [budget]
        costs = [p[1] for p in log] + [log[-1][1]]
        return times, costs

    # --- NEW LIST TO SAVE DATA ---
    all_convergence_data = []

    for k in K_VALUES:
        print(f"  K={k}")

        init_c1   = env_c1.generate_dfs_cut_initial_solution(n_clusters=k, seed=CONVERGENCE_SEED)
        _, log_c1 = env_c1.VNS(init_c1, max_seconds=VNS_SECONDS_CONV,
                                report_test=False, random_state=CONVERGENCE_SEED,
                                track_convergence=True)

        init_c2   = env_c2.generate_dfs_cut_initial_solution(k_clusters=k, seed=CONVERGENCE_SEED)
        _, log_c2 = env_c2.VNS(init_c2, max_seconds=VNS_SECONDS_CONV,
                                random_state=CONVERGENCE_SEED,
                                track_convergence=True)

        sol_dp_c1    = dp_c1.solve(k_clusters=k)
        dp_cost_c1   = sum(d['cost'] for d in sol_dp_c1.values())
        dp_mse_c1    = dp_cost_c1 / n_obs_c1

        sol_dp_c2, _ = dp_c2.solve(k_clusters=k)
        dp_cost_c2   = sum(d['cost'] for d in sol_dp_c2.values())
        dp_mse_c2    = dp_cost_c2 / n_obs_c2

        t1, c1  = to_steps(log_c1, VNS_SECONDS_CONV)
        t2, c2  = to_steps(log_c2, VNS_SECONDS_CONV)
        c1_mse  = [c / n_obs_c1 for c in c1]
        c2_mse  = [c / n_obs_c2 for c in c2]
        
        # --- COLLECT MODEL SELECTION DATA (C1) ---
        for time_val, mse_val in zip(t1, c1_mse):
             all_convergence_data.append({
                 "seed": CONVERGENCE_SEED,
                 "K": k,
                 "method": "Model_Selection",
                 "time_s": time_val,
                 "mse": mse_val,
                 "dp_optimal_mse": dp_mse_c1
             })
             
        # --- COLLECT MODEL BUILDING DATA (C2) ---
        for time_val, mse_val in zip(t2, c2_mse):
             all_convergence_data.append({
                 "seed": CONVERGENCE_SEED,
                 "K": k,
                 "method": "Model_Building",
                 "time_s": time_val,
                 "mse": mse_val,
                 "dp_optimal_mse": dp_mse_c2
             })

        print(f"    MS improvements: {len(log_c1)-1}  |  MB improvements: {len(log_c2)-1}"
              f"  |  DP_MS={dp_mse_c1:.4f}  DP_MB={dp_mse_c2:.4f}")

    # --- SAVE CSV AT END OF LOOP ---
    df_conv = pd.DataFrame(all_convergence_data)
    csv_file_path = "experiment_2_convergence_results.csv"
    df_conv.to_csv(csv_file_path, index=False)
    print(f"\nConvergence data saved to {csv_file_path}")

    # --- PLOTTING ---
    df = df_conv
    k_values = sorted(df['K'].unique())
    seed = df['seed'].iloc[0]
    budget = df['time_s'].max()

    fig, axes = plt.subplots(2, 3, figsize=(18, 9), sharey=True)
    fig.suptitle(f"", fontsize=15, fontweight="bold", y=0.98)
    axes = axes.flatten()

    for i, (ax, k) in enumerate(zip(axes, k_values)):
        df_k = df[df['K'] == k]
        df_ms = df_k[df_k['method'] == 'Model_Selection']
        df_mb = df_k[df_k['method'] == 'Model_Building']
        
        dp_ms = df_ms['dp_optimal_mse'].iloc[0] if not df_ms.empty else None
        dp_mb = df_mb['dp_optimal_mse'].iloc[0] if not df_mb.empty else None
        
        if not df_ms.empty:
            ax.step(df_ms['time_s'], df_ms['mse'], where="post", 
                    color="#0072B2", linewidth=2.5, label="VNS MS")
            ax.axhline(dp_ms, color="#0072B2", linestyle=":", 
                       linewidth=1.5, label="DP MS")
            
        if not df_mb.empty:
            ax.step(df_mb['time_s'], df_mb['mse'], where="post", 
                    color="#E69F00", linewidth=2.5, label="VNS MB")
            ax.axhline(dp_mb, color="#E69F00", linestyle=":", 
                       linewidth=1.5, label="DP MB")
            
        ax.set_title(f"$K = {k}$", fontsize=13, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=11)
        
        if i % 3 == 0:
            ax.set_ylabel("Train MSE", fontsize=11)
            
        ax.grid(linestyle="--", alpha=0.4)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', 
               bbox_to_anchor=(0.5, 0.92), ncol=4, fontsize=12, frameon=False)

    plt.tight_layout()
    fig.subplots_adjust(top=0.85)

    output_plot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp2_convergence.pdf")
    os.makedirs(os.path.dirname(output_plot), exist_ok=True)
    plt.savefig(output_plot, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Gráfica generada exitosamente y guardada como '{output_plot}'")

else:  # RUN_MODE == "full"


    results = []

    print(f"\n--- Starting experiment ({len(PARTITION_SEEDS)} seeds x {len(K_VALUES)} K values) ---\n")

    for p_idx, p_seed in enumerate(PARTITION_SEEDS):
        print(f"\n{'='*65}")
        print(f"PARTITION {p_idx+1}/{len(PARTITION_SEEDS)}  |  seed={p_seed}")
        print(f"{'='*65}")

        lin_ref = make_pipeline(StandardScaler(), Ridge(fit_intercept=True, alpha=0.01))
        env_c1  = MT_C1(G, variables, location_info,
                        model=lin_ref, test_size=0.2, random_state=p_seed)

        proxy_engine = LinearProxy(use_sgd=False, alpha=0.01, fit_intercept=True)
        env_c2       = MT_C2(G, variables, location_info,
                             model_proxy=proxy_engine,
                             validation_strategy="train_naive",
                             random_state=p_seed, val_size=0.2)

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
            print(f"\n  K={k}")
            row = {"seed": p_seed, "K": k,
                   "time_precomp_c1": t_precomp_c1,
                   "time_precomp_c2": t_precomp_c2}

            # ---- DP MODEL SELECTION ----
            t0 = time.time()
            sol_dp_c1               = dp_c1.solve(k_clusters=k)
            row["time_dp_solve_c1"] = time.time() - t0
            row["time_dp_total_c1"] = row["time_dp_solve_c1"] + t_precomp_c1
            row["mse_test_dp_c1"]   = test_mse_multitask(env_c1, sol_dp_c1)  if sol_dp_c1 else float('nan')
            row["mse_train_dp_c1"]  = train_mse_multitask(env_c1, sol_dp_c1) if sol_dp_c1 else float('nan')
            print(f"    DP  Model Selection   test={row['mse_test_dp_c1']:.4f}  train={row['mse_train_dp_c1']:.4f}  ({row['time_dp_total_c1']:.1f}s)")

            # ---- VNS MODEL SELECTION ----
            t0 = time.time()
            init_c1    = env_c1.generate_dfs_cut_initial_solution(n_clusters=k, seed=p_seed)
            sol_vns_c1 = env_c1.VNS(init_c1, max_seconds=VNS_SECONDS,
                                      report_test=False, random_state=p_seed)
            row["time_vns_c1"]      = time.time() - t0
            row["mse_test_vns_c1"]  = test_mse_multitask(env_c1, sol_vns_c1)
            row["mse_train_vns_c1"] = train_mse_multitask(env_c1, sol_vns_c1)
            print(f"    VNS Model Selection   test={row['mse_test_vns_c1']:.4f}  train={row['mse_train_vns_c1']:.4f}  ({row['time_vns_c1']:.1f}s)")

            # ---- DP MODEL BUILDING ----
            t0 = time.time()
            sol_dp_c2, _            = dp_c2.solve(k_clusters=k)
            row["time_dp_solve_c2"] = time.time() - t0
            row["time_dp_total_c2"] = row["time_dp_solve_c2"] + t_precomp_c2
            row["mse_test_dp_c2"]   = test_mse_global(env_c2, sol_dp_c2)  if sol_dp_c2 else float('nan')
            row["mse_train_dp_c2"]  = train_mse_global(env_c2, sol_dp_c2) if sol_dp_c2 else float('nan')
            print(f"    DP  Model Building    test={row['mse_test_dp_c2']:.4f}  train={row['mse_train_dp_c2']:.4f}  ({row['time_dp_total_c2']:.1f}s)")

            # ---- VNS MODEL BUILDING ----
            t0 = time.time()
            init_c2    = env_c2.generate_dfs_cut_initial_solution(k_clusters=k, seed=p_seed)
            sol_vns_c2 = env_c2.VNS(init_c2, max_seconds=VNS_SECONDS, random_state=p_seed)
            row["time_vns_c2"]      = time.time() - t0
            row["mse_test_vns_c2"]  = test_mse_global(env_c2, sol_vns_c2)
            row["mse_train_vns_c2"] = train_mse_global(env_c2, sol_vns_c2)
            print(f"    VNS Model Building    test={row['mse_test_vns_c2']:.4f}  train={row['mse_train_vns_c2']:.4f}  ({row['time_vns_c2']:.1f}s)")

            # Gaps vs DP (test and train)
            row["gap_test_c1"]  = (row["mse_test_vns_c1"]  - row["mse_test_dp_c1"])  / row["mse_test_dp_c1"]  * 100
            row["gap_test_c2"]  = (row["mse_test_vns_c2"]  - row["mse_test_dp_c2"])  / row["mse_test_dp_c2"]  * 100
            row["gap_train_c1"] = (row["mse_train_vns_c1"] - row["mse_train_dp_c1"]) / row["mse_train_dp_c1"] * 100
            row["gap_train_c2"] = (row["mse_train_vns_c2"] - row["mse_train_dp_c2"]) / row["mse_train_dp_c2"] * 100
            print(f"    Gap (test)  MS={row['gap_test_c1']:+.2f}%  MB={row['gap_test_c2']:+.2f}%")
            print(f"    Gap (train) MS={row['gap_train_c1']:+.2f}%  MB={row['gap_train_c2']:+.2f}%")

            results.append(row)

    df_res = pd.DataFrame(results)

    # Save to CSV and Excel (raw + summary sheet)
    df_res.to_csv("experiment_results.csv", index=False)
    with pd.ExcelWriter("experiment_results.xlsx", engine="openpyxl") as writer:
        df_res.to_excel(writer, sheet_name="Raw results", index=False)
        numeric_cols = [c for c in df_res.columns if c != "seed"]
        summary = df_res.groupby("K")[numeric_cols].median().round(4)
        summary.to_excel(writer, sheet_name="Median by K")
    print("\nResults saved to experiment_results.csv and experiment_results.xlsx")

    # =============================================================================
    # 6. VISUALIZATION (Embedded from graficos2_2.py)
    # =============================================================================

    def plot_full_results(df, out_dir="."):
        out_dir = Path(out_dir)
        
        K_VALUES = sorted(df["K"].unique())
        N_SEEDS  = df["seed"].nunique()
        
        has_baselines = Path("baselines_air_quality.csv").exists()
        if has_baselines:
            df_base = pd.read_csv("baselines_air_quality.csv")
            mean_global_test  = df_base["global_mse_test"].mean()
            mean_global_train = df_base["global_mse_train"].mean()
            mean_local_test   = df_base["local_mse_test"].mean()
            mean_local_train  = df_base["local_mse_train"].mean()
            print(f"Baselines cargados correctamente.")
        else:
            print(f"[AVISO] No se encontró baselines_air_quality.csv. No se dibujarán las líneas base.")
            mean_global_test = mean_global_train = mean_local_test = mean_local_train = None

        STYLE = {
            "mse_test_dp_c1":   ("DP MS",  "#1f4e79", "-",  "o"),
            "mse_test_vns_c1":  ("VNS MS", "#0072B2", "--", "s"),
            "mse_test_dp_c2":   ("DP MB",   "#7b2d00", "-",  "^"),
            "mse_test_vns_c2":  ("VNS MB",  "#E69F00", "--", "D"),
            "mse_train_dp_c1":  ("DP MS",  "#1f4e79", "-",  "o"),
            "mse_train_vns_c1": ("VNS MS", "#0072B2", "--", "s"),
            "mse_train_dp_c2":  ("DP MB",   "#7b2d00", "-",  "^"),
            "mse_train_vns_c2": ("VNS MB",  "#E69F00", "--", "D"),
        }

        COLOR_DP_C1  = "#1f4e79"
        COLOR_VNS_C1 = "#0072B2"
        COLOR_DP_C2  = "#7b2d00"
        COLOR_VNS_C2 = "#E69F00"

        def save(fname):
            keep_figs = {
                "fig11_gaps_train_vs_test.pdf": "exp2_gap.pdf",
                "fig8_time_lines_vs_K.pdf": "exp2_times.pdf",
                "fig12_combinada_train_test_mse.pdf": "exp2_11.pdf"
            }
            basename = os.path.basename(fname)
            if basename in keep_figs:
                images_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
                os.makedirs(images_dir, exist_ok=True)
                path = os.path.join(images_dir, keep_figs[basename])
                plt.savefig(path, dpi=150, bbox_inches="tight")
                print(f"  Guardada: {path}")

        def boxplot_by_k(df, method_dict, ylabel, title, fname):
            colors = {k: v[1] for k, v in method_dict.items()}
            labels = [v[0] for v in method_dict.values()]
            fig, axes = plt.subplots(1, len(K_VALUES), figsize=(16, 6), sharey=True)
            if len(K_VALUES) == 1:
                axes = [axes]
            for ax, k in zip(axes, K_VALUES):
                subset     = df[df["K"] == k]
                data_boxes = [subset[col].dropna().values for col in method_dict.keys()]
                bp = ax.boxplot(data_boxes, patch_artist=True, widths=0.5,
                                medianprops=dict(color="black", linewidth=2))
                for patch, col in zip(bp["boxes"], method_dict.keys()):
                    patch.set_facecolor(colors[col])
                    patch.set_alpha(0.8)
                ax.set_title(f"K = {k}", fontsize=12)
                ax.set_xticks(range(1, len(method_dict) + 1))
                ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
                ax.set_ylabel(ylabel if ax is axes[0] else "")
                ax.grid(axis="y", linestyle="--", alpha=0.4)
            fig.suptitle("", fontsize=13)
            plt.tight_layout()
            save(fname)

        test_methods  = {k: v for k, v in STYLE.items() if k.startswith("mse_test")}
        train_methods = {k: v for k, v in STYLE.items() if k.startswith("mse_train")}

        print("── Figura 1: Boxplots Test MSE por K")
        boxplot_by_k(df, test_methods, "MSE (Test Set)",
                     "Test MSE by number of clusters K", "fig1_boxplots_test_mse.pdf")

        def lineplot_mean(df, method_dict, ylabel, title, fname, baselines=None):
            summary = df.groupby("K")[list(method_dict.keys())].mean()
            fig, ax  = plt.subplots(figsize=(10, 6)) 
            for col, (label, color, ls, marker) in method_dict.items():
                ax.plot(summary.index, summary[col], label=label, color=color,
                        linestyle=ls, marker=marker, linewidth=2, markersize=7)
            if baselines:
                for b_label, b_val, b_color in baselines:
                    if b_val is not None and not np.isnan(b_val):
                        ax.axhline(b_val, color=b_color, linestyle=":", linewidth=1.5,
                                   label=f"{b_label} ({b_val:.4f})")
            ax.set_xlabel("Number of clusters K", fontsize=12)
            ax.set_ylabel(ylabel, fontsize=12)
            ax.set_title(title, fontsize=13)
            ax.legend(fontsize=10, loc='upper right')
            ax.grid(linestyle="--", alpha=0.4)
            plt.tight_layout()
            save(fname)

        test_baselines = []
        train_baselines = []
        if has_baselines:
            test_baselines = [
                ("Global Baseline", mean_global_test, "#009E73"),
                ("Local Baseline", mean_local_test, "#D55E00")
            ]
            train_baselines = [
                ("Global Baseline", mean_global_train, "#009E73"),
                ("Local Baseline", mean_local_train, "#D55E00")
            ]

        print("── Figura 2: Media Test MSE vs K")
        lineplot_mean(df, test_methods, "MSE (Test Set)",
                        "Mean Test MSE vs K", "fig2_mean_test_mse_vs_K.pdf", 
                        baselines=test_baselines)

        print("── Figura 3: Boxplots Train MSE por K")
        boxplot_by_k(df, train_methods, "MSE (Train Set)",
                     "", "fig3_boxplots_train_mse.pdf")

        print("── Figura 4: Media Train MSE vs K")
        lineplot_mean(df, train_methods, "MSE (Train Set)",
                        "Mean Train MSE vs K", "fig4_mean_train_mse_vs_K.pdf",
                        baselines=train_baselines)

        def gap_barplot(df, gap_cols, labels, title, fname):
            gap_med = df.groupby("K")[gap_cols].mean()
            width   = 0.35
            x       = np.arange(len(K_VALUES))
            colors  = [COLOR_VNS_C1, COLOR_VNS_C2]
            fig, ax = plt.subplots(figsize=(9, 5))
            for i, (col, label, color) in enumerate(zip(gap_cols, labels, colors)):
                ax.bar(x + (i - 0.5) * width, gap_med[col], width,
                       label=label, color=color, alpha=0.8, edgecolor="black")
            ax.axhline(0, color="black", linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels([f"K={k}" for k in K_VALUES])
            ax.set_ylabel("Gap (%) relative to DP optimum", fontsize=12)
            ax.set_title(title, fontsize=13)
            ax.legend(fontsize=10)
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            plt.tight_layout()
            save(fname)

        print("── Figura 5: Gap test MSE")
        gap_barplot(df, ["gap_test_c1", "gap_test_c2"],
                    ["Gap MS (Test Set)", "Gap MB (Train Set)"],
                    "",
                    "fig5_gap_test.pdf")

        print("── Figura 6: Gap train MSE")
        gap_barplot(df, ["gap_train_c1", "gap_train_c2"],
                    ["Gap MS (Test Set)", "Gap MB (Train Set)"],
                    "",
                    "fig6_gap_train.pdf")

        print("── Figura 7: Comparativa de tiempos (barras apiladas media)")
        med_times = df.groupby("K")[[
            "time_precomp_c1", "time_dp_solve_c1",
            "time_precomp_c2", "time_dp_solve_c2",
            "time_vns_c1", "time_vns_c2",
        ]].mean()
        n_k   = len(K_VALUES)
        x     = np.arange(n_k)
        width = 0.18
        offsets = [-1.5, -0.5, 0.5, 1.5]
        fig, ax = plt.subplots(figsize=(13, 6))
        methods_time = [
            ("VNS\nMS", "time_vns_c1",    None,             COLOR_VNS_C1, "#aac4e8"),
            ("DP\nMS",  "time_dp_solve_c1","time_precomp_c1",COLOR_DP_C1,  "#6fa8d0"),
            ("VNS\nMB", "time_vns_c2",    None,             COLOR_VNS_C2, "#f5c99a"),
            ("DP\nMB",  "time_dp_solve_c2","time_precomp_c2",COLOR_DP_C2,  "#c4603a"),
        ]
        legend_patches = []
        for i, (label, col_solve, col_precomp, c_solve, c_pre) in enumerate(methods_time):
            pos     = x + offsets[i] * width
            precomp = med_times[col_precomp].values if col_precomp else np.zeros(n_k)
            solve   = med_times[col_solve].values
            ax.bar(pos, precomp, width, color=c_pre,   edgecolor="black", linewidth=0.5, alpha=0.9)
            ax.bar(pos, solve,   width, color=c_solve, edgecolor="black", linewidth=0.5, alpha=0.9,
                   bottom=precomp)
            for p, s, pre in zip(pos, solve, precomp):
                total = s + pre
                ax.text(p, total + 0.3, f"{total:.1f}s", ha="center", va="bottom", fontsize=6.5,
                        rotation=90)
            legend_patches.append(
                mpatches.Patch(facecolor=c_solve, edgecolor="black", label=f"{label.replace(chr(10),' ')} — resolución")
            )
            if col_precomp:
                legend_patches.append(
                    mpatches.Patch(facecolor=c_pre, edgecolor="black", label=f"{label.replace(chr(10),' ')} — precomputo")
                )
        ax.set_xticks(x)
        ax.set_xticklabels([f"K = {k}" for k in K_VALUES], fontsize=11)
        ax.set_ylabel("Time (seconds)", fontsize=12)
        ax.set_title("", fontsize=13, fontweight="bold")
        ax.legend(handles=legend_patches, fontsize=8, ncol=2, loc="upper left")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "fig7_time_comparison_stacked.pdf"))

        print("── Figura 8: Línea de tiempos media vs K")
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
        fig.suptitle("", fontsize=13)
        plt.tight_layout()
        save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "fig8_time_lines_vs_K.pdf"))

        print("── Figura 9: Ratio tiempo VNS / tiempo total DP")
        med = df.groupby("K")[
            ["time_vns_c1", "time_dp_total_c1",
             "time_vns_c2", "time_dp_total_c2"]
        ].mean()
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.plot(med.index, med["time_vns_c1"]    / med["time_dp_total_c1"],
                color=COLOR_VNS_C1, marker="s", linestyle="--", linewidth=2, markersize=7,
                label="VNS MS / DP MS (total)")
        ax.plot(med.index, med["time_vns_c2"]    / med["time_dp_total_c2"],
                color=COLOR_VNS_C2, marker="D", linestyle="--", linewidth=2, markersize=7,
                label="VNS MB / DP MB (total)")
        ax.axhline(1, color="black", linewidth=1, linestyle=":")
        ax.fill_between(med.index, 0, 1, alpha=0.07, color="green")
        ax.text(K_VALUES[-1], 0.5, "VNS más rápido", ha="right", va="center",
                color="green", fontsize=9, style="italic")
        ax.set_xlabel("K (número de clusters)", fontsize=12)
        ax.set_ylabel("Ratio  t_VNS / t_DP_total", fontsize=12)
        ax.set_title("¿Cuánto tiempo consume VNS respecto al DP completo?\n(ratio < 1 → VNS más rápido)", fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(linestyle="--", alpha=0.4)
        plt.tight_layout()
        save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "fig9_time_ratio_vns_vs_dp.pdf"))

        print("── Figura 10: Boxplots de tiempos por K")
        time_cols_c1 = {
            "time_precomp_c1":  ("DP Precomputo MS",  "#6fa8d0"),
            "time_dp_solve_c1": ("DP Resolución MS",  COLOR_DP_C1),
            "time_vns_c1":      ("VNS Resolución MS", COLOR_VNS_C1),
        }
        time_cols_c2 = {
            "time_precomp_c2":  ("DP Precomputo MB",  "#f5c99a"),
            "time_dp_solve_c2": ("DP Resolución MB",  COLOR_DP_C2),
            "time_vns_c2":      ("VNS Resolución MB", COLOR_VNS_C2),
        }
        fig, axes = plt.subplots(2, len(K_VALUES), figsize=(16, 9), sharey="row")
        for row_i, (method_dict, row_label) in enumerate([
            (time_cols_c1, "MS (C1)"),
            (time_cols_c2, "MB (C2)"),
        ]):
            for ax, k in zip(axes[row_i], K_VALUES):
                subset     = df[df["K"] == k]
                data_boxes = [subset[col].dropna().values for col in method_dict.keys()]
                colors_box = [v[1] for v in method_dict.values()]
                labels_box = [v[0] for v in method_dict.values()]
                bp = ax.boxplot(data_boxes, patch_artist=True, widths=0.5,
                                medianprops=dict(color="black", linewidth=2))
                for patch, color in zip(bp["boxes"], colors_box):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.85)
                ax.set_title(f"K = {k}", fontsize=10)
                ax.set_xticks(range(1, len(method_dict) + 1))
                ax.set_xticklabels(labels_box, rotation=30, ha="right", fontsize=7)
                if ax is axes[row_i][0]:
                    ax.set_ylabel(f"{row_label}\nTiempo (s)", fontsize=9)
                ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.suptitle("Distribución de tiempos por K y método\n(precomputo, resolución DP y resolución VNS)",
                     fontsize=13, fontweight="bold")
        plt.tight_layout()
        save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "fig10_time_boxplots.pdf"))

        print("── Figura 11: Comparativa de Gaps (Train vs Test)")
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, sharey=True)
        gap_med = df.groupby("K")[["gap_train_c1", "gap_train_c2", "gap_test_c1", "gap_test_c2"]].mean()
        width = 0.35
        x = np.arange(len(K_VALUES))
        ax_train = axes[0]
        ax_train.bar(x - width/2, gap_med["gap_train_c1"], width, 
                     label="MS", color=COLOR_VNS_C1, alpha=0.85, edgecolor="black")
        ax_train.bar(x + width/2, gap_med["gap_train_c2"], width, 
                     label="MB", color=COLOR_VNS_C2, alpha=0.85, edgecolor="black")
        ax_train.axhline(0, color="black", linewidth=1.2)
        ax_train.set_ylabel("Gap (%) — Train Set", fontsize=12)
        ax_train.legend(fontsize=11, loc="upper left", ncol=2)
        ax_train.grid(axis="y", linestyle="--", alpha=0.4)
        ax_test = axes[1]
        ax_test.bar(x - width/2, gap_med["gap_test_c1"], width, 
                    color=COLOR_VNS_C1, alpha=0.85, edgecolor="black")
        ax_test.bar(x + width/2, gap_med["gap_test_c2"], width, 
                    color=COLOR_VNS_C2, alpha=0.85, edgecolor="black")
        ax_test.axhline(0, color="black", linewidth=1.2)
        ax_test.set_xticks(x)
        ax_test.set_xticklabels([f"K = {k}" for k in K_VALUES], fontsize=11)
        ax_test.set_ylabel("Gap (%) — Test Set", fontsize=12)
        ax_test.set_xlabel("Number of clusters K", fontsize=12)
        ax_test.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "fig11_gaps_train_vs_test.pdf"))

        print("── Figura 12: Combinada Train MSE e Test MSE")
        summary_train = df.groupby("K")[list(train_methods.keys())].mean()
        summary_test  = df.groupby("K")[list(test_methods.keys())].mean()
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
        for col, (label, color, ls, marker) in train_methods.items():
            axes[0].plot(summary_train.index, summary_train[col], label=label, color=color,
                         linestyle=ls, marker=marker, linewidth=2, markersize=7)
        axes[0].set_xlabel("Number of clusters K", fontsize=12)
        axes[0].set_ylabel("MSE (Train Set)", fontsize=12)
        axes[0].legend(fontsize=10, loc='upper right')
        axes[0].grid(linestyle="--", alpha=0.4)
        for col, (label, color, ls, marker) in test_methods.items():
            axes[1].plot(summary_test.index, summary_test[col], label=label, color=color,
                         linestyle=ls, marker=marker, linewidth=2, markersize=7)
        axes[1].set_xlabel("Number of clusters K", fontsize=12)
        axes[1].set_ylabel("MSE (Test Set)", fontsize=12)
        axes[1].legend(fontsize=10, loc='upper right')
        axes[1].grid(linestyle="--", alpha=0.4)
        plt.tight_layout()
        save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "fig12_combinada_train_test_mse.pdf"))
        plt.show()
        
    plot_full_results(df_res)

    # =============================================================================
    # 7. SUMMARY TABLE
    # =============================================================================
    print("\n--- SUMMARY (medians over seeds) ---")
    summary_cols = [
        "mse_test_dp_c1", "mse_test_vns_c1", "mse_test_dp_c2", "mse_test_vns_c2",
        "mse_train_dp_c1", "mse_train_vns_c1", "mse_train_dp_c2", "mse_train_vns_c2",
        "gap_test_c1", "gap_test_c2", "gap_train_c1", "gap_train_c2"
    ]
    summary_all = df_res.groupby("K")[summary_cols].median()
    print(summary_all.round(4).to_string())
