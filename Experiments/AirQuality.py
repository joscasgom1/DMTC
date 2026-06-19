import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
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

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
ax = axes[0]
colors_bar = ['#d73027' if v > 0 else '#4575b4' for v in corr_with_target.values]
bars = ax.barh(corr_with_target.index, corr_with_target.values,
               color=colors_bar, edgecolor='black', alpha=0.85)
ax.axvline(0, color='black', linewidth=0.8)
for bar, val in zip(bars, corr_with_target.values):
    ax.text(val + 0.01 * np.sign(val), bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}", va='center', ha='left' if val > 0 else 'right', fontsize=9)
ax.set_xlabel("Pearson correlation with C6H6(GT)")
ax.set_title("Feature–target correlation", fontweight='bold')
ax.grid(axis='x', linestyle='--', alpha=0.4)

ax = axes[1]
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            mask=mask, ax=ax, vmin=-1, vmax=1,
            annot_kws={"size": 8}, linewidths=0.5)
ax.set_title("Inter-feature correlation matrix", fontweight='bold')

plt.suptitle("Feature selection analysis — Air Quality dataset", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("fig0_feature_selection.pdf", dpi=150, bbox_inches="tight")
plt.close()
print("Feature selection figure saved: fig0_feature_selection.pdf")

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

# Distribution of observations per node
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(range(K), obs_per_node, color="#4C72B0", alpha=0.8, edgecolor="black", linewidth=0.3)
ax.axhline(obs_series.mean(), color="red", linestyle="--", linewidth=1.5,
           label=f"Mean = {obs_series.mean():.1f}")
ax.set_xlabel("Node (day index)", fontsize=11)
ax.set_ylabel("Number of records", fontsize=11)
ax.set_title("Records per node (day)", fontweight="bold")
ax.legend(fontsize=9)
ax.grid(axis="y", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("fig_node_obs.pdf", dpi=150, bbox_inches="tight")
plt.close()
print("Node distribution figure saved: fig_node_obs.pdf")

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

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"VNS convergence — seed={CONVERGENCE_SEED} ({VNS_SECONDS_CONV}s budget)",
                fontsize=13, fontweight="bold")
    axes = axes.flatten()

    def to_steps(log, budget):
        times = [p[0] for p in log] + [budget]
        costs = [p[1] for p in log] + [log[-1][1]]
        return times, costs

    # --- NEW LIST TO SAVE DATA ---
    all_convergence_data = []

    for ax, k in zip(axes, K_VALUES):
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

        # --- ORIGINAL DRAWING (REMAINS THE SAME) ---
        ax.step(t1, c1_mse, where="post", color="#4C72B0", linewidth=2, label="VNS Model Selection")
        ax.axhline(dp_mse_c1, color="#4C72B0", linestyle=":", linewidth=1.5, label="DP Model Selection")
        ax.step(t2, c2_mse, where="post", color="#DD8452", linewidth=2, label="VNS Model Building")
        ax.axhline(dp_mse_c2, color="#DD8452", linestyle=":", linewidth=1.5, label="DP Model Building")
        ax.set_title(f"K = {k}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=9)
        ax.set_ylabel("Train MSE", fontsize=9)
        ax.legend(fontsize=8)
        ax.grid(linestyle="--", alpha=0.4)
        print(f"    MS improvements: {len(log_c1)-1}  |  MB improvements: {len(log_c2)-1}"
              f"  |  DP_MS={dp_mse_c1:.4f}  DP_MB={dp_mse_c2:.4f}")

    # --- SAVE CSV AT END OF LOOP ---
    df_conv = pd.DataFrame(all_convergence_data)
    df_conv.to_csv("experiment_2_convergence_results.csv", index=False)
    print("\nConvergence data saved to experiment_convergence_results.csv")

    plt.tight_layout()
    plt.savefig("fig_convergence.pdf", dpi=150, bbox_inches="tight")
    plt.close()
    print("Convergence figure saved: fig_convergence.pdf")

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
    # 6. VISUALIZATION
    # =============================================================================

    test_methods = {
        "mse_test_dp_c1":  ("DP Model Selection",  "#1f4e79", "-",  "o"),
        "mse_test_vns_c1": ("VNS Model Selection", "#4C72B0", "--", "s"),
        "mse_test_dp_c2":  ("DP Model Building",   "#7b2d00", "-",  "^"),
        "mse_test_vns_c2": ("VNS Model Building",  "#DD8452", "--", "D"),
    }
    train_methods = {
        "mse_train_dp_c1":  ("DP Model Selection",  "#1f4e79", "-",  "o"),
        "mse_train_vns_c1": ("VNS Model Selection", "#4C72B0", "--", "s"),
        "mse_train_dp_c2":  ("DP Model Building",   "#7b2d00", "-",  "^"),
        "mse_train_vns_c2": ("VNS Model Building",  "#DD8452", "--", "D"),
    }


    def boxplot_by_k(df, method_dict, ylabel, title, fname):
        colors_box = {k: v[1] for k, v in method_dict.items()}
        labels_box = [v[0] for v in method_dict.values()]
        fig, axes  = plt.subplots(1, len(K_VALUES), figsize=(16, 6), sharey=False)
        for ax, k in zip(axes, K_VALUES):
            subset     = df[df["K"] == k]
            data_boxes = [subset[col].dropna().values for col in method_dict.keys()]
            bp = ax.boxplot(data_boxes, patch_artist=True, widths=0.5,
                            medianprops=dict(color="black", linewidth=2))
            for patch, col in zip(bp["boxes"], method_dict.keys()):
                patch.set_facecolor(colors_box[col])
                patch.set_alpha(0.8)
            ax.set_title(f"K = {k}", fontsize=12)
            ax.set_xticks(range(1, len(method_dict) + 1))
            ax.set_xticklabels(labels_box, rotation=30, ha='right', fontsize=8)
            ax.set_ylabel(ylabel if ax is axes[0] else "")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.suptitle(f"{title}\n({len(PARTITION_SEEDS)} seeds, Air Quality dataset)", fontsize=13)
        plt.tight_layout()
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()


    def lineplot_median(df, method_dict, ylabel, title, fname):
        summary = df.groupby("K")[list(method_dict.keys())].median()
        fig, ax = plt.subplots(figsize=(9, 5))
        for col, (label, color, ls, marker) in method_dict.items():
            ax.plot(summary.index, summary[col], label=label, color=color,
                    linestyle=ls, marker=marker, linewidth=2, markersize=7)
        ax.set_xlabel("Number of clusters K", fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()


    def gap_barplot(df, gap_cols, labels, title, fname):
        gap_med = df.groupby("K")[gap_cols].median()
        width, x = 0.35, np.arange(len(K_VALUES))
        colors = ["#4C72B0", "#DD8452"]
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
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()


    # Figs 1–2: MSE Test
    boxplot_by_k(df_res, test_methods, "Test MSE",
                 "Test MSE by number of clusters K", "fig1_boxplots_test_mse.pdf")
    lineplot_median(df_res, test_methods, "Test MSE (median)",
                    "Median test MSE vs K — all methods", "fig2_median_test_mse_vs_K.pdf")

    # Figs 3–4: Train MSE
    boxplot_by_k(df_res, train_methods, "Train MSE",
                 "Train MSE by number of clusters K", "fig3_boxplots_train_mse.pdf")
    lineplot_median(df_res, train_methods, "Train MSE (median)",
                    "Median train MSE vs K — all methods", "fig4_median_train_mse_vs_K.pdf")

    # Fig 5: Gap on MSE test
    gap_barplot(df_res,
                ["gap_test_c1", "gap_test_c2"],
                ["Gap MS (test)", "Gap MB (test)"],
                "Optimality gap VNS vs DP — Test MSE (median over seeds)",
                "fig5_gap_test.pdf")

    # Fig 6: Gap on train MSE (fairer — same criterion as DP optimises)
    gap_barplot(df_res,
                ["gap_train_c1", "gap_train_c2"],
                ["Gap MS (train)", "Gap MB (train)"],
                "Optimality gap VNS vs DP — Train MSE (median over seeds)",
                "fig6_gap_train.pdf")

    print("Figures saved: fig0–fig6")

    # =============================================================================
    # 7. SUMMARY TABLE
    # =============================================================================
    print("\n--- SUMMARY (medians over seeds) ---")
    summary_cols = (
        list(test_methods.keys()) + list(train_methods.keys()) +
        ["gap_test_c1", "gap_test_c2", "gap_train_c1", "gap_train_c2"]
    )
    summary_all = df_res.groupby("K")[summary_cols].median()
    print(summary_all.round(4).to_string())
