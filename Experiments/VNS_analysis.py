import os
"""
Experiment: analysis of the VNS (Supplementary Material)
========================================================
All runs use a fixed data partition (PARTITION_SEED) so that the variability only comes
from the VNS seed, and the quantities are computed on the training objective.
  "ablation"    : full VNS vs. VNS without each shaking neighborhood, without the
                  static-model proxy (MB) and with every order of the local search.
  "convergence" : objective gap to the DP optimum vs. time, several VNS seeds (cycles only).
  "proxy"       : computational savings of the static-model proxy in MB: time and
                  number of model fits of Refine Boundaries with and without proxy,
                  and inside the whole VNS (Air Quality only).
  "seeds"       : final training objective of several VNS seeds (robustness to the seed).
Datasets: "airquality" (C365) and "bike" (C24), where the DP gives the exact optimum used
as reference, "chickenpox" (county graph of Hungary), "california" (county graph, ridge regression),
"california_tree" (county graph, regression trees), "california_complete" and "california_tree_complete"
(same on the complete graph), "torus" (Bike Sharing 3D torus) and "synthetic_s1" (Scenario S1, first
replication), where the reference is the best objective found over all the runs of the same method and K.
The tables of the Supplementary Material are built from the CSV files by VNS_analysis_tables.py.

Usage: python VNS_analysis.py ablation | convergence | proxy | seeds
                              [airquality | bike | chickenpox | california | california_tree |
                               california_complete | california_tree_complete | torus | synthetic_s1] [K list]
"""

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import time
import itertools
import copy
import warnings
import sys
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()

project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from C1.MT_model_selection import MT_model_selection as MT_C1, SpatialDP_model_selection as SpatialDP_Multitask
from C2.MT_model_building  import MT_model_building  as MT_C2, SpatialDP_model_building  as SpatialDP
from C2.model_proxies import LinearProxy, PoissonRidgeProxy, DecisionTreeProxy
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

# =============================================================================
# PARAMETERS
# =============================================================================
RUN_MODE       = sys.argv[1] if len(sys.argv) > 1 else "ablation"
DATASET        = sys.argv[2] if len(sys.argv) > 2 else "airquality"
K_VALUES       = {"airquality": [5, 12, 30], "bike": [3, 6, 12], "chickenpox": [3, 6, 10], "california": [5, 10, 20],
                  "california_tree": [5, 10, 20], "california_complete": [5, 10, 20],
                  "california_tree_complete": [5, 10, 20], "torus": [12, 48, 150], "synthetic_s1": [5]}[DATASET]
VNS_SEEDS      = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
PARTITION_SEED = 42
VNS_SECONDS    = {"airquality": 15, "bike": 10, "chickenpox": 5, "california": 20, "california_tree": 20,
                  "california_complete": 20, "california_tree_complete": 20, "torus": 20,
                  "synthetic_s1": 2}[DATASET]   # same as the main experiments
VNS_SECONDS_CONV = 4 * VNS_SECONDS                                                      # convergence budget
if len(sys.argv) > 3:                                                                 # optional subset of K (parallel runs)
    K_VALUES = [int(k) for k in sys.argv[3].split(",")]
SUFFIX         = ("" if DATASET == "airquality" else f"_{DATASET}") + (f"_K{sys.argv[3].replace(',', '-')}" if len(sys.argv) > 3 else "")

# Variants of the VNS: (name, shakings, local search order, use_proxy)
FULL_ORDER = ("graft", "split_merge", "refine")
VARIANTS = [("Full", (1, 2, 3, 4), FULL_ORDER, True)]
for s in (1, 2, 3, 4):
    VARIANTS.append((f"No N{s}", tuple(x for x in (1, 2, 3, 4) if x != s), FULL_ORDER, True))
VARIANTS.append(("No shaking", (), FULL_ORDER, True))
VARIANTS.append(("No proxy", (1, 2, 3, 4), FULL_ORDER, False))
for order in itertools.permutations(FULL_ORDER):
    if order != FULL_ORDER:
        VARIANTS.append(("LS " + "-".join(order), (1, 2, 3, 4), order, True))

# runs the data section of an experiment script (up to marker) and returns its variables
def load_script(name, marker, argv):
    src = open(current_dir / name).read().split(marker)[0]
    old_argv, sys.argv = sys.argv, [name] + argv
    scope = {"__file__": str(current_dir / name), "__name__": "data_only"}
    exec(src, scope)
    sys.argv = old_argv
    return scope

# =============================================================================
# 1. DATA AND ENVIRONMENTS (same preprocessing and models as the main experiments)
# =============================================================================
if DATASET == "airquality":
    print("--- Loading Air Quality dataset ---")
    air_quality = fetch_ucirepo(id=360)
    df = pd.concat([air_quality.data.features, air_quality.data.targets], axis=1)

    df = df.replace(-200, np.nan)
    df['Timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    df['DayDate']   = df['Timestamp'].dt.date
    df = df.dropna(subset=['C6H6(GT)', 'Timestamp'])

    counts      = df.groupby('DayDate')['Timestamp'].count()
    valid_days  = counts[counts > 20].index
    df_filtered = df[df['DayDate'].isin(valid_days)].copy()
    unique_days = sorted(df_filtered['DayDate'].unique())[:365]
    df_filtered = df_filtered[df_filtered['DayDate'].isin(unique_days)].copy()

    feature_cols = ['PT08.S1(CO)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'AH']
    target_col = 'C6H6(GT)'

    df_filtered['hour'] = df_filtered['Timestamp'].dt.hour
    df_encoded = pd.get_dummies(df_filtered, columns=['hour'], drop_first=True)
    X_columns = feature_cols + [c for c in df_encoded.columns if 'hour_' in c]
    df_encoded[X_columns] = df_encoded[X_columns].ffill().bfill()

    N             = len(unique_days)
    G             = nx.cycle_graph(N)
    pos_dict      = nx.circular_layout(G)
    location_info = {i: tuple(pos_dict[i]) for i in range(N)}

    variables   = {}
    day_to_node = {date: i for i, date in enumerate(unique_days)}
    df_encoded['node_id'] = df_encoded['DayDate'].map(day_to_node)
    for node_id in range(N):
        mask = (df_encoded['node_id'] == node_id).values
        variables[node_id] = {
            "X": df_encoded.loc[mask, X_columns].values.astype(float),
            "y": df_encoded.loc[mask, target_col].values.astype(float),
        }

    lin_ref = make_pipeline(StandardScaler(), Ridge(fit_intercept=True, alpha=0.01))
    env_c1  = MT_C1(G, variables, location_info, model=lin_ref, test_size=0.2,
                    random_state=PARTITION_SEED, split="block")
    env_c2  = MT_C2(G, variables, location_info,
                    model_proxy=LinearProxy(use_sgd=False, alpha=0.01, fit_intercept=True),
                    validation_strategy="train_naive", random_state=PARTITION_SEED,
                    test_size=0.2, split="block")
    ENVS = {"MS": env_c1, "MB": env_c2}

if DATASET == "bike":
    sc = load_script("BikeSharing_cycle.py", "# 3. TEST EVALUATION FUNCTIONS", [])
    G, location_info = sc["G"], sc["location_info"]
    env_c1 = MT_C1(G, sc["variables_no_hr"], location_info,
                   model=sc["PoissonRidgeCV"](alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]), test_size=0.2,
                   random_state=PARTITION_SEED, split="temporal", loss='deviance_poisson')
    env_c2 = MT_C2(G, sc["variables_no_hr"], location_info, model_proxy=PoissonRidgeProxy(alpha=1.0),
                   validation_strategy="train_naive", random_state=PARTITION_SEED, split="temporal")
    env_c3 = MT_C2(G, sc["variables_with_hr"], location_info, model_proxy=PoissonRidgeProxy(alpha=1.0),
                   validation_strategy="train_naive", random_state=PARTITION_SEED, split="temporal")
    ENVS = {"MS CB": env_c1, "MB CB": env_c2, "MB CA": env_c3}

if DATASET == "torus":
    sc = load_script("BikeSharing_torus.py", "# 4. MAIN LOOP", [])
    G, location_info = sc["G"], sc["location_info"]
    env_c1 = MT_C1(G, sc["variables_no_struct"], location_info,
                   model=sc["PoissonRidgeCV"](alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]), test_size=0.2,
                   random_state=PARTITION_SEED, split="temporal", loss='deviance_poisson')
    env_c2 = MT_C2(G, sc["variables_no_struct"], location_info, model_proxy=PoissonRidgeProxy(alpha=1.0),
                   validation_strategy="train_naive", random_state=PARTITION_SEED, split="temporal")
    env_c3 = MT_C2(G, sc["variables_with_struct"], location_info, model_proxy=PoissonRidgeProxy(alpha=1.0),
                   validation_strategy="train_naive", random_state=PARTITION_SEED, split="temporal")
    ENVS = {"MS CB": env_c1, "MB CB": env_c2, "MB CA": env_c3}

if DATASET == "chickenpox":
    sc = load_script("Chickenpox.py", "# 5. MAIN LOOP", [])
    G = sc["G"]
    ENVS = {"MS": sc["env_A"], "MB": sc["env_B"]}

if DATASET.startswith("california"):
    # county graph or complete graph (no connectivity constraint), ridge regression or regression trees
    from sklearn.tree import DecisionTreeRegressor
    tree = "tree" in DATASET
    sc = load_script("CaliforniaHousing.py", "# 4. ENVIRONMENTS AND BASELINES",
                     ["county_complete" if DATASET.endswith("complete") else "county", "tree" if tree else "ridge"])
    G, location_info = sc["G"], sc["location_info"]
    if tree:
        model = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=42)
        proxy = DecisionTreeProxy(max_depth=4, min_samples_leaf=5)
    else:
        model = make_pipeline(StandardScaler(), Ridge(fit_intercept=True, alpha=1.0))
        proxy = LinearProxy(use_sgd=False, alpha=1.0, fit_intercept=True)
    env_c1 = MT_C1(G, sc["variables"], location_info, model=model, test_size=0.2, random_state=PARTITION_SEED, loss='mse')
    env_c2 = MT_C2(G, sc["variables"], location_info, model_proxy=proxy, validation_strategy="train_naive",
                   test_size=0.2, random_state=PARTITION_SEED)
    ENVS = {"MS": env_c1, "MB": env_c2}

if DATASET == "synthetic_s1":
    # Scenario S1 of the synthetic study, first replication, with the models of synthetic_scenarios.py
    # (all the data are used for training)
    from sklearn.linear_model import LinearRegression
    sys.path.append(str(current_dir / "synthetic_experiments"))
    old_argv, sys.argv = sys.argv, ["synthetic_scenarios.py", "scenario"]   # synthetic_scenarios reads its arguments at import
    import synthetic_scenarios as fd
    sys.argv = old_argv
    cfg = dict(fd.BASE)
    G, location_info, groups, betas = fd.build_setting(cfg, fd.init_r(fd.RDATA))
    variables = fd.generate(cfg, betas, 1)
    env_c1 = MT_C1(G, variables, location_info, test_size=0.0, random_state=1, model=LinearRegression(fit_intercept=False))
    env_c2 = MT_C2(G, variables, location_info, LinearProxy(base_model=Ridge(alpha=0.0, fit_intercept=False)),
                   validation_strategy="train_naive", random_state=1, test_size=0.0)
    ENVS = {"MS": env_c1, "MB": env_c2}

# =============================================================================
# 2. EXACT REFERENCE (DP on the cycles)
# =============================================================================
dp_sol = {}
if DATASET in ("airquality", "bike"):
    for meth, env in ENVS.items():
        if isinstance(env, MT_C1):
            dp = SpatialDP_Multitask(env)
            dp.validate_and_order()
            dp.precompute_costs()
            for k in K_VALUES:
                dp_sol[(meth, k)] = dp.solve(k_clusters=k)
        else:
            dp = SpatialDP(env)
            dp.validate_and_order()
            dp.precompute_test_costs(use_precise=False)
            for k in K_VALUES:
                dp_sol[(meth, k)] = dp.solve(k_clusters=k)[0]

env_ref = next(e for e in ENVS.values() if isinstance(e, MT_C2))   # same data partition for all the methods
n_train = sum(len(env_ref.STORAGE_y_TRAIN[env_ref.n_idx[n]]) for n in env_ref.all_nodes_ordered)
n_test  = sum(len(env_ref.STORAGE_y_TEST[env_ref.n_idx[n]]) for n in env_ref.all_nodes_ordered)

def objective(meth, sol):
    env = ENVS[meth]
    if isinstance(env, MT_C1):
        return sum(d['cost'] for d in sol.values())
    return sum(env.update_cluster_center(d['nodes'])[1] for d in sol.values())

# the DP partitions are evaluated with the same objective as the VNS solutions (with Poisson
# models, the costs stored during the DP and the refitted objective differ slightly)
dp_obj = {key: objective(key[0], sol) for key, sol in dp_sol.items()}

def test_mse(meth, sol):
    env = ENVS[meth]
    if n_test == 0:
        return np.nan
    if isinstance(env, MT_C1):
        return env.get_global_test_cost(sol) / n_test
    return env.get_global_test_error(sol) / n_test

def run_vns(meth, k, v_seed, max_seconds, shakings=(1, 2, 3, 4), ls_order=FULL_ORDER,
            use_proxy=True, track=False):
    env = ENVS[meth]
    if isinstance(env, MT_C1):
        init = env.generate_dfs_cut_initial_solution(n_clusters=k, seed=v_seed)
        return env.VNS(init, max_seconds=max_seconds, report_test=False, random_state=v_seed,
                       shakings=shakings, ls_order=ls_order, track_convergence=track)
    init = env.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
    return env.VNS(init, max_seconds=max_seconds, random_state=v_seed, shakings=shakings,
                   ls_order=ls_order, use_proxy=use_proxy, track_convergence=track)

# gap (%) to the DP optimum on the cycles, or to the best objective found over all the runs
# of the same method and K on the general graphs
def add_gap(df):
    if dp_obj:
        df["ref_obj"] = [dp_obj[(m, k)] for m, k in zip(df["method"], df["K"])]
    else:
        df["ref_obj"] = df.groupby(["method", "K"])["obj"].transform("min")
    df["gap"] = 100 * (df["obj"] - df["ref_obj"]) / df["ref_obj"]
    return df

# =============================================================================
# 3. ABLATION
# =============================================================================
if RUN_MODE == "ablation":
    results = []
    for k in K_VALUES:
        for name, shakings, ls_order, use_proxy in VARIANTS:
            for meth, env in ENVS.items():
                if isinstance(env, MT_C1) and not use_proxy:
                    continue
                for v_seed in VNS_SEEDS:
                    t0 = time.time()
                    sol = run_vns(meth, k, v_seed, VNS_SECONDS, shakings, ls_order, use_proxy)
                    results.append({"K": k, "variant": name, "method": meth, "seed": v_seed,
                                    "obj": objective(meth, sol), "mse_test": test_mse(meth, sol),
                                    "time": time.time() - t0})
                sub = pd.DataFrame(results[-len(VNS_SEEDS):])
                print(f"  K={k:<3} {meth} {name:<28} obj={sub['obj'].mean():.4f} (sd {sub['obj'].std():.4f})", flush=True)
        pd.DataFrame(results).to_csv(f"exp_vns_ablation{SUFFIX}.csv", index=False)

    df_ab = add_gap(pd.DataFrame(results))
    df_ab.to_csv(f"exp_vns_ablation{SUFFIX}.csv", index=False)
    print("\n--- Mean gap (%) to the reference ---")
    print(df_ab.pivot_table(index="variant", columns=["method", "K"], values="gap", aggfunc="mean").round(2).to_string())

# =============================================================================
# 4. CONVERGENCE
# =============================================================================
if RUN_MODE == "convergence":
    grid = np.linspace(0, VNS_SECONDS_CONV, 121)
    rows = []
    for k in K_VALUES:
        for meth, env in ENVS.items():
            for v_seed in VNS_SEEDS:
                sol, log = run_vns(meth, k, v_seed, VNS_SECONDS_CONV, track=True)
                t_log = np.array([t for t, _ in log])
                c_log = np.array([c for _, c in log])
                t_test = np.array([t for t, _ in env.test_log])
                c_test = np.array([c for _, c in env.test_log])
                for t in grid:
                    i = np.searchsorted(t_log, t, side="right") - 1
                    j = np.searchsorted(t_test, t, side="right") - 1
                    rows.append({"K": k, "method": meth, "seed": v_seed, "time_s": t,
                                 "gap": 100 * (c_log[i] - dp_obj[(meth, k)]) / dp_obj[(meth, k)],
                                 "mse_train": c_log[i] / n_train,
                                 "mse_test": c_test[j] / n_test})
                print(f"  K={k:<3} {meth} seed={v_seed}  final gap={rows[-1]['gap']:.2f}%")
    df_conv = pd.DataFrame(rows)
    df_conv.to_csv(f"exp_vns_convergence{SUFFIX}.csv", index=False)

    # ---- gap (%) vs time: median and interquartile range ----
    colors = {"MS": "#0072B2", "MB": "#E69F00", "MS CB": "#0072B2", "MB CB": "#E69F00", "MB CA": "#CC79A7"}
    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(14, 4.5), sharey=True)
    for ax, k in zip(axes, K_VALUES):
        for meth in ENVS:
            sub = df_conv[(df_conv['K'] == k) & (df_conv['method'] == meth)]
            q = sub.groupby('time_s')['gap'].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(q.index, q[0.5], color=colors[meth], linewidth=2, label=meth)
            ax.fill_between(q.index, q[0.25], q[0.75], color=colors[meth], alpha=0.2)
        ax.axvline(VNS_SECONDS, color="gray", linestyle=":", linewidth=1.2)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title(f"K = {k}", fontsize=12)
        ax.set_xlabel("Time (s)", fontsize=12)
        ax.grid(linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Gap (%) to DP optimum — Train Set", fontsize=12)
    axes[0].legend(fontsize=11, loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", f"exp{3 if DATASET == 'bike' else 2}_gap_time.pdf"), dpi=150, bbox_inches="tight")
    plt.show()

# =============================================================================
# 5. PROXY: COMPUTATIONAL SAVINGS (MB)
# =============================================================================
if RUN_MODE == "proxy":
    fit_counter = {"n": 0, "t": 0.0}
    refine_counter = {"n": 0, "t": 0.0}
    original_update = env_c2.update_cluster_center
    original_refine = env_c2.refine_boundaries_incremental

    def counted_update(nodes_set, cluster_id=None):
        t0 = time.time()
        out = original_update(nodes_set, cluster_id=cluster_id)
        fit_counter["n"] += 1
        fit_counter["t"] += time.time() - t0
        return out

    def counted_refine(solution):
        t0 = time.time()
        out = original_refine(solution)
        refine_counter["n"] += 1
        refine_counter["t"] += time.time() - t0
        return out

    env_c2.update_cluster_center = counted_update
    env_c2.refine_boundaries_incremental = counted_refine

    rows_micro, rows_macro = [], []
    for k in K_VALUES:
        for v_seed in VNS_SEEDS:
            # ---- (1) one pass of Refine Boundaries from the same starting solution ----
            init = env_c2.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed)
            for use_proxy in (True, False):
                sol = copy.deepcopy(init)
                env_c2.use_proxy = use_proxy
                env_c2.dirty_clusters = set(sol.keys())
                cost0 = sum(d['cost'] for d in sol.values())
                fit_counter.update(n=0, t=0.0)
                t0 = time.time()
                sol = original_refine(sol)
                elapsed = time.time() - t0
                cost1 = sum(d['cost'] for d in sol.values())
                rows_micro.append({"K": k, "seed": v_seed, "proxy": use_proxy, "time": elapsed,
                                   "fits": fit_counter["n"], "fit_time": fit_counter["t"],
                                   "improvement (%)": 100 * (cost0 - cost1) / cost0})

            # ---- (2) whole VNS with the same budget ----
            for use_proxy in (True, False):
                fit_counter.update(n=0, t=0.0)
                refine_counter.update(n=0, t=0.0)
                sol, log = run_vns("MB", k, v_seed, VNS_SECONDS, use_proxy=use_proxy, track=True)
                obj = objective("MB", sol)
                rows_macro.append({"K": k, "seed": v_seed, "proxy": use_proxy, "fits": fit_counter["n"],
                                   "fit_time": fit_counter["t"], "refine_calls": refine_counter["n"],
                                   "refine_time": refine_counter["t"],
                                   "time_per_refine": refine_counter["t"] / max(refine_counter["n"], 1),
                                   "improvements": len(log) - 1,
                                   "gap": 100 * (obj - dp_obj[("MB", k)]) / dp_obj[("MB", k)]})
            print(f"  K={k} seed={v_seed} done", flush=True)

    df_micro, df_macro = pd.DataFrame(rows_micro), pd.DataFrame(rows_macro)
    df_micro.to_csv("exp_vns_proxy_micro.csv", index=False)
    df_macro.to_csv("exp_vns_proxy_macro.csv", index=False)
    print("\n--- One pass of Refine Boundaries (mean over seeds) ---")
    print(df_micro.groupby(["K", "proxy"])[["time", "fits", "improvement (%)"]].mean().round(4).to_string())
    print("\n--- Whole VNS, 15 s (mean over seeds) ---")
    print(df_macro.groupby(["K", "proxy"])[["fits", "refine_calls", "time_per_refine", "improvements", "gap"]].mean().round(3).to_string())

# =============================================================================
# 6. ROBUSTNESS TO THE SEED: FINAL TRAINING OBJECTIVE OF EVERY SEED
# =============================================================================
if RUN_MODE == "seeds":
    rows = []
    for k in K_VALUES:
        for meth in ENVS:
            for v_seed in VNS_SEEDS:
                sol = run_vns(meth, k, v_seed, VNS_SECONDS)
                rows.append({"K": k, "method": meth, "seed": v_seed, "obj": objective(meth, sol),
                             "mse_test": test_mse(meth, sol)})
            print(f"  K={k:<3} {meth} done", flush=True)
            pd.DataFrame(rows).to_csv(f"exp_vns_seeds{SUFFIX}.csv", index=False)
    df_seeds = add_gap(pd.DataFrame(rows))
    df_seeds.to_csv(f"exp_vns_seeds{SUFFIX}.csv", index=False)
    print(df_seeds.groupby(["method", "K"])["gap"].agg(["mean", "std", "max"]).round(3).to_string())
