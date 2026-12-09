"""
Selection of K by validation in the comparison of methods on the real datasets (Comparison_real.py)
====================================================================================================
For the data partition of the comparison (partition seed 42) of BikeSharing_cycle.py, AirQuality.py,
Chickenpox.py and CaliforniaHousing.py, the training data of every node is split again, with the same kind of split as the
train/test split, into inner training data and validation data (20%). MS and MB are solved with the VNS on the
inner training data for every K of the grid of the comparison, with the same models and time limit as in the
experiments, and the validation error of every solution is stored. Comparison_real.py selects the K with the
smallest validation error and takes the test error of the solution obtained with all the training data from
the results of the experiments.

The validation error of every K is stored for the 10 seeds of the VNS, and Comparison_real.py averages it over them.
California is run on the county graph and on the complete graph, with ridge regression and with regression trees.

Usage: python Comparison_real_K_validation.py bike | torus | airquality | chickenpox | california | california_tree |
                                              california_complete | california_complete_tree  [values of K]
"""

import numpy as np
import pandas as pd
import time
import warnings
import sys
from pathlib import Path

warnings.filterwarnings("ignore")

try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()

project_root = current_dir.parent
for p in (project_root, current_dir):
    if str(p) not in sys.path:
        sys.path.append(str(p))

from sklearn.model_selection import train_test_split

DATASET = sys.argv[1] if len(sys.argv) > 1 else "california"
INNER_SEED = 1042   # seed of the inner (validation) split
CAL_K = [2, 3, 5, 8, 10, 15, 20, 30, 50]
K_GRID = {"bike": [2, 3, 4, 6, 8, 12, 16, 20], "torus": [4, 12, 24, 48, 96, 150, 500], "airquality": [3, 5, 8, 12, 20, 30],
          "chickenpox": [2, 3, 4, 5, 6, 7, 8, 9, 10], "california": CAL_K, "california_tree": CAL_K,
          "california_complete": CAL_K, "california_complete_tree": CAL_K}   # as in Comparison_real.py
# data partition and VNS seed of every run: the data partition of the comparison and the 10 seeds of the VNS
SEEDS_10 = [(42, s) for s in range(1, 11)]

# script of the experiment, arguments, end of the data and evaluation part and split
CAL = ("CaliforniaHousing.py", "# 4. ENVIRONMENTS AND BASELINES", "random")
SETUP = {"bike": ("BikeSharing_cycle.py", [], "# 4. MAIN LOOP", "temporal"),
         "torus": ("BikeSharing_torus.py", [], "# 4. MAIN LOOP (VNS)", "temporal"),
         "airquality": ("AirQuality.py", [], "# 5. EXPERIMENT DISPATCH", "block"),
         "chickenpox": ("Chickenpox.py", [], "# 4. ENVIRONMENTS AND BASELINES", "temporal"),
         "california": (CAL[0], ["county", "ridge"], CAL[1], CAL[2]),
         "california_tree": (CAL[0], ["county", "tree"], CAL[1], CAL[2]),
         "california_complete": (CAL[0], ["county_complete", "ridge"], CAL[1], CAL[2]),
         "california_complete_tree": (CAL[0], ["county_complete", "tree"], CAL[1], CAL[2])}
script, args, end, SPLIT = SETUP[DATASET]
runs = SEEDS_10
K_VALUES = [int(k) for k in sys.argv[2].split(",")] if len(sys.argv) > 2 else K_GRID[DATASET]
SUFFIX = f"_K{sys.argv[2].replace(',', '-')}" if len(sys.argv) > 2 else ""

# data, graph and evaluation functions of the experiment
src = open(current_dir / script).read().split(end)[0]
old_argv, sys.argv = sys.argv, [script] + args
scope = {"__file__": str(current_dir / script), "__name__": "experiment_data"}
exec(src, scope)
sys.argv = old_argv
G, location_info, VNS_SECONDS = scope["G"], scope["location_info"], scope["VNS_SECONDS"]
MT_C1, MT_C2 = scope["MT_C1"], scope["MT_C2"]

if DATASET == "bike":
    from C2.model_proxies import PoissonRidgeProxy
    data_ms, data_mb = scope["variables_no_hr"], scope["variables_with_hr"]   # MS CB and MB CA
    make_ms = lambda: scope["PoissonRidgeCV"](alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
    make_mb = lambda: PoissonRidgeProxy(alpha=1.0)
    loss, error_ms, error_mb = "deviance_poisson", scope["test_mse_multitask"], scope["test_mse_global"]
elif DATASET == "torus":
    # same models as BikeSharing_torus.py: MS without and MB with the season, day and hour indicators
    data_ms, data_mb = scope["variables_no_struct"], scope["variables_with_struct"]
    make_ms = lambda: scope["PoissonRidgeCV"](alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0])
    make_mb = lambda: scope["PoissonRidgeProxy"](alpha=1.0)
    loss, error_ms, error_mb = "deviance_poisson", scope["test_deviance_multitask"], scope["test_deviance_global"]
elif DATASET == "airquality":
    from C2.model_proxies import LinearProxy
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    data_ms = data_mb = scope["variables"]
    make_ms = lambda: make_pipeline(StandardScaler(), Ridge(fit_intercept=True, alpha=0.01))
    make_mb = lambda: LinearProxy(use_sgd=False, alpha=0.01, fit_intercept=True)
    loss, error_ms, error_mb = "mse", scope["test_mse_multitask"], scope["test_mse_global"]
elif DATASET == "chickenpox":
    from C2.model_proxies import PoissonRidgeProxy
    data_ms = data_mb = scope["variables"]
    make_ms = lambda: scope["PoissonRidgeCV"]()
    make_mb = lambda: PoissonRidgeProxy(alpha=1.0)
    loss, error_ms, error_mb = "deviance_poisson", scope["dev_multitask"], scope["dev_global"]
elif args[1] == "tree":
    # same models as CaliforniaHousing.py
    data_ms = data_mb = scope["variables"]
    make_ms = lambda: scope["DecisionTreeRegressor"](max_depth=4, min_samples_leaf=5, random_state=42)
    make_mb = lambda: scope["DecisionTreeProxy"](max_depth=4, min_samples_leaf=5)
    loss, error_ms, error_mb = "mse", scope["mse_multitask"], scope["mse_global"]
else:
    from C2.model_proxies import LinearProxy
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    data_ms = data_mb = scope["variables"]
    make_ms = lambda: make_pipeline(StandardScaler(), Ridge(fit_intercept=True, alpha=1.0))
    make_mb = lambda: LinearProxy(use_sgd=False, alpha=1.0, fit_intercept=True)
    loss, error_ms, error_mb = "mse", scope["mse_multitask"], scope["mse_global"]

def training_part(variables, seed):
    """Training data of every node with the train/test split of MT_model_selection and MT_model_building."""
    out = {}
    for idx, node in enumerate(G.nodes()):
        X, y = np.asarray(variables[node]["X"]), np.asarray(variables[node]["y"])
        n_test = max(1, int(round(len(y) * 0.2)))
        if SPLIT == "temporal":
            X, y = X[:-n_test], y[:-n_test]
        elif SPLIT == "block":
            start = np.random.RandomState(seed + idx).randint(len(y))
            keep = np.ones(len(y), dtype=bool)
            keep[(start + np.arange(n_test)) % len(y)] = False
            X, y = X[keep], y[keep]
        else:
            X, _, y, _ = train_test_split(X, y, test_size=0.2, random_state=seed)
        out[node] = {"X": X, "y": y}
    return out

rows = []
for p_seed, v_seed in runs:
    train_ms, train_mb = training_part(data_ms, p_seed), training_part(data_mb, p_seed)
    n_train = sum(len(d["y"]) for d in train_mb.values())
    p_ms = next(iter(data_ms.values()))["X"].shape[1] + 1
    p_mb = next(iter(data_mb.values()))["X"].shape[1] + 1
    env_ms = MT_C1(G, train_ms, location_info, model=make_ms(), test_size=0.2, random_state=INNER_SEED,
                   split=SPLIT, loss=loss)
    env_mb = MT_C2(G, train_mb, location_info, model_proxy=make_mb(), validation_strategy="train_naive",
                   test_size=0.2, random_state=INNER_SEED, split=SPLIT)
    for k in K_VALUES:
        t0 = time.time()
        sol_ms = env_ms.VNS(env_ms.generate_dfs_cut_initial_solution(k, seed=v_seed), max_seconds=VNS_SECONDS,
                            report_test=False, random_state=v_seed)
        sol_mb = env_mb.VNS(env_mb.generate_dfs_cut_initial_solution(k_clusters=k, seed=v_seed),
                            max_seconds=VNS_SECONDS, random_state=v_seed)
        rows.append({"dataset": DATASET, "partition": p_seed, "seed": v_seed, "K": k,
                     "val_MS": error_ms(env_ms, sol_ms), "val_MB": error_mb(env_mb, sol_mb),
                     "n_train": n_train, "p_MS": p_ms, "p_MB": p_mb})
        print(f"  partition={p_seed} K={k}  val MS={rows[-1]['val_MS']:.4f}  MB={rows[-1]['val_MB']:.4f}  "
              f"({time.time() - t0:.1f}s)", flush=True)

pd.DataFrame(rows).to_csv(f"exp_kvalidation_{DATASET}{SUFFIX}.csv", index=False)
