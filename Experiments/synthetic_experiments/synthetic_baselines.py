# =============================================================================
# synthetic_baselines.py
#
# Other methods of the literature on Scenarios S1-S5 (same data and seeds as
# synthetic_scenarios.py, so the results can be compared run by run):
#   Global   : a single model fitted to the data of all the nodes
#   Local    : one model per node
#   KMeans   : k-means on the local coefficient vectors (two-stage, ignores the graph)
#   Ward-C   : Ward clustering of the local coefficients restricted to merge adjacent
#              clusters (spatially constrained clustering / regionalization)
#   Spectral : spectral clustering of the graph (graph partitioning, ignores the data)
#   NetLasso : Network Lasso (Hallac et al., 2015), lambda chosen by BIC
#   GraphMTL : graph-regularized multitask learning (R package RMTL), one model per node
#   CMTL     : clustered multitask learning (R package RMTL), k-means of its coefficients
#              and one model per cluster
# The methods that need the number of clusters use the K selected by MB with validation in the
# same replication, read from the CSV files of synthetic_scenarios.py scenario (working directory),
# as in the comparison on the real datasets (Comparison_real.py). The penalties of GraphMTL and
# CMTL are chosen on a validation split (20% of the observations of every node), as in
# Comparison_real_baselines.py.
#
# Usage: python synthetic_baselines.py [replicas] [scenarios, comma separated]
# =============================================================================
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
warnings.filterwarnings("ignore")

try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()
for p in (current_dir.parent.parent, current_dir.parent, current_dir):
    if str(p) not in sys.path:
        sys.path.append(str(p))

N_REPLICAS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
ONLY_LEVELS = sys.argv[2].split(",") if len(sys.argv) > 2 else None
sys.argv = [sys.argv[0], "scenario"]   # synthetic_scenarios reads its arguments at import
import synthetic_scenarios as fd
from C2.MT_model_building import MT_model_building as MT_C2
from C2.model_proxies import LinearProxy
from baselines import local_coefficients, baseline_partitions, n_disconnected, network_lasso, rmtl_fit

LAM_GRID = list(np.logspace(-2, 3, 40))

# K selected by MB with validation in every scenario and replication (synthetic_scenarios.py)
mb_val = pd.concat([pd.read_csv(f) for f in sorted(Path(".").glob("synthetic_scenario*.csv"))])
mb_val = mb_val[mb_val["method"] == "MB(Val.)"]
K_MB_VAL = {(lv, sd): int(k) for lv, sd, k in zip(mb_val["level"], mb_val["seed"], mb_val["K"])}

def settings():
    """(scenario, cfg, station data) of every scenario to run."""
    for scen, (rdata, n_obs) in fd.SCENARIOS.items():
        cfg = dict(fd.BASE)
        cfg["n_obs"] = n_obs
        if scen == "S4":
            cfg.update(fd.S4_CFG)
        yield scen, cfg, fd.init_r(str(current_dir / rdata))

def cluster_models(m2, assign, N, p):
    """Coefficients of every node with one model per cluster, as in MB."""
    sol = m2.sol_definition_from_dict(assign)
    return fd.node_betas(m2, sol, N, p), fd.solution_to_labels(sol, N)

def validation_split(data, seed):
    rng = np.random.RandomState(seed)
    fit, val = {}, {}
    for i, (X, y) in data.items():
        m = np.zeros(len(y), dtype=bool)
        m[rng.choice(len(y), int(round(0.2 * len(y))), replace=False)] = True
        fit[i], val[i] = (X[~m], y[~m]), (X[m], y[m])
    return fit, val

def sse(W, C, data):
    return sum(np.sum((y - X @ W[i] - C[i]) ** 2) for i, (X, y) in data.items())

if __name__ == "__main__":
    rows = []
    for level, cfg, station_df in settings():
        if ONLY_LEVELS is not None and str(level) not in ONLY_LEVELS:
            continue
        G, location_info, groups, betas = fd.build_setting(cfg, station_df)
        N, p = len(groups), cfg["dim"]
        nodes = list(range(N))
        for seed in range(1, N_REPLICAS + 1):
            variables = fd.generate(cfg, betas, seed)
            variables_test = fd.generate(cfg, betas, seed + 10000)
            data = {i: (variables[i]["X"], variables[i]["y"]) for i in nodes}
            fit, val = validation_split(data, seed)
            m2 = MT_C2(G, variables, location_info, LinearProxy(base_model=Ridge(alpha=0.0, fit_intercept=False)),
                       validation_strategy="train_naive", test_size=0.0)

            k = K_MB_VAL[(level, seed)]
            base = {"factor": "scenario", "level": level, "seed": seed, "K_mb_val": k}

            # global model and one model per node
            for name, assign in (("Global", {0: nodes}), ("Local", {i: [i] for i in nodes})):
                t0 = time.time()
                B, labels = cluster_models(m2, assign, N, p)
                rows.append({**base, "method": name, "time": time.time() - t0, "n_disconnected": 0,
                             **fd.metrics(B, labels, betas, groups, variables_test, len(assign))})

            # two-stage baselines
            for name, (assign, t_b) in baseline_partitions(m2, k, local_coefficients(m2), seed=seed).items():
                B, labels = cluster_models(m2, assign, N, p)
                rows.append({**base, "method": name, "time": t_b, "n_disconnected": n_disconnected(G, assign),
                             **fd.metrics(B, labels, betas, groups, variables_test, len(assign))})

            # Network Lasso
            t0 = time.time()
            Bd, lab, lam = network_lasso(G, nodes, data, LAM_GRID)
            labels = np.array([lab[i] for i in nodes])
            rows.append({**base, "method": "NetLasso", "time": time.time() - t0, "lambda": lam, "n_disconnected": 0,
                         **fd.metrics(np.array([Bd[i] for i in nodes]), labels, betas, groups, variables_test,
                                      len(set(labels)))})

            # GraphMTL: one model per node
            t0 = time.time()
            l1 = min(10.0 ** np.arange(3, -5, -1), key=lambda l: sse(*rmtl_fit(G, nodes, fit, "Graph", lams=(l,)), val))
            W, C = rmtl_fit(G, nodes, data, "Graph", lams=(l1,))
            B = np.array([W[i] for i in nodes])
            mse_test = float(np.mean([np.mean((variables_test[i]["y"] - variables_test[i]["X"] @ B[i] - C[i]) ** 2)
                                      for i in nodes]))
            rows.append({**base, "method": "GraphMTL", "time": time.time() - t0, "lambda": l1, "K": N,
                         "beta_mse": float(np.mean((B - betas) ** 2)), "mse_test": mse_test})

            # CMTL: clusters of its coefficients and one model per cluster
            t0 = time.time()
            try:
                best = None
                for l1 in (10.0, 1.0, 0.1, 0.01, 0.001, 0.0001):
                    for l2 in (0.01, 0.1, 1.0):
                        err = sse(*rmtl_fit(G, nodes, fit, "CMTL", k=k, lams=(l1, l2)), val)
                        if best is None or err < best[0]:
                            best = (err, l1, l2)
                W, C = rmtl_fit(G, nodes, data, "CMTL", k=k, lams=best[1:])
            except Exception as e:   # RMTL can fail in its internal SVD
                print(f"  {level} seed {seed}: CMTL failed ({e})", flush=True)
            else:
                lab = KMeans(k, n_init=10, random_state=seed).fit_predict(np.array([W[i] for i in nodes]))
                assign = {c: list(np.where(lab == c)[0]) for c in np.unique(lab)}
                B, labels = cluster_models(m2, assign, N, p)
                rows.append({**base, "method": "CMTL", "time": time.time() - t0, "lambda": best[1],
                             "lambda2": best[2], "n_disconnected": n_disconnected(G, assign),
                             **fd.metrics(B, labels, betas, groups, variables_test, len(assign))})
            print(f"  {level} seed {seed}", flush=True)

        df = pd.DataFrame(rows)
        df.to_csv("synthetic_baselines_scenario" + (f"_{'-'.join(ONLY_LEVELS)}" if ONLY_LEVELS else "") + ".csv",
                  index=False)
        print(df[df.level == level].groupby("method")[["K", "beta_mse", "mse_test", "sens", "spec", "ari",
                                                       "n_disconnected", "time"]]
              .mean().round(4).to_string(), flush=True)
