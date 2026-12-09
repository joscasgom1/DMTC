# =============================================================================
# synthetic_scenarios.py
#
# Synthetic study of the paper.
#   scenario   : Scenarios S1-S5 (S1: N=50 n=50, S2: N=50 n=100, S3: N=100 n=50, S4: the data of
#                S3 on the complete graph, so the graph gives no information, S5: as S3 with
#                n=10, noisy local models). Methods: DTFLR, MS and MB with the true K, with K
#                selected by BIC and by validation (K in K_RANGE, independent of DTFLR) and with the
#                K estimated by DTFLR in the same replication. For validation, 20% of the data of every
#                node is held out, the VNS is run on the other 80% for every K, and the smallest K whose
#                validation error is within 5% of the minimum is kept, as in Comparison_real.py (the
#                reported solution is the one fitted on all the data).
#   noise      : Scenario S1 with increasing standard deviation of the error term,
#   separation : Scenario S1 with decreasing distance between the cluster coefficient vectors,
#                only MS and MB with the true K (recovery curves).
# The VNS is run for VNS_SECONDS seconds for every value of K.
#
# Usage: python synthetic_scenarios.py scenario | noise | separation [replicas] [levels, comma separated]
# =============================================================================
import sys
import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import adjusted_rand_score
warnings.filterwarnings("ignore")

try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()
project_root = current_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))
if str(current_dir) not in sys.path:
    sys.path.append(str(current_dir))

from C1.MT_model_selection import MT_model_selection as MT_C1
from C2.MT_model_building  import MT_model_building  as MT_C2
from C2.model_proxies      import LinearProxy
from compare_dtflr_vns import (init_r, run_dtflr, build_graph, ensure_group_connectivity,
                               pairwise_metrics, compute_bic, solution_to_labels, BETA_VALUES)

# =============================================================================
# PARAMETERS
# =============================================================================
FACTOR      = sys.argv[1] if len(sys.argv) > 1 else "scenario"
N_REPLICAS  = int(sys.argv[2]) if len(sys.argv) > 2 else 100
DATA_SEEDS  = list(range(1, N_REPLICAS + 1))
VNS_SECONDS = 2
ONLY_LEVELS = sys.argv[3].split(",") if len(sys.argv) > 3 else None
VALIDATION  = FACTOR == "scenario"
TRUE_K_ONLY = FACTOR != "scenario"   # only MS and MB with the true K (recovery curves)
TRUE_K      = 5
K_RANGE     = [3, 4, 5, 6, 7, 8] if not TRUE_K_ONLY else [TRUE_K]
TOL         = 0.05   # parsimonious validation: smallest K with validation error within 5% of the minimum
RDATA       = str(current_dir / "Station_info_50_5.RData")

BASE = {"noise": 1.0, "separation": 1.0, "n_obs": 50, "density": 0.5, "dim": 3, "complete": False}

LEVELS = {
    "scenario":   ["S1", "S2", "S3", "S4", "S5"],
    "noise":      [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0],
    "separation": [1.0, 0.75, 0.5, 0.35, 0.25, 0.2, 0.15, 0.125, 0.1, 0.075, 0.05, 0.025, 0.0],
}
SCENARIOS = {"S1": ("Station_info_50_5.RData", 50), "S2": ("Station_info_50_5.RData", 100),
             "S3": ("Station_info_100_5.RData", 50), "S4": ("Station_info_100_5.RData", 50),
             "S5": ("Station_info_100_5.RData", 10)}
S4_CFG = {"complete": True}

# =============================================================================
# SETTING CONSTRUCTION
# =============================================================================

def build_setting(cfg, station_df):
    """Graph, true groups and true coefficient vector of every node."""
    st = station_df.copy()
    G, location_info = build_graph(st, cfg["density"])
    G = ensure_group_connectivity(G, st)
    if not nx.is_connected(G):
        comps = list(nx.connected_components(G))
        for a, b in zip(comps[:-1], comps[1:]):
            G.add_edge(min(a), min(b))

    if cfg["complete"]:
        G.add_edges_from(list(nx.non_edges(G)))

    p = cfg["dim"]
    groups = st["group_ID"].values.astype(int)
    B = np.array([BETA_VALUES[g] for g in range(1, TRUE_K + 1)], dtype=float)
    if p > 3:
        B = np.hstack([B, np.random.RandomState(123).normal(0, 3, size=(TRUE_K, p - 3))])
    B = B.mean(axis=0) + cfg["separation"] * (B - B.mean(axis=0))
    betas = B[groups - 1]
    return G, location_info, groups, betas

def generate(cfg, betas, data_seed):
    N, p, n = betas.shape[0], cfg["dim"], cfg["n_obs"]
    rng = np.random.RandomState(data_seed)
    cov = 0.5 ** np.abs(np.subtract.outer(np.arange(p), np.arange(p)))
    variables = {}
    for i in range(N):
        X = rng.multivariate_normal(np.zeros(p), cov, size=n)
        variables[i] = {"X": X, "y": X @ betas[i] + rng.normal(0, cfg["noise"], n)}
    return variables

# =============================================================================
# METRICS
# =============================================================================

def node_betas(m_obj, sol, N, p):
    est = np.zeros((N, p))
    for cid, data in sol.items():
        if isinstance(data["model"], (int, np.integer)):
            coef = m_obj.GLOBAL_MODELS[m_obj.n_idx[data["model"]]].coef_
        else:
            coef = data["model"].base_model.coef_
        for node in data["nodes"]:
            est[node] = coef
    return est

def test_mse(beta_est, variables_test):
    return float(np.mean([np.mean((v["X"] @ beta_est[i] - v["y"]) ** 2)
                          for i, v in variables_test.items()]))

def metrics(beta_est, labels, betas, groups, variables_test, k):
    sens, spec = pairwise_metrics(labels, groups)
    return {"beta_mse": float(np.mean((beta_est - betas) ** 2)),
            "mse_test": test_mse(beta_est, variables_test),
            "K": k, "sens": sens, "spec": spec, "ari": adjusted_rand_score(groups, np.asarray(labels))}

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    station_df = init_r(RDATA)
    rows = []
    t_global = time.time()

    levels = LEVELS[FACTOR]
    if TRUE_K_ONLY and ONLY_LEVELS is not None:   # numeric factors: the levels are given in the command line
        levels = [float(v) for v in ONLY_LEVELS]
    for level in levels:
        if ONLY_LEVELS is not None and str(level) not in ONLY_LEVELS:
            continue
        cfg = dict(BASE)
        if FACTOR == "scenario":
            station_df = init_r(str(current_dir / SCENARIOS[level][0]))
            cfg["n_obs"] = SCENARIOS[level][1]
            if level == "S4":
                cfg.update(S4_CFG)
        else:
            cfg[FACTOR] = level
        G, location_info, groups, betas = build_setting(cfg, station_df)
        N, p, n = len(groups), cfg["dim"], cfg["n_obs"]
        A = nx.to_numpy_array(G, nodelist=range(N))
        print(f"\n{'='*65}\n  {FACTOR} = {level}  |  edges={G.number_of_edges()}  "
              f"sizes={np.bincount(groups)[1:].tolist()}\n{'='*65}")

        for seed in DATA_SEEDS:
            t0 = time.time()
            variables      = generate(cfg, betas, seed)
            variables_test = generate(cfg, betas, seed + 10000)
            base = {"factor": FACTOR, "level": level, "seed": seed}

            # ---- DTFLR ----
            X_all = np.vstack([variables[i]["X"] for i in range(N)])
            y_all = np.concatenate([variables[i]["y"] for i in range(N)])
            k_dtflr = None
            if not TRUE_K_ONLY:
                try:
                    t1 = time.time()
                    d = run_dtflr(X_all, y_all, N, n, A=A)
                    k_dtflr = int(d["K_hat"])
                    rows.append({**base, "method": "DTFLR", "time": time.time() - t1,
                                 **metrics(d["beta"], d["membership"], betas, groups, variables_test, d["K_hat"])})
                except Exception as e:
                    print(f"  [seed={seed}] DTFLR error: {e}")

            # ---- MS and MB for every K in K_RANGE ----
            m1 = MT_C1(G, variables, location_info, test_size=0.0, random_state=seed,
                       model=LinearRegression(fit_intercept=False))
            m2 = MT_C2(G, variables, location_info,
                       LinearProxy(base_model=Ridge(alpha=0.0, fit_intercept=False)),
                       validation_strategy="train_naive", random_state=seed, test_size=0.0)
            sweep = {}
            for k in K_RANGE:
                t1 = time.time()
                s1 = m1.VNS(m1.generate_dfs_cut_initial_solution(k, seed=seed),
                            max_seconds=VNS_SECONDS, report_test=False, random_state=seed)
                t_ms = time.time() - t1
                t1 = time.time()
                s2 = m2.VNS(m2.generate_dfs_cut_initial_solution(k_clusters=k, seed=seed),
                            max_seconds=VNS_SECONDS, random_state=seed)
                t_mb = time.time() - t1
                sweep[k] = {"MS": (s1, compute_bic(s1, n, p), t_ms, m1),
                            "MB": (s2, compute_bic(s2, n, p), t_mb, m2)}

            # ---- K estimated by DTFLR (VNS also run for it if it is outside K_RANGE) ----
            if k_dtflr is not None and k_dtflr not in sweep:
                t1 = time.time()
                s1 = m1.VNS(m1.generate_dfs_cut_initial_solution(k_dtflr, seed=seed),
                            max_seconds=VNS_SECONDS, report_test=False, random_state=seed)
                t_ms = time.time() - t1
                t1 = time.time()
                s2 = m2.VNS(m2.generate_dfs_cut_initial_solution(k_clusters=k_dtflr, seed=seed),
                            max_seconds=VNS_SECONDS, random_state=seed)
                t_mb = time.time() - t1
                sweep[k_dtflr] = {"MS": (s1, compute_bic(s1, n, p), t_ms, m1),
                                  "MB": (s2, compute_bic(s2, n, p), t_mb, m2)}

            # ---- K selected by validation (20% of every node held out) ----
            val_error = {"MS": {}, "MB": {}}
            if VALIDATION:
                v1 = MT_C1(G, variables, location_info, test_size=0.2, random_state=seed,
                           model=LinearRegression(fit_intercept=False))
                v2 = MT_C2(G, variables, location_info,
                           LinearProxy(base_model=Ridge(alpha=0.0, fit_intercept=False)),
                           validation_strategy="train_naive", random_state=seed, test_size=0.2)
                for k in K_RANGE:
                    s1 = v1.VNS(v1.generate_dfs_cut_initial_solution(k, seed=seed),
                                max_seconds=VNS_SECONDS, report_test=False, random_state=seed)
                    s2 = v2.VNS(v2.generate_dfs_cut_initial_solution(k_clusters=k, seed=seed),
                                max_seconds=VNS_SECONDS, random_state=seed)
                    val_error["MS"][k] = v1.get_global_test_cost(s1)
                    val_error["MB"][k] = v2.get_global_test_error(s2)

            for meth in ("MS", "MB"):
                if VALIDATION:
                    e_min = min(val_error[meth].values())
                    k_val = min(k for k in K_RANGE if val_error[meth][k] <= (1 + TOL) * e_min)
                    s, _, _, m_obj = sweep[k_val][meth]
                    rows.append({**base, "method": f"{meth}(Val.)", "time": np.nan,
                                 **{f"val_K{k}": val_error[meth][k] for k in K_RANGE},
                                 **metrics(node_betas(m_obj, s, N, p), solution_to_labels(s, N),
                                           betas, groups, variables_test, k_val)})
                s, _, t, m_obj = sweep[TRUE_K][meth]
                rows.append({**base, "method": f"{meth}(Ora.)", "time": t,
                             **metrics(node_betas(m_obj, s, N, p), solution_to_labels(s, N),
                                       betas, groups, variables_test, TRUE_K)})
                if k_dtflr is not None:
                    s, _, t, m_obj = sweep[k_dtflr][meth]
                    rows.append({**base, "method": f"{meth}(DTFLR K)", "time": t,
                                 **metrics(node_betas(m_obj, s, N, p), solution_to_labels(s, N),
                                           betas, groups, variables_test, k_dtflr)})
                if TRUE_K_ONLY:
                    continue
                k_bic = min(K_RANGE, key=lambda k: sweep[k][meth][1])
                s, _, _, m_obj = sweep[k_bic][meth]
                rows.append({**base, "method": f"{meth}(BIC)", "time": sum(sweep[k][meth][2] for k in K_RANGE),
                             **metrics(node_betas(m_obj, s, N, p), solution_to_labels(s, N),
                                       betas, groups, variables_test, k_bic)})

            print(f"  Seed {seed:>3}/{N_REPLICAS} ({time.time() - t0:.1f}s)", flush=True)

        df_res = pd.DataFrame(rows)
        df_res.to_csv(f"synthetic_{FACTOR}" + (f"_{'-'.join(ONLY_LEVELS)}" if ONLY_LEVELS else "") + ".csv", index=False)
        print(df_res[df_res["level"] == level].groupby("method")[["beta_mse", "mse_test", "K", "sens", "spec"]]
              .mean().round(4).to_string())

    print(f"\nTotal time: {time.time() - t_global:.0f}s")
