"""
Alternative methods in the comparison on the real datasets (Comparison_real.py)
================================================================================
Same data, splits and test metrics as BikeSharing_cycle.py / BikeSharing_torus.py / AirQuality.py / Chickenpox.py /
CaliforniaHousing.py:
  bike_cycle, bike_torus, airquality, chickenpox, california : global and local models (Air Quality) and two-stage
                  baselines (KMeans, Ward-C, Spectral; see baselines.py) with one model per cluster fitted as in MB
                  (California: ridge regression on the county graph and on the complete graph)
  rmtl          : GraphMTL (one model per node) and CMTL of the R package RMTL
  netlasso_path : Network Lasso, test error of every lambda of the grid
  dtflr         : DTFLR (dtflr.R), test error of every lambda of the grid
The last three only support the squared loss, so they are run on Air Quality and on California with ridge
regression, on the county graph (california) and on the complete graph (california_complete).
The methods that depend on a random initialization (KMeans and Spectral) or on a random validation split (GraphMTL
and CMTL) are run with the 10 seeds of the VNS; the other ones are deterministic and are run once.

Usage: python Comparison_real_baselines.py bike_cycle | bike_torus | airquality | chickenpox | california
       python Comparison_real_baselines.py rmtl | netlasso_path | dtflr  [airquality,california,california_complete]
                                           [seeds, comma separated, to split the runs in parallel]
"""

import numpy as np
import pandas as pd
import networkx as nx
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

from C2.MT_model_building import MT_model_building as MT_C2
from C2.model_proxies import LinearProxy, PoissonRidgeProxy
from baselines import local_coefficients, baseline_partitions, n_disconnected, network_lasso, rmtl_fit, dtflr_path
from sklearn.cluster import KMeans

CASE = sys.argv[1] if len(sys.argv) > 1 else "airquality"
DATASETS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["airquality", "california", "california_complete"]
PARTITION = 42   # data partition of the comparison (the first one of AirQuality.py)
SEEDS = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(range(1, 11))   # seeds of the VNS
CAL_K = [2, 3, 5, 8, 10, 15, 20, 30, 50]
LAM_GRID = list(np.logspace(-2, 3, 40))
DTFLR_GRID = np.concatenate([[0.0], 2 ** np.linspace(np.log2(1e-5), np.log2(100.0), 60)])   # grid of Simu.R, extended up to 100

def poisson_deviance(y_true, y_pred):
    y_s = np.maximum(y_true, 1e-6)
    p_s = np.maximum(y_pred, 1e-6)
    return 2 * np.sum(y_s * np.log(y_s / p_s) - (y_s - p_s))

def test_error(env, assign, loss):
    """Mean test loss with one model per cluster fitted on the training data (as in MB)."""
    total, n_obs = 0.0, 0
    for nodes in assign.values():
        X_tr = np.vstack([env.STORAGE_X_TRAIN[env.n_idx[n]] for n in nodes])
        y_tr = np.concatenate([env.STORAGE_y_TRAIN[env.n_idx[n]].ravel() for n in nodes])
        X_te = np.vstack([env.STORAGE_X_TEST[env.n_idx[n]] for n in nodes])
        y_te = np.concatenate([env.STORAGE_y_TEST[env.n_idx[n]].ravel() for n in nodes])
        proxy = env.GLOBAL_MODEL_PROXY.clone()
        proxy.fit_precise(X_tr, y_tr)
        y_hat = proxy.predict(X_te)
        total += poisson_deviance(y_te, y_hat) if loss == "poisson" else np.sum((y_te - y_hat) ** 2)
        n_obs += len(y_te)
    return total / n_obs

def run_baselines(env, k_values, loss, tag):
    rows = []
    coefs = local_coefficients(env)
    for k in k_values:
        for seed in SEEDS:
            for name, (assign, t_b) in baseline_partitions(env, k, coefs, seed=seed).items():
                if name == "Ward-C" and seed != SEEDS[0]:   # deterministic
                    continue
                rows.append({"case": tag, "seed": seed, "K": k, "method": name, "K_obtained": len(assign),
                             "n_disconnected": n_disconnected(env.G, assign), "time": t_b,
                             "test_error": test_error(env, assign, loss)})
        print(f"  {tag} K={k} done", flush=True)
    return rows

def standardized_data(env):
    """Training and test data of every node, with the covariates standardized on the training data."""
    nodes = env.all_nodes_ordered
    X_all = np.vstack([env.STORAGE_X_TRAIN[env.n_idx[n]] for n in nodes])
    mu, sd = X_all.mean(axis=0), X_all.std(axis=0)
    sd[sd == 0] = 1.0
    train = {n: ((env.STORAGE_X_TRAIN[env.n_idx[n]] - mu) / sd, env.STORAGE_y_TRAIN[env.n_idx[n]].ravel()) for n in nodes}
    test = {n: ((env.STORAGE_X_TEST[env.n_idx[n]] - mu) / sd, env.STORAGE_y_TEST[env.n_idx[n]].ravel()) for n in nodes}
    return nodes, train, test

# =============================================================================
# DATA (same preprocessing as AirQuality.py and CaliforniaHousing.py)
# =============================================================================
def airquality_data():
    from ucimlrepo import fetch_ucirepo
    aq = fetch_ucirepo(id=360)
    df = pd.concat([aq.data.features, aq.data.targets], axis=1).replace(-200, np.nan)
    df['Timestamp'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    df['DayDate'] = df['Timestamp'].dt.date
    df = df.dropna(subset=['C6H6(GT)', 'Timestamp'])
    counts = df.groupby('DayDate')['Timestamp'].count()
    df = df[df['DayDate'].isin(counts[counts > 20].index)].copy()
    unique_days = sorted(df['DayDate'].unique())[:365]
    df = df[df['DayDate'].isin(unique_days)].copy()
    feature_cols = ['PT08.S1(CO)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'AH']
    df['hour'] = df['Timestamp'].dt.hour
    enc = pd.get_dummies(df, columns=['hour'], drop_first=True)
    names = feature_cols + [c for c in enc.columns if c.startswith('hour_')]
    enc[names] = enc[names].ffill().bfill()
    N = len(unique_days)
    enc['node_id'] = enc['DayDate'].map({d: i for i, d in enumerate(unique_days)})
    variables = {i: {"X": enc.loc[enc['node_id'] == i, names].values.astype(float),
                     "y": enc.loc[enc['node_id'] == i, 'C6H6(GT)'].values.astype(float)} for i in range(N)}
    G = nx.cycle_graph(N)
    loc = {i: (np.cos(2 * np.pi * i / N), np.sin(2 * np.pi * i / N)) for i in range(N)}
    return G, variables, loc

def airquality_env(G, variables, loc):
    return MT_C2(G.copy(), variables, loc, model_proxy=LinearProxy(use_sgd=False, alpha=0.01, fit_intercept=True),
                 validation_strategy="train_naive", test_size=0.2, random_state=PARTITION, split="block")

def california_env(graph):
    src = open(current_dir / "CaliforniaHousing.py").read().split("# 4. ENVIRONMENTS AND BASELINES")[0]
    old_argv, sys.argv = sys.argv, ["CaliforniaHousing.py", graph, "ridge"]
    scope = {"__file__": str(current_dir / "CaliforniaHousing.py"), "__name__": "california_data"}
    exec(src, scope)
    sys.argv = old_argv
    return MT_C2(scope["G"], scope["variables"], scope["location_info"],
                 model_proxy=LinearProxy(use_sgd=False, alpha=1.0, fit_intercept=True),
                 validation_strategy="train_naive", test_size=0.2, random_state=42)

rows = []

# =============================================================================
# BIKE SHARING: 24-HOUR CYCLE (temporal split)
# =============================================================================
if CASE == "bike_cycle":
    from ucimlrepo import fetch_ucirepo
    bike = fetch_ucirepo(id=275)
    X_df = bike.data.features.copy()
    y_all = bike.data.targets['cnt'].values.astype(float)
    hours_raw = X_df['hr'].values
    base_cols = ['season', 'mnth', 'holiday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'weekday', 'yr']
    dummies = ['season', 'mnth', 'weathersit', 'weekday', 'yr']
    X_cb = pd.get_dummies(X_df[base_cols], columns=dummies, drop_first=True).values.astype(float)
    X_ca = pd.get_dummies(X_df[base_cols + ['hr']], columns=dummies + ['hr'], drop_first=True).values.astype(float)
    G = nx.cycle_graph(24)
    loc = {h: (np.cos(2 * np.pi * h / 24), np.sin(2 * np.pi * h / 24)) for h in range(24)}
    for tag, X in (("bike_cycle_CB", X_cb), ("bike_cycle_CA", X_ca)):
        variables = {h: {"X": X[hours_raw == h], "y": y_all[hours_raw == h]} for h in range(24)}
        env = MT_C2(G.copy(), variables, loc, model_proxy=PoissonRidgeProxy(alpha=1.0),
                    validation_strategy="train_naive", random_state=42, split="temporal")
        rows += run_baselines(env, [2, 3, 4, 6, 8, 12, 16, 20], "poisson", tag)

# =============================================================================
# BIKE SHARING: 3D TORUS (temporal split), same data and model as BikeSharing_torus.py
# =============================================================================
if CASE == "bike_torus":
    from ucimlrepo import fetch_ucirepo
    bike = fetch_ucirepo(id=275)
    X_df = bike.data.features.copy()
    y_all = bike.data.targets['cnt'].values.astype(float)
    days, hours, seasons = X_df['weekday'].values, X_df['hr'].values, X_df['season'].values
    base_cols = ['mnth', 'holiday', 'workingday', 'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'yr']
    X_cb = pd.get_dummies(X_df[base_cols], columns=['mnth', 'weathersit', 'yr'], drop_first=True).values.astype(float)
    X_ca = pd.get_dummies(X_df[base_cols + ['season', 'weekday', 'hr']],
                          columns=['season', 'mnth', 'weathersit', 'weekday', 'hr', 'yr'], drop_first=True).values.astype(float)
    S, D, H = 4, 7, 24
    G = nx.Graph()
    for s in range(S):
        for d in range(D):
            for h in range(H):
                G.add_edge((s, d, h), (s, d, (h - 1) % H))
                G.add_edge((s, d, h), (s, (d - 1) % D, h))
                G.add_edge((s, d, h), ((s - 1) % S, d, h))
    loc = {n: (n[2] + 30 * n[0], -n[1] + 10 * n[0]) for n in G.nodes()}
    for tag, X in (("bike_torus_CB", X_cb), ("bike_torus_CA", X_ca)):
        variables = {}
        for (s, d, h) in G.nodes():
            mask = (seasons == s + 1) & (days == d) & (hours == h)
            variables[(s, d, h)] = {"X": X[mask], "y": y_all[mask]}
        env = MT_C2(G.copy(), variables, loc, model_proxy=PoissonRidgeProxy(alpha=1.0),
                    validation_strategy="train_naive", random_state=42, split="temporal")
        rows += run_baselines(env, [4, 12, 24, 48, 96, 150, 500], "poisson", tag)

# =============================================================================
# AIR QUALITY (C365, block split): global, local and two-stage baselines
# =============================================================================
if CASE == "airquality":
    G, variables, loc = airquality_data()
    env = airquality_env(G, variables, loc)
    for name, assign in (("Global", {0: list(G.nodes())}), ("Local", {i: [i] for i in G.nodes()})):
        rows.append({"case": "airquality", "seed": 0, "K": len(assign), "method": name, "K_obtained": len(assign),
                     "n_disconnected": 0, "test_error": test_error(env, assign, "mse")})
    rows += run_baselines(env, [3, 5, 8, 12, 20, 30], "mse", "airquality")

# =============================================================================
# CHICKENPOX (temporal split), same data and model as Chickenpox.py
# =============================================================================
if CASE == "chickenpox":
    src = open(current_dir / "Chickenpox.py").read().split("# 4. ENVIRONMENTS AND BASELINES")[0]
    old_argv, sys.argv = sys.argv, ["Chickenpox.py"]
    scope = {"__file__": str(current_dir / "Chickenpox.py"), "__name__": "chickenpox_data"}
    exec(src, scope)
    sys.argv = old_argv
    env = MT_C2(scope["G"], scope["variables"], scope["location_info"], model_proxy=PoissonRidgeProxy(alpha=1.0),
                validation_strategy="train_naive", test_size=0.2, split=scope["SPLIT"])
    rows += run_baselines(env, [2, 3, 4, 5, 6, 7, 8, 9, 10], "poisson", "chickenpox")

# =============================================================================
# CALIFORNIA (random split), ridge regression on the county graph and on the complete graph
# =============================================================================
if CASE == "california":
    for tag, graph in (("california", "county"), ("california_complete", "county_complete")):
        rows += run_baselines(california_env(graph), CAL_K, "mse", tag)

# =============================================================================
# RMTL: GRAPH-REGULARIZED MTL (GraphMTL) AND CLUSTERED MTL (CMTL)
# =============================================================================
# The penalties are chosen on a validation split of the training data (20% of the observations
# of the nodes with at least 5 of them), since the cross-validation of RMTL fails with nodes
# that have very few observations. CMTL is followed by one model refitted on each cluster.
def rmtl_rows(env, tag, seed, k_values):
    """GraphMTL and CMTL with the validation split and the k-means of the given seed."""
    nodes, data, test = standardized_data(env)
    rng = np.random.RandomState(seed)
    fit, val = {}, {}
    for n in nodes:
        X, y = data[n]
        m_val = np.zeros(len(y), dtype=bool)
        if len(y) >= 5:
            m_val[rng.choice(len(y), int(round(0.2 * len(y))), replace=False)] = True
        fit[n], val[n] = (X[~m_val], y[~m_val]), (X[m_val], y[m_val])
    sse = lambda W, C, d: sum(np.sum((d[n][1] - d[n][0] @ W[n] - C[n]) ** 2) for n in nodes)
    out = []

    t0 = time.time()
    l1 = min(10.0 ** np.arange(3, -5, -1), key=lambda l: sse(*rmtl_fit(env.G, nodes, fit, "Graph", lams=(l,)), val))
    W, C = rmtl_fit(env.G, nodes, data, "Graph", lams=(l1,))
    out.append({"case": tag, "seed": seed, "K": len(nodes), "method": "GraphMTL", "K_obtained": len(nodes),
                "n_disconnected": 0, "time": time.time() - t0, "lambda": l1,
                "test_error": sse(W, C, test) / sum(len(test[n][1]) for n in nodes)})

    for k in k_values:
        t0 = time.time()
        # RMTL can fail in its internal SVD for some penalties: those are skipped, and the final fit uses the best
        # penalties on the validation split for which it does not fail
        cand = []
        for l1 in (10.0, 1.0, 0.1, 0.01, 0.001, 0.0001):
            for l2 in (0.01, 0.1, 1.0):
                try:
                    cand.append((sse(*rmtl_fit(env.G, nodes, fit, "CMTL", k=k, lams=(l1, l2)), val), l1, l2))
                except Exception:
                    pass
        best = None
        for err, l1, l2 in sorted(cand):
            try:
                W, C = rmtl_fit(env.G, nodes, data, "CMTL", k=k, lams=(l1, l2))
            except Exception:
                continue
            best = (err, l1, l2)
            break
        if best is None:
            print(f"  CMTL {tag} seed={seed} K={k}: failed for every penalty", flush=True)
            continue
        lab = KMeans(k, n_init=10, random_state=seed).fit_predict(np.array([W[n] for n in nodes]))
        assign = {c: [n for n, l in zip(nodes, lab) if l == c] for c in np.unique(lab)}
        out.append({"case": tag, "seed": seed, "K": k, "method": "CMTL-refit", "K_obtained": len(assign),
                    "n_disconnected": n_disconnected(env.G, assign), "time": time.time() - t0,
                    "lambda": best[1], "lambda2": best[2], "test_error": test_error(env, assign, "mse")})
    print(f"  RMTL {tag} seed={seed} done", flush=True)
    return out

# =============================================================================
# NETWORK LASSO AND DTFLR: TEST ERROR OF EVERY LAMBDA OF THE GRID
# =============================================================================
def path_rows(path, lam_bic, env, tag, method, t):
    out = []
    for lam, lab in path:
        assign = {}
        for n in env.all_nodes_ordered:
            assign.setdefault(lab[n], []).append(n)
        out.append({"case": tag, "seed": 0, "method": method, "lambda": lam, "K": len(assign),
                    "bic_choice": lam == lam_bic, "time": t, "n_disconnected": n_disconnected(env.G, assign),
                    "test_error": test_error(env, assign, "mse")})
    print(f"  {method} {tag} done", flush=True)
    return out

def netlasso_rows(env, tag):
    nodes, data, _ = standardized_data(env)
    t0 = time.time()
    _, _, lam_bic, path = network_lasso(env.G, nodes, data, LAM_GRID, intercept=True, return_path=True)
    return path_rows(path, lam_bic, env, tag, "NetLasso", time.time() - t0)

def dtflr_rows(env, tag, ridge):
    nodes, data, _ = standardized_data(env)
    t0 = time.time()
    path = dtflr_path(env.G, nodes, data, DTFLR_GRID, ridge)
    lam_bic = min(path, key=lambda x: x[2])[0]
    return path_rows([(lam, lab) for lam, lab, _ in path], lam_bic, env, tag, "DTFLR", time.time() - t0)

for tag, graph in (("california", "county"), ("california_complete", "county_complete")):
    if CASE in ("rmtl", "netlasso_path", "dtflr") and tag in DATASETS:
        env = california_env(graph)
        if CASE == "rmtl":
            for seed in SEEDS:
                rows += rmtl_rows(env, tag, seed, CAL_K)
        if CASE == "netlasso_path":
            rows += netlasso_rows(env, tag)
        if CASE == "dtflr":
            rows += dtflr_rows(env, tag, ridge=1.0)
if CASE in ("rmtl", "netlasso_path", "dtflr") and "airquality" in DATASETS:
    G, variables, loc = airquality_data()
    env = airquality_env(G, variables, loc)
    if CASE == "rmtl":
        for seed in SEEDS:
            rows += rmtl_rows(env, "airquality", seed, [3, 5, 8, 12, 20, 30])
    if CASE == "netlasso_path":
        rows += netlasso_rows(env, "airquality")
    if CASE == "dtflr":
        rows += dtflr_rows(env, "airquality", ridge=0.01)

suffix = ("" if CASE in ("airquality", "bike_cycle", "bike_torus", "chickenpox", "california") else "_" + "-".join(DATASETS)) + \
         (f"_{SEEDS[0]}" if len(sys.argv) > 3 else "")
df_res = pd.DataFrame(rows)
df_res.to_csv(f"baselines_{CASE}{suffix}.csv", index=False)
print(df_res.groupby([c for c in ("case", "K", "method") if c in df_res])["test_error"].mean().round(4).to_string())
