import os
# =============================================================================
# compare_dtflr_vns.py
#
# Head-to-head comparison between:
#   - DTFLR  : Distributed Spanning-Tree-based Fused Lasso Regression (R)
#   - VNS-C1 : Model Selection
#   - VNS-C2 : Model Building
#
# VNS methods are run twice:
#   (a) with K equal to the number of clusters estimated by DTFLR
#   (b) with K = 5 (true number of clusters)
#
# Data is generated in Python (numpy) and passed to R via rpy2,
# so both methods work on exactly the same datasets.
#
# Required files in the same folder as this script:
#   - functions.R
#   - Station_info_50_5.RData
#   - Station_info_100_5.RData
#   - C1/MT_model_selection.py  (+ C1/__init__.py)
#   - C2/MT_model_building.py   (+ C2/__init__.py)
#   - C2/model_proxies.py
#
# Scenario to be selected with parameter SCENARIO_IDX
# =============================================================================
import sys
import time
import warnings
import copy
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree as scipy_mst
from scipy.sparse import csr_matrix
from sklearn.linear_model import LinearRegression
warnings.filterwarnings("ignore")
# --------------------------------------------------------------------------- #
# Path setup
# --------------------------------------------------------------------------- #
try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()
project_root = current_dir.parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))
from C1.MT_model_selection import MT_model_selection as MT_C1
from C2.MT_model_building  import MT_model_building  as MT_C2
from C2.model_proxies      import LinearProxy
# --------------------------------------------------------------------------- #
# rpy2 setup  (imported once, kept alive for the whole script)
# --------------------------------------------------------------------------- #
try:
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri, pandas2ri
    from rpy2.robjects.packages import importr
    from rpy2.robjects import default_converter
    from rpy2.robjects.conversion import localconverter
    # Build a combined converter (new rpy2 API, no activate/deactivate)
    _R_CONVERTER = default_converter + numpy2ri.converter + pandas2ri.converter
    RPY2_OK = True
except ImportError:
    RPY2_OK = False
    print("WARNING: rpy2 not found. DTFLR will be skipped.")
# =============================================================================
# SCENARIO SELECTION  (change this index before running)
#   0 → K= 50,  n=50    (Case A, Table 1)
#   1 → K=100, n=50    (Case C, Table 1)
#   2 → K=50,  n=100   (Case B, Table 1)
# =============================================================================
SCENARIO_IDX = 0
# =============================================================================
# GLOBAL PARAMETERS
# =============================================================================
D_THRE      = 0.5           # distance threshold to build the communication graph
TRUE_K      = 5             # ground-truth number of clusters
P_FEATURES  = 3             # number of regression coefficients (betas)
VNS_SECONDS = 1         # VNS time budget per k value
VNS_SEED    = 42
# Lambda grid – same as in Simu.R
LAMBDA_GRID = np.concatenate([[0.0],
    2 ** np.linspace(np.log2(1e-5), np.log2(1.0), 49)])
N_REPLICAS  = 100
DATA_SEEDS  = list(range(1, N_REPLICAS + 1))   # seeds 1..100, same as Simu.R
SCENARIOS = [
    {"K": 50,  "n": 50,  "rdata": str(current_dir / "Station_info_50_5.RData"),
     "label": "K=50  n=50"},
    {"K": 100, "n": 50,  "rdata": str(current_dir / "Station_info_100_5.RData"),
     "label": "K=100 n=50"},
    {"K": 50,  "n": 100, "rdata": str(current_dir / "Station_info_50_5.RData"),
     "label": "K=50  n=100"},
]
# True beta values per cluster (from the paper)
BETA_VALUES = {
    1: ( 4.59,  2.60, -5.12),
    2: (-2.88,  1.51,  0.59),
    3: ( 3.04,  0.53, -4.74),
    4: (-8.09, -3.20, -2.45),
    5: (-0.28, -4.25, -1.28),
}
# Covariance matrix for covariates (same as the paper)
SIGMA = np.array([[1.00, 0.50, 0.25],
                  [0.50, 1.00, 0.50],
                  [0.25, 0.50, 1.00]])
# =============================================================================
# R INITIALIZATION  (called once at startup)
# =============================================================================
R_INIT_CODE = """
suppressMessages({{
    library(MASS)
    library(Matrix)
    library(ape)
    library(tidyr)
    library(dplyr)
    library(plyr)
    library(expm)
    library(reshape)
}})
source("{functions_r}")
load("{rdata}")
"""
def init_r(rdata_path: str):
    """
    Loads R packages, functions.R, and station_info RData.
    Must be called once before any DTFLR run.
    """
    code = R_INIT_CODE.format(
        functions_r = str(current_dir / "functions.R").replace("\\", "/"),
        rdata       = rdata_path.replace("\\", "/"),
    )
    ro.r(code)
    # Pull station_info into Python as well
    station_df = ro.r("station_info")
    # Convert R data.frame to pandas
    with _R_CONVERTER.context():
        df = ro.conversion.rpy2py(station_df)
    df = df.reset_index(drop=True)
    df["ID"] = np.arange(len(df))
    return df
# =============================================================================
# DATA GENERATION  (Python-side, numpy only)
# =============================================================================
def generate_data(K: int, n: int, station_df: pd.DataFrame,
                  data_seed: int) -> dict:
    """
    Generates one synthetic dataset for K nodes with n observations each.
    Returns a dict {node_id: {'X': array (n,3), 'y': array (n,)}}.
    """
    rng        = np.random.RandomState(data_seed)
    covariates = rng.multivariate_normal(np.zeros(3), SIGMA, size=K * n)
    obs        = pd.DataFrame(covariates, columns=["x1", "x2", "x3"])
    obs        = pd.concat(
        [station_df.loc[station_df.index.repeat(n)].reset_index(drop=True), obs],
        axis=1,
    )
    obs["y"] = (obs["x1"] * obs["beta_1"] +
                obs["x2"] * obs["beta_2"] +
                obs["x3"] * obs["beta_3"] +
                rng.normal(0, 1.0, K * n))
    variables = {}
    for sid in station_df["ID"]:
        sub = obs[obs["ID"] == sid]
        variables[sid] = {
            "X": sub[["x1", "x2", "x3"]].values,
            "y": sub["y"].values,
        }
    return variables

def variables_to_arrays(variables: dict, K: int, n: int):
    """
    Stacks all node data into flat arrays for passing to R.
    Returns X_all (K*n, 3) and y_all (K*n,) in node order 0..K-1.
    """
    X_all = np.vstack([variables[i]["X"] for i in range(K)])   # (K*n, 3)
    y_all = np.concatenate([variables[i]["y"] for i in range(K)])  # (K*n,)
    return X_all, y_all
# =============================================================================
# GRAPH BUILDING
# =============================================================================
def build_graph(station_df: pd.DataFrame, d_thre: float):
    """Builds a NetworkX graph from station coordinates."""
    K      = len(station_df)
    coords = station_df[["loc_x", "loc_y"]].values
    dist   = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    G = nx.Graph()
    for i in range(K):
        G.add_node(i,
                   group   = int(station_df.loc[i, "group_ID"]),
                   pos     = (station_df.loc[i, "loc_x"],
                              station_df.loc[i, "loc_y"]))
    for i in range(K):
        for j in range(i + 1, K):
            if dist[i, j] <= d_thre:
                G.add_edge(i, j)
    location_info = {i: (station_df.loc[i, "loc_x"], station_df.loc[i, "loc_y"])
                     for i in range(K)}
    return G, location_info

def ensure_group_connectivity(G: nx.Graph, station_df: pd.DataFrame):
    """Adds bridge edges so every true cluster is connected in the graph."""
    edges_added = 0
    for g_id in station_df["group_ID"].unique():
        nodes = station_df[station_df["group_ID"] == g_id].index.tolist()
        if len(nodes) < 2:
            continue
        if nx.is_connected(G.subgraph(nodes)):
            continue
        coords   = station_df.loc[nodes, ["loc_x", "loc_y"]].values
        dist_mat = squareform(pdist(coords))
        mst      = scipy_mst(csr_matrix(dist_mat)).tocoo()
        for i, j in zip(mst.row, mst.col):
            a, b = nodes[i], nodes[j]
            if not G.has_edge(a, b):
                G.add_edge(a, b)
                edges_added += 1
    return G
# =============================================================================
# DTFLR  (runs entirely in R via rpy2)
# =============================================================================
# R code template: receives X_all_r and y_all_r as globals, runs DTFLR,
# returns a list with beta matrix, K_hat, membership, and best BIC.
DTFLR_R_CODE = """
run_dtflr <- function(X_all_r, y_all_r, K, n, lambda_grid) {{
    p <- 3  # number of features
    # Reconstruct block-diagonal design matrix
    X_block <- as.matrix(X_all_r[1:n, ])
    for (k in 2:K) {{
        X_block <- bdiag(X_block,
                         as.matrix(X_all_r[((k-1)*n+1):(k*n), ]))
    }}
    X_block <- as.matrix(X_block)
    y_vec   <- as.matrix(y_all_r)
    # Local OLS estimates (used to build the MST)
    local_beta <- solve(t(X_block) %*% X_block) %*% t(X_block) %*% y_vec
    # ---- Build communication graph ----------------------------------------
    G_dist <- as.matrix(dist(station_info[1:2]))
    G_adj  <- G_dist
    G_adj[G_adj >  0.5] <- 10000
    G_adj[G_adj <= 0.5] <- 0
    G_adj <- exp(-G_adj) - diag(K)
    # ---- Build MST based on model similarity (DTFLR) ----------------------
    model_sim <- as.matrix(dist(matrix(local_beta, nrow=K, byrow=TRUE)))
    M2        <- mst(model_sim + 1000 * (G_adj == 0))
    M2[lower.tri(M2)] <- 0
    M2_link <- data.frame(
        node = matrix(which(M2 != 0, arr.ind=TRUE), ncol=1, byrow=TRUE),
        link = rep(1:nrow(which(M2 != 0, arr.ind=TRUE)), times=2)
    )
    M2_link2 <- M2_link %>% arrange(link) %>%
        mutate(id = rep(1:2, times=K-1)) %>% spread(id, node)
    H2 <- matrix(0, K-1, K)
    for (i in 1:(K-1)) {{
        H2[i, M2_link2[i, 2]] <-  1
        H2[i, M2_link2[i, 3]] <- -1
    }}
    # ---- Sweep over lambda and compute BIC --------------------------------
    best_bic   <- Inf
    best_beta  <- local_beta
    best_theta <- NULL
    best_K_hat <- K
    best_lam   <- 0
    for (lam in lambda_grid) {{
        res <- ADMM_solver(X_block, y_vec,
                           initial_beta = local_beta,
                           H            = H2,
                           lambda_l1    = lam,
                           K            = K,
                           n            = n,
                           C            = 10)
        beta_est  <- matrix(res$beta,  ncol=p, byrow=TRUE)
        theta_est <- matrix(res$theta, ncol=p, byrow=TRUE)
        # Cluster membership via connected components of the pruned MST
        # Edges where all |theta| < 1e-6 are intra-cluster (keep them)
        M_adj <- M2 + t(M2)   # symmetric adjacency
        for (i in 1:(K-1)) {{
            if (any(abs(theta_est[i, ]) >= 1e-6)) {{
                # inter-cluster edge → remove it
                src <- M2_link2[i, 2]
                dst <- M2_link2[i, 3]
                M_adj[src, dst] <- 0
                M_adj[dst, src] <- 0
            }}
        }}
        # find_cluster gives (K×K) connectivity matrix
        M_conn   <- find_cluster(M_adj)
        diag(M_conn) <- 1
        K_hat    <- sum(eigen(M_conn)$values > 0.1)
        # BIC formula matching the paper (Sec. 6, distributed BIC)
        y_hat  <- X_block %*% res$beta
        resids <- y_vec - y_hat
        sse    <- mean(resids^2)
        if (sse <= 0) next
        bic_val <- K * n * log(sse) + log(K * n) * K_hat * p
        if (bic_val < best_bic) {{
            best_bic   <- bic_val
            best_beta  <- beta_est
            best_theta <- theta_est
            best_K_hat <- K_hat
            best_lam   <- lam
            # Membership vector (1-indexed cluster labels)
            membership <- integer(K)
            cid <- 1L
            for (i in 1:K) {{
                if (membership[i] == 0L) {{
                    for (j in 1:K) {{
                        if (M_conn[i, j] > 0) membership[j] <- cid
                    }}
                    cid <- cid + 1L
                }}
            }}
        }}
    }}
    return(list(
        beta       = best_beta,         # (K × p) matrix
        K_hat      = best_K_hat,        # integer
        membership = membership,        # integer vector length K (1-indexed)
        best_lambda= best_lam,
        best_bic   = best_bic
    ))
}}
"""
def run_dtflr(X_all: np.ndarray, y_all: np.ndarray, K: int, n: int) -> dict:
    """
    Passes Python-generated data to R and runs DTFLR with BIC lambda selection.
    Returns
    -------
    dict with keys:
        'beta'       : np.ndarray (K, 3) – estimated coefficients per node
        'K_hat'      : int        – estimated number of clusters
        'membership' : np.ndarray (K,) int – cluster label per node (0-indexed)
        'best_lambda': float
    """
    # Push data into R global environment
    ro.globalenv["X_all_r"] = ro.r.matrix(
        ro.FloatVector(X_all.flatten(order="C")),
        nrow=X_all.shape[0], ncol=X_all.shape[1],
        **{"byrow": True})
    ro.globalenv["y_all_r"]     = ro.FloatVector(y_all)
    ro.globalenv["K_dtflr"]     = ro.IntVector([K])
    ro.globalenv["n_dtflr"]     = ro.IntVector([n])
    ro.globalenv["lambda_grid_r"] = ro.FloatVector(LAMBDA_GRID)
    # Define the function in R (only needs to happen once, but harmless to repeat)
    ro.r(DTFLR_R_CODE)
    # Call it
    ro.r("""
    dtflr_result <- run_dtflr(X_all_r, y_all_r,
                               K = K_dtflr[1],
                               n = n_dtflr[1],
                               lambda_grid = lambda_grid_r)
    """)
    # Pull results back to Python
    r_res      = ro.globalenv["dtflr_result"]
    beta_flat  = np.array(r_res.rx2("beta"), dtype=float)
    beta_r     = beta_flat.reshape(K, 3, order="F")         # (K, 3)
    K_hat      = int(np.array(r_res.rx2("K_hat"))[0])
    membership = np.array(r_res.rx2("membership"), dtype=int) - 1  # 0-indexed
    best_lam   = float(np.array(r_res.rx2("best_lambda"))[0])
    return {
        "beta"       : beta_r,
        "K_hat"      : K_hat,
        "membership" : membership,
        "best_lambda": best_lam,
    }
# =============================================================================
# METRICS
# =============================================================================
def beta_mse_dtflr(beta_est: np.ndarray, station_df: pd.DataFrame) -> float:
    """
    Mean squared error between estimated and true beta coefficients,
    averaged over all nodes and all p dimensions.
    Matches MSE(beta) in Table 1 of the paper.
    """
    errors = []
    for i in range(len(station_df)):
        row       = station_df.iloc[i]
        beta_true = np.array([row["beta_1"], row["beta_2"], row["beta_3"]])
        errors.append(np.mean((beta_est[i] - beta_true) ** 2))
    return float(np.mean(errors))

def graph_prediction_mse_dtflr(beta_est: np.ndarray, variables: dict, K: int) -> float:
    """
    MSE of predictions averaged over all K nodes:
        (1/K) * sum_k  mean( (X_k @ beta_k_hat  -  y_k)^2 )
    Uses the per-node beta estimated by DTFLR.
    """
    errors = []
    for i in range(K):
        X_i   = variables[i]["X"]          # (n, p)
        y_i   = variables[i]["y"]          # (n,)
        y_hat = X_i @ beta_est[i]          # (n,)
        errors.append(float(np.mean((y_hat - y_i) ** 2)))
    return float(np.mean(errors))

def graph_prediction_mse_vns(m_obj, sol: dict, variables: dict) -> float:
    """
    MSE of predictions averaged over all K nodes:
        (1/K) * sum_k  mean( (X_k @ beta_cluster_hat  -  y_k)^2 )
    Handles both solution formats:
      - C1 (MT_model_selection): data['model'] is an int (node ID of the
        cluster center) → the model is looked up in m_obj.GLOBAL_MODELS.
      - C2 (MT_model_building):  data['model'] is already a fitted proxy
        object with a .predict() method → used directly.
    """
    errors = []
    for cid, data in sol.items():
        center = data["model"]
        # Resolve the actual sklearn/proxy model
        if isinstance(center, (int, np.integer)):
            # C1 format: center is a node ID; model lives in GLOBAL_MODELS
            center_idx = m_obj.n_idx[center]
            model = m_obj.GLOBAL_MODELS[center_idx]
        elif hasattr(center, "predict"):
            # C2 format: center is already a fitted proxy
            model = center
        else:
            continue  # unknown format – skip
        for node_id in data["nodes"]:
            X_i   = variables[node_id]["X"]   # (n, p)
            y_i   = variables[node_id]["y"]   # (n,)
            y_hat = model.predict(X_i)         # (n,)
            errors.append(float(np.mean((y_hat - y_i) ** 2)))
    return float(np.mean(errors)) if errors else float("nan")

def pairwise_metrics(pred_labels: np.ndarray,
                     true_labels: np.ndarray) -> tuple:
    """
    Computes pairwise sensitivity and specificity (same definitions as Table 1).
    """
    K        = len(pred_labels)
    true_mat = true_labels[:, None] == true_labels[None, :]
    pred_mat = pred_labels[:, None] == pred_labels[None, :]
    mask     = np.triu(np.ones((K, K), dtype=bool), k=1)
    TP = np.sum(( true_mat &  pred_mat) & mask)
    TN = np.sum((~true_mat & ~pred_mat) & mask)
    FP = np.sum((~true_mat &  pred_mat) & mask)
    FN = np.sum(( true_mat & ~pred_mat) & mask)
    sens = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    spec = TN / (TN + FP) if (TN + FP) > 0 else 0.0
    return float(sens), float(spec)

def compute_bic(solution_dict: dict, n_obs_per_node: int, p: int) -> float:
    """BIC = N * log(SSE/N) + k * p * log(N)"""
    N   = sum(len(d["nodes"]) for d in solution_dict.values()) * n_obs_per_node
    SSE = sum(d["cost"] for d in solution_dict.values())
    k   = len(solution_dict)
    if SSE <= 0 or N <= 0:
        return float("inf")
    return N * np.log(SSE / N) + k * p * np.log(N)

def solution_to_labels(solution_dict: dict, K: int) -> np.ndarray:
    """Converts a VNS solution dict to a label array of length K."""
    labels = np.zeros(K, dtype=int)
    for cid, data in solution_dict.items():
        for node in data["nodes"]:
            labels[node] = cid
    return labels
# =============================================================================
# VNS RUNNER  (runs both C1 and C2 for a given K)
# =============================================================================
def run_vns_for_k(m1: MT_C1, m2: MT_C2,
                  k_target: int,
                  n_obs: int,
                  vns_seed: int) -> dict:
    """
    Runs both VNS methods for a single fixed k_target.
    Returns timing, BIC, solution dicts for both methods.
    """
    # --- C1: Multitask VNS ---
    t0    = time.time()
    init1 = m1.generate_dfs_cut_initial_solution(k_target, seed=vns_seed)
    sol1  = m1.VNS(init1, max_seconds=VNS_SECONDS, report_test=False,
                   random_state=vns_seed)
    time1 = time.time() - t0
    # --- C2: Global Learning VNS ---
    t0    = time.time()
    init2 = m2.generate_dfs_cut_initial_solution(k_clusters=k_target,
                                                  seed=vns_seed)
    sol2  = m2.VNS(init2, max_seconds=VNS_SECONDS, random_state=vns_seed)
    time2 = time.time() - t0
    # cost_init = sum(d['cost'] for d in init2.values())
    # cost_final = sum(d['cost'] for d in sol2.values())
    # print(f"  C2 time={time2:.2f}s  cost_init={cost_init:.4f}  cost_final={cost_final:.4f}  improvement={cost_init-cost_final:.4f}")
    return {
        "sol_c1": sol1, "time_c1": time1,
        "bic_c1": compute_bic(sol1, n_obs, P_FEATURES),
        "sol_c2": sol2, "time_c2": time2,
        "bic_c2": compute_bic(sol2, n_obs, P_FEATURES),
    }
# =============================================================================
# CONVERGENCE TIMES
# =============================================================================
def plot_convergence_times(all_results: list, label: str, save_path: str = None):
    data, names, colors = [], [], []
    for key, name, col in [
            ("time_MS_K5",   "MS (K=5)",  "#4CAF50"),
            ("time_MS_KHat", "MS (K=K̂)", "#9C27B0"),
            ("time_MB_K5",   "MB (K=5)",  "#FF9800"),
            ("time_MB_KHat", "MB (K=K̂)", "#F44336"),
        ]:
        vals = [r[key] for r in all_results if key in r]
        if vals:
            data.append(vals)
            names.append(name)
            colors.append(col)
    fig, ax = plt.subplots(figsize=(9, 5))
    bp = ax.boxplot(data, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.8))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    for i, d in enumerate(data):
        med = np.median(d)
        ax.text(i + 1, med, f"{med:.2f}s", ha="center", va="bottom",
                fontsize=8, fontweight="bold", color="white",
                bbox=dict(facecolor="black", alpha=0.5, pad=1, boxstyle="round"))
    ax.axhline(VNS_SECONDS, color="red", linestyle="--",
               linewidth=1.5, label=f"Budget = {VNS_SECONDS}s")
    ax.legend(fontsize=9)
    ax.set_xticks(range(1, len(names) + 1))
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel("Convergence time (s)")
    ax.set_title(f"VNS convergence times — {label}", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = save_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "images", f"convergence_times_{label.replace(' ', '_')}.pdf")
    plt.savefig(out, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Convergence time figure saved: {out}")

# =============================================================================
# ONE REPLICA
# =============================================================================
def run_one_replica(seed: int,
                    K: int,
                    n_obs: int,
                    station_df: pd.DataFrame,
                    G: nx.Graph,
                    location_info: dict,
                    k_range: list,
                    run_dtflr_flag: bool) -> dict:
    """
    Full pipeline for one data seed:
      1. Generate data in Python
      2. Run DTFLR in R  → K_dtflr
      3. Run VNS-C1 and VNS-C2 for K_dtflr and K=TRUE_K
    """
    true_groups = station_df["group_ID"].values
    # ── 1. Generate data ────────────────────────────────────────────────────
    variables    = generate_data(K, n_obs, station_df, data_seed=seed)
    variables_test = generate_data(K, n_obs, station_df, data_seed=seed + 10000)
    X_all, y_all = variables_to_arrays(variables, K, n_obs)
    # ── 2. DTFLR in R ───────────────────────────────────────────────────────
    dtflr_out = None
    if run_dtflr_flag and RPY2_OK:
        try:
            dtflr_out = run_dtflr(X_all, y_all, K, n_obs)
        except Exception as e:
            print(f"  [seed={seed}] DTFLR error: {e}")
    # ── 3. VNS objects (built once per replica) ────────────────────────────
    lin_ref      = LinearRegression(fit_intercept=False)
    m1           = MT_C1(G, variables, location_info,
                         test_size=0.0, random_state=seed, model=lin_ref)
    from sklearn.linear_model import Ridge
    linear_proxy = LinearProxy(base_model=Ridge(alpha=0.0, fit_intercept=False))
    m2           = MT_C2(G, variables, location_info, linear_proxy,
                         validation_strategy="train_naive",
                         random_state=seed, test_size=0.0)
    # ── 3a. VNS with K = TRUE_K  ────────────────────────────────────────────
    vns_true = run_vns_for_k(m1, m2, TRUE_K, n_obs, seed)
    # ── 3b. VNS with K = K_dtflr (only if DTFLR ran successfully) ──────────
    vns_khat = None
    if dtflr_out is not None:
        k_hat = dtflr_out["K_hat"]
        if k_hat >= 2:   # safety guard
            vns_khat = run_vns_for_k(m1, m2, k_hat, n_obs, seed)
    # ── 4. Compute metrics ──────────────────────────────────────────────────
    result = {"seed": seed}
    # --- DTFLR metrics ---
    if dtflr_out is not None:
        dtflr_labels = dtflr_out["membership"]
        sens_d, spec_d = pairwise_metrics(dtflr_labels, true_groups)
        result["dtflr"] = {
            "mse"      : beta_mse_dtflr(dtflr_out["beta"], station_df),
            "graph_mse": graph_prediction_mse_dtflr(dtflr_out["beta"], variables, K),
            "test_gMSE": graph_prediction_mse_dtflr(dtflr_out["beta"], variables_test, K),
            "K"        : dtflr_out["K_hat"],
            "sens"     : sens_d,
            "spec"     : spec_d,
        }
    # --- Helper: extract VNS metrics ---
    def vns_metrics(m_obj, sol, method_name):
        labels = solution_to_labels(sol, K)
        sens, spec = pairwise_metrics(labels, true_groups)
        mse       = m_obj.calculate_beta_recovery_error(sol, station_df)
        graph_mse = graph_prediction_mse_vns(m_obj, sol, variables)
        test_gMSE = graph_prediction_mse_vns(m_obj, sol, variables_test)
        k_v       = len(sol)
        return {"mse": mse, "graph_mse": graph_mse, "test_gMSE": test_gMSE, "K": k_v, "sens": sens, "spec": spec}
    # --- VNS with true K ---
    result["MS_K5"]        = vns_metrics(m1, vns_true["sol_c1"], "c1")
    result["MB_K5"]        = vns_metrics(m2, vns_true["sol_c2"], "c2")
    result["time_MS_K5"]   = vns_true["time_c1"]
    result["time_MB_K5"]   = vns_true["time_c2"]
    # --- VNS with K_dtflr ---
    if vns_khat is not None:
        result["MS_KHat"]      = vns_metrics(m1, vns_khat["sol_c1"], "c1")
        result["MB_KHat"]      = vns_metrics(m2, vns_khat["sol_c2"], "c2")
        result["time_MS_KHat"] = vns_khat["time_c1"]
        result["time_MB_KHat"] = vns_khat["time_c2"]
    return result
# =============================================================================
# AGGREGATION HELPERS
# =============================================================================
def safe_mean(lst): return float(np.mean(lst)) if lst else float("nan")
def safe_std(lst):  return float(np.std(lst))  if lst else float("nan")

def aggregate_results(all_results: list, method_key: str) -> dict:
    """
    Extracts and aggregates metrics for one method across all replicas.
    Returns dict with mean/std for mse, graph_mse, test_gMSE, K, sens, spec.
    """
    mse_list       = [r[method_key]["mse"]       for r in all_results if method_key in r]
    graph_mse_list = [r[method_key]["graph_mse"] for r in all_results if method_key in r]
    test_gMSE_list = [r[method_key]["test_gMSE"] for r in all_results if method_key in r]
    K_list         = [r[method_key]["K"]         for r in all_results if method_key in r]
    sens_list      = [r[method_key]["sens"]      for r in all_results if method_key in r]
    spec_list      = [r[method_key]["spec"]      for r in all_results if method_key in r]
    return {
        "mse"      : {"mean": safe_mean(mse_list),       "std": safe_std(mse_list),
                      "values": mse_list},
        "graph_mse": {"mean": safe_mean(graph_mse_list), "std": safe_std(graph_mse_list),
                      "values": graph_mse_list},
        "test_gMSE": {"mean": safe_mean(test_gMSE_list), "std": safe_std(test_gMSE_list),
                      "values": test_gMSE_list},
        "K"        : {"mean": safe_mean(K_list),         "std": safe_std(K_list),
                      "values": K_list},
        "sens"     : {"mean": safe_mean(sens_list),      "std": safe_std(sens_list),
                      "values": sens_list},
        "spec"     : {"mean": safe_mean(spec_list),      "std": safe_std(spec_list),
                      "values": spec_list},
    }
# =============================================================================
# PRINT SUMMARY TABLE
# =============================================================================
def print_summary(agg: dict, label: str):
    methods = list(agg.keys())
    width = 135
    print(f"\n{'='*width}")
    print(f"  RESULTS — {label}  ({N_REPLICAS} replicas)")
    print(f"{'='*width}")
    header = (f"{'Method':<22} | {'MSE(β)':>18} | {'MSE(graph)':>18} | {'test MSE(graph)':>18} | "
              f"{'K̂':>14} | {'Sens':>18} | {'Spec':>18}")
    print(header)
    print("-" * width)
    for mkey in methods:
        m = agg[mkey]
        print(f"{mkey:<22} | "
              f"{m['mse']['mean']:>8.4f} ± {m['mse']['std']:>7.4f} | "
              f"{m['graph_mse']['mean']:>8.4f} ± {m['graph_mse']['std']:>7.4f} | "
              f"{m['test_gMSE']['mean']:>8.4f} ± {m['test_gMSE']['std']:>7.4f} | "
              f"{m['K']['mean']:>5.2f} ± {m['K']['std']:>5.2f} | "
              f"{m['sens']['mean']:>8.4f} ± {m['sens']['std']:>7.4f} | "
              f"{m['spec']['mean']:>8.4f} ± {m['spec']['std']:>7.4f}")
    print(f"{'='*width}")
    print(f"  True K = {TRUE_K}")
# =============================================================================
# VISUALIZATION
# =============================================================================
def plot_results(agg: dict, label: str, save_path: str = None):
    methods       = list(agg.keys())
    display_names = {
        "DTFLR"   : "DTFLR",
        "MS_KHat" : "MS\n(K=K̂)",
        "MS_K5"   : "MS\n(K=5)",
        "MB_KHat" : "MB\n(K=K̂)",
        "MB_K5"   : "MB\n(K=5)",
    }
    colors = ["#2196F3", "#9C27B0", "#4CAF50", "#FF9800", "#F44336"]
    metrics = [
        ("mse",       "MSE(β)"),
        ("sens",      "Sensitivity (pairs)"),
        ("spec",      "Specificity (pairs)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Comparison — {label}", fontsize=14, fontweight="bold")
    for ax, (metric, ylabel) in zip(axes, metrics):
        data  = [agg[m][metric]["values"] for m in methods if agg[m][metric]["values"]]
        names = [display_names.get(m, m)  for m in methods if agg[m][metric]["values"]]
        bp = ax.boxplot(data, patch_artist=True,
                        medianprops=dict(color="black", linewidth=1.8),
                        flierprops=dict(marker="o", markersize=3, alpha=0.5))
        for patch, col in zip(bp["boxes"], colors[:len(data)]):
            patch.set_facecolor(col)
            patch.set_alpha(0.7)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split("↓")[0].split("↑")[0].strip(),
                     fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=colors[i], alpha=0.7, label=m)
                       for i, m in enumerate(methods)]
    fig.legend(handles=legend_elements, loc="upper center",
           bbox_to_anchor=(0.5, 1.08), ncol=len(methods), fontsize=9)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out = save_path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "images", f"comparison_{label.replace(' ', '_')}.pdf")
    plt.savefig(out, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Figure saved: {out}")
# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    sc    = SCENARIOS[SCENARIO_IDX]
    K     = sc["K"]
    n_obs = sc["n"]
    label = sc["label"]
    print(f"\n{'='*65}")
    print(f"  SCENARIO : {label}")
    print(f"  Replicas : {N_REPLICAS}  |  VNS: {VNS_SECONDS}s/k  "
          f"|  True K: {TRUE_K}")
    print(f"  DTFLR    : {'enabled (rpy2)' if RPY2_OK else 'DISABLED (rpy2 missing)'}")
    print(f"{'='*65}\n")
    # ── Initialize R and load station layout ─────────────────────────────────
    if RPY2_OK:
        station_df = init_r(sc["rdata"])
        print(f"  Station data loaded: {len(station_df)} nodes\n")
    else:
        import pyreadr
        result     = pyreadr.read_r(sc["rdata"])
        station_df = list(result.values())[0].reset_index(drop=True)
        station_df["ID"] = np.arange(len(station_df))
    # ── Build graph (fixed across all replicas) ───────────────────────────────
    G, location_info = build_graph(station_df, D_THRE)
    G                = ensure_group_connectivity(G, station_df)
    print(f"  Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges\n")
    # ── Run all replicas ──────────────────────────────────────────────────────
    all_results = []
    t_global    = time.time()
    for seed in DATA_SEEDS:
        t0 = time.time()
        print(f"  Seed {seed:>3}/{N_REPLICAS} ...", end=" ", flush=True)
        try:
            rep = run_one_replica(
                seed         = seed,
                K            = K,
                n_obs        = n_obs,
                station_df   = station_df,
                G            = G,
                location_info= location_info,
                k_range      = list(range(3, 11)),
                run_dtflr_flag = RPY2_OK,
            )
            all_results.append(rep)

            # Quick per-seed summary
            parts = []
            if "dtflr" in rep:
                d = rep["dtflr"]
                parts.append(f"DTFLR K={d['K']} [MSE:{d['mse']:.3f} gMSE:{d['graph_mse']:.3f} tgMSE:{d['test_gMSE']:.3f}]")
            if "MS_KHat" in rep:
                parts.append(f"MS(KHat={rep['dtflr']['K']}) [MSE:{rep['MS_KHat']['mse']:.3f} gMSE:{rep['MS_KHat']['graph_mse']:.3f} tgMSE:{rep['MS_KHat']['test_gMSE']:.3f}]")
            if "MS_K5" in rep:
                parts.append(f"MS(K5) [MSE:{rep['MS_K5']['mse']:.3f} gMSE:{rep['MS_K5']['graph_mse']:.3f} tgMSE:{rep['MS_K5']['test_gMSE']:.3f}]")
            if "MB_KHat" in rep:
                parts.append(f"MB(KHat) [MSE:{rep['MB_KHat']['mse']:.3f} gMSE:{rep['MB_KHat']['graph_mse']:.3f} tgMSE:{rep['MB_KHat']['test_gMSE']:.3f}]")
            if "MB_K5" in rep:
                parts.append(f"MB(K5) [MSE:{rep['MB_K5']['mse']:.3f} gMSE:{rep['MB_K5']['graph_mse']:.3f} tgMSE:{rep['MB_K5']['test_gMSE']:.3f}]")
            print(" | ".join(parts) + f"  ({time.time()-t0:.1f}s)")
        except Exception as e:
            print(f"ERROR: {e}")
    # ── Aggregate ─────────────────────────────────────────────────────────────
    agg = {}
    if any("dtflr"   in r for r in all_results):
        agg["DTFLR"]   = aggregate_results(all_results, "dtflr")
    if any("MS_KHat" in r for r in all_results):
        agg["MS_KHat"] = aggregate_results(all_results, "MS_KHat")
    agg["MS_K5"]       = aggregate_results(all_results, "MS_K5")
    if any("MB_KHat" in r for r in all_results):
        agg["MB_KHat"] = aggregate_results(all_results, "MB_KHat")
    agg["MB_K5"]       = aggregate_results(all_results, "MB_K5")
    # ── Print and plot ────────────────────────────────────────────────────────
    print_summary(agg, label)
    plot_results(agg, label)
    plot_convergence_times(all_results, label)
    # ── Save raw results ──────────────────────────────────────────────────────
    import json
    out_path = f"raw_results_{label.replace(' ', '_').replace('=','')}.json"
    with open(out_path, "w") as f:
        # Convert numpy types for JSON serialisation
        def to_py(obj):
            if isinstance(obj, (np.integer,)): return int(obj)
            if isinstance(obj, (np.floating,)): return float(obj)
            if isinstance(obj, np.ndarray):    return obj.tolist()
            if isinstance(obj, set):           return list(obj)
            raise TypeError(type(obj))
        json.dump(all_results, f, default=to_py, indent=2)
    print(f"Raw results saved: {out_path}")

