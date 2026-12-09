# =============================================================================
# compare_dtflr_vns.py
#
# Functions shared by the synthetic experiments (synthetic_scenarios.py, synthetic_baselines.py):
# loading of the station layouts of functions.R, construction of the graph, DTFLR (run in R
# via rpy2) and the metrics of the partitions.
#
# Required files in the same folder as this script:
#   - functions.R
#   - Station_info_50_5.RData
#   - Station_info_100_5.RData
#   - C1/MT_model_selection.py  (+ C1/__init__.py)
#   - C2/MT_model_building.py   (+ C2/__init__.py)
#   - C2/model_proxies.py
# =============================================================================
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from scipy.spatial.distance import pdist, squareform
from scipy.sparse.csgraph import minimum_spanning_tree as scipy_mst
from scipy.sparse import csr_matrix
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
# --------------------------------------------------------------------------- #
# rpy2
# --------------------------------------------------------------------------- #
try:
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri, pandas2ri
    from rpy2.robjects import default_converter
    _R_CONVERTER = default_converter + numpy2ri.converter + pandas2ri.converter
    RPY2_OK = True
except ImportError:
    RPY2_OK = False
    print("WARNING: rpy2 not found. DTFLR will be skipped.")
# =============================================================================
# GLOBAL PARAMETERS
# =============================================================================
# lambda grid of Simu.R
LAMBDA_GRID = np.concatenate([[0.0],
    2 ** np.linspace(np.log2(1e-5), np.log2(1.0), 49)])
# true coefficients of every cluster (Zhang et al., 2024)
BETA_VALUES = {
    1: ( 4.59,  2.60, -5.12),
    2: (-2.88,  1.51,  0.59),
    3: ( 3.04,  0.53, -4.74),
    4: (-8.09, -3.20, -2.45),
    5: (-0.28, -4.25, -1.28),
}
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
def init_r(rdata_path):
    """
    Loads R packages, functions.R, and station_info RData.
    Must be called once before any DTFLR run.
    """
    code = R_INIT_CODE.format(
        functions_r = str(current_dir / "functions.R").replace("\\", "/"),
        rdata       = rdata_path.replace("\\", "/"),
    )
    ro.r(code)
    station_df = ro.r("station_info")
    with _R_CONVERTER.context():
        df = ro.conversion.rpy2py(station_df)
    df = df.reset_index(drop=True)
    df["ID"] = np.arange(len(df))
    return df
# =============================================================================
# GRAPH BUILDING
# =============================================================================
def build_graph(station_df, d_thre):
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
    p <- ncol(X_all_r)  # number of features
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
    if (exists("A_r")) {{
        G_adj <- A_r   # adjacency matrix given from Python (same graph as VNS)
    }} else {{
    G_dist <- as.matrix(dist(station_info[1:2]))
    G_adj  <- G_dist
    G_adj[G_adj >  0.5] <- 10000
    G_adj[G_adj <= 0.5] <- 0
    G_adj <- exp(-G_adj) - diag(K)
    }}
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
                           p            = p,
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
                # edge between two clusters: removed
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
        # BIC of Zhang et al. (2024)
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
            # cluster of every node (1-indexed)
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
        beta       = best_beta,
        K_hat      = best_K_hat,
        membership = membership,
        best_lambda= best_lam,
        best_bic   = best_bic
    ))
}}
"""
def run_dtflr(X_all, y_all, K, n, A=None):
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
    ro.globalenv["X_all_r"] = ro.r.matrix(
        ro.FloatVector(X_all.flatten(order="C")),
        nrow=X_all.shape[0], ncol=X_all.shape[1],
        **{"byrow": True})
    ro.globalenv["y_all_r"]     = ro.FloatVector(y_all)
    ro.globalenv["K_dtflr"]     = ro.IntVector([K])
    ro.globalenv["n_dtflr"]     = ro.IntVector([n])
    ro.globalenv["lambda_grid_r"] = ro.FloatVector(LAMBDA_GRID)
    if A is not None:
        ro.globalenv["A_r"] = ro.r.matrix(ro.FloatVector(A.flatten(order="C")),
                                          nrow=K, ncol=K, **{"byrow": True})
    ro.r(DTFLR_R_CODE)
    ro.r("""
    dtflr_result <- run_dtflr(X_all_r, y_all_r,
                               K = K_dtflr[1],
                               n = n_dtflr[1],
                               lambda_grid = lambda_grid_r)
    """)
    r_res      = ro.globalenv["dtflr_result"]
    beta_flat  = np.array(r_res.rx2("beta"), dtype=float)
    beta_r     = beta_flat.reshape(K, X_all.shape[1], order="F")   # (K, p)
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



def pairwise_metrics(pred_labels, true_labels):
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

def compute_bic(solution_dict, n_obs_per_node, p):
    """BIC = N * log(SSE/N) + k * p * log(N)"""
    N   = sum(len(d["nodes"]) for d in solution_dict.values()) * n_obs_per_node
    SSE = sum(d["cost"] for d in solution_dict.values())
    k   = len(solution_dict)
    if SSE <= 0 or N <= 0:
        return float("inf")
    return N * np.log(SSE / N) + k * p * np.log(N)

def solution_to_labels(solution_dict, K):
    """Converts a VNS solution dict to a label array of length K."""
    labels = np.zeros(K, dtype=int)
    for cid, data in solution_dict.items():
        for node in data["nodes"]:
            labels[node] = cid
    return labels
