"""
Two-stage baselines: a partition of the nodes is computed first and then one
model is fitted per cluster (as in MB).
  KMeans   : k-means on the local coefficient vectors (ignores the graph)
  Ward-C   : Ward agglomerative clustering of the local coefficient vectors,
             restricted to merge adjacent clusters (spatially constrained)
  Spectral : spectral clustering of the graph (topology only, ignores the data)
It also contains the Network Lasso, the wrapper of the R package RMTL and the wrapper of
DTFLR (dtflr.R), used in Comparison_real_baselines.py and synthetic_baselines.py.
"""
import os
import time
import numpy as np
import networkx as nx
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering
from sklearn.preprocessing import StandardScaler


def local_coefficients(env_c2):
    """Coefficient vector of the model fitted on each single node."""
    coefs = []
    for node in env_c2.all_nodes_ordered:
        proxy, _ = env_c2.update_cluster_center({node})
        if hasattr(proxy, 'model') and hasattr(proxy.model, 'coef_'):
            c = np.r_[proxy.model.intercept_, proxy.model.coef_]
        else:
            est = proxy.base_model
            est = est.steps[-1][1] if hasattr(est, 'steps') else est
            c = np.r_[np.atleast_1d(getattr(est, 'intercept_', 0.0)), est.coef_]
        coefs.append(c)
    return StandardScaler().fit_transform(np.array(coefs))


def baseline_partitions(env_c2, k, coefs=None, seed=0):
    """Returns {name: (assignment dict {cid: [nodes]}, time)} for the three baselines."""
    if coefs is None:
        coefs = local_coefficients(env_c2)
    nodes = env_c2.all_nodes_ordered
    A = nx.to_scipy_sparse_array(env_c2.G, nodelist=nodes)
    out = {}

    t0 = time.time()
    labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(coefs)
    out["KMeans"] = (labels, time.time() - t0)

    t0 = time.time()
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward", connectivity=A).fit_predict(coefs)
    out["Ward-C"] = (labels, time.time() - t0)

    t0 = time.time()
    labels = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=seed).fit_predict(A.toarray())
    out["Spectral"] = (labels, time.time() - t0)

    for name, (labels, t) in out.items():
        assign = {}
        for node, lab in zip(nodes, labels):
            assign.setdefault(int(lab), []).append(node)
        out[name] = (assign, t)
    return out


def n_disconnected(G, assign):
    """Number of clusters that are not connected in G."""
    return sum(not nx.is_connected(G.subgraph(v)) for v in assign.values())


def network_lasso(G, nodes, data, lam_grid, intercept=False, rho=1.0, max_iter=500, tol=1e-5, return_path=False):
    """
    Network Lasso (Hallac et al., 2015):
        min 1/2 sum_i ||y_i - Z_i b_i||^2 + lambda sum_(i,j) in E ||b_i - b_j||_2
    solved by ADMM for every lambda of lam_grid (warm starts). The clusters are the connected
    components of the graph after removing the edges whose coefficients differ (as in DTFLR);
    one least-squares model is refitted on every cluster to remove the shrinkage of the penalty,
    and lambda is chosen by the BIC of the refitted models.
    Returns (refitted coefficients {node: b_i}, labels {node: cluster}, chosen lambda); with
    return_path=True, also the list of (lambda, labels) of every lambda of the grid.
    """
    from scipy.sparse import block_diag, csr_matrix, identity, kron
    from scipy.sparse.linalg import splu
    idx = {n: k for k, n in enumerate(nodes)}
    Z = {n: (np.hstack([np.ones((len(data[n][1]), 1)), data[n][0]]) if intercept else data[n][0]) for n in nodes}
    p = Z[nodes[0]].shape[1]
    edges = [(idx[u], idx[v]) for u, v in G.edges()]
    inc = np.zeros((len(edges), len(nodes)))
    for e, (a, b) in enumerate(edges):
        inc[e, a], inc[e, b] = 1.0, -1.0
    D = kron(csr_matrix(inc), identity(p), format="csr")
    XtX = block_diag([Z[n].T @ Z[n] for n in nodes], format="csc")
    Xty = np.concatenate([Z[n].T @ data[n][1] for n in nodes])
    lu = splu((XtX + rho * (D.T @ D) + 1e-8 * identity(len(nodes) * p)).tocsc())
    n_obs = sum(len(data[n][1]) for n in nodes)

    b = lu.solve(Xty)
    z = D @ b
    u = np.zeros_like(z)
    best, path = None, []
    for lam in sorted(lam_grid):
        for _ in range(max_iter):
            b = lu.solve(Xty + rho * (D.T @ (z - u)))
            Db = D @ b
            z_old = z
            v = (Db + u).reshape(len(edges), p)
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            z = (np.maximum(1.0 - (lam / rho) / np.maximum(norms, 1e-12), 0.0) * v).ravel()
            u = u + Db - z
            if np.linalg.norm(Db - z) < tol * (1 + np.linalg.norm(Db)) and \
               np.linalg.norm(z - z_old) < tol * (1 + np.linalg.norm(z)):
                break
        fused = np.all(np.abs(z.reshape(len(edges), p)) < 1e-6, axis=1)
        H = nx.Graph()
        H.add_nodes_from(range(len(nodes)))
        H.add_edges_from(e for e, f in zip(edges, fused) if f)
        comps = list(nx.connected_components(H))
        refit, sse = {}, 0.0
        for comp in comps:
            Zc = np.vstack([Z[nodes[k]] for k in comp])
            yc = np.concatenate([data[nodes[k]][1] for k in comp])
            bc = np.linalg.lstsq(Zc, yc, rcond=None)[0]
            sse += np.sum((yc - Zc @ bc) ** 2)
            for k in comp:
                refit[nodes[k]] = bc
        bic = n_obs * np.log(sse / n_obs) + len(comps) * p * np.log(n_obs)
        lab = {}
        for c, comp in enumerate(comps):
            for k in comp:
                lab[nodes[k]] = c
        path.append((lam, lab))
        if best is None or bic < best[0]:
            best = (bic, refit, lab, lam)
    if return_path:
        return best[1], best[2], best[3], path
    return best[1], best[2], best[3]


def rmtl_fit(G, nodes, data, regularization, k=None, nfolds=3, lams=None):
    """
    Multi-task learning with the R package RMTL (Cao and Schwarz, 2018):
      'Graph' : graph-regularized MTL, Lam1 ||W D||^2 with D the incidence matrix of G
      'CMTL'  : clustered MTL with k clusters
    Lam1 is chosen by cross-validation (cvMTL, 5 folds for Graph); with lams=(Lam1,), Graph is fitted
    with this value and no cross-validation. For CMTL, Lam1 and Lam2 in
    {0.01, 0.1, 1} are chosen by nfolds-fold cross-validation (3 by default). With lams=(Lam1, Lam2),
    CMTL is fitted with these values and no cross-validation.
    Returns ({node: coefficients}, {node: intercept}).
    """
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter
    conv = ro.default_converter + numpy2ri.converter
    ro.r('suppressMessages(library(RMTL))')
    idx = {n: i for i, n in enumerate(nodes)}
    inc = np.zeros((len(nodes), G.number_of_edges()))
    for e, (u, v) in enumerate(G.edges()):
        inc[idx[u], e], inc[idx[v], e] = 1.0, -1.0
    with localconverter(conv):
        ro.globalenv['Xr'] = ro.r['list'](*[data[n][0] for n in nodes])
        ro.globalenv['Yr'] = ro.r['list'](*[np.asarray(data[n][1], dtype=float).reshape(-1, 1) for n in nodes])
        ro.globalenv['Gr'] = inc
        if regularization == "Graph" and lams is not None:
            ro.r(f'm <- MTL(Xr, Yr, type="Regression", Regularization="Graph", G=Gr, Lam1={lams[0]})')
        elif regularization == "Graph":
            ro.r('cvr <- cvMTL(Xr, Yr, type="Regression", Regularization="Graph", G=Gr, Lam1_seq=10^seq(1,-4,-1), nfolds=5); '
                 'm <- MTL(Xr, Yr, type="Regression", Regularization="Graph", G=Gr, Lam1=cvr$Lam1.min)')
        elif lams is not None:
            ro.r(f'm <- MTL(Xr, Yr, type="Regression", Regularization="CMTL", k={k}, Lam1={lams[0]}, Lam2={lams[1]})')
        else:
            ro.r(f'best <- Inf; for (l2 in c(0.01, 0.1, 1)) {{ '
                 f'cvr <- cvMTL(Xr, Yr, type="Regression", Regularization="CMTL", k={k}, Lam2=l2, Lam1_seq=10^seq(1,-4,-1), nfolds={nfolds}); '
                 f'if (min(cvr$cvm) < best) {{ best <- min(cvr$cvm); l1 <- cvr$Lam1.min; l2b <- l2 }} }}; '
                 f'm <- MTL(Xr, Yr, type="Regression", Regularization="CMTL", k={k}, Lam1=l1, Lam2=l2b)')
        W = np.asarray(ro.r('m$W'))
        C = np.asarray(ro.r('m$C')).ravel()
    return {n: W[:, idx[n]] for n in nodes}, {n: C[idx[n]] for n in nodes}


def dtflr_path(G, nodes, data, lam_grid, ridge, intercept=True):
    """
    DTFLR (Zhang et al., 2024) with dtflr.R. data: {node: (X, y)} with standardized X.
    Returns the list of (lambda, labels {node: cluster}, BIC) of every lambda of lam_grid.
    """
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.conversion import localconverter
    conv = ro.default_converter + numpy2ri.converter
    ro.r(f'suppressMessages(source("{os.path.join(os.path.dirname(os.path.abspath(__file__)), "dtflr.R")}"))')
    Z = [np.hstack([np.ones((len(data[n][1]), 1)), data[n][0]]) if intercept else data[n][0] for n in nodes]
    A = nx.to_numpy_array(G, nodelist=nodes)
    with localconverter(conv):
        ro.globalenv['Xr'] = ro.r['list'](*Z)
        ro.globalenv['Yr'] = ro.r['list'](*[np.asarray(data[n][1], dtype=float) for n in nodes])
        ro.globalenv['Ar'] = A
        ro.globalenv['lam_r'] = np.asarray(lam_grid, dtype=float)
        ro.r(f'res <- dtflr_path(Xr, Yr, Ar, lam_r, ridge={ridge})')
        path = []
        for j in range(int(ro.r('length(res)')[0])):
            lam = float(ro.r(f'res[[{j + 1}]]$lambda')[0])
            bic = float(ro.r(f'res[[{j + 1}]]$bic')[0])
            memb = np.asarray(ro.r(f'res[[{j + 1}]]$membership'))
            path.append((lam, {n: int(memb[i]) for i, n in enumerate(nodes)}, bic))
    return path
