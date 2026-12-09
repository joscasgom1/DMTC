# =============================================================================
# scalability.py
#
# Scalability of the VNS on synthetic random geometric graphs. Starting from a
# base setting (N=200 nodes, mean degree 6, K=10 clusters, n=50 observations
# per node), one factor is changed at a time: N, mean degree (|E|), K and n.
# The true clusters are graph Voronoi cells and every cluster has its own
# linear model. The objective of the true partition is used as reference:
#   gap(t) = 100 * (objective of the best VNS solution at time t - reference) / reference
# (negative values mean that the VNS found a better partition than the true one).
#
# Usage: python scalability.py <factor>      factor in N, degree, K, n_obs
# =============================================================================
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.linear_model import LinearRegression, Ridge
warnings.filterwarnings("ignore")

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

# =============================================================================
# PARAMETERS
# =============================================================================
FACTOR      = sys.argv[1] if len(sys.argv) > 1 else "N"
VNS_SEEDS   = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
VNS_SECONDS = 60
P_FEATURES  = 3
NOISE       = 1.0

BASE   = {"N": 200, "degree": 6, "K": 10, "n_obs": 50}
LEVELS = {
    "N":      [100, 200, 400, 800, 1600],
    "degree": [4, 6, 10, 16],
    "K":      [5, 10, 20, 40],
    "n_obs":  [20, 50, 200],
}

# =============================================================================
# INSTANCE GENERATION
# =============================================================================

def build_instance(cfg, seed=0):
    rng = np.random.RandomState(seed)
    N = cfg["N"]
    radius = np.sqrt(cfg["degree"] / (np.pi * N))     # expected mean degree in [0,1]^2
    G = nx.random_geometric_graph(N, radius, seed=seed)
    if not nx.is_connected(G):
        comps = sorted(nx.connected_components(G), key=len, reverse=True)
        pos = nx.get_node_attributes(G, "pos")
        for comp in comps[1:]:
            u = min(comp)
            v = min(comps[0], key=lambda w: np.hypot(pos[u][0] - pos[w][0], pos[u][1] - pos[w][1]))
            G.add_edge(u, v)
            comps[0] = comps[0] | comp
    pos = nx.get_node_attributes(G, "pos")
    location_info = {i: pos[i] for i in G.nodes()}

    # true clusters: graph Voronoi cells of K random centers (connected by construction)
    centers = rng.choice(N, cfg["K"], replace=False)
    group = {c: i for i, c in enumerate(centers)}
    frontier = list(centers)
    while frontier:
        new_frontier = []
        for u in frontier:
            for v in sorted(G.neighbors(u)):
                if v not in group:
                    group[v] = group[u]
                    new_frontier.append(v)
        frontier = new_frontier
    groups = np.array([group[i] for i in range(N)])

    B = rng.uniform(-5, 5, size=(cfg["K"], P_FEATURES))
    cov = 0.5 ** np.abs(np.subtract.outer(np.arange(P_FEATURES), np.arange(P_FEATURES)))
    variables = {}
    for i in range(N):
        X = rng.multivariate_normal(np.zeros(P_FEATURES), cov, size=cfg["n_obs"])
        variables[i] = {"X": X, "y": X @ B[groups[i]] + rng.normal(0, NOISE, cfg["n_obs"])}
    return G, location_info, variables, groups

def to_steps(log, t_grid):
    t_log = np.array([t for t, _ in log])
    c_log = np.array([c for _, c in log])
    return c_log[np.searchsorted(t_log, t_grid, side="right") - 1]

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    t_grid = np.array([1, 2, 5, 10, 15, 20, 30, 45, 60], dtype=float)
    rows = []
    for level in LEVELS[FACTOR]:
        cfg = dict(BASE)
        cfg[FACTOR] = level
        G, location_info, variables, groups = build_instance(cfg)
        true_assign = {g: list(np.where(groups == g)[0]) for g in range(cfg["K"])}
        print(f"\n{'='*65}\n  {FACTOR} = {level}  |  N={G.number_of_nodes()}  |E|={G.number_of_edges()}"
              f"  K={cfg['K']}  n={cfg['n_obs']}\n{'='*65}")

        m1 = MT_C1(G, variables, location_info, test_size=0.0, model=LinearRegression(fit_intercept=False))
        m2 = MT_C2(G, variables, location_info, LinearProxy(base_model=Ridge(alpha=0.0, fit_intercept=False)),
                   validation_strategy="train_naive", test_size=0.0)
        ref_ms = sum(d['cost'] for d in m1.sol_definition_from_dict(true_assign).values())
        ref_mb = sum(d['cost'] for d in m2.sol_definition_from_dict(true_assign).values())

        for v_seed in VNS_SEEDS:
            for meth, m_obj, ref in (("MS", m1, ref_ms), ("MB", m2, ref_mb)):
                if meth == "MS":
                    init = m_obj.generate_dfs_cut_initial_solution(cfg["K"], seed=v_seed)
                    _, log = m_obj.VNS(init, max_seconds=VNS_SECONDS, report_test=False,
                                       random_state=v_seed, track_convergence=True)
                else:
                    init = m_obj.generate_dfs_cut_initial_solution(k_clusters=cfg["K"], seed=v_seed)
                    _, log = m_obj.VNS(init, max_seconds=VNS_SECONDS, random_state=v_seed,
                                       track_convergence=True)
                costs = to_steps(log, t_grid)
                gaps = 100 * (costs - ref) / ref
                t_1pct = next((t for t, c in log if 100 * (c - ref) / ref <= 1.0), np.nan)
                for t, g in zip(t_grid, gaps):
                    rows.append({"factor": FACTOR, "level": level, "N": G.number_of_nodes(),
                                 "edges": G.number_of_edges(), "K": cfg["K"], "n_obs": cfg["n_obs"],
                                 "method": meth, "seed": v_seed, "time_s": t, "gap": g,
                                 "time_to_1pct": t_1pct, "n_improvements": len(log) - 1})
                print(f"  {meth} seed={v_seed}  gap@10s={gaps[3]:6.2f}%  gap@60s={gaps[-1]:6.2f}%"
                      f"  t(1%)={t_1pct:.1f}s", flush=True)

        pd.DataFrame(rows).to_csv(f"scalability_{FACTOR}.csv", index=False)
