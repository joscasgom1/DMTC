import os
# ===================================================
# CALENDAR
# ===================================================
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo


import sys
from pathlib import Path

try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()

project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from C1.MT_model_selection import MT_model_selection as MT_C1, SpatialDP_model_selection
from C2.MT_model_building import MT_model_building as MT_C2, SpatialDP_model_building
from C2.model_proxies import LinearProxy, PoissonRidgeProxy

from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import train_test_split


# =============================================================================
# PARAMETERS
# =============================================================================
target_seed = 42
target_k    = 4
VNS_SECONDS = 10

# =============================================================================
# DATA
# =============================================================================
bike_sharing = fetch_ucirepo(id=275)
X_df = bike_sharing.data.features.copy()
y_df = bike_sharing.data.targets.copy()
hours_raw = X_df['hr'].values
y_all = y_df['cnt'].values.flatten().astype(float)

base_cols_no_hr = ['season', 'mnth', 'holiday', 'workingday',
                   'weathersit', 'temp', 'atemp', 'hum', 'windspeed', 'weekday', 'yr']
X_no_hr = pd.get_dummies(X_df[base_cols_no_hr],
                          columns=['season', 'mnth', 'weathersit', 'weekday', 'yr'],
                          drop_first=True).values.astype(float)

X_with_hr = pd.get_dummies(X_df[base_cols_no_hr + ['hr']],
                            columns=['season', 'mnth', 'weathersit', 'weekday', 'yr', 'hr'],
                            drop_first=True).values.astype(float)

# =============================================================================
# GRAPH
# =============================================================================
H = 24
G = nx.cycle_graph(H)
pos_dict = nx.circular_layout(G)
location_info = {i: tuple(pos_dict[i]) for i in range(H)}

variables_no_hr   = {h: {"X": X_no_hr[hours_raw == h],   "y": y_all[hours_raw == h]} for h in range(H)}
variables_with_hr = {h: {"X": X_with_hr[hours_raw == h], "y": y_all[hours_raw == h]} for h in range(H)}

# =============================================================================
# MODEL
# =============================================================================
class PoissonRidgeCV(BaseEstimator, RegressorMixin):
    def __init__(self, alpha_grid=None):
        self.alpha_grid = alpha_grid or [0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]
        self.best_alpha_ = None
        self.model_ = None

    def fit(self, X, y):
        if len(X) < 20:
            self.best_alpha_ = max(self.alpha_grid)
            self.model_ = make_pipeline(StandardScaler(), PoissonRegressor(alpha=self.best_alpha_))
            self.model_.fit(X, np.maximum(y, 0))
            return self
        X_t, X_v, y_t, y_v = train_test_split(X, y, test_size=0.2, random_state=42)
        best_cost, best_alpha = float('inf'), self.alpha_grid[0]
        for a in self.alpha_grid:
            m = make_pipeline(StandardScaler(), PoissonRegressor(alpha=a, max_iter=300))
            m.fit(X_t, np.maximum(y_t, 0))
            preds = np.maximum(m.predict(X_v), 1e-6)
            y_s = np.maximum(y_v, 1e-6)
            cost = 2 * np.sum(y_s * np.log(y_s / preds) - (y_s - preds))
            if cost < best_cost:
                best_cost, best_alpha = cost, a
        self.best_alpha_ = best_alpha
        self.model_ = make_pipeline(StandardScaler(), PoissonRegressor(alpha=best_alpha, max_iter=500))
        self.model_.fit(X, np.maximum(y, 0))
        return self

    def predict(self, X):
        return self.model_.predict(X)

# =============================================================================
# RUN VNS (3 methods, single seed and K)
# =============================================================================
print(f"Running VNS for seed={target_seed}, K={target_k}...")

lin_ref_h = PoissonRidgeCV()
env_A = MT_C1(G, variables_no_hr, location_info,
              model=lin_ref_h, test_size=0.2,
              random_state=target_seed, loss='deviance_poisson')
init_A = env_A.generate_dfs_cut_initial_solution(target_k, seed=target_seed)
sol_A  = env_A.VNS(init_A, max_seconds=VNS_SECONDS, report_test=False, random_state=target_seed)
print("  (A) done")

proxy_B = PoissonRidgeProxy(alpha=1.0)
env_B   = MT_C2(G, variables_no_hr, location_info,
                model_proxy=proxy_B, validation_strategy="train_naive", random_state=target_seed)
init_B  = env_B.generate_dfs_cut_initial_solution(k_clusters=target_k, seed=target_seed)
sol_B   = env_B.VNS(init_B, max_seconds=VNS_SECONDS, random_state=target_seed)
print("  (B) done")

proxy_C = PoissonRidgeProxy(alpha=1.0)
env_C   = MT_C2(G, variables_with_hr, location_info,
                model_proxy=proxy_C, validation_strategy="train_naive", random_state=target_seed)
init_C  = env_C.generate_dfs_cut_initial_solution(k_clusters=target_k, seed=target_seed)
sol_C   = env_C.VNS(init_C, max_seconds=VNS_SECONDS, random_state=target_seed)
print("  (C) done")

# =============================================================================
# FIGURE
# =============================================================================
def solution_to_hour_labels(solution, n_hours=24):
    raw_labels = np.zeros(n_hours, dtype=int)
    for cid, data in solution.items():
        for node in data['nodes']:
            raw_labels[node] = cid
    unique_cids = sorted(set(raw_labels), key=lambda c: min(h for h in range(n_hours) if raw_labels[h] == c))
    remap = {old: new for new, old in enumerate(unique_cids)}
    return np.array([remap[l] for l in raw_labels])

labels_A = solution_to_hour_labels(sol_A)
labels_B = solution_to_hour_labels(sol_B)
labels_C = solution_to_hour_labels(sol_C)

fig, axes = plt.subplots(3, 1, figsize=(14, 5), sharex=True)
titles = [
    f"(A) MS CB  | K={target_k}",
    f"(B) MB CB  | K={target_k}",
    f"(C) MB CA  | K={target_k}",
]
for ax, labels, title in zip(axes, [labels_A, labels_B, labels_C], titles):
    WONG_8 = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#000000']
    ax.bar(range(24), np.ones(24), color=[WONG_8[l % len(WONG_8)] for l in labels],
           edgecolor='black', linewidth=0.6)
    ax.set_yticks([])
    ax.set_ylabel(title, fontsize=9, rotation=0, labelpad=200, va='center')
    ax.set_xlim(-0.5, 23.5)

axes[-1].set_xticks(range(24))
axes[-1].set_xlabel("Hour of the day (0–23)", fontsize=11)
fig.suptitle(f"", fontsize=13)
plt.tight_layout()
os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'images'), exist_ok=True)
plt.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images", "exp3_calendar.pdf"), dpi=300, bbox_inches="tight")
plt.show()
