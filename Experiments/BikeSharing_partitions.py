import os
"""
Experiment: effect of the graph - Bike Sharing, partitions of the 24-hour cycle
================================================================================
Optimal partitions (DP) of MS CB, MB CB and MB CA with K = 6 (K selected for MB CA in the
comparison of methods), with the data, models and temporal split of BikeSharing_cycle.py
(partition seed 42), and standardized coefficients of the models of the clusters of MB CA against those of
the 24 local models.
Output: exp3_partitions_K6.pdf, bike_partitions_K6.csv, exp3_coefs_K6.pdf and bike_coefs_K6.csv

Usage: python BikeSharing_partitions.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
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

from C1.MT_model_selection import MT_model_selection as MT_C1, SpatialDP_model_selection
from C2.MT_model_building import MT_model_building as MT_C2, SpatialDP_model_building
from C2.model_proxies import PoissonRidgeProxy

K6 = 6
IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
WONG_8 = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7', '#56B4E9', '#F0E442', '#000000']

# data of BikeSharing_cycle.py
src = open(current_dir / "BikeSharing_cycle.py").read().split("# 3. TEST EVALUATION FUNCTIONS")[0]
sys.argv = ["BikeSharing_cycle.py"]
scope = {"__file__": str(current_dir / "BikeSharing_cycle.py"), "__name__": "bike_data"}
exec(src, scope)
G, location_info = scope["G"], scope["location_info"]

def hour_labels(solution):
    """Cluster label of every hour, clusters numbered by their first hour."""
    raw = {n: cid for cid, d in solution.items() for n in d['nodes']}
    order = list(dict.fromkeys(raw[h] for h in range(24)))
    return np.array([order.index(raw[h]) for h in range(24)])

labels, envs = {}, {}
env_ms = MT_C1(G, scope["variables_no_hr"], location_info,
               model=scope["PoissonRidgeCV"](alpha_grid=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0]),
               test_size=0.2, random_state=42, split="temporal", loss="deviance_poisson")
dp = SpatialDP_model_selection(env_ms)
dp.validate_and_order()
dp.precompute_costs()
labels["MS CB"] = hour_labels(dp.solve(k_clusters=K6))

for name, variables in (("MB CB", scope["variables_no_hr"]), ("MB CA", scope["variables_with_hr"])):
    env = MT_C2(G, variables, location_info, model_proxy=PoissonRidgeProxy(alpha=1.0),
                validation_strategy="train_naive", test_size=0.2, random_state=42, split="temporal")
    envs[name] = env
    dp = SpatialDP_model_building(env)
    dp.validate_and_order()
    dp.precompute_test_costs(use_precise=False)
    labels[name] = hour_labels(dp.solve(k_clusters=K6)[0])

for name, lab in labels.items():
    print(f"{name}: {lab.tolist()}", flush=True)
pd.DataFrame([{"approach": name, **{f"h{h}": lab[h] for h in range(24)}} for name, lab in labels.items()]).to_csv(
    f"bike_partitions_K{K6}.csv", index=False)

fig, axes = plt.subplots(3, 1, figsize=(14, 5), sharex=True)
for ax, name in zip(axes, ("MS CB", "MB CB", "MB CA")):
    ax.bar(range(24), np.ones(24), color=[WONG_8[l % len(WONG_8)] for l in labels[name]], edgecolor="black", linewidth=0.6)
    ax.set_yticks([])
    ax.set_ylabel(name, fontsize=14, rotation=0, labelpad=50, va="center")
    ax.set_xlim(-0.5, 23.5)
axes[-1].set_xticks(range(24))
axes[-1].set_xlabel("Hour of the day (0–23)", fontsize=11)
plt.tight_layout()
os.makedirs(IMAGES, exist_ok=True)
plt.savefig(os.path.join(IMAGES, f"exp3_partitions_K{K6}.pdf"), dpi=150, bbox_inches="tight")
plt.close()

# =============================================================================
# COEFFICIENTS OF THE MODELS OF THE CLUSTERS OF MB CA AND OF THE 24 LOCAL MODELS
# =============================================================================
# standardized coefficients beta * sd(x), with sd(x) the standard deviation of the feature in the training data
# of all the hours; the dummies of the hour are constant inside a node, so they are not shown
names = list(pd.get_dummies(scope["X_proc_with_hr"], columns=['season', 'mnth', 'weathersit', 'weekday', 'yr', 'hr'],
                            drop_first=True).columns)
months = ["Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
groups = [("Day", [("workingday", "Working day"), ("holiday", "Holiday")] + [(f"weekday_{d + 1}", n) for d, n in enumerate(days)]),
          ("Season", [("season_2", "Spring"), ("season_3", "Summer"), ("season_4", "Fall")] +
                     [(f"mnth_{m + 2}", n) for m, n in enumerate(months)]),
          ("Weather", [("weathersit_2", "Mist"), ("weathersit_3", "Light rain or snow"), ("weathersit_4", "Heavy rain"),
                       ("temp", "Temperature"), ("atemp", "Feeling temperature"), ("hum", "Humidity"), ("windspeed", "Wind speed")]),
          ("Year", [("yr_1", "Year 2012")])]
cols = [names.index(c) for _, g in groups for c, _ in g]
env = envs["MB CA"]
lab = labels["MB CA"]
sd = np.vstack([env.STORAGE_X_TRAIN[env.n_idx[h]] for h in range(24)]).std(axis=0)

def coefs(nodes):
    model = PoissonRidgeProxy(alpha=1.0)
    model.fit_precise(np.vstack([env.STORAGE_X_TRAIN[env.n_idx[n]] for n in nodes]),
                      np.concatenate([env.STORAGE_y_TRAIN[env.n_idx[n]].ravel() for n in nodes]))
    return (model.model.coef_ / model.scaler.scale_ * sd)[cols]

local = np.array([coefs([h]) for h in range(24)])
cluster = np.array([coefs(list(np.where(lab == c)[0])) for c in range(lab.max() + 1)])
pd.DataFrame(np.vstack([local, cluster]), columns=[names[i] for i in cols],
             index=[f"hour {h}" for h in range(24)] + [f"cluster {c + 1}" for c in range(len(cluster))]).to_csv(
    f"bike_coefs_K{K6}.csv", index_label="model")

lim = max(np.abs(local).max(), np.abs(cluster).max())
norm = TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
ends = np.cumsum([len(g) for _, g in groups])
fig, axes = plt.subplots(1, 2, figsize=(14, 9.5), sharey=True)
for ax, M, title in ((axes[0], local.T, "Local models"), (axes[1], cluster[lab].T, f"MB CA, K = {K6}")):
    im = ax.imshow(M, cmap="RdBu_r", norm=norm, aspect="auto")
    for b in np.where(np.diff(lab) != 0)[0]:
        ax.axvline(b + 0.5, color="black", linewidth=1.5)
    for e in ends[:-1]:
        ax.axhline(e - 0.5, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour of the day (0–23)", fontsize=11)
    ax.set_title(title, fontsize=13)
axes[0].set_yticks(range(ends[-1]))
axes[0].set_yticklabels([n for _, g in groups for _, n in g], fontsize=10)
for (group, g), e in zip(groups, ends):
    axes[0].text(-0.36, e - (len(g) + 1) / 2, group, transform=axes[0].get_yaxis_transform(), rotation=90,
                 ha="center", va="center", fontsize=12)
fig.colorbar(im, ax=axes, fraction=0.03, pad=0.02).set_label("Standardized coefficient", fontsize=11)
plt.savefig(os.path.join(IMAGES, f"exp3_coefs_K{K6}.pdf"), dpi=150, bbox_inches="tight")
plt.close()
