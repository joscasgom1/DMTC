import os
# =============================================================================
# plot_graphs.py
#
# Graph and true clusters of the synthetic scenarios: the 50 stations of S1 and S2
# (station_graph_50.pdf, with the legend), the 100 stations of S3 (station_graph_100.pdf)
# and the 100 stations of S3 on the complete graph of S4 (station_graph_100_S4.pdf).
# =============================================================================
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

try:
    current_dir = Path(__file__).resolve().parent
except NameError:
    current_dir = Path().resolve()
sys.argv = [sys.argv[0], "scenario"]   # synthetic_scenarios reads its arguments at import
import synthetic_scenarios as fd

IMAGES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "images")
WONG = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#CC79A7']

# scenario, output, legend, transparency of the edges (lower in the complete graph)
for scen, name, legend, alpha in (("S1", "station_graph_50", True, 0.5), ("S3", "station_graph_100", False, 0.5),
                                  ("S4", "station_graph_100_S4", False, 0.08)):
    station_df = fd.init_r(str(current_dir / fd.SCENARIOS[scen][0]))
    cfg = dict(fd.BASE)
    if scen == "S4":
        cfg.update(fd.S4_CFG)
    G, location_info, groups, betas = fd.build_setting(cfg, station_df)
    xy = station_df[["loc_x", "loc_y"]].values

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_collection(LineCollection([(xy[u], xy[v]) for u, v in G.edges()], colors="gray", linewidths=0.6,
                                     linestyles="--", alpha=alpha, zorder=1))
    # the true clusters: a disk around the origin (C1) and the four quadrants outside it
    ax.add_patch(plt.Circle((0, 0), 0.65, fill=False, color="black", linewidth=1.5, zorder=2))
    ax.plot([-1.05, 1.05], [0, 0], color="black", linewidth=1.2, zorder=2)
    ax.plot([0, 0], [-1.05, 1.05], color="black", linewidth=1.2, zorder=2)
    for g in range(1, fd.TRUE_K + 1):
        pts = xy[groups == g]
        ax.scatter(pts[:, 0], pts[:, 1], s=60, color=WONG[g - 1], label=f"$C_{g}$", zorder=3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    if legend:
        ax.legend(loc="upper right", fontsize=10)
    plt.savefig(os.path.join(IMAGES, f"{name}.pdf"), bbox_inches="tight")
    plt.close()
    print(f"{name}: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
