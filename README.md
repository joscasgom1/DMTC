## Repository Structure

This repository contains the implementation of the Multitask Model Selection (MS) and Model Building (MB) Clustering frameworks, along with the scripts required to reproduce the experiments on synthetic and real-world datasets.

### Core Modules

* **`C1/` (Model Selection - MS)**: 
  * `MT_model_selection.py`: Implements the Variable Neighborhood Search (VNS) heuristic and the exact Dynamic Programming (DP) algorithm. It partitions the graph by selecting a pre-trained local model from a prototype node to govern each cluster.
* **`C2/` (Model Building - MB)**: 
  * `MT_model_building.py`: Implements the VNS and DP algorithms to dynamically train a single joint predictive model per cluster by pooling data from its constituent connected nodes.
  * `model_proxies.py`: Contains the core implementations of the predictive models (e.g., Linear Regression, Penalized Poisson, Regression Trees) that can be embedded within the clusters.

### Experiments

Every script writes its CSV files to the working directory and its figures to `images/`. The scripts that build tables and figures from the results of other experiments read the CSV files from the working directory, so all of them must be run from the same folder.

* **Synthetic data (`Experiments/synthetic_experiments/`)**:
  * `synthetic_scenarios.py`: Scenarios S1–S5 with DTFLR, MS and MB (`scenario`), and recovery of the true partition in S1 as the noise grows and the separation decreases (`noise`, `separation`).
  * `synthetic_baselines.py`: Global and local models and alternative methods (Network Lasso, GraphMTL, KMeans, Ward-C, Spectral, CMTL) on Scenarios S1–S5; the methods that need K use the K selected by MB with validation, so it is run after `synthetic_scenarios.py scenario`.
  * `scalability.py`: Scalability of the VNS (Scenario S6), one parameter at a time (`N`, `degree`, `n_obs`, `K`).
  * `synthetic_results.py`: Table of Scenarios S1–S5, recovery figures (`exp1_recovery_*.pdf`), scalability figure and table (`exp1_scalability.pdf`).
  * `plot_graphs.py`: Graph and true clusters of the scenarios (`station_graph_50.pdf`, `station_graph_100.pdf`, `station_graph_100_S4.pdf`).
  * `compare_dtflr_vns.py`, `functions.R`, `Station_info_*.RData`: Station layouts, graph construction, DTFLR and partition metrics shared by the synthetic experiments.
* **Bike Sharing**:
  * `BikeSharing_cycle.py`: 24-hour cycle, MS CB, MB CB and MB CA with the VNS and the DP (`exp3_times.pdf`).
  * `BikeSharing_torus.py`: 3D toroidal graph (Season × Day of the week × Hour).
  * `BikeSharing_cycle_vs_torus.py`: MB CA on the cycle and on the torus (`exp3_6.pdf`, first seed of the VNS; `exp3_6_seeds.pdf`, the 10 seeds).
  * `BikeSharing_partitions.py`: Optimal partitions with K = 6 (`exp3_partitions_K6.pdf`) and standardized coefficients of the models of the clusters of MB CA and of the 24 local models (`exp3_coefs_K6.pdf`).
* **`AirQuality.py`**: Benzene (C6H6) concentration over a 365-day cycle graph, MS and MB with the VNS (10 seeds, a single data partition) and the DP (`exp2_times.pdf`).
* **`Chickenpox.py`**: Weekly chickenpox cases on the county graph of Hungary.
* **California Housing**:
  * `CaliforniaHousing.py`: County graph or complete graph (`county`, `county_complete`), ridge regression or regression trees (`ridge`, `tree`).
  * `CaliforniaHousing_graphs.py`: County graph against complete graph, first seed of the VNS (`exp5_california_gap_graphs.pdf`, `exp5_california_partitions_K8.pdf`, `exp5_california_value_vs_global_K8.pdf`) and the 10 seeds (`exp5_california_gap_graphs_seeds.pdf`).
* **Comparison with exact solutions**: `Exact_comparison.py`, gap of the VNS to the DP on the two cycles, first seed (`exp3_gap.pdf`, `exp2_gap.pdf`) and the 10 seeds (`exp3_gap_seeds.pdf`, `exp2_gap_seeds.pdf` and the table of runs that are not optimal).
* **Comparison with alternative methods**:
  * `Comparison_real_baselines.py`: Global and local models, two-stage methods, GraphMTL, CMTL, Network Lasso and DTFLR (`dtflr.R`) on the real datasets (Bike Sharing cycle and torus, Air Quality, Chickenpox, California on the county and complete graphs). The methods that depend on a random initialization or validation split (KMeans, Spectral, GraphMTL, CMTL) are run with the 10 seeds of the VNS.
  * `Comparison_real_K_validation.py`: Selection of K by validation for MS and MB, with the 10 seeds of the VNS, for every dataset, graph and predictive model.
  * `Comparison_real.py`: Table of the comparison for every dataset, graph and predictive model (Poisson deviance or MSE), with the first seed of the VNS (main text) and with the 10 seeds (Supplementary Material). Air Quality uses the runs of `AirQuality.py`.
* **Analysis of the VNS (Supplementary Material)**:
  * `VNS_analysis.py`: Ablation of the components, convergence (`exp3_gap_time.pdf`, `exp2_gap_time.pdf`), savings of the static-model proxy and robustness to the seed.
  * `VNS_analysis_tables.py`: Tables of robustness to the seed, ablation and proxy.
* **Helpers**: `baselines.py` (alternative methods).
* **`Experiments/data/`**: Hungarian chickenpox cases and county adjacency, and the Census county boundaries and adjacency file of California. Bike Sharing and Air Quality are downloaded from the UCI repository (`ucimlrepo`) and California Housing from scikit-learn.

### Reproducing the figures and tables

From a working folder (for instance `Experiments/`):

```bash
# synthetic data
python synthetic_experiments/synthetic_scenarios.py scenario
python synthetic_experiments/synthetic_scenarios.py noise
python synthetic_experiments/synthetic_scenarios.py separation
python synthetic_experiments/synthetic_baselines.py
for f in N degree n_obs K; do python synthetic_experiments/scalability.py $f; done
python synthetic_experiments/synthetic_results.py
python synthetic_experiments/plot_graphs.py

# real-world data
python BikeSharing_cycle.py
python AirQuality.py
python Chickenpox.py
for g in county county_complete; do for m in ridge tree; do python CaliforniaHousing.py $g $m; done; done
python BikeSharing_torus.py
python BikeSharing_cycle_vs_torus.py
python Exact_comparison.py
python BikeSharing_partitions.py
python CaliforniaHousing_graphs.py

# comparison with alternative methods
python Comparison_real_baselines.py bike_cycle
python Comparison_real_baselines.py bike_torus
python Comparison_real_baselines.py airquality
python Comparison_real_baselines.py chickenpox
python Comparison_real_baselines.py california
for m in rmtl netlasso_path dtflr; do python Comparison_real_baselines.py $m; done
for d in bike torus airquality chickenpox california california_tree california_complete california_complete_tree; do python Comparison_real_K_validation.py $d; done
python Comparison_real.py

# analysis of the VNS
python VNS_analysis.py convergence bike
python VNS_analysis.py convergence airquality
python VNS_analysis.py proxy airquality
python VNS_analysis.py seeds torus
for d in synthetic_s1 bike airquality chickenpox california california_tree california_complete california_tree_complete torus; do python VNS_analysis.py ablation $d; done
python VNS_analysis_tables.py
```

Most experiment scripts accept a list of values of K as last argument (e.g. `python CaliforniaHousing.py county ridge 2,3`) to split long runs; the output then has the suffix `_K2-3`. `VNS_analysis_tables.py` reads these partial files of the ablation, `Comparison_real.py` and `CaliforniaHousing_graphs.py` those of `CaliforniaHousing.py`, and the other scripts read the complete files.

## Installation

1. Clone the repository:
```bash
   git clone https://github.com/joscasgom1/DMTC.git
   cd DMTC
```
2. Install the Python packages of `requirements.txt` (Python 3.11):
```bash
   pip install -r requirements.txt
```
3. For DTFLR and the methods of the RMTL package, install R (4.5) with the packages `MASS`, `Matrix`, `ape`, `tidyr`, `dplyr`, `plyr`, `expm`, `reshape` and `RMTL`.

## Reproducibility

The VNS stops after a time limit, so the number of iterations, and therefore the solutions, depend on the speed and the load of the computer: the same seeds may lead to slightly different results on another machine, and the running times depend on the hardware. The DP, the baselines and the data partitions do not depend on it. The results of the paper were obtained on an Apple M1 Max with Python 3.11.9, R 4.5.2 and the versions of `requirements.txt`, with one thread per run:
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```
