## Repository Structure

This repository contains the implementation of the Multitask Model Selection (MS) and Model Building (MB) Clustering frameworks, along with the scripts required to reproduce the experiments on synthetic and real-world datasets.

### Core Modules

* **`C1/` (Model Selection - MS)**: 
  * `MT_model_selection.py`: Implements the Variable Neighborhood Search (VNS) heuristic and the exact Dynamic Programming (DP) algorithm. It partitions the graph by selecting a pre-trained local model from a prototype node to govern each cluster.
* **`C2/` (Model Building - MB)**: 
  * `MT_model_building.py`: Implements the VNS and DP algorithms to dynamically train a single joint predictive model per cluster by pooling data from its constituent connected nodes.
  * `model_proxies.py`: Contains the core implementations of the predictive models (e.g., Linear Regression, Penalized Poisson) that can be embedded within the clusters.

### Experiments

* **`Experiments/AirQuality.py`**: Predicts Benzene (C6H6) concentration over a 365-day cycle graph (temporal clustering).
* **`Experiments/BikeSharing_*.py`**: Analyzes bicycle rental demand using different temporal topologies:
  * `BikeSharing_1.py`: Models a 24-hour cycle.
  * `BikeSharing_2.py`: Models a highly granular 3D toroidal graph (Season × Day of the week × Hour).
  * `BikeSharing_3.py`: Evaluates computational time and optimality gaps.
  * `BikeSharing_calendar.py`: Generates the hourly clustering visualizations.
* **`Experiments/synthetic_experiment/`**:
  * `compare_dtflr_vns.py`: Benchmarks the proposed VNS framework against the DTFLR baseline.

## Installation

1. Clone the repository:
```bash
   git clone <repository-url>
   cd <repository-dir>
