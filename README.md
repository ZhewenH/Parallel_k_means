# Parallel_k_means

## Overview

Parallel_k_means runs and benchmarks three implementations of K-means clustering. It includes a sequential implementation of Lloyd’s algorithm and two MPI implementations, PA1 and PA2. Use a CSV file or generate synthetic data, then compare execution times and visualize cluster assignments. Sections 1–3 of the [project report](Parallel_Clustering_Kmeans_Report.pdf) describe the algorithms.

## Setup

You’ll need Python 3.12 or later, a C compiler, and an MPI installation that provides `mpicc` and `mpiexec`. Run the following commands from the repository root.

Install the Python dependencies.

```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

Build the three C executables. Use `mpicc` and `mpiexec` from the same MPI installation.

```bash
cc -O2 Sequential.c -o Sequential -lm
mpicc -O2 PA1.c -o Pa1 -lm
mpicc -O2 PA2.c -o Pa2 -lm
```

## Quick Start

### File mode

Use `--mode file` to run the CSV example.

```bash
python main.py run --mode file --dataset datasets/yellow_tripdata_2016-03_10000_al.csv \
  --header dimensions --clusters 3 --processors 2 4 --iterations 100 --plot
```

For your own CSV, use `--header names` if the first row contains feature names or `--header dimensions` if it contains the number of rows and features. Omit `--header` if the first row is a data point. The feature values must be numeric.

### Synthetic mode

Use `--mode synthetic` to generate random data. Set the number of rows with `--data-points` and the number of columns with `--features`.

```bash
python main.py run --mode synthetic --data-points 1000 --features 3 \
  --clusters 3 --processors 2 4 --iterations 100 --plot
```

In either mode, `run --plot` generates timing figures automatically using the default settings. The program checks all four axes. Each axis needs at least two distinct values in the selected workload. When several groups of runs match, the first difference in points, features, clusters, processors, or iterations determines which group to plot. The program favors the higher value. Both examples vary only the number of processors, so they generate timing figures for that axis.

## Plot Saved Results

Use `python main.py plot` to choose what to plot after a run. Replace `results/synthetic_YYYYMMDD_HHMMSS` with the experiment folder printed by `run`.

```bash
python main.py plot results/synthetic_YYYYMMDD_HHMMSS --axis processors --visualize silhouette
```

Use `--axis` to select `processors`, `clusters`, `points`, or `features` for timing figures. Omit it to check all four axes. You can fix another setting with a filter such as `--clusters 3`.

Use `--visualize 0 1` to plot the first two features or `--visualize silhouette` to select the feature pair with the highest silhouette score for visualizing the cluster assignments. Use `--visualize_sample 1000` to select 1000 data points for visualization. Cluster plots use PA1’s assignments.

## Output Structure

```text
results/
└── synthetic_YYYYMMDD_HHMMSS/
    ├── timings.csv             # Timing summary across all runs
    ├── datasets/               # Data used by the backends
    ├── figures/                # Timing plots and cluster visualizations
    └── 3clusters_1000points_3features/  # Raw timings and cluster assignments
        ├── Sequential/
        ├── 2processors/
        │   ├── Pa1/
        │   └── Pa2/
        └── 4processors/
            ├── Pa1/
            └── Pa2/
```
