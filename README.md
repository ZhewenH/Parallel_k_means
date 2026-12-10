# Parallel_k_means
## Overview
Parallel_k_means runs and benchmarks three implementations of K-means clustering: sequential Lloyd’s algorithm and two MPI implementations, PA1 and PA2. Use a CSV file or generate synthetic data, then compare execution times and visualize cluster assignments. For detailed discription of the algorithms, refering to the report (Parallel_Clustering_Kmeans_Report.pdf) Section 1-3.

## Setup
Install package requirement:
```bash
python -m pip install numpy pandas matplotlib scikit-learn
```

For reproducing executable file for backend c programs:
```bash
cc -O2 Sequential.c -o Sequential -lm
mpicc -O2 PA1.c -o Pa1 -lm
mpicc -O2 PA2.c -o Pa2 -lm
```

## Quick Start
There are two modes of input. You can either input provided csv dataset file by --mode file:
```bash
python main.py run --mode file --dataset datasets/yellow_tripdata_2016-03_10000_al.csv --header dimensions --clusters 3 --processors 2 4 --iterations 100 --plot
```

--header names skips column names, --header dimensions checks a dimensions row, and omitting --header indicates that the input dataset file does not have header.

You can also let the program generate the random dataset by --mode synthetic and specifing the --data-points, --features:
```bash
python main.py run --mode synthetic --data-points 1000 --features 3 --clusters 3 --processors 2 4 --iterations 100 --plot
```

--plot generates timing figures for each axis with at least two distinct values in the selected workload.

You can also set plot by different axis and set the values of fixed settings as well by python main.py plot. Use --axis to choose one axis. For the setting not inputed, it automatically use the highest value. When you do not set the axis, the program will generate the plots for each of four settings like --plot. For cluster visualization, you can use --visualize. You can either give the feature indices (start from 0) and use --visualize sihouttee to select the feature pair with the highest silhouette score:
```bash
python main.py plot results/synthetic_YYYYMMDD_HHMMSS --axis processors --visualize silhouette
```

## Output Structure
```text
results/
└── synthetic_YYYYMMDD_HHMMSS/
    ├── timings.csv             # Timing summary across all runs
    ├── datasets/               # Data used by the backends
    ├── figures/                # Timing plots and cluster visualizations
    └── 3clusters_1000points_3features/  # Raw timings and cluster assignments
        ├── Sequential/       
        └── 2processors/
            ├── Pa1/
            └── Pa2/
```