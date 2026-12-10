import sys
import argparse
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Patch
from sklearn.metrics import silhouette_score

X_AXIS = {  # x axis labels
    "points": "Number of Points",
    "features": "Number of Features",
    "clusters": "Number of Clusters",
    "processors": "Number of Processors",
}
Y_AXIS = { # y axis labels
    "total": "Total Time Spent (s)",
    "comp": "Computation Time (s)",
    "comm": "Communication Time (s)",
}
SETTINGS = ["points", "features", "clusters", "processors", "iterations"]
METHODS = {
    "Seq": ("#1f77b4", "o"),
    "Pa1": ("#ff7f0e", "s"),
    "Pa2": ("#2ca02c", "^"),
}
COMPONENTS = {
    "Communication": ["comm1", "comm2", "comm3", "comm4"],
    "Computation": ["comp1", "comp2"],
}
COMPONENT_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

def parse_size(value): # deal with all case
    if value.lower() == "all": # case insensitive
        return None
    return int(value)

def add_plot_arguments(parser):
    parser.add_argument("--axis", choices=("processors", "clusters", "points", "features"))
    parser.add_argument("--processors", type=int) 
    parser.add_argument("--clusters", type=int) 
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--data-points", type=parse_size,
                        help="row counts, or 'all' in file mode")
    parser.add_argument("--features", type=parse_size,
                        help="feature counts, or 'all' in file mode (up to 20)")
    parser.add_argument("--visualize", type=str, nargs="*",
                        help="Use two zero-based feature indices or 'silhouette' to select a pair automatically.")
    parser.add_argument("--visualize_sample", type=int)

def select_results(table, axis, user_settings):
    fixed_columns = []
    for column in SETTINGS:
        if column != axis:
            fixed_columns.append(column)

    parallel = table[table["method"].isin(("Pa1", "Pa2"))]
    sequential = table[table["method"] == "Seq"]
    for setting, value in user_settings.items():
        parallel = parallel[parallel[setting] == value]
    if parallel.empty:
         raise ValueError(f"The settings for plotting is not used in running!")
    values, parallel = max(parallel.groupby(fixed_columns, sort=True), key=lambda group: group[0]) # default: select the one with highest fixed feature
    fixed = dict(zip(fixed_columns, values))
    for name, value in fixed.items(): # find corresponding sequential model result
        if name != "processors":
            sequential = sequential[sequential[name] == value] # repeatedly narrowing the result
    return pd.concat([sequential, parallel]), fixed

# total line chart
def plot_totals(table, axis, values, title, output_path):
    x = np.arange(len(values))
    figure, axes = plt.subplots(1, 3, figsize=(24, 6)) # comm, comp, total 3 in 1
    for ax, (column, ylabel) in zip(axes, Y_AXIS.items()):
        for method, (color, marker) in METHODS.items():
            runs = table[table["method"] == method]
            value = runs.set_index(axis)[column].dropna()
            if value.empty: # seq comm
                continue
            if method == "Seq" and axis == "processors": # write a line to indicate the time will not change (seq baseline)
                ax.axhline(value.iloc[0], color=color, linestyle="--", label=method, linewidth=2)
            else: # pairs each position in x with a timing (we may type 8 2 4)
                ax.plot(x, value.reindex(values), marker=marker, color=color, label=method, linewidth=2)
        ax.set_xlabel(X_AXIS[axis], fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xticks(x, values)
        ax.grid(False)
        ax.set_title(f"{ylabel.removesuffix(' (s)')} by {X_AXIS[axis]}", fontsize=14)
        ax.legend(fontsize="large")
    figure.suptitle(title, fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path.name

# components bar chart
def plot_components(table, axis, values, title, output_path):
    x = np.arange(len(values))
    width = 0.33
    figure_width = max(12, 16 * len(values) / 5)
    figure, axes = plt.subplots(1, 2, figsize=(figure_width, 6)) # comm, comp
    for ax, (label, columns) in zip(axes, COMPONENTS.items()):
        legend_methods = []
        for method, offset, hatch in (("Pa1", -width / 2, ""), ("Pa2", width / 2, "//")):
            runs = table[table["method"] == method]
            value = runs.set_index(axis)[columns].reindex(values)
            bottom = np.zeros(len(values))
            for column, color in zip(columns, COMPONENT_COLORS):
                heights = value[column]
                if heights.isna().all(): # PA1 has no comm4
                    continue
                ax.bar(x + offset, heights, width, bottom=bottom,
                       color=color, edgecolor="white", hatch=hatch, alpha=0.9)
                bottom += heights.fillna(0).to_numpy()
            legend_methods.append(Patch(facecolor="white", edgecolor="black", hatch=hatch, label=method.upper()))

        ax.set_xlabel(X_AXIS[axis], fontsize=12)
        ax.set_ylabel(f"{label} Time (s)", fontsize=12)
        ax.set_xticks(x, values)
        ax.set_title(f"{label} Time by {X_AXIS[axis]}", fontsize=14)
        ax.grid(axis="y", linestyle="--", alpha=0.7)

        legend_stages = []
        for column, color in zip(columns, COMPONENT_COLORS):
            if table[column].notna().any():
                stage = column.replace("comm", "cm").replace("comp", "cp")
                legend_stages.append(Patch(facecolor=color, label=stage))
        ax.legend(handles=legend_stages + legend_methods)
    figure.suptitle(title, fontsize=14)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)
    return output_path.name

def select_by_silhouette(data, labels):
    max = float("-inf")
    for i in range(data.shape[1] - 1):
        for j in range(i + 1, data.shape[1]):
            score = silhouette_score(data.iloc[:, [i, j]], labels, random_state=42)
            if score > max:
                max = score
                x = i
                y = j
    return (x, y)
    

def visualize_result(result_path, args = None, parser = None):
    axis = getattr(args, "axis", None)
    num_processors = getattr(args, "processors", None)
    clusters = getattr(args, "clusters", None)
    iterations = getattr(args, "iterations", None)
    data_points = getattr(args, "data_points", None)
    features = getattr(args, "features", None)
    visualize_values = getattr(args, "visualize", None)
    visualize_sample = getattr(args, "visualize_sample", None)

    settings = {
    "processors": num_processors,
    "clusters": clusters,
    "iterations": iterations,
    "points": data_points,
    "features": features,
    }

    if axis is not None and settings.get(axis) is not None:
        parser.error(f"Can not vary and fix the same setting {args.axis}!")

    user_settings = {} # filtering out all none settings
    for name, value in settings.items():
        if value is not None:
            user_settings[name] = value

    result_path = Path(result_path)
    table = pd.read_csv(result_path)
    output_dir = result_path.parent / "figures" # result_path.parent is experiment_dir
    output_dir.mkdir(exist_ok=True)

    figures = []
    if axis is not None:
        user_xaxis = [axis]
    else:
        user_xaxis = X_AXIS
    for xaxis in user_xaxis:
        results, fixed = select_results(table, xaxis, user_settings)
        values = sorted(results.loc[results["method"] != "Seq", xaxis].unique())
        if len(values) < 2:
            print(f"Warning: you should input at least 2 distinct values for the {xaxis} plot, the {xaxis} plot is not created!")
            continue

        subtitle = ", ".join(f"{name}={value}" for name, value in fixed.items())
        xaxis_title = X_AXIS[xaxis].lower() 
        title = f"Timing by {xaxis_title}\n{subtitle}" # Time by {xaxis_title}
        plot_totals_path = output_dir / f"timing_by_{xaxis}.png"
        figures.append(plot_totals(results, xaxis, values, title, plot_totals_path))
        plot_components_path = output_dir / f"timing_components_by_{xaxis}.png"
        figures.append(plot_components(results, xaxis, values, title, plot_components_path))

    # cluster visualization
    run = table.loc[table["method"] == "Pa1"]
    for setting, value in user_settings.items():
        run = run[run[setting] == value]
    if run.empty:
        raise ValueError("No run matches the requested settings.")
    # settings, matching_rows = max(run.groupby(SETTINGS), key=lambda group: group[0])
    # run = matching_rows.iloc[0]
    run = run.sort_values(SETTINGS).iloc[-1]
    if visualize_values is None: # no need for cluster visualization
        return figures
    elif visualize_values == ["silhouette"]:
        visualize_features = None
        silhouette = True # use silhouette to choose feature pair
    elif visualize_values == []:
        silhouette = False
        visualize_features = (0, 1) # default show first 2 features
    else:
        silhouette = False
        visualize_features = tuple(map(int, visualize_values))

    dataset_path = result_path.parent / "datasets" / f"dataset_{run["points"]}_{run["features"]}.csv"
    assignment_path = result_path.parent / f"{run["clusters"]}clusters_{run["points"]}points_{run["features"]}features" / f"{run["processors"]}processors" / "Pa1"
    assignment = next(assignment_path.glob("parallel_results_1_*.txt"))
    figures.append(visualize_clusters(
        dataset_path, assignment, visualize_features, silhouette, visualize_sample, output_dir,
    ))
    
    return figures

def visualize_clusters(dataset_path, assignment_path, features, silhouette, sample_size, output_dir):
    data = pd.read_csv(dataset_path, header=None, skiprows=1)
    if data.shape[1] < 2:
        raise ValueError("A cluster plot requires at least two features.")
    if sample_size is None or sample_size > data.shape[0]:
        sample_size = data.shape[0]
        print(f"Warning: The sample size should be smaller than number of data points {data.shape[0]}, now used {data.shape[0]}.")
    
    labels = {} # read labels from cluster assignment result
    with assignment_path.open() as f:
        for line in f:
            if line.strip():  # not empty
                match = re.fullmatch(r"Point (\d+) is in Cluster (\d+)", line.strip())
                point, cluster = map(int, match.groups())
                labels[point] = cluster
    # assignments in point order
    label_list = []
    for point in range(len(data)):
        label_list.append(labels[point])
    labels = np.array(label_list)
    clusters = np.unique(labels)

    # stratify sample rows by cluster
    if sample_size < data.shape[0]:
        sample_indices = []
        rng = np.random.default_rng(42)
        if len(clusters) < 2:
            raise ValueError("A cluster plot requires at least two clusters.")
        if sample_size <= len(clusters):
            raise ValueError(f"The sample size should be more than cluster count: {len(clusters)}.")
        for j in clusters:
            cluster_indices = np.flatnonzero(labels == j)
            cluster_sample_size = 1 + (sample_size  - len(clusters)) * (len(cluster_indices) - 1) // (data.shape[0] - len(clusters)) # sample at least 1 point from each cluster 
            selected_indices = rng.choice(cluster_indices, size=cluster_sample_size, replace=False)
            for indice in selected_indices:
                sample_indices.append(indice)
        if (len(sample_indices) < sample_size):
            # add remaining_count into sample_indices
            remaining_count = sample_size - len(sample_indices)
            unused_indices = np.setdiff1d(np.arange(len(labels)), sample_indices) # indices not included in sample
            extra_indices = rng.choice(unused_indices, size=remaining_count, replace=False)
            for extra_indice in extra_indices:
                sample_indices.append(extra_indice)
        data = data.iloc[sample_indices]
        labels = labels[sample_indices]

    if silhouette:
        features = select_by_silhouette(data, labels)

    x, y = features
    if x == y or min(x, y) < 0 or max(x, y) >= data.shape[1]:
        raise ValueError(f"Choose two different feature indices from 0 to {data.shape[1] - 1}.")
    score = silhouette_score(data.iloc[:, [x, y]], labels, random_state=42)
    score_text = f"\nSilhouette for features {x} and {y}: {score:.4f} ({sample_size:,} rows)"

    output_path = output_dir / f"clusters_features_{x}_{y}.png"
    figure, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for cluster in clusters:
        points = data.loc[labels == cluster]
        ax.scatter(points.iloc[:, x], points.iloc[:, y], s=15, alpha=0.6, label=str(cluster))
    ax.set(xlabel=f"Feature {x}", ylabel=f"Feature {y}", title=f"Cluster assignments{score_text}")
    ax.legend(title="Cluster")
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path.name
