import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.patches import Patch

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
    parser.add_argument("--axis", choices=("processors", "clusters", "iterations", "points", "features"))
    parser.add_argument("--processors", type=int) 
    parser.add_argument("--clusters", type=int) 
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--data-points", type=parse_size,
                        help="row counts, or 'all' in file mode")
    parser.add_argument("--features", type=parse_size,
                        help="feature counts, or 'all' in file mode (up to 20)")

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
    return output_path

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
    return output_path
    

def visualize_result(result_path, args = None, parser = None):
    axis = getattr(args, "axis", None)
    num_processors = getattr(args, "processors", None)
    clusters = getattr(args, "clusters", None)
    iterations = getattr(args, "iterations", None)
    data_points = getattr(args, "data_points", None)
    features = getattr(args, "features", None)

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
            print(f"Warning: you should at least 2 distinct values for the {xaxis} plot!")
            continue

        subtitle = ", ".join(f"{name}={value}" for name, value in fixed.items())
        xaxis_title = X_AXIS[xaxis].lower() 
        title = f"Timing by {xaxis_title}\n{subtitle}" # Time by {xaxis_title}
        plot_totals_path = output_dir / f"timing_by_{xaxis}.png"
        figures.append(plot_totals(results, xaxis, values, title, plot_totals_path))
        plot_components_path = output_dir / f"timing_components_by_{xaxis}.png"
        figures.append(plot_components(results, xaxis, values, title, plot_components_path))
    return figures