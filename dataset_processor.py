# File mode dataset prepare
import sys
import random
import pandas as pd
import numpy as np
from pathlib import Path

def prepare_dataset(num_points, num_features, path, header, output_path):
    # change csv to intended format (first line number_of_rows,number_of_feature)
    if not header:
        data = pd.read_csv(path, header=None)
    else:
        data = pd.read_csv(path, header=None, skiprows=1) # skip the header
        if header == "dimensions":
            header_info = pd.read_csv(path, header=None, nrows=1)
            if data.shape != (header_info.iloc[0][0], header_info.iloc[0][1]):
                raise ValueError(f"CSV declares {(header_info.iloc[0][0], header_info.iloc[0][1])} but contains {data.shape}!")

    # data preprocessing
    data = data.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(data.to_numpy(dtype=float)).all():
        raise ValueError("The selected data contains a blank cell, NaN, or infinity.")
    
    if num_points is None:
        num_points = data.shape[0] # full selection case
    elif num_points > data.shape[0]:
        print(f"CSV have {data.shape[0]} rows but you declared {num_points} rows, now used {data.shape[0]}.")
        num_points = data.shape[0]
    elif num_points != data.shape[0]:
        data = data.iloc[:num_points, :] # perserve the row order for better comparision of k-means

    if num_features is None and data.shape[1] <= 20:
        num_features = data.shape[1]
    elif num_features is None: # dataset has more than 20 features
        num_features = 20
    elif num_features > data.shape[1]:
        raise ValueError(f"CSV have {data.shape[1]} features but you declared {num_features} features!")
    if num_features != data.shape[1]:
        data = data.iloc[:, :num_features] # perserve the features order for better comparision of k-means

    processed = output_path / f"dataset_{num_points}_{num_features}.csv"
    with open(processed, "w") as f:
        f.write(f"{data.shape[0]},{data.shape[1]}\n")
        data.to_csv(f, index=False, header=False)
    
    return processed, num_points, num_features # return real number of points/features in full case

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: " + sys.argv[0] + " NUM_POINTS NUM_FEATURES PATH HEADER")
    else:
        source_path = Path(sys.argv[3])
        output_path = source_path.parent / "datasets"
        output_path.mkdir(exist_ok=True)

        header = sys.argv[4].strip().lower()
        if header not in ("none", "dimensions", "names"):
            raise SystemExit("HEADER must be none, dimensions, or names.")
        prepare_dataset(int(sys.argv[1]), int(sys.argv[2]), source_path, None if header == "none" else header, output_path)