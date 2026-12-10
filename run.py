import argparse
import subprocess
import itertools
import sys
from os.path import relpath
from pathlib import Path
from dataset_generator import generate_dataset
from dataset_processor import prepare_dataset
from visualization import visualize_result
from datetime import datetime
from zoneinfo import ZoneInfo

def parse_size(value): # deal with all case
    if value.lower() == "all": # case insensitive
        return None
    return int(value)

def create_experiment_dir(project_dir, mode):
    results_root = project_dir / "results"
    results_root.mkdir(exist_ok=True)
    timestamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d_%H%M%S")
    experiment_dir = results_root / f"{mode}_{timestamp}"
    experiment_dir.mkdir()
    return experiment_dir

def read_txt(path):
    times = []
    with path.open() as f:
        for line in f:
            if line.strip(): # not empty
                label, value = line.split(":", 1)
                times.append(float(value))
    return times

def run_backend(launcher, executable, dataset, cluster, iterations, run_dir, experiment_dir, label, data_point, feature, processor): # executable: compile c executable file address 
    run_dir.mkdir(parents=True)
    arguments = [relpath(executable, run_dir), str(cluster), str(iterations), relpath(dataset, run_dir)]
    subprocess.run(launcher + arguments, cwd=run_dir, check=True)

    time_root = run_dir / "time.txt"
    timings_root = experiment_dir / "timings.csv"

    # read txt to extract times
    data = read_txt(time_root)

    with open(timings_root, "a") as f:
        if f.tell() == 0: # add header
            f.write(f"method,processors,points,features,clusters,iterations,comm1,comm2,comm3,comm4,comm,comp1,comp2,comp,total\n")

    if label == "Pa1":
        with open(timings_root, "a") as f:
            f.write(f"{label}, {processor}, {data_point}, {feature}, {cluster}, {iterations}, {data[0]}, {data[1]}, {data[2]},nan, {data[3]}, {data[4]}, {data[5]}, {data[6]}, {data[7]}\n")
    if label == "Pa2":
        with open(timings_root, "a") as f:
            f.write(f"{label}, {processor}, {data_point}, {feature}, {cluster}, {iterations}, {data[0]}, {data[1]}, {data[2]}, {data[3]}, {data[4]}, {data[5]}, {data[6]}, {data[7]}, {data[8]}\n")
    if label == "Seq":
        with open(timings_root, "a") as f:
            f.write(f"{label}, {processor}, {data_point}, {feature}, {cluster}, {iterations},nan,nan,nan,nan,nan,nan,nan, {data[0]}, {data[1]}\n")


def add_run_arguments(parser):
    parser.add_argument('--mode', choices=("file", "synthetic"), required=True)
    parser.add_argument('--dataset')
    parser.add_argument("--processors", type=int, nargs="+", default=[4]) #{4, 8, 12, 16} 
    parser.add_argument("--clusters", type=int, nargs="+", default=[10]) #{3, 5, 10, 25, 50}
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--data-points", type=parse_size, nargs="+", default=[],
                        help="row counts, or 'all' in file mode")
    parser.add_argument("--features", type=parse_size, nargs="+", default=[],
                        help="feature counts, or 'all' in file mode (up to 20)")
    parser.add_argument("--header", choices=("dimensions", "names"),
                        help="Whether input file have header and the header contains dataset dimensions or feature names.")


def run_experiment(args, parser):
    num_processors = list(dict.fromkeys(args.processors)) # preven problem when input repeated value 
    clusters = list(dict.fromkeys(args.clusters))
    data_points = list(dict.fromkeys(args.data_points))
    features = list(dict.fromkeys(args.features))
    iterations = args.iterations
    header = args.header
    project_dir = Path(__file__).resolve().parent

    if iterations <= 0:
        parser.error("Please choose more than 0 iterations!")

    dataset_shapes = itertools.product(data_points or [None], features or [None])
    experiment_dir = create_experiment_dir(project_dir, args.mode)
    dataset_dir = experiment_dir / "datasets"
    dataset_dir.mkdir()
    
    if args.mode == "file":
        if args.dataset is None:
            parser.error("Dataset path is required in file mode!")
        # Input validation in front end because the CSV readers in C ignore fscanf return values
        dataset = Path(args.dataset)   
        if dataset.suffix.lower() != ".csv":
            parser.error("File format error, please use .csv!")
        if dataset.is_file() is False:
            parser.error("Can not find the file!")
        datasets = []
        prepared_shapes = set()
        for data_point, feature in dataset_shapes:
            if data_point is not None and data_point <= 0:
                parser.error("Please select more than 0 points!")
            if feature is not None and (feature <= 0 or feature > 20): # accept max 20 features in c backend processing file
                parser.error("Please select 1-20 features!")
            processed, data_point, feature = prepare_dataset(data_point, feature, dataset, header, dataset_dir)
            shape = (data_point, feature)
            if shape not in prepared_shapes:
                datasets.append((processed, data_point, feature))
                prepared_shapes.add(shape)
    else: # synthetic
        if data_points == []:
            parser.error("Please specify number of points in synthetic mode!")
        if features == []:
            parser.error("Please specify number of features in synthetic mode!")
        if None in data_points or None in features:
            parser.error("'all' is only available in file mode. Use integer sizes in synthetic mode.")
        datasets = []
        for data_point, feature in dataset_shapes:
            if data_point is not None and data_point <= 0:
                parser.error("Please select more than 0 points!")
            if feature is not None and  (feature <= 0 or feature > 20):
                parser.error("Please select more than 0 features!")
            dataset = dataset_dir / f"dataset_{data_point}_{feature}.csv"
            generate_dataset(data_point, feature, dataset)
            datasets.append((dataset, data_point, feature))

    conditions = itertools.product(clusters, datasets)
    for cluster, (dataset, data_point, feature) in conditions:
        if cluster <= 0:
            parser.error("Please choose more than 0 clusters!")
        if cluster > data_point:
            parser.error(f"Can not set cluster number ({cluster}) bigger than point number ({data_point})!")
        condition = experiment_dir / (f"{cluster}clusters_{data_point}points_{feature}features")
        run_backend([], project_dir / "Sequential", dataset, cluster, iterations, condition / "Sequential", experiment_dir, "Seq", data_point, feature, 1)
        for num_processor in num_processors:
            if num_processor <= 1:
                parser.error("Please choose more than 1 processors!")
            processor_dir = condition / f"{num_processor}processors"
            launcher = ["mpiexec", "-n", str(num_processor)]
            for method in ("Pa1", "Pa2"):
                run_backend(launcher, project_dir / method, dataset, cluster, iterations, processor_dir / method, experiment_dir, method, data_point, feature, num_processor)
    
    return experiment_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_run_arguments(parser)
    result_path = run_experiment(parser.parse_args(), parser)
    visualize_result(result_path / "timings.csv")
    print("Processing finished!")
