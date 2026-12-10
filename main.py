import argparse
from pathlib import Path
from run import add_run_arguments, run_experiment
from visualization import add_plot_arguments, visualize_result


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    add_run_arguments(run_parser)
    run_parser.add_argument("--plot", action="store_true", help="plot directly after the run with default setting: "
                                                                "one figure for each setting with multiple values and choose the highest value on other settings")

    plot_parser = commands.add_parser("plot")
    plot_parser.add_argument("result_path", type=Path, help="path of experiment folder") # works like sys.argv (positional argument)
    add_plot_arguments(plot_parser)

    args = parser.parse_args()
    if args.command == "run":
        result_path = run_experiment(args, run_parser)
        print(f"Running finished! Result is saved in {result_path}") # need to tell them since it will be difficult to find in folders with same prefix one by one
        if args.plot:
            figures = visualize_result(result_path / "timings.csv")
        else:
            return
    else:
        result_path = args.result_path / "timings.csv"
        figures = visualize_result(result_path, args, plot_parser)

    for figure in figures:
        print(f"Saved {figure}")


if __name__ == "__main__":
    main()
