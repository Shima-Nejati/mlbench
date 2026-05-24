"""
This code benchmark famous ML models on popular datasets, with a focus on simplicity and extensibility.
main.py — CLI entry point for mlbenchmark.

Usage:
    python main.py                              # run with default config
    python main.py --config configs/fast.yaml  # custom config
    python main.py --datasets iris titanic     # override datasets
    python main.py --models LogisticRegression RandomForest  # override models
    python main.py --no-report                 # skip markdown report
"""

import argparse
import sys
import yaml

from benchmarks.runner import run_benchmarks
from benchmarks.reporter import save_results


def parse_args():
    parser = argparse.ArgumentParser(
        description="mlbench — reusable ML benchmarking CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", "-c",
        default="configs/default.yaml",
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--datasets", "-d",
        nargs="+",
        help="Override datasets to run (e.g. --datasets iris titanic)",
    )
    parser.add_argument(
        "--models", "-m",
        nargs="+",
        help="Override models to run (e.g. --models LogisticRegression XGBoost)",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip generating the Markdown report",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"[error] Config file not found: {path}")
        sys.exit(1)


def apply_overrides(config: dict, args) -> dict:
    """Apply CLI overrides on top of YAML config."""
    if args.datasets:
        config["datasets"] = [
            {"name": name, "source": "auto", "task": "classification"}
            for name in args.datasets
        ]
    if args.models:
        enabled_names = set(args.models)
        config["models"] = [
            m for m in config["models"] if m["name"] in enabled_names
        ]
        if not config["models"]:
            print(f"[error] None of the specified models found in config: {args.models}")
            sys.exit(1)
    return config


def main():
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args)

    print("=" * 20)
    print(" mlbench — ML Benchmark Suite")
    print("=" * 20)
    print(f"Config : {args.config}")
    print(f"Datasets: {[d['name'] for d in config['datasets']]}")
    print(f"Models  : {[m['name'] for m in config['models'] if m.get('enabled', True)]}")

    # Run
    results_df = run_benchmarks(config)

    if results_df.empty:
        print("\n[warning] No results produced. Check your config.")
        sys.exit(1)

    # Save the result to csv and store reports
    out = config.get("output", {})
    csv_path = out.get("results_csv", "reports/results.csv")
    report_path = out.get("report_md", "reports/report.md")

    if args.no_report:
        import os, pandas as pd
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        results_df.to_csv(csv_path, index=False)
        print(f"\n💾 Results saved → {csv_path}")
    else:
        save_results(results_df, csv_path, report_path)

    # Print summary table to terminal
    print("\n" + "=" * 20)
    print("  Results Summary")
    print("=" * 20)
    print(results_df.to_string(index=False))
    print()


if __name__ == "__main__":
    main()
