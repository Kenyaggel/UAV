"""Multi-seed training wrapper for statistical rigor.

Runs training across multiple seeds and aggregates evaluation results
with mean +/- std and confidence intervals.
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_SEEDS = [42, 123, 456, 789, 1024]


def run_multi_seed(
    config_path: str,
    seeds: list[int] | None = None,
    debug: bool = False,
):
    """Run training for each seed sequentially."""
    seeds = seeds or DEFAULT_SEEDS
    print(f"Multi-seed training with seeds: {seeds}")

    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"Starting training with seed={seed}")
        print(f"{'='*60}")

        cmd = [
            sys.executable, "training/train.py",
            "--config", config_path,
            "--seed", str(seed),
        ]
        if debug:
            cmd.append("--debug")

        result = subprocess.run(cmd, cwd=os.path.dirname(os.path.dirname(__file__)))
        if result.returncode != 0:
            print(f"WARNING: Training with seed={seed} exited with code {result.returncode}")

    print(f"\n{'='*60}")
    print("All seeds complete.")
    print(f"{'='*60}")


def aggregate_evaluations(
    results_base: str = "results",
    seeds: list[int] | None = None,
    output_path: str | None = None,
):
    """Aggregate evaluation results across seeds.

    Expects each seed's results in results_base/models_seed{N}/ or similar.
    Reads JSON evaluation files produced by evaluate.py.
    """
    seeds = seeds or DEFAULT_SEEDS
    all_results = []

    for seed in seeds:
        eval_path = os.path.join(results_base, f"eval_seed{seed}.json")
        if os.path.exists(eval_path):
            with open(eval_path) as f:
                result = json.load(f)
                result["seed"] = seed
                all_results.append(result)
        else:
            print(f"Warning: No evaluation results found for seed {seed} at {eval_path}")

    if not all_results:
        print("No evaluation results found to aggregate.")
        return None

    # Aggregate metrics
    metrics = {}
    numeric_keys = [
        k for k in all_results[0]
        if isinstance(all_results[0][k], (int, float)) and k != "seed"
    ]

    for key in numeric_keys:
        values = [r[key] for r in all_results if key in r]
        n = len(values)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if n > 1 else 0.0
        # 95% CI using t-distribution approximation
        ci_95 = 1.96 * std / np.sqrt(n) if n > 1 else 0.0
        metrics[key] = {
            "mean": mean,
            "std": std,
            "ci_95": ci_95,
            "min": float(np.min(values)),
            "max": float(np.max(values)),
            "n_seeds": n,
            "values": values,
        }

    # Print summary
    print(f"\n{'='*60}")
    print(f"Multi-Seed Aggregation ({len(all_results)} seeds)")
    print(f"{'='*60}")
    for key, stats in metrics.items():
        print(f"  {key:25s}: {stats['mean']:.4f} +/- {stats['std']:.4f}  (95% CI: +/- {stats['ci_95']:.4f})")
    print(f"{'='*60}")

    # Save aggregated results
    output = output_path or os.path.join(results_base, "multi_seed_summary.json")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w") as f:
        json.dump({"seeds": seeds, "metrics": metrics, "per_seed": all_results}, f, indent=2)
    print(f"Summary saved to {output}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-seed training and evaluation")
    subparsers = parser.add_subparsers(dest="command")

    # Train subcommand
    train_parser = subparsers.add_parser("train", help="Run training across multiple seeds")
    train_parser.add_argument("--config", type=str, default="training/hyperparams.yaml")
    train_parser.add_argument("--seeds", type=int, nargs="+", default=None)
    train_parser.add_argument("--debug", action="store_true")

    # Aggregate subcommand
    agg_parser = subparsers.add_parser("aggregate", help="Aggregate evaluation results across seeds")
    agg_parser.add_argument("--results-dir", type=str, default="results")
    agg_parser.add_argument("--seeds", type=int, nargs="+", default=None)
    agg_parser.add_argument("--output", type=str, default=None)

    args = parser.parse_args()

    if args.command == "train":
        run_multi_seed(args.config, seeds=args.seeds, debug=args.debug)
    elif args.command == "aggregate":
        aggregate_evaluations(args.results_dir, seeds=args.seeds, output_path=args.output)
    else:
        parser.print_help()
