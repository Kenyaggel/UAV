"""Auto-generate comprehensive results report.

Collects configuration, learning curves, evaluation metrics, noise robustness
plots, and sample trajectories into a single summary report.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def generate_report(
    results_dir: str = "results",
    output_path: str | None = None,
    config_path: str | None = None,
):
    """Generate a comprehensive markdown report of training results."""
    results_path = Path(results_dir)
    report_lines = []

    def add(line=""):
        report_lines.append(line)

    add("# UAV Obstacle Avoidance — Results Report")
    add(f"\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    add()

    # Configuration table
    add("## Configuration")
    add()
    if config_path and os.path.exists(config_path):
        import yaml
        with open(config_path) as f:
            config = yaml.safe_load(f)

        # PPO params
        if "ppo" in config:
            add("### PPO Hyperparameters")
            add()
            add("| Parameter | Value |")
            add("|-----------|-------|")
            for key, val in config["ppo"].items():
                add(f"| {key} | {val} |")
            add()

        # Env params
        if "env" in config:
            add("### Environment")
            add()
            add("| Parameter | Value |")
            add("|-----------|-------|")
            for key, val in config["env"].items():
                add(f"| {key} | {val} |")
            add()

        # Noise curriculum
        if "noise_curriculum" in config:
            add("### Noise Curriculum")
            add()
            add("| Step | Noise Std | Dropout | Bias Drift |")
            add("|------|-----------|---------|------------|")
            for stage in config["noise_curriculum"]:
                add(f"| {stage['step']:,} | {stage.get('noise_std', 0)} | {stage.get('dropout_prob', 0)} | {stage.get('bias_drift_std', 0)} |")
            add()

        # Difficulty curriculum
        if "difficulty_curriculum" in config:
            add("### Difficulty Curriculum")
            add()
            add("| Step | Static Obstacles | Dynamic Obstacles |")
            add("|------|-----------------|-------------------|")
            for stage in config["difficulty_curriculum"]:
                add(f"| {stage['step']:,} | {stage.get('n_static', 5)} | {stage.get('n_dynamic', 0)} |")
            add()

    # Evaluation results
    add("## Evaluation Results")
    add()

    eval_files = list(results_path.glob("**/eval_results.json"))
    for eval_file in eval_files:
        with open(eval_file) as f:
            results = json.load(f)

        rel_path = eval_file.relative_to(results_path)
        add(f"### {rel_path.parent}")
        add()
        add("| Metric | Value |")
        add("|--------|-------|")
        for key, val in results.items():
            if val is None:
                continue
            if isinstance(val, float):
                if "rate" in key or "fraction" in key:
                    add(f"| {key} | {val:.2%} |")
                else:
                    add(f"| {key} | {val:.4f} |")
            else:
                add(f"| {key} | {val} |")
        add()

    # Multi-seed summary
    multi_seed_file = results_path / "multi_seed_summary.json"
    if multi_seed_file.exists():
        add("## Multi-Seed Summary")
        add()
        with open(multi_seed_file) as f:
            ms_data = json.load(f)

        add(f"Seeds: {ms_data.get('seeds', [])}")
        add()
        add("| Metric | Mean | Std | 95% CI | Min | Max |")
        add("|--------|------|-----|--------|-----|-----|")
        for key, stats in ms_data.get("metrics", {}).items():
            add(
                f"| {key} | {stats['mean']:.4f} | {stats['std']:.4f} | "
                f"+/-{stats['ci_95']:.4f} | {stats['min']:.4f} | {stats['max']:.4f} |"
            )
        add()

    # Figures
    add("## Figures")
    add()

    figure_patterns = ["*.png", "**/*.png"]
    found_figures = set()
    for pattern in figure_patterns:
        for fig_path in results_path.glob(pattern):
            if fig_path not in found_figures:
                found_figures.add(fig_path)
                rel = fig_path.relative_to(results_path)
                add(f"### {fig_path.stem.replace('_', ' ').title()}")
                add(f"![{fig_path.stem}]({rel})")
                add()

    # Noise analysis results
    noise_files = list(results_path.glob("**/noise_analysis_*.json"))
    if noise_files:
        add("## Noise Robustness Analysis")
        add()

    for nf in noise_files:
        with open(nf) as f:
            noise_data = json.load(f)

        sweep_type = nf.stem.replace("noise_analysis_", "")
        add(f"### {sweep_type.title()} Sweep")
        add()

        if isinstance(noise_data, list):
            add("| Parameters | Success Rate | Mean Reward |")
            add("|------------|-------------|-------------|")
            for entry in noise_data:
                params = ", ".join(
                    f"{k}={v}" for k, v in entry.items()
                    if k not in ("success_rate", "mean_reward", "std_reward")
                )
                add(f"| {params} | {entry['success_rate']:.2%} | {entry['mean_reward']:.1f} |")
            add()

    # Sweep results
    sweep_file = results_path / "sweep" / "best_params.json"
    if sweep_file.exists():
        add("## Hyperparameter Sweep Results")
        add()
        with open(sweep_file) as f:
            sweep_data = json.load(f)

        add(f"Best success rate: {sweep_data.get('value', 0):.2%}")
        add()
        add("| Parameter | Value |")
        add("|-----------|-------|")
        for key, val in sweep_data.get("params", {}).items():
            if isinstance(val, float):
                add(f"| {key} | {val:.6g} |")
            else:
                add(f"| {key} | {val} |")
        add()

    # Write report
    output = output_path or os.path.join(results_dir, "report.md")
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w") as f:
        f.write("\n".join(report_lines))

    print(f"Report generated: {output}")
    print(f"  Sections: {sum(1 for l in report_lines if l.startswith('## '))}")
    print(f"  Lines: {len(report_lines)}")

    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate comprehensive results report")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--config", type=str, default="training/hyperparams.yaml")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    generate_report(
        results_dir=args.results_dir,
        config_path=args.config,
        output_path=args.output,
    )
