"""Learning curve visualization from TensorBoard event files.

Parses TensorBoard logs to generate publication-quality plots of
training metrics, including multi-seed mean +/- std envelopes.
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_tensorboard_events(log_dir: str, tags: list[str] | None = None) -> dict[str, list[tuple[int, float]]]:
    """Parse TensorBoard event files and extract scalar data.

    Returns:
        Dict mapping tag names to list of (step, value) tuples.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    data: dict[str, list[tuple[int, float]]] = {}

    # Find event files
    log_path = Path(log_dir)
    event_dirs = [log_path]

    # Also check subdirectories (SB3 creates PPO_N subdirs)
    for subdir in sorted(log_path.iterdir()):
        if subdir.is_dir():
            event_dirs.append(subdir)

    for event_dir in event_dirs:
        ea = EventAccumulator(str(event_dir))
        ea.Reload()

        available_tags = ea.Tags().get("scalars", [])
        target_tags = tags if tags else available_tags

        for tag in target_tags:
            if tag in available_tags:
                events = ea.Scalars(tag)
                if tag not in data:
                    data[tag] = []
                data[tag].extend([(e.step, e.value) for e in events])

    # Sort by step
    for tag in data:
        data[tag].sort(key=lambda x: x[0])

    return data


def ema_smooth(values: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Exponential moving average smoothing."""
    smoothed = np.zeros_like(values)
    smoothed[0] = values[0]
    for i in range(1, len(values)):
        smoothed[i] = alpha * values[i] + (1 - alpha) * smoothed[i - 1]
    return smoothed


def plot_single_seed(
    log_dir: str,
    output_dir: str = "results/figures",
    smoothing: float = 0.1,
):
    """Plot learning curves for a single training run."""
    tags = [
        "rollout/ep_rew_mean",
        "eval/mean_reward",
        "eval/success_rate",
        "train/entropy_loss",
        "train/policy_gradient_loss",
        "train/value_loss",
    ]
    data = load_tensorboard_events(log_dir, tags)

    if not data:
        print(f"No data found in {log_dir}")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Determine which tags we have
    has_eval = "eval/mean_reward" in data
    has_rollout = "rollout/ep_rew_mean" in data
    has_train = "train/entropy_loss" in data

    n_plots = sum([has_rollout or has_eval, has_eval, has_train])
    n_plots = max(n_plots, 1)

    fig, axes = plt.subplots(1, min(n_plots, 3), figsize=(6 * min(n_plots, 3), 5))
    if n_plots == 1:
        axes = [axes]

    plot_idx = 0

    # Episode reward
    if has_rollout:
        ax = axes[plot_idx]
        steps, values = zip(*data["rollout/ep_rew_mean"])
        steps, values = np.array(steps), np.array(values)
        ax.plot(steps, values, alpha=0.3, color="steelblue", linewidth=0.5)
        ax.plot(steps, ema_smooth(values, smoothing), color="steelblue", linewidth=2, label="Training")

        if has_eval:
            e_steps, e_values = zip(*data["eval/mean_reward"])
            ax.plot(e_steps, e_values, "o-", color="darkorange", markersize=3, linewidth=1.5, label="Evaluation")

        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Episode Reward")
        ax.set_title("Learning Curve")
        ax.legend()
        ax.grid(alpha=0.3)
        plot_idx += 1

    # Eval success rate (if custom-logged)
    if "eval/success_rate" in data and plot_idx < len(axes):
        ax = axes[plot_idx]
        steps, values = zip(*data["eval/success_rate"])
        ax.plot(steps, np.array(values) * 100, "o-", color="forestgreen", markersize=3, linewidth=1.5)
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Success Rate (%)")
        ax.set_title("Evaluation Success Rate")
        ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        plot_idx += 1

    # Training losses
    if has_train and plot_idx < len(axes):
        ax = axes[plot_idx]
        for tag, label, color in [
            ("train/entropy_loss", "Entropy", "purple"),
            ("train/policy_gradient_loss", "Policy", "crimson"),
            ("train/value_loss", "Value", "teal"),
        ]:
            if tag in data:
                steps, values = zip(*data[tag])
                steps, values = np.array(steps), np.array(values)
                ax.plot(steps, ema_smooth(values, smoothing), label=label, linewidth=1.5, color=color)
        ax.set_xlabel("Timesteps")
        ax.set_ylabel("Loss")
        ax.set_title("Training Losses")
        ax.legend()
        ax.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "learning_curves.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved learning curves to {save_path}")
    plt.close()


def plot_multi_seed(
    log_dirs: list[str],
    output_dir: str = "results/figures",
    smoothing: float = 0.1,
    labels: list[str] | None = None,
):
    """Plot learning curves with mean +/- std envelope across seeds."""
    tag = "rollout/ep_rew_mean"
    eval_tag = "eval/mean_reward"

    os.makedirs(output_dir, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Collect all seeds' data
    all_rollout = []
    all_eval = []

    for i, log_dir in enumerate(log_dirs):
        data = load_tensorboard_events(log_dir, [tag, eval_tag])

        if tag in data:
            steps, values = zip(*data[tag])
            all_rollout.append((np.array(steps), np.array(values)))
            label = labels[i] if labels else f"Seed {i}"
            ax1.plot(steps, ema_smooth(np.array(values), smoothing),
                     alpha=0.3, linewidth=0.8, label=label)

        if eval_tag in data:
            steps, values = zip(*data[eval_tag])
            all_eval.append((np.array(steps), np.array(values)))

    # Interpolate to common step grid for envelope
    if len(all_rollout) > 1:
        _plot_envelope(ax1, all_rollout, smoothing, color="steelblue", label="Mean +/- Std")

    ax1.set_xlabel("Timesteps")
    ax1.set_ylabel("Episode Reward")
    ax1.set_title("Training Reward (Multi-Seed)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3)

    if len(all_eval) > 1:
        _plot_envelope(ax2, all_eval, smoothing=0.0, color="darkorange", label="Mean +/- Std")
    elif len(all_eval) == 1:
        steps, values = all_eval[0]
        ax2.plot(steps, values, "o-", color="darkorange", markersize=3)

    ax2.set_xlabel("Timesteps")
    ax2.set_ylabel("Eval Reward")
    ax2.set_title("Evaluation Reward (Multi-Seed)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "learning_curves_multi_seed.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved multi-seed learning curves to {save_path}")
    plt.close()


def _plot_envelope(
    ax, data_list: list[tuple[np.ndarray, np.ndarray]],
    smoothing: float, color: str, label: str,
):
    """Plot mean +/- std envelope on common step grid."""
    # Find common step range
    min_step = max(d[0][0] for d in data_list)
    max_step = min(d[0][-1] for d in data_list)

    if min_step >= max_step:
        return

    common_steps = np.linspace(min_step, max_step, 500)
    interpolated = []

    for steps, values in data_list:
        smoothed = ema_smooth(values, smoothing) if smoothing > 0 else values
        interp_vals = np.interp(common_steps, steps, smoothed)
        interpolated.append(interp_vals)

    interpolated = np.array(interpolated)
    mean = np.mean(interpolated, axis=0)
    std = np.std(interpolated, axis=0)

    ax.plot(common_steps, mean, color=color, linewidth=2.5, label=label)
    ax.fill_between(common_steps, mean - std, mean + std, color=color, alpha=0.2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot learning curves from TensorBoard logs")
    parser.add_argument("--log-dir", type=str, nargs="+", required=True,
                        help="Path(s) to TensorBoard log directory(ies)")
    parser.add_argument("--output-dir", type=str, default="results/figures")
    parser.add_argument("--smoothing", type=float, default=0.1, help="EMA smoothing factor")
    parser.add_argument("--labels", type=str, nargs="+", default=None)
    args = parser.parse_args()

    if len(args.log_dir) == 1:
        plot_single_seed(args.log_dir[0], args.output_dir, args.smoothing)
    else:
        plot_multi_seed(args.log_dir, args.output_dir, args.smoothing, args.labels)
