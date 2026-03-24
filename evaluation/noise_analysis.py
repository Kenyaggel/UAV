"""Noise robustness analysis: sweep noise, dropout, bias levels and plot performance."""

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.uav_env import UAVEnv


def _run_episodes(model, env_factory, vec_normalize_path, n_episodes, seed):
    """Run evaluation episodes and return success rate + reward stats."""
    env = DummyVecEnv([env_factory])
    if vec_normalize_path and os.path.exists(vec_normalize_path):
        env = VecNormalize.load(vec_normalize_path, env)
        env.training = False
        env.norm_reward = False

    successes = 0
    rewards = []

    for _ in range(n_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += reward[0]

        rewards.append(ep_reward)
        if info[0].get("goal_distance", float("inf")) < 0.5:
            successes += 1

    env.close()
    return {
        "success_rate": successes / n_episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
    }


def noise_sweep(
    model_path: str,
    vec_normalize_path: str | None = None,
    sweep_type: str = "noise",
    noise_levels: list[float] | None = None,
    dropout_levels: list[float] | None = None,
    bias_levels: list[float] | None = None,
    n_episodes: int = 50,
    seed: int = 0,
    output_dir: str = "results/figures",
):
    model = PPO.load(model_path)
    os.makedirs(output_dir, exist_ok=True)

    if sweep_type == "noise":
        results = _sweep_noise(model, vec_normalize_path, noise_levels, n_episodes, seed)
        _plot_noise_sweep(results, output_dir)
    elif sweep_type == "dropout":
        results = _sweep_dropout(model, vec_normalize_path, dropout_levels, n_episodes, seed)
        _plot_dropout_sweep(results, output_dir)
    elif sweep_type == "bias":
        results = _sweep_bias(model, vec_normalize_path, bias_levels, n_episodes, seed)
        _plot_bias_sweep(results, output_dir)
    elif sweep_type == "grid":
        results = _sweep_grid(model, vec_normalize_path, noise_levels, dropout_levels, n_episodes, seed)
        _plot_grid_heatmap(results, output_dir)
    else:
        raise ValueError(f"Unknown sweep_type: {sweep_type}")

    # Save raw results
    json_path = os.path.join(output_dir, f"noise_analysis_{sweep_type}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {json_path}")

    return results


def _sweep_noise(model, vec_normalize_path, noise_levels, n_episodes, seed):
    """Sweep sensor noise std at zero dropout."""
    if noise_levels is None:
        noise_levels = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]

    results = []
    for noise_std in noise_levels:
        factory = lambda ns=noise_std: UAVEnv(noise_std=ns, seed=seed)
        r = _run_episodes(model, factory, vec_normalize_path, n_episodes, seed)
        r["noise_std"] = noise_std
        r["dropout_prob"] = 0.0
        results.append(r)
        print(f"  noise={noise_std:.3f}: success={r['success_rate']*100:.1f}%, reward={r['mean_reward']:.1f}")

    return results


def _sweep_dropout(model, vec_normalize_path, dropout_levels, n_episodes, seed):
    """Sweep dropout probability at fixed noise."""
    if dropout_levels is None:
        dropout_levels = [0.0, 0.05, 0.1, 0.15, 0.2]

    results = []
    for dropout in dropout_levels:
        factory = lambda dp=dropout: UAVEnv(noise_std=0.1, dropout_prob=dp, seed=seed)
        r = _run_episodes(model, factory, vec_normalize_path, n_episodes, seed)
        r["noise_std"] = 0.1
        r["dropout_prob"] = dropout
        results.append(r)
        print(f"  dropout={dropout:.3f}: success={r['success_rate']*100:.1f}%, reward={r['mean_reward']:.1f}")

    return results


def _sweep_bias(model, vec_normalize_path, bias_levels, n_episodes, seed):
    """Sweep bias drift std at fixed noise."""
    if bias_levels is None:
        bias_levels = [0.0, 0.001, 0.002, 0.005, 0.01]

    results = []
    for bias in bias_levels:
        factory = lambda b=bias: UAVEnv(noise_std=0.1, bias_drift_std=b, seed=seed)
        r = _run_episodes(model, factory, vec_normalize_path, n_episodes, seed)
        r["noise_std"] = 0.1
        r["bias_drift_std"] = bias
        results.append(r)
        print(f"  bias_drift={bias:.4f}: success={r['success_rate']*100:.1f}%, reward={r['mean_reward']:.1f}")

    return results


def _sweep_grid(model, vec_normalize_path, noise_levels, dropout_levels, n_episodes, seed):
    """2D grid sweep: noise_std x dropout_prob."""
    if noise_levels is None:
        noise_levels = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
    if dropout_levels is None:
        dropout_levels = [0.0, 0.05, 0.1, 0.15, 0.2]

    results = []
    for noise_std in noise_levels:
        for dropout in dropout_levels:
            factory = lambda ns=noise_std, dp=dropout: UAVEnv(
                noise_std=ns, dropout_prob=dp, seed=seed
            )
            r = _run_episodes(model, factory, vec_normalize_path, n_episodes, seed)
            r["noise_std"] = noise_std
            r["dropout_prob"] = dropout
            results.append(r)
            print(
                f"  noise={noise_std:.2f}, dropout={dropout:.2f}: "
                f"success={r['success_rate']*100:.1f}%"
            )

    return results


def _plot_noise_sweep(results, output_dir):
    """Bar + line plot for noise std sweep."""
    noise_levels = [r["noise_std"] for r in results]
    success_rates = [r["success_rate"] * 100 for r in results]
    mean_rewards = [r["mean_reward"] for r in results]
    std_rewards = [r["std_reward"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(range(len(noise_levels)), success_rates, color="steelblue", alpha=0.8)
    ax1.set_xticks(range(len(noise_levels)))
    ax1.set_xticklabels([f"{n:.2f}" for n in noise_levels])
    ax1.set_xlabel("Sensor Noise Std (m)")
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Success Rate vs Sensor Noise")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", alpha=0.3)

    ax2.errorbar(noise_levels, mean_rewards, yerr=std_rewards,
                 fmt="o-", color="steelblue", capsize=5, linewidth=2)
    ax2.set_xlabel("Sensor Noise Std (m)")
    ax2.set_ylabel("Mean Episode Reward")
    ax2.set_title("Reward vs Sensor Noise")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "noise_robustness.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved noise sweep plot to {save_path}")
    plt.close()


def _plot_dropout_sweep(results, output_dir):
    """Bar + line plot for dropout sweep."""
    dropout_levels = [r["dropout_prob"] for r in results]
    success_rates = [r["success_rate"] * 100 for r in results]
    mean_rewards = [r["mean_reward"] for r in results]
    std_rewards = [r["std_reward"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(range(len(dropout_levels)), success_rates, color="darkorange", alpha=0.8)
    ax1.set_xticks(range(len(dropout_levels)))
    ax1.set_xticklabels([f"{d:.2f}" for d in dropout_levels])
    ax1.set_xlabel("Dropout Probability")
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Success Rate vs Sensor Dropout")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", alpha=0.3)

    ax2.errorbar(dropout_levels, mean_rewards, yerr=std_rewards,
                 fmt="o-", color="darkorange", capsize=5, linewidth=2)
    ax2.set_xlabel("Dropout Probability")
    ax2.set_ylabel("Mean Episode Reward")
    ax2.set_title("Reward vs Sensor Dropout")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "dropout_robustness.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved dropout sweep plot to {save_path}")
    plt.close()


def _plot_bias_sweep(results, output_dir):
    """Bar + line plot for bias drift sweep."""
    bias_levels = [r["bias_drift_std"] for r in results]
    success_rates = [r["success_rate"] * 100 for r in results]
    mean_rewards = [r["mean_reward"] for r in results]
    std_rewards = [r["std_reward"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(range(len(bias_levels)), success_rates, color="forestgreen", alpha=0.8)
    ax1.set_xticks(range(len(bias_levels)))
    ax1.set_xticklabels([f"{b:.3f}" for b in bias_levels])
    ax1.set_xlabel("Bias Drift Std")
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_title("Success Rate vs Bias Drift")
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", alpha=0.3)

    ax2.errorbar(bias_levels, mean_rewards, yerr=std_rewards,
                 fmt="o-", color="forestgreen", capsize=5, linewidth=2)
    ax2.set_xlabel("Bias Drift Std")
    ax2.set_ylabel("Mean Episode Reward")
    ax2.set_title("Reward vs Bias Drift")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "bias_robustness.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved bias sweep plot to {save_path}")
    plt.close()


def _plot_grid_heatmap(results, output_dir):
    """2D heatmap: noise_std x dropout_prob."""
    noise_levels = sorted(set(r["noise_std"] for r in results))
    dropout_levels = sorted(set(r["dropout_prob"] for r in results))

    # Build success rate grid
    grid = np.zeros((len(dropout_levels), len(noise_levels)))
    for r in results:
        ni = noise_levels.index(r["noise_std"])
        di = dropout_levels.index(r["dropout_prob"])
        grid[di, ni] = r["success_rate"] * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto", origin="lower")

    ax.set_xticks(range(len(noise_levels)))
    ax.set_xticklabels([f"{n:.2f}" for n in noise_levels])
    ax.set_yticks(range(len(dropout_levels)))
    ax.set_yticklabels([f"{d:.2f}" for d in dropout_levels])
    ax.set_xlabel("Sensor Noise Std (m)")
    ax.set_ylabel("Dropout Probability")
    ax.set_title("Success Rate (%) — Noise vs Dropout")

    # Annotate cells
    for di in range(len(dropout_levels)):
        for ni in range(len(noise_levels)):
            color = "white" if grid[di, ni] < 50 else "black"
            ax.text(ni, di, f"{grid[di, ni]:.0f}", ha="center", va="center", color=color, fontsize=10)

    plt.colorbar(im, ax=ax, label="Success Rate (%)")
    plt.tight_layout()
    save_path = os.path.join(output_dir, "noise_dropout_heatmap.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Saved grid heatmap to {save_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Noise robustness analysis")
    parser.add_argument("--model", type=str, required=True, help="Path to model .zip file")
    parser.add_argument("--vec-normalize", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--output-dir", type=str, default="results/figures")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sweep-type", type=str, default="noise",
        choices=["noise", "dropout", "bias", "grid"],
        help="Type of sweep to perform",
    )
    args = parser.parse_args()

    noise_sweep(
        model_path=args.model,
        vec_normalize_path=args.vec_normalize,
        sweep_type=args.sweep_type,
        n_episodes=args.episodes,
        output_dir=args.output_dir,
        seed=args.seed,
    )
