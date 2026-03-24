"""Policy transfer from custom UAVEnv to gym-pybullet-drones for validation.

Two transfer modes:
  1. Direct evaluation: Load Track A policy + VecNormalize, test in PyBullet.
  2. Fine-tuning: Load Track A policy weights, retrain in PyBullet with
     fresh VecNormalize to adapt to physics differences.

Usage:
    # Direct evaluation
    python pybullet_validation/transfer.py evaluate \\
        --model results/best_model/best_model.zip \\
        --vec-normalize results/models/vec_normalize_5M.pkl

    # Fine-tune in PyBullet
    python pybullet_validation/transfer.py finetune \\
        --model results/best_model/best_model.zip \\
        --timesteps 500000

    # Validate environment
    python pybullet_validation/transfer.py check
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import EvalCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False

try:
    from pybullet_validation.aviary import PYBULLET_AVAILABLE
    from pybullet_validation.wrapper import create_eval_env, create_finetune_env, validate_env
except ImportError:
    PYBULLET_AVAILABLE = False


def evaluate_transfer(
    model_path: str,
    vec_normalize_path: str | None = None,
    n_episodes: int = 50,
    n_obstacles: int = 5,
    gui: bool = False,
    seed: int = 0,
):
    """Directly evaluate a Track A policy in the PyBullet environment."""
    if not PYBULLET_AVAILABLE:
        print("ERROR: pybullet / gym-pybullet-drones not installed.")
        print("Install with:")
        print("  pip install pybullet")
        print("  pip install git+https://github.com/utiasDSL/gym-pybullet-drones.git")
        return None

    model = PPO.load(model_path)
    env, has_norm = create_eval_env(
        n_obstacles=n_obstacles,
        vec_normalize_path=vec_normalize_path,
        gui=gui,
        seed=seed,
    )

    print(f"Evaluating in PyBullet ({n_episodes} episodes)")
    print(f"  Model: {model_path}")
    print(f"  VecNormalize: {'loaded' if has_norm else 'none'}")
    print(f"  Obstacles: {n_obstacles}")

    successes = 0
    collisions = 0
    timeouts = 0
    rewards = []
    min_clearances = []
    trajectory_lengths = []

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        ep_steps = 0
        min_clearance = float("inf")

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            ep_reward += reward[0]
            ep_steps += 1

            info_dict = info[0]
            mc = info_dict.get("min_obstacle_distance", float("inf"))
            if mc < min_clearance:
                min_clearance = mc

        rewards.append(ep_reward)
        min_clearances.append(min_clearance)
        trajectory_lengths.append(ep_steps)

        goal_dist = info_dict.get("goal_distance", float("inf"))
        if goal_dist < 0.5:
            successes += 1
        elif info_dict.get("collision", False):
            collisions += 1
        else:
            timeouts += 1

        if (ep + 1) % 10 == 0:
            print(f"  Episode {ep+1}/{n_episodes}: success_rate={successes/(ep+1)*100:.0f}%")

    env.close()

    print(f"\n{'='*55}")
    print(f"PyBullet Validation Results ({n_episodes} episodes)")
    print(f"{'='*55}")
    print(f"Success rate:    {successes/n_episodes*100:.1f}% ({successes}/{n_episodes})")
    print(f"Collision rate:  {collisions/n_episodes*100:.1f}% ({collisions}/{n_episodes})")
    print(f"Timeout rate:    {timeouts/n_episodes*100:.1f}% ({timeouts}/{n_episodes})")
    print(f"Mean reward:     {np.mean(rewards):.2f} +/- {np.std(rewards):.2f}")
    print(f"Mean length:     {np.mean(trajectory_lengths):.1f} +/- {np.std(trajectory_lengths):.1f}")
    print(f"Mean min clear:  {np.mean(min_clearances):.3f} +/- {np.std(min_clearances):.3f}")
    print(f"{'='*55}")

    return {
        "success_rate": successes / n_episodes,
        "collision_rate": collisions / n_episodes,
        "timeout_rate": timeouts / n_episodes,
        "mean_reward": float(np.mean(rewards)),
        "mean_min_clearance": float(np.mean(min_clearances)),
    }


def finetune_transfer(
    model_path: str,
    total_timesteps: int = 500_000,
    n_envs: int = 4,
    n_obstacles: int = 5,
    save_dir: str = "results/pybullet_models",
    seed: int = 0,
):
    """Load Track A weights and fine-tune in the PyBullet environment."""
    if not PYBULLET_AVAILABLE:
        print("ERROR: pybullet / gym-pybullet-drones not installed.")
        return

    os.makedirs(save_dir, exist_ok=True)

    # Create training env with fresh VecNormalize
    train_env = create_finetune_env(
        n_envs=n_envs, n_obstacles=n_obstacles, seed=seed
    )

    # Create eval env
    eval_env, _ = create_eval_env(
        n_obstacles=n_obstacles, gui=False, seed=seed + 1000
    )
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # Load Track A model into the new env
    model = PPO.load(model_path, env=train_env)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        eval_freq=max(10000 // n_envs, 1),
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )

    print(f"Fine-tuning Track A policy in PyBullet")
    print(f"  Source model: {model_path}")
    print(f"  Timesteps: {total_timesteps}")
    print(f"  Envs: {n_envs}")

    model.learn(
        total_timesteps=total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )

    model.save(os.path.join(save_dir, "ppo_pybullet_finetuned"))
    train_env.save(os.path.join(save_dir, "vec_normalize_pybullet.pkl"))

    print(f"Fine-tuning complete. Model saved to {save_dir}/")

    train_env.close()
    eval_env.close()


def compare_tracks(
    model_path: str,
    vec_normalize_path: str | None = None,
    n_episodes: int = 50,
    seed: int = 0,
):
    """Run the same policy in both custom UAVEnv and PyBullet, compare results."""
    if not PYBULLET_AVAILABLE or not SB3_AVAILABLE:
        print("ERROR: Missing dependencies.")
        return

    from evaluation.evaluate import evaluate as eval_custom

    print("=" * 60)
    print("TRACK COMPARISON: Custom UAVEnv vs PyBullet")
    print("=" * 60)

    print("\n--- Track A (Custom UAVEnv) ---")
    results_a = eval_custom(
        model_path=model_path,
        vec_normalize_path=vec_normalize_path,
        n_episodes=n_episodes,
        deterministic=True,
        seed=seed,
    )

    print("\n--- Track B (PyBullet) ---")
    results_b = evaluate_transfer(
        model_path=model_path,
        vec_normalize_path=vec_normalize_path,
        n_episodes=n_episodes,
        seed=seed,
    )

    if results_a and results_b:
        print(f"\n{'='*60}")
        print("COMPARISON SUMMARY")
        print(f"{'='*60}")
        print(f"{'Metric':<25} {'Track A':>12} {'Track B':>12} {'Delta':>10}")
        print(f"{'-'*60}")
        for key in ["success_rate", "collision_rate", "mean_reward"]:
            a_val = results_a.get(key, 0)
            b_val = results_b.get(key, 0)
            delta = b_val - a_val
            if "rate" in key:
                print(f"{key:<25} {a_val*100:>11.1f}% {b_val*100:>11.1f}% {delta*100:>+9.1f}%")
            else:
                print(f"{key:<25} {a_val:>12.1f} {b_val:>12.1f} {delta:>+10.1f}")
        print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Track B: PyBullet policy transfer")
    subparsers = parser.add_subparsers(dest="command")

    # Evaluate
    eval_parser = subparsers.add_parser("evaluate", help="Direct policy evaluation in PyBullet")
    eval_parser.add_argument("--model", type=str, required=True)
    eval_parser.add_argument("--vec-normalize", type=str, default=None)
    eval_parser.add_argument("--episodes", type=int, default=50)
    eval_parser.add_argument("--obstacles", type=int, default=5)
    eval_parser.add_argument("--gui", action="store_true")
    eval_parser.add_argument("--seed", type=int, default=0)

    # Fine-tune
    ft_parser = subparsers.add_parser("finetune", help="Fine-tune Track A policy in PyBullet")
    ft_parser.add_argument("--model", type=str, required=True)
    ft_parser.add_argument("--timesteps", type=int, default=500000)
    ft_parser.add_argument("--envs", type=int, default=4)
    ft_parser.add_argument("--obstacles", type=int, default=5)
    ft_parser.add_argument("--save-dir", type=str, default="results/pybullet_models")
    ft_parser.add_argument("--seed", type=int, default=0)

    # Compare
    cmp_parser = subparsers.add_parser("compare", help="Compare policy in both environments")
    cmp_parser.add_argument("--model", type=str, required=True)
    cmp_parser.add_argument("--vec-normalize", type=str, default=None)
    cmp_parser.add_argument("--episodes", type=int, default=50)
    cmp_parser.add_argument("--seed", type=int, default=0)

    # Check env
    subparsers.add_parser("check", help="Validate ObstacleAviary with check_env")

    args = parser.parse_args()

    if args.command == "evaluate":
        evaluate_transfer(
            model_path=args.model,
            vec_normalize_path=args.vec_normalize,
            n_episodes=args.episodes,
            n_obstacles=args.obstacles,
            gui=args.gui,
            seed=args.seed,
        )
    elif args.command == "finetune":
        finetune_transfer(
            model_path=args.model,
            total_timesteps=args.timesteps,
            n_envs=args.envs,
            n_obstacles=args.obstacles,
            save_dir=args.save_dir,
            seed=args.seed,
        )
    elif args.command == "compare":
        compare_tracks(
            model_path=args.model,
            vec_normalize_path=args.vec_normalize,
            n_episodes=args.episodes,
            seed=args.seed,
        )
    elif args.command == "check":
        validate_env()
    else:
        parser.print_help()
