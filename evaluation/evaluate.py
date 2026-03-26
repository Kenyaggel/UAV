"""Deterministic evaluation of trained PPO agent with expanded metrics."""

import argparse
import json
import os
import sys

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.uav_env import UAVEnv


def evaluate(
    model_path: str,
    n_episodes: int = 100,
    deterministic: bool = True,
    vec_normalize_path: str | None = None,
    save_trajectories: bool = False,
    output_dir: str = "results",
    seed: int = 0,
    save_json: bool = False,
    dt: float = 0.05,
):
    # Load model
    model = PPO.load(model_path)

    # Create eval environment
    env = DummyVecEnv([lambda: UAVEnv(seed=seed, dt=dt)])

    # Load VecNormalize stats if available
    if vec_normalize_path and os.path.exists(vec_normalize_path):
        env = VecNormalize.load(vec_normalize_path, env)
        env.training = False
        env.norm_reward = False
    else:
        print("Warning: No VecNormalize stats found. Using raw observations.")

    # Per-episode storage
    successes = 0
    collisions = 0
    timeouts = 0
    episode_rewards = []
    episode_lengths = []
    final_distances = []
    min_clearances = []
    trajectories = []

    # Expanded metrics storage
    path_efficiencies = []
    jerk_values = []
    mean_clearances = []
    danger_zone_fractions = []
    near_miss_counts = []
    time_to_goals = []

    # Per-outcome breakdowns
    outcome_metrics = {"success": [], "collision": [], "timeout": []}

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_reward = 0.0
        ep_length = 0
        min_clearance = float("inf")
        trajectory = []
        velocities = []
        clearances = []
        start_pos = None
        goal_pos = None
        near_misses = 0
        danger_steps = 0

        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, info = env.step(action)
            ep_reward += reward[0]
            ep_length += 1

            info_dict = info[0]
            obs_dist = info_dict.get("min_obstacle_distance", float("inf"))
            if obs_dist < min_clearance:
                min_clearance = obs_dist
            clearances.append(obs_dist)

            # Track danger zone (within 2x collision radius = 0.5m default)
            collision_radius = 0.25
            if obs_dist < 2 * collision_radius:
                danger_steps += 1

            # Near-miss: came within 1.5x collision radius but didn't collide
            if collision_radius < obs_dist < 1.5 * collision_radius:
                near_misses += 1

            if "position" in info_dict:
                pos = info_dict["position"].copy()
                trajectory.append(pos)
                if start_pos is None:
                    start_pos = pos.copy()

            if "goal" in info_dict and goal_pos is None:
                goal_pos = info_dict["goal"].copy()

        # Determine outcome from final info
        final_dist = info_dict.get("goal_distance", float("inf"))
        final_distances.append(final_dist)

        if info_dict.get("reward_collision", 0) < 0:
            outcome = "collision"
            collisions += 1
        elif final_dist < 0.5:
            outcome = "success"
            successes += 1
        else:
            outcome = "timeout"
            timeouts += 1

        episode_rewards.append(ep_reward)
        episode_lengths.append(ep_length)
        min_clearances.append(min_clearance)

        # Path efficiency: actual path length / straight-line distance
        if len(trajectory) >= 2 and start_pos is not None and goal_pos is not None:
            traj_arr = np.array(trajectory)
            path_length = float(np.sum(np.linalg.norm(np.diff(traj_arr, axis=0), axis=1)))
            straight_dist = float(np.linalg.norm(goal_pos - start_pos))
            path_eff = path_length / max(straight_dist, 1e-6)
            path_efficiencies.append(path_eff)

            # Jerk (smoothness): compute from position differences
            if len(traj_arr) >= 4:
                vel = np.diff(traj_arr, axis=0) / dt
                accel = np.diff(vel, axis=0) / dt
                jerk = np.diff(accel, axis=0) / dt
                mean_jerk = float(np.mean(np.linalg.norm(jerk, axis=1)))
                jerk_values.append(mean_jerk)
        else:
            path_eff = float("nan")
            path_efficiencies.append(path_eff)

        # Clearance stats
        if clearances:
            mean_clearances.append(float(np.mean(clearances)))
        danger_zone_fractions.append(danger_steps / max(ep_length, 1))
        near_miss_counts.append(near_misses)

        # Time-to-goal (only for successes)
        if outcome == "success":
            time_to_goals.append(ep_length * dt)

        # Per-outcome metrics
        outcome_metrics[outcome].append({
            "reward": ep_reward,
            "length": ep_length,
            "final_distance": final_dist,
            "min_clearance": min_clearance,
            "path_efficiency": path_eff,
        })

        if save_trajectories and trajectory:
            trajectories.append(np.array(trajectory))

    env.close()

    # Print results
    print(f"\n{'='*60}")
    print(f"Evaluation Results ({n_episodes} episodes)")
    print(f"{'='*60}")
    print(f"Success rate:      {successes/n_episodes*100:.1f}% ({successes}/{n_episodes})")
    print(f"Collision rate:    {collisions/n_episodes*100:.1f}% ({collisions}/{n_episodes})")
    print(f"Timeout rate:      {timeouts/n_episodes*100:.1f}% ({timeouts}/{n_episodes})")
    print(f"Mean reward:       {np.mean(episode_rewards):.2f} +/- {np.std(episode_rewards):.2f}")
    print(f"Mean length:       {np.mean(episode_lengths):.1f} +/- {np.std(episode_lengths):.1f}")
    print(f"Mean final dist:   {np.mean(final_distances):.3f} +/- {np.std(final_distances):.3f}")
    print(f"Mean min clear:    {np.mean(min_clearances):.3f} +/- {np.std(min_clearances):.3f}")

    print(f"\n--- Expanded Metrics ---")
    valid_pe = [x for x in path_efficiencies if not np.isnan(x)]
    if valid_pe:
        print(f"Path efficiency:   {np.mean(valid_pe):.3f} +/- {np.std(valid_pe):.3f}  (optimal=1.0)")
    if jerk_values:
        print(f"Mean jerk:         {np.mean(jerk_values):.2f} +/- {np.std(jerk_values):.2f}")
    if mean_clearances:
        print(f"Mean clearance:    {np.mean(mean_clearances):.3f} +/- {np.std(mean_clearances):.3f}")
    print(f"Danger zone frac:  {np.mean(danger_zone_fractions):.4f}")
    print(f"Near-miss count:   {np.mean(near_miss_counts):.2f} +/- {np.std(near_miss_counts):.2f}")
    if time_to_goals:
        print(f"Time-to-goal (s):  {np.mean(time_to_goals):.2f} +/- {np.std(time_to_goals):.2f}")

    # Per-outcome breakdown
    for outcome_name in ["success", "collision", "timeout"]:
        episodes = outcome_metrics[outcome_name]
        if episodes:
            print(f"\n--- {outcome_name.capitalize()} episodes ({len(episodes)}) ---")
            print(f"  Mean reward:     {np.mean([e['reward'] for e in episodes]):.2f}")
            print(f"  Mean length:     {np.mean([e['length'] for e in episodes]):.1f}")
            print(f"  Mean min clear:  {np.mean([e['min_clearance'] for e in episodes]):.3f}")

    print(f"{'='*60}")

    # Build results dict
    results = {
        "success_rate": successes / n_episodes,
        "collision_rate": collisions / n_episodes,
        "timeout_rate": timeouts / n_episodes,
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "mean_final_distance": float(np.mean(final_distances)),
        "mean_min_clearance": float(np.mean(min_clearances)),
        "mean_path_efficiency": float(np.nanmean(valid_pe)) if valid_pe else None,
        "mean_jerk": float(np.mean(jerk_values)) if jerk_values else None,
        "mean_clearance": float(np.mean(mean_clearances)) if mean_clearances else None,
        "danger_zone_fraction": float(np.mean(danger_zone_fractions)),
        "mean_near_misses": float(np.mean(near_miss_counts)),
        "mean_time_to_goal": float(np.mean(time_to_goals)) if time_to_goals else None,
        "n_episodes": n_episodes,
    }

    # Save trajectories
    if save_trajectories and trajectories:
        os.makedirs(output_dir, exist_ok=True)
        traj_path = os.path.join(output_dir, "trajectories.npy")
        np.save(traj_path, np.array(trajectories, dtype=object), allow_pickle=True)
        print(f"Trajectories saved to {traj_path}")

    # Save JSON results
    if save_json:
        os.makedirs(output_dir, exist_ok=True)
        json_path = os.path.join(output_dir, "eval_results.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {json_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate trained UAV agent")
    parser.add_argument("--model", type=str, required=True, help="Path to model .zip file")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--stochastic", action="store_true", default=False,
                        help="Use stochastic (non-deterministic) action selection")
    parser.add_argument("--vec-normalize", type=str, default=None, help="Path to VecNormalize .pkl")
    parser.add_argument("--save-trajectories", action="store_true")
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        n_episodes=args.episodes,
        deterministic=not args.stochastic,
        vec_normalize_path=args.vec_normalize,
        save_trajectories=args.save_trajectories,
        output_dir=args.output_dir,
        seed=args.seed,
        save_json=args.save_json,
    )
