"""Hyperparameter sweep using Optuna for UAV obstacle avoidance PPO training."""

import argparse
import os
import sys

import numpy as np
import optuna
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.uav_env import UAVEnv


def linear_schedule(initial_value: float, final_value: float):
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


def objective(trial: optuna.Trial, config: dict, timesteps: int = 500_000) -> float:
    """Optuna objective: train PPO and return negative eval success rate."""
    env_config = config.get("env", {})

    # Sample hyperparameters
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
    n_steps = trial.suggest_categorical("n_steps", [512, 1024, 2048, 4096])
    clip_range = trial.suggest_float("clip_range", 0.1, 0.4)
    ent_coef = trial.suggest_float("ent_coef", 1e-4, 0.1, log=True)
    gamma = trial.suggest_float("gamma", 0.95, 0.999)
    gae_lambda = trial.suggest_float("gae_lambda", 0.8, 0.99)

    # Reward weights
    w_collision = trial.suggest_float("w_collision", -100.0, -10.0)
    w_proximity = trial.suggest_float("w_proximity", -3.0, -0.1)
    w_goal_progress = trial.suggest_float("w_goal_progress", 5.0, 20.0)

    env_config_trial = {
        **env_config,
        "reward_weights": {
            "goal_progress": w_goal_progress,
            "collision": w_collision,
            "proximity": w_proximity,
            "goal_reached": 200.0,
            "step": -0.1,
            "smoothness": -0.5,
            "time_efficiency": 50.0,
        },
    }

    seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Training env
    env = make_vec_env(UAVEnv, n_envs=4, seed=seed, env_kwargs=env_config_trial, vec_env_cls=DummyVecEnv)
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Eval env
    eval_env = make_vec_env(UAVEnv, n_envs=1, seed=seed + 1000, env_kwargs=env_config_trial, vec_env_cls=DummyVecEnv)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    save_dir = f"results/sweep/trial_{trial.number}"
    os.makedirs(save_dir, exist_ok=True)

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=linear_schedule(lr, lr * 0.1),
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=10,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs={"net_arch": [256, 256]},
        seed=seed,
        verbose=0,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=save_dir,
        log_path=save_dir,
        eval_freq=max(5000 // 4, 1),
        n_eval_episodes=20,
        deterministic=True,
        verbose=0,
    )

    try:
        model.learn(total_timesteps=timesteps, callback=eval_callback, progress_bar=False)
    except Exception as e:
        print(f"Trial {trial.number} failed: {e}")
        env.close()
        eval_env.close()
        return 0.0

    # Evaluate final performance
    successes = 0
    n_eval = 50
    for _ in range(n_eval):
        obs = eval_env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, info = eval_env.step(action)
        if info[0].get("goal_distance", float("inf")) < 0.5:
            successes += 1

    success_rate = successes / n_eval
    env.close()
    eval_env.close()

    trial.set_user_attr("success_rate", success_rate)

    print(f"Trial {trial.number}: success_rate={success_rate:.2%}, lr={lr:.2e}, batch={batch_size}")

    return success_rate


def run_sweep(
    config_path: str = "training/hyperparams.yaml",
    n_trials: int = 50,
    timesteps: int = 500_000,
    study_name: str = "uav_ppo_sweep",
    storage: str | None = None,
):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        storage=storage,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, config, timesteps),
        n_trials=n_trials,
        show_progress_bar=True,
    )

    print(f"\n{'='*60}")
    print("Best trial:")
    best = study.best_trial
    print(f"  Success rate: {best.value:.2%}")
    print(f"  Params:")
    for key, value in best.params.items():
        print(f"    {key}: {value}")
    print(f"{'='*60}")

    # Save best params
    os.makedirs("results/sweep", exist_ok=True)
    import json
    with open("results/sweep/best_params.json", "w") as f:
        json.dump({"value": best.value, "params": best.params}, f, indent=2)
    print("Best params saved to results/sweep/best_params.json")

    return study


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Hyperparameter sweep with Optuna")
    parser.add_argument("--config", type=str, default="training/hyperparams.yaml")
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--timesteps", type=int, default=500_000)
    parser.add_argument("--study-name", type=str, default="uav_ppo_sweep")
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URL (e.g. sqlite:///sweep.db)")
    args = parser.parse_args()

    run_sweep(
        config_path=args.config,
        n_trials=args.n_trials,
        timesteps=args.timesteps,
        study_name=args.study_name,
        storage=args.storage,
    )
