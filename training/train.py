"""Main training script for UAV obstacle avoidance with PPO."""

import argparse
import os
import sys

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv, VecNormalize

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.uav_env import UAVEnv
from training.callbacks import NoiseCurriculumCallback, RewardLoggingCallback, DifficultyCallback


def linear_schedule(initial_value: float, final_value: float):
    """Returns a function that computes linearly decaying value."""
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


def make_env(env_config: dict, seed: int):
    """Factory function for creating UAVEnv instances."""
    def _init():
        env = UAVEnv(seed=seed, **env_config)
        return env
    return _init


def train(config_path: str, debug: bool = False, seed_override: int | None = None):
    # Load config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    ppo_config = config["ppo"]
    env_config = config["env"]
    train_config = config["training"]
    noise_curriculum = config.get("noise_curriculum", [])
    difficulty_curriculum = config.get("difficulty_curriculum", [])

    seed = seed_override if seed_override is not None else train_config["seed"]
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Create directories (with seed suffix when using override)
    if seed_override is not None:
        suffix = f"_seed{seed}"
        log_dir = train_config["log_dir"] + suffix
        save_dir = train_config["save_dir"] + suffix
        best_model_dir = train_config["best_model_dir"] + suffix
    else:
        log_dir = train_config["log_dir"]
        save_dir = train_config["save_dir"]
        best_model_dir = train_config["best_model_dir"]

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(best_model_dir, exist_ok=True)

    # Create vectorized environments
    n_envs = 1 if debug else train_config["n_envs"]
    VecEnvClass = DummyVecEnv if debug else SubprocVecEnv

    env = make_vec_env(
        UAVEnv,
        n_envs=n_envs,
        seed=seed,
        env_kwargs=env_config,
        vec_env_cls=VecEnvClass,
    )

    # Wrap with VecNormalize
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    # Create eval environment (single env, DummyVecEnv)
    eval_env = make_vec_env(
        UAVEnv,
        n_envs=1,
        seed=seed + 1000,
        env_kwargs=env_config,
        vec_env_cls=DummyVecEnv,
    )
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    # Learning rate schedule
    lr_schedule = linear_schedule(ppo_config["learning_rate"], ppo_config["learning_rate_end"])

    # Entropy coefficient schedule
    ent_coef_end = ppo_config.get("ent_coef_end")
    if ent_coef_end is not None:
        ent_coef = linear_schedule(ppo_config["ent_coef"], ent_coef_end)
    else:
        ent_coef = ppo_config["ent_coef"]

    # Initialize PPO
    model = PPO(
        policy=ppo_config["policy"],
        env=env,
        learning_rate=lr_schedule,
        n_steps=ppo_config["n_steps"],
        batch_size=ppo_config["batch_size"],
        n_epochs=ppo_config["n_epochs"],
        gamma=ppo_config["gamma"],
        gae_lambda=ppo_config["gae_lambda"],
        clip_range=ppo_config["clip_range"],
        ent_coef=ent_coef,
        vf_coef=ppo_config["vf_coef"],
        max_grad_norm=ppo_config["max_grad_norm"],
        policy_kwargs=ppo_config["policy_kwargs"],
        tensorboard_log=log_dir,
        seed=seed,
        verbose=1,
    )

    # Callbacks
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=log_dir,
        eval_freq=max(train_config["eval_freq"] // n_envs, 1),
        n_eval_episodes=train_config["n_eval_episodes"],
        deterministic=True,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(train_config["save_freq"] // n_envs, 1),
        save_path=save_dir,
        name_prefix="ppo_uav",
    )

    reward_logging_callback = RewardLoggingCallback()

    callback_list = [eval_callback, checkpoint_callback, reward_logging_callback]

    if noise_curriculum:
        noise_callback = NoiseCurriculumCallback(
            curriculum=noise_curriculum, verbose=1
        )
        callback_list.append(noise_callback)

    if difficulty_curriculum:
        difficulty_callback = DifficultyCallback(
            schedule=difficulty_curriculum, verbose=1
        )
        callback_list.append(difficulty_callback)

    callbacks = CallbackList(callback_list)

    # Train
    print(f"Starting training for {ppo_config['total_timesteps']} timesteps")
    print(f"  Environments: {n_envs} ({'DummyVecEnv' if debug else 'SubprocVecEnv'})")
    print(f"  Seed: {seed}")

    model.learn(
        total_timesteps=ppo_config["total_timesteps"],
        callback=callbacks,
        progress_bar=True,
    )

    # Save final model and normalization stats
    final_path = os.path.join(save_dir, "ppo_uav_final")
    model.save(final_path)
    env.save(os.path.join(save_dir, "vec_normalize.pkl"))
    # Also save VecNormalize alongside the best model so they stay paired
    env.save(os.path.join(best_model_dir, "vec_normalize.pkl"))

    print(f"Training complete. Model saved to {final_path}.zip")
    print(f"VecNormalize stats saved to {save_dir}/vec_normalize.pkl")
    print(f"VecNormalize stats also saved to {best_model_dir}/vec_normalize.pkl")

    env.close()
    eval_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO agent for UAV obstacle avoidance")
    parser.add_argument(
        "--config", type=str, default="training/hyperparams.yaml",
        help="Path to hyperparameter config file"
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Use DummyVecEnv (single env) for debugging"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override seed from config file"
    )
    args = parser.parse_args()
    train(args.config, args.debug, seed_override=args.seed)
