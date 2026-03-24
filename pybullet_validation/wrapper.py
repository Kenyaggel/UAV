"""Gymnasium wrapper for bridging a trained UAVEnv policy to PyBullet aviary.

The ObstacleAviary already produces 28-dim observations matching UAVEnv format,
but the normalization statistics (VecNormalize) were collected in the custom env.
This wrapper handles two transfer strategies:

1. Direct transfer: Use VecNormalize stats from Track A. Works if the observation
   distributions are similar enough between the two envs.
2. Fine-tuning: Resume PPO training in the PyBullet env with fresh VecNormalize,
   using the Track A policy weights as initialization.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.env_checker import check_env
    from pybullet_validation.aviary import ObstacleAviary, PYBULLET_AVAILABLE
except ImportError:
    PYBULLET_AVAILABLE = False


def create_eval_env(
    n_obstacles: int = 5,
    goal_position: np.ndarray | None = None,
    vec_normalize_path: str | None = None,
    gui: bool = False,
    seed: int | None = None,
):
    """Create a PyBullet eval environment, optionally with VecNormalize stats.

    Args:
        n_obstacles: Number of obstacles to spawn.
        goal_position: Goal position (default [3, 3, 1.5]).
        vec_normalize_path: Path to VecNormalize .pkl from Track A training.
        gui: Enable PyBullet GUI rendering.
        seed: Random seed.

    Returns:
        (env, is_vec_normalized): The environment and whether VecNormalize is applied.
    """
    if not PYBULLET_AVAILABLE:
        raise ImportError(
            "gym-pybullet-drones and pybullet are required.\n"
            "  pip install pybullet  (needs Visual C++ 14.0+ Build Tools on Windows)\n"
            "  pip install git+https://github.com/utiasDSL/gym-pybullet-drones.git"
        )

    def make_env():
        return ObstacleAviary(
            n_obstacles=n_obstacles,
            goal_position=goal_position,
            gui=gui,
            seed=seed,
        )

    env = DummyVecEnv([make_env])

    if vec_normalize_path and os.path.exists(vec_normalize_path):
        env = VecNormalize.load(vec_normalize_path, env)
        env.training = False
        env.norm_reward = False
        return env, True

    return env, False


def create_finetune_env(
    n_envs: int = 4,
    n_obstacles: int = 5,
    goal_position: np.ndarray | None = None,
    seed: int = 0,
):
    """Create a vectorized PyBullet env for fine-tuning with fresh VecNormalize.

    Returns:
        VecNormalize-wrapped env ready for PPO.learn().
    """
    if not PYBULLET_AVAILABLE:
        raise ImportError("gym-pybullet-drones and pybullet are required.")

    def make_env(rank):
        def _init():
            return ObstacleAviary(
                n_obstacles=n_obstacles,
                goal_position=goal_position,
                gui=False,
                seed=seed + rank,
            )
        return _init

    env = DummyVecEnv([make_env(i) for i in range(n_envs)])
    env = VecNormalize(env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    return env


def validate_env():
    """Run SB3 check_env on ObstacleAviary to verify compatibility."""
    if not PYBULLET_AVAILABLE:
        print("Skipping: pybullet not installed.")
        return False

    env = ObstacleAviary(n_obstacles=3, gui=False, seed=42)
    try:
        check_env(env, warn=True)
        print("ObstacleAviary passed check_env!")
        return True
    except Exception as e:
        print(f"check_env failed: {e}")
        return False
    finally:
        env.close()
