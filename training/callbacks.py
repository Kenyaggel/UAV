"""Custom callbacks for PPO training: evaluation, logging, and noise curriculum."""

import os

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import VecEnv


class NoiseCurriculumCallback(BaseCallback):
    """Adjusts sensor noise parameters based on training progress.

    Takes a list of curriculum stages, each specifying when to activate
    and what noise parameters to use.
    """

    def __init__(
        self,
        curriculum: list[dict],
        verbose: int = 0,
    ):
        super().__init__(verbose)
        # Sort by step threshold
        self.curriculum = sorted(curriculum, key=lambda x: x["step"])
        self.current_stage = -1

    def _on_step(self) -> bool:
        total_steps = self.num_timesteps

        # Find which curriculum stage we should be in
        new_stage = self.current_stage
        for i, stage in enumerate(self.curriculum):
            if total_steps >= stage["step"]:
                new_stage = i

        if new_stage != self.current_stage:
            self.current_stage = new_stage
            stage = self.curriculum[new_stage]

            if self.verbose > 0:
                print(
                    f"[NoiseCurriculum] Step {total_steps}: "
                    f"noise_std={stage.get('noise_std', 0)}, "
                    f"dropout={stage.get('dropout_prob', 0)}, "
                    f"bias_drift={stage.get('bias_drift_std', 0)}"
                )

            # Update noise params on all envs
            env = self.training_env
            if hasattr(env, 'env_method'):
                env.env_method(
                    "set_sensor_noise",
                    noise_std=stage.get("noise_std", 0.0),
                    dropout_prob=stage.get("dropout_prob", 0.0),
                    bias_drift_std=stage.get("bias_drift_std", 0.0),
                )

        return True


class RewardLoggingCallback(BaseCallback):
    """Logs individual reward components to TensorBoard."""

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._per_env_components: dict[int, dict[str, list[float]]] = {}

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for i, info in enumerate(infos):
            if i not in self._per_env_components:
                self._per_env_components[i] = {}

            # Accumulate reward components for this env
            for key in ["goal_progress", "collision", "proximity", "goal_reached", "step", "smoothness", "time_efficiency"]:
                reward_key = f"reward_{key}"
                if reward_key in info:
                    if reward_key not in self._per_env_components[i]:
                        self._per_env_components[i][reward_key] = []
                    self._per_env_components[i][reward_key].append(info[reward_key])

            # On episode end, log averages for this env only
            if dones is not None and dones[i]:
                for key, values in self._per_env_components[i].items():
                    if values:
                        self.logger.record(f"reward_components/{key}", np.mean(values))
                self._per_env_components[i] = {}

                # Log episode metrics
                if "goal_distance" in info:
                    self.logger.record("metrics/final_goal_distance", info["goal_distance"])
                if "min_obstacle_distance" in info:
                    self.logger.record("metrics/final_min_obs_distance", info["min_obstacle_distance"])

        return True


class DifficultyCallback(BaseCallback):
    """Increases environment difficulty (obstacle count) over training."""

    def __init__(
        self,
        schedule: list[dict],
        verbose: int = 0,
    ):
        super().__init__(verbose)
        # Each entry: {"step": N, "n_static": M, "n_dynamic": D}
        self.schedule = sorted(schedule, key=lambda x: x["step"])
        self.current_stage = -1

    def _on_step(self) -> bool:
        total_steps = self.num_timesteps

        new_stage = self.current_stage
        for i, stage in enumerate(self.schedule):
            if total_steps >= stage["step"]:
                new_stage = i

        if new_stage != self.current_stage:
            self.current_stage = new_stage
            stage = self.schedule[new_stage]

            if self.verbose > 0:
                print(
                    f"[Difficulty] Step {total_steps}: "
                    f"n_static={stage.get('n_static', 5)}, "
                    f"n_dynamic={stage.get('n_dynamic', 0)}"
                )

            env = self.training_env
            if hasattr(env, 'env_method'):
                env.env_method(
                    "set_obstacle_count",
                    n_static=stage.get("n_static", 5),
                    n_dynamic=stage.get("n_dynamic", 0),
                )

        return True
