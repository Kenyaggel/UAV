"""Custom Gymnasium environment for UAV obstacle avoidance."""

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from envs.dynamics import UAVDynamics
from envs.obstacles import ObstacleManager
from envs.sensors import RangeSensor


class UAVEnv(gym.Env):
    """3D UAV obstacle avoidance environment.

    The agent controls a UAV via velocity commands and must navigate
    to a goal while avoiding obstacles, using noisy range sensor readings.
    """

    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(
        self,
        dt: float = 0.05,
        max_steps: int = 500,
        max_velocity: float = 2.0,
        n_rays: int = 16,
        sensor_max_range: float = 5.0,
        n_static_obstacles: int = 5,
        n_dynamic_obstacles: int = 0,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        bias_drift_std: float = 0.0,
        horizontal_fov: float = 360.0,
        goal_threshold: float = 0.5,
        collision_radius: float = 0.25,
        bounds_min: np.ndarray | None = None,
        bounds_max: np.ndarray | None = None,
        reward_weights: dict[str, float] | None = None,
        domain_randomization: bool = False,
        render_mode: str | None = None,
        seed: int | None = None,
    ):
        super().__init__()

        self.dt = dt
        self.max_steps = max_steps
        self.goal_threshold = goal_threshold
        self.collision_radius = collision_radius
        self.n_static_obstacles = n_static_obstacles
        self.n_dynamic_obstacles = n_dynamic_obstacles
        self.domain_randomization = domain_randomization
        self.render_mode = render_mode

        self.bounds_min = bounds_min if bounds_min is not None else np.array([-10.0, -10.0, 0.3])
        self.bounds_max = bounds_max if bounds_max is not None else np.array([10.0, 10.0, 10.0])
        world_size = np.max(self.bounds_max - self.bounds_min)

        # Reward weights
        default_weights = {
            "goal_progress": 10.0,
            "collision": -50.0,
            "proximity": -1.0,
            "goal_reached": 200.0,
            "step": -0.1,
            "smoothness": -0.5,
            "time_efficiency": 50.0,
        }
        self.reward_weights = {**default_weights, **(reward_weights or {})}

        # Sub-components
        self.dynamics = UAVDynamics(
            dt=dt,
            max_velocity=max_velocity,
            bounds_min=self.bounds_min,
            bounds_max=self.bounds_max,
        )
        self.obstacle_manager = ObstacleManager(
            bounds_min=self.bounds_min,
            bounds_max=self.bounds_max,
            seed=seed,
        )
        self.sensor = RangeSensor(
            n_rays=n_rays,
            max_range=sensor_max_range,
            noise_std=noise_std,
            dropout_prob=dropout_prob,
            bias_drift_std=bias_drift_std,
            horizontal_fov=horizontal_fov,
            seed=seed,
        )

        # Observation: position(3) + velocity(3) + relative_goal(3) + sensors(n_rays) + prev_action(3)
        self.obs_dim = 3 + 3 + 3 + n_rays + 3
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32
        )

        # Action: velocity commands (vx, vy, vz) in [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(3,), dtype=np.float32
        )

        # Normalization constants
        self._pos_scale = (self.bounds_max - self.bounds_min) / 2.0
        self._pos_offset = (self.bounds_max + self.bounds_min) / 2.0
        self._vel_scale = max_velocity
        self._goal_dist_scale = world_size

        # State
        self.goal_position = np.zeros(3)
        self.prev_action = np.zeros(3)
        self.current_step = 0
        self.prev_goal_dist = 0.0

        # Logging (for TensorBoard via info dict)
        self._reward_components: dict[str, float] = {}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)

        if seed is not None:
            self.obstacle_manager.rng = np.random.default_rng(seed)
            self.sensor.rng = np.random.default_rng(seed)

        # Domain randomization: sample noise/obstacle params each episode
        if self.domain_randomization:
            rand_noise = float(self.np_random.uniform(0.0, 0.2))
            rand_dropout = float(self.np_random.uniform(0.0, 0.1))
            rand_bias = float(self.np_random.uniform(0.0, 0.005))
            self.sensor.set_noise_params(
                noise_std=rand_noise,
                dropout_prob=rand_dropout,
                bias_drift_std=rand_bias,
            )
            self.n_static_obstacles = int(self.np_random.integers(3, 11))
            self.n_dynamic_obstacles = int(self.np_random.integers(0, 4))

        # Random start and goal positions
        margin = 1.5
        start_pos = self.np_random.uniform(
            self.bounds_min + margin, self.bounds_max - margin
        )
        self.goal_position = self.np_random.uniform(
            self.bounds_min + margin, self.bounds_max - margin
        )

        # Ensure start and goal are not too close
        while np.linalg.norm(self.goal_position - start_pos) < 3.0:
            self.goal_position = self.np_random.uniform(
                self.bounds_min + margin, self.bounds_max - margin
            )

        self.dynamics.reset(start_pos)
        self.sensor.reset()

        self.obstacle_manager.reset(
            n_static=self.n_static_obstacles,
            n_dynamic=self.n_dynamic_obstacles,
            uav_position=start_pos,
            goal_position=self.goal_position,
        )

        # Validate goal is not inside/too close to any obstacle
        goal_clearance = self.goal_threshold + 0.5
        for _ in range(50):
            if self.obstacle_manager.min_distance(self.goal_position) > goal_clearance:
                break
            self.goal_position = self.np_random.uniform(
                self.bounds_min + margin, self.bounds_max - margin
            )
            while np.linalg.norm(self.goal_position - start_pos) < 3.0:
                self.goal_position = self.np_random.uniform(
                    self.bounds_min + margin, self.bounds_max - margin
                )

        self.prev_action = np.zeros(3)
        self.current_step = 0
        self.prev_goal_dist = float(np.linalg.norm(self.goal_position - start_pos))
        self._reward_components = {}

        return self._get_obs(), self._get_info()

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=np.float64)
        self.current_step += 1

        # Advance dynamics
        position, velocity = self.dynamics.step(action)

        # Advance dynamic obstacles
        self.obstacle_manager.step(self.dt)

        # Compute reward
        reward, terminated = self._compute_reward(position, action)

        # Ground collision (z < 0.1m)
        if position[2] < 0.1 and not terminated:
            reward += self.reward_weights["collision"]
            self._reward_components["collision"] = self.reward_weights["collision"]
            terminated = True

        # Time limit
        truncated = self.current_step >= self.max_steps

        self.prev_action = action.copy()

        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def _get_obs(self) -> np.ndarray:
        position = self.dynamics.position
        velocity = self.dynamics.velocity

        # Normalize position to [-1, 1]
        norm_pos = (position - self._pos_offset) / self._pos_scale

        # Normalize velocity to [-1, 1]
        norm_vel = velocity / self._vel_scale

        # Relative goal position, normalized
        rel_goal = self.goal_position - position
        goal_dist = np.linalg.norm(rel_goal)
        norm_rel_goal = rel_goal / self._goal_dist_scale

        # Sensor readings normalized to [0, 1] then shifted to [-1, 1]
        sensor_readings = self.sensor.sense(
            position,
            self.obstacle_manager.obstacles,
            self.bounds_min,
            self.bounds_max,
            heading=velocity,
        )
        norm_sensors = (sensor_readings / self.sensor.max_range) * 2.0 - 1.0

        obs = np.concatenate([
            norm_pos,
            norm_vel,
            np.clip(norm_rel_goal, -1.0, 1.0),
            np.clip(norm_sensors, -1.0, 1.0),
            self.prev_action,
        ]).astype(np.float32)

        return obs

    def _compute_reward(
        self, position: np.ndarray, action: np.ndarray
    ) -> tuple[float, bool]:
        w = self.reward_weights
        components: dict[str, float] = {}

        goal_dist = float(np.linalg.norm(self.goal_position - position))
        min_obs_dist = self.obstacle_manager.min_distance(position)

        # Goal progress — clamp to only reward positive progress (anti-oscillation)
        progress = self.prev_goal_dist - goal_dist
        components["goal_progress"] = w["goal_progress"] * max(progress, 0.0)
        self.prev_goal_dist = goal_dist

        # Step penalty
        components["step"] = w["step"]

        # Action smoothness
        action_diff = np.linalg.norm(action - self.prev_action)
        components["smoothness"] = w["smoothness"] * action_diff

        # Proximity warning — smooth exponential decay (no cliff at 0.1m)
        if min_obs_dist < self.sensor.max_range and min_obs_dist > 0:
            base_proximity = np.exp(-min_obs_dist / 1.0)

            # Velocity-aware scaling: penalize more when approaching obstacle
            velocity = self.dynamics.velocity
            # Direction from UAV to nearest obstacle
            nearest_obs = min(
                self.obstacle_manager.obstacles,
                key=lambda o: o.distance_to(position),
            )
            dir_to_obs = nearest_obs.center - position
            dir_norm = np.linalg.norm(dir_to_obs)
            if dir_norm > 1e-8:
                approach_speed = np.dot(velocity, dir_to_obs / dir_norm)
                vel_scale = max(0.0, approach_speed) / self.dynamics.max_velocity
                # Base penalty + extra penalty for approaching
                base_proximity *= (1.0 + vel_scale)

            components["proximity"] = w["proximity"] * base_proximity
        else:
            components["proximity"] = 0.0

        # Collision check (using collision_radius around UAV)
        terminated = False
        if min_obs_dist < self.collision_radius:
            components["collision"] = w["collision"]
            terminated = True
        else:
            components["collision"] = 0.0

        # Goal reached
        if goal_dist < self.goal_threshold:
            components["goal_reached"] = w["goal_reached"]
            # Time efficiency bonus: reward faster completion
            components["time_efficiency"] = (
                w["time_efficiency"] * (self.max_steps - self.current_step) / self.max_steps
            )
            terminated = True
        else:
            components["goal_reached"] = 0.0
            components["time_efficiency"] = 0.0

        self._reward_components = components
        total_reward = sum(components.values())
        return float(total_reward), terminated

    def _get_info(self) -> dict[str, Any]:
        position = self.dynamics.position
        goal_dist = float(np.linalg.norm(self.goal_position - position))
        min_obs_dist = self.obstacle_manager.min_distance(position)

        info: dict[str, Any] = {
            "goal_distance": goal_dist,
            "min_obstacle_distance": min_obs_dist,
            "position": position.copy(),
            "goal": self.goal_position.copy(),
            "step": self.current_step,
        }
        # Include reward components for logging
        for key, val in self._reward_components.items():
            info[f"reward_{key}"] = val

        return info

    def set_sensor_noise(
        self,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        bias_drift_std: float = 0.0,
    ) -> None:
        """Update sensor noise parameters (called by curriculum callback)."""
        self.sensor.set_noise_params(
            noise_std=noise_std,
            dropout_prob=dropout_prob,
            bias_drift_std=bias_drift_std,
        )

    def set_obstacle_count(
        self,
        n_static: int = 5,
        n_dynamic: int = 0,
    ) -> None:
        """Update obstacle counts for future resets."""
        self.n_static_obstacles = n_static
        self.n_dynamic_obstacles = n_dynamic
