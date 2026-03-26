"""Custom aviary for UAV obstacle avoidance validation in gym-pybullet-drones.

Subclasses BaseAviary to add:
- Spherical obstacle spawning with collision detection
- PyBullet ray-cast range sensors matching the custom UAVEnv
- DSLPIDControl for velocity-to-RPM conversion

Compatible with gym-pybullet-drones v2.0+ (uses pyb_freq/ctrl_freq API).

Requires: pip install pybullet gym-pybullet-drones
(pybullet needs Microsoft Visual C++ 14.0+ Build Tools on Windows)
"""

import numpy as np

try:
    import pybullet as p
    from gym_pybullet_drones.envs.BaseAviary import BaseAviary
    from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
    from gym_pybullet_drones.utils.enums import DroneModel, Physics
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False

if PYBULLET_AVAILABLE:
    import gymnasium as gym
    from gymnasium import spaces

    class ObstacleAviary(BaseAviary):
        """Single-drone aviary with obstacles for policy validation.

        Provides a 28-dim observation and 3-dim velocity action space
        matching the custom UAVEnv so trained policies can transfer directly.
        """

        SPEED_LIMIT = 2.0  # m/s, matches UAVEnv max_velocity
        EPISODE_LEN_SEC = 25  # max episode duration in seconds

        def __init__(
            self,
            drone_model: DroneModel = DroneModel.CF2X,
            n_obstacles: int = 5,
            obstacle_radius_range: tuple[float, float] = (0.3, 0.5),
            goal_position: np.ndarray | None = None,
            n_rays: int = 16,
            sensor_max_range: float = 5.0,
            goal_threshold: float = 0.5,
            gui: bool = False,
            pyb_freq: int = 240,
            ctrl_freq: int = 20,
            seed: int | None = None,
        ):
            self._n_obstacles = n_obstacles
            self._obstacle_radius_range = obstacle_radius_range
            self._goal_position = goal_position if goal_position is not None else np.array([3.0, 3.0, 1.5])
            self._n_rays = n_rays
            self._sensor_max_range = sensor_max_range
            self._goal_threshold = goal_threshold
            self._seed = seed

            self.obstacle_ids: list[int] = []
            self.obstacle_positions: list[np.ndarray] = []
            self.obstacle_radii: list[float] = []
            self._prev_action = np.zeros(3)
            self._prev_goal_dist = 0.0
            self._step_count = 0

            # Ray directions (same pattern as custom env sensors.py)
            self._ray_directions = self._build_ray_directions()

            super().__init__(
                drone_model=drone_model,
                num_drones=1,
                physics=Physics.PYB,
                neighbourhood_radius=np.inf,
                pyb_freq=pyb_freq,
                ctrl_freq=ctrl_freq,
                gui=gui,
                obstacles=True,  # triggers _addObstacles()
            )

            # PID controller for velocity → RPM mapping
            self.ctrl = DSLPIDControl(drone_model=drone_model)

            # Override spaces to match UAVEnv
            obs_dim = 3 + 3 + 3 + n_rays + 3  # 28
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32
            )
            self.action_space = spaces.Box(
                low=-1.0, high=1.0, shape=(3,), dtype=np.float32
            )

        def _build_ray_directions(self) -> np.ndarray:
            """Generate ray directions matching UAVEnv sensor pattern."""
            directions = []
            n_horizontal = self._n_rays - 2
            for i in range(n_horizontal):
                angle = 2 * np.pi * i / n_horizontal
                directions.append([np.cos(angle), np.sin(angle), 0.0])
            directions.append([0.0, 0.0, 1.0])
            directions.append([0.0, 0.0, -1.0])
            return np.array(directions)

        # ------------------------------------------------------------------
        # BaseAviary overrides
        # ------------------------------------------------------------------

        def _addObstacles(self):
            """Spawn spherical obstacles in the PyBullet scene."""
            self.obstacle_ids = []
            self.obstacle_positions = []
            self.obstacle_radii = []

            rng = np.random.default_rng(self._seed)
            drone_start = np.array([0.0, 0.0, 1.0])

            for _ in range(self._n_obstacles):
                for _attempt in range(100):
                    pos = rng.uniform([-3.0, -3.0, 0.3], [3.0, 3.0, 2.5])
                    radius = rng.uniform(*self._obstacle_radius_range)

                    # Clearance from drone start and goal
                    if np.linalg.norm(pos - drone_start) < radius + 1.0:
                        continue
                    if np.linalg.norm(pos - self._goal_position) < radius + 1.0:
                        continue

                    # Clearance from other obstacles
                    too_close = False
                    for op, orad in zip(self.obstacle_positions, self.obstacle_radii):
                        if np.linalg.norm(pos - op) < radius + orad + 0.3:
                            too_close = True
                            break
                    if too_close:
                        continue

                    col_id = p.createCollisionShape(
                        p.GEOM_SPHERE,
                        radius=radius,
                        physicsClientId=self.CLIENT,
                    )
                    vis_id = p.createVisualShape(
                        p.GEOM_SPHERE,
                        radius=radius,
                        rgbaColor=[1, 0, 0, 0.7],
                        physicsClientId=self.CLIENT,
                    )
                    body_id = p.createMultiBody(
                        baseMass=0,
                        baseCollisionShapeIndex=col_id,
                        baseVisualShapeIndex=vis_id,
                        basePosition=pos.tolist(),
                        physicsClientId=self.CLIENT,
                    )
                    self.obstacle_ids.append(body_id)
                    self.obstacle_positions.append(pos.copy())
                    self.obstacle_radii.append(radius)
                    break

        def _actionSpace(self):
            """3-dim velocity commands matching UAVEnv."""
            return spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        def _observationSpace(self):
            """28-dim observation matching UAVEnv."""
            obs_dim = 3 + 3 + 3 + self._n_rays + 3
            return spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        def _computeObs(self):
            """Build 28-dim observation matching UAVEnv format."""
            state = self._getDroneStateVector(0)
            pos = state[0:3]
            vel = state[10:13]

            # Normalize position to [-1, 1] (world bounds roughly [-5, 5] x [-5, 5] x [0, 4])
            bounds_min = np.array([-5.0, -5.0, 0.0])
            bounds_max = np.array([5.0, 5.0, 4.0])
            pos_scale = (bounds_max - bounds_min) / 2.0
            pos_offset = (bounds_max + bounds_min) / 2.0
            norm_pos = np.clip((pos - pos_offset) / pos_scale, -1.0, 1.0)

            # Normalize velocity
            norm_vel = np.clip(vel / self.SPEED_LIMIT, -1.0, 1.0)

            # Relative goal
            rel_goal = self._goal_position - pos
            world_size = np.max(bounds_max - bounds_min)
            norm_rel_goal = np.clip(rel_goal / world_size, -1.0, 1.0)

            # Range sensor readings via PyBullet ray casting
            sensor_readings = self._cast_rays(pos)
            norm_sensors = np.clip((sensor_readings / self._sensor_max_range) * 2.0 - 1.0, -1.0, 1.0)

            obs = np.concatenate([
                norm_pos,
                norm_vel,
                norm_rel_goal,
                norm_sensors,
                self._prev_action,
            ]).astype(np.float32)

            return obs

        def _preprocessAction(self, action):
            """Convert 3-dim velocity command to 4 motor RPMs via PID."""
            action = np.clip(action.flatten()[:3], -1.0, 1.0)
            target_vel = action * self.SPEED_LIMIT

            state = self._getDroneStateVector(0)
            cur_pos = state[0:3]
            cur_quat = state[3:7]
            cur_vel = state[10:13]
            cur_ang_vel = state[13:16]

            # Compute a target position ahead in the velocity direction
            dt_lookahead = 0.5  # seconds
            target_pos = cur_pos + target_vel * dt_lookahead

            # Clamp target position to bounds
            target_pos = np.clip(target_pos, [-5, -5, 0.1], [5, 5, 3.9])

            rpm, _, _ = self.ctrl.computeControl(
                control_timestep=self.CTRL_TIMESTEP,
                cur_pos=cur_pos,
                cur_quat=cur_quat,
                cur_vel=cur_vel,
                cur_ang_vel=cur_ang_vel,
                target_pos=target_pos,
                target_vel=target_vel,
            )

            return np.array([rpm])  # shape (1, 4) for single drone

        def _computeReward(self):
            """Multi-component reward matching UAVEnv."""
            state = self._getDroneStateVector(0)
            pos = state[0:3]
            goal_dist = float(np.linalg.norm(self._goal_position - pos))

            reward = 0.0

            # Goal progress
            reward += 10.0 * (self._prev_goal_dist - goal_dist)
            self._prev_goal_dist = goal_dist

            # Step penalty
            reward -= 0.1

            # Collision check
            collision = self._check_collision()
            if collision:
                reward -= 100.0

            # Goal reached
            if goal_dist < self._goal_threshold:
                reward += 200.0

            # Proximity warning
            min_dist = self._min_obstacle_distance(pos)
            if 0 < min_dist < self._sensor_max_range:
                reward -= 0.5 / max(min_dist, 0.1)

            return reward

        def _computeTerminated(self):
            state = self._getDroneStateVector(0)
            pos = state[0:3]
            goal_dist = np.linalg.norm(self._goal_position - pos)

            if goal_dist < self._goal_threshold:
                return True
            if self._check_collision():
                return True
            return False

        def _computeTruncated(self):
            state = self._getDroneStateVector(0)
            pos = state[0:3]

            # Out of bounds
            if np.any(np.abs(pos[:2]) > 5) or pos[2] < 0.05 or pos[2] > 4:
                return True
            # Time limit
            if self._step_count >= self.EPISODE_LEN_SEC * self.CTRL_FREQ:
                return True
            return False

        def _computeInfo(self):
            state = self._getDroneStateVector(0)
            pos = state[0:3]
            return {
                "position": pos.copy(),
                "goal_distance": float(np.linalg.norm(self._goal_position - pos)),
                "min_obstacle_distance": self._min_obstacle_distance(pos),
                "collision": self._check_collision(),
            }

        # ------------------------------------------------------------------
        # Gym interface overrides
        # ------------------------------------------------------------------

        def reset(self, seed=None, options=None):
            self._prev_action = np.zeros(3)
            self._step_count = 0
            obs, info = super().reset(seed=seed, options=options)

            state = self._getDroneStateVector(0)
            self._prev_goal_dist = float(np.linalg.norm(self._goal_position - state[0:3]))

            return self._computeObs(), info

        def step(self, action):
            self._step_count += 1

            # SB3 may pass action as (1, 3); flatten to (3,)
            action = np.asarray(action, dtype=np.float64).flatten()[:3]

            obs, reward, terminated, truncated, info = super().step(action)

            self._prev_action = np.clip(action, -1.0, 1.0)

            return self._computeObs(), reward, terminated, truncated, info

        # ------------------------------------------------------------------
        # Helpers
        # ------------------------------------------------------------------

        def _cast_rays(self, position: np.ndarray) -> np.ndarray:
            """Cast rays using PyBullet for range sensor readings."""
            readings = np.full(self._n_rays, self._sensor_max_range)

            for i, direction in enumerate(self._ray_directions):
                ray_end = position + direction * self._sensor_max_range
                result = p.rayTest(
                    rayFromPosition=position.tolist(),
                    rayToPosition=ray_end.tolist(),
                    physicsClientId=self.CLIENT,
                )
                if result[0][0] != -1:  # hit something
                    hit_fraction = result[0][2]
                    readings[i] = hit_fraction * self._sensor_max_range

            return readings

        def _check_collision(self) -> bool:
            """Check if the drone is colliding with any obstacle."""
            drone_id = self.DRONE_IDS[0]
            for obs_id in self.obstacle_ids:
                contacts = p.getContactPoints(
                    bodyA=drone_id,
                    bodyB=obs_id,
                    physicsClientId=self.CLIENT,
                )
                if contacts:
                    return True
            # Also check ground collision
            contacts = p.getContactPoints(
                bodyA=drone_id,
                bodyB=self.PLANE_ID,
                physicsClientId=self.CLIENT,
            )
            if contacts:
                return True
            return False

        def _min_obstacle_distance(self, position: np.ndarray) -> float:
            """Minimum surface distance from position to any obstacle."""
            if not self.obstacle_positions:
                return float('inf')
            dists = []
            for center, radius in zip(self.obstacle_positions, self.obstacle_radii):
                d = float(np.linalg.norm(position - center)) - radius
                dists.append(d)
            return min(dists)
