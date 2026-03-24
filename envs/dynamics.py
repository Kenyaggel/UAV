"""UAV kinematic/dynamic model for simplified 3D navigation."""

import numpy as np


class UAVDynamics:
    """UAV model with selectable fidelity.

    Supports two modes:
    - "simple": First-order kinematic with velocity commands (default, fast).
    - "enhanced": Adds drag, acceleration limits, mass, and gravity.
    """

    def __init__(
        self,
        dt: float = 0.05,
        max_velocity: float = 2.0,
        velocity_time_constant: float = 0.2,
        bounds_min: np.ndarray | None = None,
        bounds_max: np.ndarray | None = None,
        dynamics_model: str = "simple",
        mass: float = 0.027,          # Crazyflie 2.x mass (kg)
        max_acceleration: float = 5.0, # m/s^2
        drag_coefficient: float = 0.1, # linear drag
        gravity: float = 9.81,
    ):
        self.dt = dt
        self.max_velocity = max_velocity
        self.tau = velocity_time_constant
        self.alpha = dt / (self.tau + dt)
        self.dynamics_model = dynamics_model

        self.bounds_min = bounds_min if bounds_min is not None else np.array([-10.0, -10.0, 0.0])
        self.bounds_max = bounds_max if bounds_max is not None else np.array([10.0, 10.0, 10.0])

        # Enhanced model parameters
        self.mass = mass
        self.max_acceleration = max_acceleration
        self.drag_coefficient = drag_coefficient
        self.gravity = gravity

        self.position = np.zeros(3)
        self.velocity = np.zeros(3)

    def reset(self, position: np.ndarray) -> None:
        self.position = position.copy().astype(np.float64)
        self.velocity = np.zeros(3)

    def step(self, velocity_command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Apply velocity command and advance one timestep.

        Args:
            velocity_command: Desired velocity in [-1, 1]^3, scaled by max_velocity.

        Returns:
            (position, velocity) after the step.
        """
        if self.dynamics_model == "enhanced":
            return self._step_enhanced(velocity_command)
        return self._step_simple(velocity_command)

    def _step_simple(self, velocity_command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Original first-order kinematic model."""
        target_velocity = np.clip(velocity_command, -1.0, 1.0) * self.max_velocity

        # First-order lag to smooth velocity transitions
        self.velocity = self.alpha * target_velocity + (1 - self.alpha) * self.velocity

        # Integrate position
        self.position = self.position + self.velocity * self.dt

        # Clamp to world bounds
        self.position = np.clip(self.position, self.bounds_min, self.bounds_max)

        return self.position.copy(), self.velocity.copy()

    def _step_enhanced(self, velocity_command: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Enhanced model with drag, acceleration limits, mass, and gravity."""
        target_velocity = np.clip(velocity_command, -1.0, 1.0) * self.max_velocity

        # Desired acceleration to reach target velocity
        desired_accel = (target_velocity - self.velocity) / max(self.dt, 1e-6)

        # Clamp to max acceleration
        accel_norm = np.linalg.norm(desired_accel)
        if accel_norm > self.max_acceleration:
            desired_accel = desired_accel * (self.max_acceleration / accel_norm)

        # Velocity-dependent drag force: F_drag = -c * v
        drag_accel = -self.drag_coefficient * self.velocity

        # Gravity (acts downward on z-axis)
        # The command implicitly includes thrust to hover;
        # any z-velocity command is relative to hovering
        gravity_accel = np.array([0.0, 0.0, -self.gravity])

        # Thrust needed to hover + desired maneuver
        # Model: thrust = mass * (desired_accel + gravity) / mass
        # Net acceleration = desired_accel + drag - gravity + hover_thrust
        # Simplified: hover thrust exactly cancels gravity for z-component of desired
        # So: the UAV must "spend" acceleration budget on hovering
        hover_thrust_accel = np.array([0.0, 0.0, self.gravity])

        # Total acceleration
        total_accel = desired_accel + drag_accel + gravity_accel + hover_thrust_accel

        # Clamp total acceleration (physical limit of motors)
        total_norm = np.linalg.norm(total_accel)
        if total_norm > self.max_acceleration:
            total_accel = total_accel * (self.max_acceleration / total_norm)

        # Integrate velocity
        self.velocity = self.velocity + total_accel * self.dt

        # Clamp velocity
        speed = np.linalg.norm(self.velocity)
        if speed > self.max_velocity:
            self.velocity = self.velocity * (self.max_velocity / speed)

        # Integrate position
        self.position = self.position + self.velocity * self.dt

        # Clamp to world bounds
        for dim in range(3):
            if self.position[dim] < self.bounds_min[dim]:
                self.position[dim] = self.bounds_min[dim]
                self.velocity[dim] = max(self.velocity[dim], 0.0)
            elif self.position[dim] > self.bounds_max[dim]:
                self.position[dim] = self.bounds_max[dim]
                self.velocity[dim] = min(self.velocity[dim], 0.0)

        return self.position.copy(), self.velocity.copy()
