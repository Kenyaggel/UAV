"""Range sensor simulation with configurable noise models."""

import numpy as np

from envs.obstacles import BaseObstacle, Obstacle


class RangeSensor:
    """Simulated range sensor array (LiDAR-like) with noise injection.

    Casts rays from the UAV position in a fixed pattern and returns
    distances to the nearest obstacles.
    """

    def __init__(
        self,
        n_rays: int = 16,
        max_range: float = 5.0,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        bias_drift_std: float = 0.0,
        quantization_step: float = 0.0,
        horizontal_fov: float = 360.0,
        seed: int | None = None,
    ):
        self.n_rays = n_rays
        self.max_range = max_range
        self.noise_std = noise_std
        self.dropout_prob = dropout_prob
        self.bias_drift_std = bias_drift_std
        self.quantization_step = quantization_step
        self.horizontal_fov = horizontal_fov  # degrees, 360 = full coverage
        self.rng = np.random.default_rng(seed)

        self._base_ray_directions = self._generate_ray_directions()
        self.ray_directions = self._base_ray_directions.copy()
        self.bias = np.zeros(n_rays)

    def _generate_ray_directions(self) -> np.ndarray:
        """Generate ray directions distributed around the UAV.

        Uses a pattern with rays in the horizontal plane plus
        upward/downward rays for 3D coverage. Rays are distributed
        within horizontal_fov arc (default 360 for full coverage).
        """
        directions = []

        # Horizontal rays evenly spaced within FOV
        n_horizontal = self.n_rays - 2  # reserve 2 for up/down
        fov_rad = np.deg2rad(self.horizontal_fov)

        if self.horizontal_fov >= 360.0:
            # Full coverage: evenly spaced around full circle
            for i in range(n_horizontal):
                angle = 2 * np.pi * i / n_horizontal
                directions.append([np.cos(angle), np.sin(angle), 0.0])
        else:
            # Limited FOV: distribute rays within arc centered at 0 (forward)
            half_fov = fov_rad / 2.0
            for i in range(n_horizontal):
                angle = -half_fov + fov_rad * i / max(n_horizontal - 1, 1)
                directions.append([np.cos(angle), np.sin(angle), 0.0])

        # Up and down rays
        directions.append([0.0, 0.0, 1.0])
        directions.append([0.0, 0.0, -1.0])

        return np.array(directions)

    def reset(self) -> None:
        self.bias = np.zeros(self.n_rays)

    def sense(
        self,
        position: np.ndarray,
        obstacles: list[BaseObstacle],
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
        heading: np.ndarray | None = None,
    ) -> np.ndarray:
        """Cast rays and return noisy distance readings.

        Args:
            position: UAV position (3,).
            obstacles: List of obstacles to detect.
            bounds_min: World boundary minimum.
            bounds_max: World boundary maximum.
            heading: Optional velocity/heading direction (3,) for FOV orientation.
                     Only used when horizontal_fov < 360.

        Returns:
            Array of shape (n_rays,) with distance readings in [0, max_range].
        """
        # Orient rays by heading when FOV is limited
        if heading is not None and self.horizontal_fov < 360.0:
            heading_2d = heading[:2]
            heading_norm = np.linalg.norm(heading_2d)
            if heading_norm > 1e-6:
                # Rotation angle from default forward (+x) to heading
                cos_a = heading_2d[0] / heading_norm
                sin_a = heading_2d[1] / heading_norm
                rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
                # Rotate horizontal ray directions
                rotated = self._base_ray_directions.copy()
                for i in range(self.n_rays - 2):  # skip up/down
                    xy = rot @ rotated[i, :2]
                    rotated[i, 0] = xy[0]
                    rotated[i, 1] = xy[1]
                self.ray_directions = rotated
            else:
                self.ray_directions = self._base_ray_directions.copy()
        else:
            self.ray_directions = self._base_ray_directions.copy()

        readings = np.full(self.n_rays, self.max_range)

        for i, direction in enumerate(self.ray_directions):
            # Check distance to each obstacle along this ray
            for obs in obstacles:
                d = obs.ray_intersection(position, direction)
                if 0 < d < readings[i]:
                    readings[i] = d

            # Check distance to world bounds along this ray
            d_bound = self._ray_bounds_distance(position, direction, bounds_min, bounds_max)
            if 0 < d_bound < readings[i]:
                readings[i] = d_bound

        # Apply noise
        readings = self._apply_noise(readings)

        return np.clip(readings, 0.0, self.max_range)

    def _ray_sphere_distance(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        center: np.ndarray,
        radius: float,
    ) -> float:
        """Compute distance along ray to sphere surface."""
        oc = origin - center
        a = np.dot(direction, direction)
        b = 2.0 * np.dot(oc, direction)
        c = np.dot(oc, oc) - radius * radius
        discriminant = b * b - 4 * a * c

        if discriminant < 0:
            return float('inf')

        sqrt_disc = np.sqrt(discriminant)
        t1 = (-b - sqrt_disc) / (2 * a)
        t2 = (-b + sqrt_disc) / (2 * a)

        if t1 > 0:
            return float(t1)
        if t2 > 0:
            return float(t2)
        return float('inf')

    def _ray_bounds_distance(
        self,
        origin: np.ndarray,
        direction: np.ndarray,
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
    ) -> float:
        """Compute distance along ray to axis-aligned bounding box."""
        min_dist = float('inf')

        for dim in range(3):
            if abs(direction[dim]) < 1e-10:
                continue
            for bound_val in [bounds_min[dim], bounds_max[dim]]:
                t = (bound_val - origin[dim]) / direction[dim]
                if t > 0:
                    hit = origin + t * direction
                    # Check if hit point is within bounds in other dimensions
                    in_bounds = True
                    for d2 in range(3):
                        if d2 != dim and not (bounds_min[d2] - 0.01 <= hit[d2] <= bounds_max[d2] + 0.01):
                            in_bounds = False
                            break
                    if in_bounds and t < min_dist:
                        min_dist = t

        return min_dist

    def _apply_noise(self, readings: np.ndarray) -> np.ndarray:
        """Apply all configured noise models to readings."""
        noisy = readings.copy()

        # Gaussian noise
        if self.noise_std > 0:
            noisy += self.rng.normal(0, self.noise_std, size=self.n_rays)

        # Bias drift
        if self.bias_drift_std > 0:
            self.bias += self.rng.normal(0, self.bias_drift_std, size=self.n_rays)
            noisy += self.bias

        # Sensor dropout (replace with max_range)
        if self.dropout_prob > 0:
            dropout_mask = self.rng.random(self.n_rays) < self.dropout_prob
            noisy[dropout_mask] = self.max_range

        # Quantization
        if self.quantization_step > 0:
            noisy = np.round(noisy / self.quantization_step) * self.quantization_step

        return noisy

    def set_noise_params(
        self,
        noise_std: float = 0.0,
        dropout_prob: float = 0.0,
        bias_drift_std: float = 0.0,
        quantization_step: float = 0.0,
    ) -> None:
        """Update noise parameters (used by curriculum callbacks)."""
        self.noise_std = noise_std
        self.dropout_prob = dropout_prob
        self.bias_drift_std = bias_drift_std
        self.quantization_step = quantization_step
