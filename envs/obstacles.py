"""Obstacle generation and management for the UAV environment."""

import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


class BaseObstacle(ABC):
    """Abstract base class for obstacles."""

    def __init__(self, center: np.ndarray, velocity: np.ndarray | None = None):
        self.center = np.asarray(center, dtype=np.float64)
        self.velocity = np.asarray(velocity, dtype=np.float64) if velocity is not None else np.zeros(3)

    @abstractmethod
    def contains(self, point: np.ndarray) -> bool:
        """Return True if point is inside the obstacle."""

    @abstractmethod
    def distance_to(self, point: np.ndarray) -> float:
        """Signed distance from point to obstacle surface (negative = inside)."""

    @abstractmethod
    def ray_intersection(self, origin: np.ndarray, direction: np.ndarray) -> float:
        """Distance along ray to obstacle surface. Returns inf if no hit."""

    @abstractmethod
    def bounding_radius(self) -> float:
        """Radius of bounding sphere centered at self.center."""


@dataclass
class Obstacle(BaseObstacle):
    """A spherical obstacle in 3D space (backward compatible)."""
    center: np.ndarray
    radius: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)

    def contains(self, point: np.ndarray) -> bool:
        return np.linalg.norm(point - self.center) < self.radius

    def distance_to(self, point: np.ndarray) -> float:
        return float(np.linalg.norm(point - self.center) - self.radius)

    def closest_point_on_surface(self, point: np.ndarray) -> np.ndarray:
        direction = point - self.center
        dist = np.linalg.norm(direction)
        if dist < 1e-8:
            direction = np.array([1.0, 0.0, 0.0])
            dist = 1.0
        return self.center + direction / dist * self.radius

    def ray_intersection(self, origin: np.ndarray, direction: np.ndarray) -> float:
        oc = origin - self.center
        a = np.dot(direction, direction)
        b = 2.0 * np.dot(oc, direction)
        c = np.dot(oc, oc) - self.radius * self.radius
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

    def bounding_radius(self) -> float:
        return self.radius


SphereObstacle = Obstacle  # Alias


@dataclass
class CylinderObstacle(BaseObstacle):
    """A vertical cylinder obstacle (poles, trees)."""
    center: np.ndarray  # base center (x, y, z)
    radius: float
    height: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)

    def contains(self, point: np.ndarray) -> bool:
        dx = point[0] - self.center[0]
        dy = point[1] - self.center[1]
        horiz_dist = np.sqrt(dx * dx + dy * dy)
        z_in = self.center[2] <= point[2] <= self.center[2] + self.height
        return horiz_dist < self.radius and z_in

    def distance_to(self, point: np.ndarray) -> float:
        dx = point[0] - self.center[0]
        dy = point[1] - self.center[1]
        horiz_dist = np.sqrt(dx * dx + dy * dy)

        # Signed distance to infinite cylinder
        radial_dist = horiz_dist - self.radius

        # Vertical distance to cylinder caps
        z_lo = self.center[2]
        z_hi = self.center[2] + self.height
        if point[2] < z_lo:
            vert_dist = z_lo - point[2]
        elif point[2] > z_hi:
            vert_dist = point[2] - z_hi
        else:
            vert_dist = -min(point[2] - z_lo, z_hi - point[2])

        if radial_dist > 0 and vert_dist > 0:
            return float(np.sqrt(radial_dist**2 + vert_dist**2))
        return float(max(radial_dist, vert_dist))

    def ray_intersection(self, origin: np.ndarray, direction: np.ndarray) -> float:
        # Solve for intersection with infinite cylinder
        ox = origin[0] - self.center[0]
        oy = origin[1] - self.center[1]
        dx, dy = direction[0], direction[1]

        a = dx * dx + dy * dy
        if a < 1e-12:
            return float('inf')

        b = 2.0 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - self.radius * self.radius

        disc = b * b - 4 * a * c
        if disc < 0:
            return float('inf')

        sqrt_disc = np.sqrt(disc)
        z_lo = self.center[2]
        z_hi = self.center[2] + self.height

        best_t = float('inf')
        for t in [(-b - sqrt_disc) / (2 * a), (-b + sqrt_disc) / (2 * a)]:
            if t > 0:
                z_hit = origin[2] + t * direction[2]
                if z_lo <= z_hit <= z_hi and t < best_t:
                    best_t = t

        # Check caps
        if abs(direction[2]) > 1e-10:
            for z_cap in [z_lo, z_hi]:
                t = (z_cap - origin[2]) / direction[2]
                if t > 0:
                    hx = origin[0] + t * direction[0] - self.center[0]
                    hy = origin[1] + t * direction[1] - self.center[1]
                    if hx * hx + hy * hy <= self.radius * self.radius and t < best_t:
                        best_t = t

        return best_t

    def bounding_radius(self) -> float:
        return np.sqrt(self.radius**2 + (self.height / 2)**2)


@dataclass
class BoxObstacle(BaseObstacle):
    """An axis-aligned box obstacle (buildings)."""
    center: np.ndarray  # center of the box
    half_extents: np.ndarray  # (hx, hy, hz) half-sizes
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=np.float64)
        self.half_extents = np.asarray(self.half_extents, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)

    def contains(self, point: np.ndarray) -> bool:
        diff = np.abs(point - self.center)
        return bool(np.all(diff < self.half_extents))

    def distance_to(self, point: np.ndarray) -> float:
        diff = np.abs(point - self.center)
        # Distance to nearest surface
        outside = np.maximum(diff - self.half_extents, 0.0)
        outside_dist = np.linalg.norm(outside)
        if outside_dist > 0:
            return float(outside_dist)
        # Inside: negative distance
        inside = self.half_extents - diff
        return -float(np.min(inside))

    def ray_intersection(self, origin: np.ndarray, direction: np.ndarray) -> float:
        bmin = self.center - self.half_extents
        bmax = self.center + self.half_extents

        t_near = -float('inf')
        t_far = float('inf')

        for dim in range(3):
            if abs(direction[dim]) < 1e-10:
                if origin[dim] < bmin[dim] or origin[dim] > bmax[dim]:
                    return float('inf')
                continue
            t1 = (bmin[dim] - origin[dim]) / direction[dim]
            t2 = (bmax[dim] - origin[dim]) / direction[dim]
            if t1 > t2:
                t1, t2 = t2, t1
            t_near = max(t_near, t1)
            t_far = min(t_far, t2)
            if t_near > t_far:
                return float('inf')

        if t_near > 0:
            return float(t_near)
        if t_far > 0:
            return float(t_far)
        return float('inf')

    def bounding_radius(self) -> float:
        return float(np.linalg.norm(self.half_extents))


@dataclass
class WallObstacle(BaseObstacle):
    """A thin vertical wall obstacle (corridor walls)."""
    center: np.ndarray  # center of the wall
    length: float       # extent along primary axis
    height: float       # vertical extent
    thickness: float    # wall thickness (thin)
    angle: float = 0.0  # rotation angle in XY plane (radians)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self):
        self.center = np.asarray(self.center, dtype=np.float64)
        self.velocity = np.asarray(self.velocity, dtype=np.float64)
        # Precompute rotation
        self._cos_a = np.cos(self.angle)
        self._sin_a = np.sin(self.angle)
        self._half_extents = np.array([self.length / 2, self.thickness / 2, self.height / 2])

    def _to_local(self, point: np.ndarray) -> np.ndarray:
        """Transform point to wall-local coordinates."""
        p = point - self.center
        local = np.array([
            self._cos_a * p[0] + self._sin_a * p[1],
            -self._sin_a * p[0] + self._cos_a * p[1],
            p[2],
        ])
        return local

    def _dir_to_local(self, direction: np.ndarray) -> np.ndarray:
        return np.array([
            self._cos_a * direction[0] + self._sin_a * direction[1],
            -self._sin_a * direction[0] + self._cos_a * direction[1],
            direction[2],
        ])

    def contains(self, point: np.ndarray) -> bool:
        local = self._to_local(point)
        return bool(np.all(np.abs(local) < self._half_extents))

    def distance_to(self, point: np.ndarray) -> float:
        local = self._to_local(point)
        diff = np.abs(local)
        outside = np.maximum(diff - self._half_extents, 0.0)
        outside_dist = np.linalg.norm(outside)
        if outside_dist > 0:
            return float(outside_dist)
        inside = self._half_extents - diff
        return -float(np.min(inside))

    def ray_intersection(self, origin: np.ndarray, direction: np.ndarray) -> float:
        local_origin = self._to_local(origin)
        local_dir = self._dir_to_local(direction)

        bmin = -self._half_extents
        bmax = self._half_extents

        t_near = -float('inf')
        t_far = float('inf')

        for dim in range(3):
            if abs(local_dir[dim]) < 1e-10:
                if local_origin[dim] < bmin[dim] or local_origin[dim] > bmax[dim]:
                    return float('inf')
                continue
            t1 = (bmin[dim] - local_origin[dim]) / local_dir[dim]
            t2 = (bmax[dim] - local_origin[dim]) / local_dir[dim]
            if t1 > t2:
                t1, t2 = t2, t1
            t_near = max(t_near, t1)
            t_far = min(t_far, t2)
            if t_near > t_far:
                return float('inf')

        if t_near > 0:
            return float(t_near)
        if t_far > 0:
            return float(t_far)
        return float('inf')

    def bounding_radius(self) -> float:
        return float(np.linalg.norm(self._half_extents))


class ObstacleManager:
    """Generates and manages obstacles for the environment."""

    def __init__(
        self,
        bounds_min: np.ndarray,
        bounds_max: np.ndarray,
        seed: int | None = None,
        shape_distribution: dict[str, float] | None = None,
    ):
        self.bounds_min = bounds_min
        self.bounds_max = bounds_max
        self.rng = np.random.default_rng(seed)
        self.obstacles: list[BaseObstacle] = []
        self._placement_info: dict = {}

        # Shape distribution: probabilities for each shape type
        # Default: all spheres (backward compatible)
        self.shape_distribution = shape_distribution or {"sphere": 1.0}
        self._shape_names = list(self.shape_distribution.keys())
        self._shape_probs = np.array([self.shape_distribution[k] for k in self._shape_names])
        self._shape_probs /= self._shape_probs.sum()

    def _create_obstacle(
        self, center: np.ndarray, radius: float, velocity: np.ndarray,
    ) -> BaseObstacle:
        """Create an obstacle of a random shape type."""
        shape = self.rng.choice(self._shape_names, p=self._shape_probs)

        if shape == "sphere":
            return Obstacle(center=center, radius=radius, velocity=velocity)
        elif shape == "cylinder":
            height = self.rng.uniform(1.0, 4.0)
            return CylinderObstacle(
                center=center - np.array([0, 0, height / 2]),
                radius=radius * 0.6,
                height=height,
                velocity=velocity,
            )
        elif shape == "box":
            half_extents = self.rng.uniform(0.3, 1.2, size=3)
            return BoxObstacle(
                center=center, half_extents=half_extents, velocity=velocity,
            )
        elif shape == "wall":
            length = self.rng.uniform(2.0, 5.0)
            height = self.rng.uniform(2.0, 5.0)
            thickness = self.rng.uniform(0.1, 0.3)
            angle = self.rng.uniform(0, np.pi)
            return WallObstacle(
                center=center, length=length, height=height,
                thickness=thickness, angle=angle, velocity=velocity,
            )
        else:
            return Obstacle(center=center, radius=radius, velocity=velocity)

    def reset(
        self,
        n_static: int = 5,
        n_dynamic: int = 0,
        uav_position: np.ndarray | None = None,
        goal_position: np.ndarray | None = None,
        min_clearance: float = 1.5,
        radius_range: tuple[float, float] = (0.3, 1.0),
        max_dynamic_speed: float = 0.5,
    ) -> list[BaseObstacle]:
        """Generate a new set of obstacles, avoiding UAV start and goal positions."""
        self.obstacles = []
        exclusion_zones = []
        if uav_position is not None:
            exclusion_zones.append(uav_position)
        if goal_position is not None:
            exclusion_zones.append(goal_position)

        n_requested = n_static + n_dynamic
        n_failed = 0

        for i in range(n_requested):
            placed = False
            for _ in range(100):  # max placement attempts
                center = self.rng.uniform(self.bounds_min + 1.0, self.bounds_max - 1.0)
                radius = self.rng.uniform(*radius_range)

                # Check clearance from exclusion zones
                too_close = False
                for zone in exclusion_zones:
                    if np.linalg.norm(center - zone) < radius + min_clearance:
                        too_close = True
                        break

                # Check clearance from other obstacles
                if not too_close:
                    for obs in self.obstacles:
                        obs_dist = np.linalg.norm(center - obs.center)
                        min_sep = radius + obs.bounding_radius() + 0.5
                        if obs_dist < min_sep:
                            too_close = True
                            break

                if not too_close:
                    velocity = np.zeros(3)
                    if i >= n_static:
                        direction = self.rng.standard_normal(3)
                        direction /= np.linalg.norm(direction) + 1e-8
                        speed = self.rng.uniform(0.1, max_dynamic_speed)
                        velocity = direction * speed

                    obs = self._create_obstacle(center, radius, velocity)
                    self.obstacles.append(obs)
                    placed = True
                    break

            if not placed:
                n_failed += 1

        if n_failed > 0:
            warnings.warn(
                f"ObstacleManager: Failed to place {n_failed}/{n_requested} obstacles "
                f"after 100 attempts each. Placed {len(self.obstacles)}/{n_requested}."
            )

        self._placement_info = {
            "n_requested": n_requested,
            "n_placed": len(self.obstacles),
            "n_failed": n_failed,
        }

        return self.obstacles

    def step(self, dt: float) -> None:
        """Advance dynamic obstacles by one timestep."""
        for obs in self.obstacles:
            if np.linalg.norm(obs.velocity) > 1e-8:
                obs.center = obs.center + obs.velocity * dt
                br = obs.bounding_radius()
                # Bounce off bounds
                for dim in range(3):
                    if obs.center[dim] - br < self.bounds_min[dim]:
                        obs.center[dim] = self.bounds_min[dim] + br
                        obs.velocity[dim] *= -1
                    elif obs.center[dim] + br > self.bounds_max[dim]:
                        obs.center[dim] = self.bounds_max[dim] - br
                        obs.velocity[dim] *= -1

    def check_collision(self, point: np.ndarray) -> bool:
        return any(obs.contains(point) for obs in self.obstacles)

    def min_distance(self, point: np.ndarray) -> float:
        if not self.obstacles:
            return float('inf')
        return min(obs.distance_to(point) for obs in self.obstacles)
