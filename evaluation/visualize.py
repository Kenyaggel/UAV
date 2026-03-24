"""Trajectory visualization: 3D flight paths, 2D top-down views, and animations."""

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d import art3d

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def plot_3d_trajectory(
    trajectory: np.ndarray,
    obstacles: list[dict] | None = None,
    goal: np.ndarray | None = None,
    title: str = "UAV Flight Path",
    save_path: str | None = None,
):
    """Plot a 3D trajectory with obstacles."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Plot trajectory, color-coded by time
    n_points = len(trajectory)
    colors = plt.cm.viridis(np.linspace(0, 1, n_points))

    for i in range(n_points - 1):
        ax.plot(
            trajectory[i:i+2, 0],
            trajectory[i:i+2, 1],
            trajectory[i:i+2, 2],
            color=colors[i],
            linewidth=2,
        )

    # Start and end markers
    ax.scatter(*trajectory[0], color="green", s=100, marker="^", label="Start", zorder=5)
    ax.scatter(*trajectory[-1], color="red", s=100, marker="v", label="End", zorder=5)

    if goal is not None:
        ax.scatter(*goal, color="gold", s=150, marker="*", label="Goal", zorder=5)

    # Draw obstacles as wireframe spheres
    if obstacles:
        for obs in obstacles:
            _draw_sphere(ax, obs["center"], obs["radius"], color="red", alpha=0.2)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)
    ax.legend()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved 3D plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_2d_topdown(
    trajectory: np.ndarray,
    obstacles: list[dict] | None = None,
    goal: np.ndarray | None = None,
    title: str = "UAV Flight Path (Top-Down)",
    save_path: str | None = None,
):
    """Plot a 2D top-down (XY) view of the trajectory."""
    fig, ax = plt.subplots(figsize=(8, 8))

    # Trajectory
    ax.plot(trajectory[:, 0], trajectory[:, 1], "b-", linewidth=1.5, alpha=0.7)
    ax.scatter(trajectory[0, 0], trajectory[0, 1], color="green", s=100, marker="^", label="Start", zorder=5)
    ax.scatter(trajectory[-1, 0], trajectory[-1, 1], color="red", s=100, marker="v", label="End", zorder=5)

    if goal is not None:
        ax.scatter(goal[0], goal[1], color="gold", s=150, marker="*", label="Goal", zorder=5)

    # Obstacles as circles (XY projection)
    if obstacles:
        for obs in obstacles:
            circle = Circle(
                (obs["center"][0], obs["center"][1]),
                obs["radius"],
                fill=True,
                color="red",
                alpha=0.3,
            )
            ax.add_patch(circle)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.legend()
    ax.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved 2D plot to {save_path}")
    else:
        plt.show()
    plt.close()


def plot_multiple_trajectories(
    trajectories: list[np.ndarray],
    title: str = "Multiple Flight Paths",
    save_path: str | None = None,
):
    """Plot multiple trajectories overlaid in 3D."""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    cmap = plt.cm.tab10
    for i, traj in enumerate(trajectories):
        color = cmap(i % 10)
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=color, alpha=0.6, linewidth=1.5)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(title)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved multi-trajectory plot to {save_path}")
    else:
        plt.show()
    plt.close()


def animate_trajectory(
    trajectory: np.ndarray,
    obstacles: list[dict] | None = None,
    goal: np.ndarray | None = None,
    sensor_readings: np.ndarray | None = None,
    ray_directions: np.ndarray | None = None,
    dt: float = 0.05,
    output_path: str = "trajectory.mp4",
    fps: int = 20,
    trail_length: int = 50,
):
    """Create animated trajectory visualization.

    Args:
        trajectory: (N, 3) array of positions.
        obstacles: List of obstacle dicts with "center" and "radius".
        goal: Goal position (3,).
        sensor_readings: (N, n_rays) array of sensor distances (optional).
        ray_directions: (n_rays, 3) array of ray directions (optional).
        dt: Simulation timestep.
        output_path: Output file path (.mp4 or .gif).
        fps: Frames per second.
        trail_length: Number of past positions to show in trail.
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    n_frames = len(trajectory)

    # Set axis limits
    margin = 1.0
    ax.set_xlim(trajectory[:, 0].min() - margin, trajectory[:, 0].max() + margin)
    ax.set_ylim(trajectory[:, 1].min() - margin, trajectory[:, 1].max() + margin)
    ax.set_zlim(trajectory[:, 2].min() - margin, trajectory[:, 2].max() + margin)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")

    # Static elements
    if goal is not None:
        ax.scatter(*goal, color="gold", s=200, marker="*", label="Goal", zorder=5)

    if obstacles:
        for obs in obstacles:
            _draw_sphere(ax, obs["center"], obs["radius"], color="red", alpha=0.15)

    ax.scatter(*trajectory[0], color="green", s=100, marker="^", label="Start", zorder=5)

    # Dynamic elements
    uav_marker = ax.plot([], [], [], "bo", markersize=8, zorder=10)[0]
    trail_line = ax.plot([], [], [], "b-", linewidth=1.5, alpha=0.6)[0]
    time_text = ax.text2D(0.02, 0.95, "", transform=ax.transAxes, fontsize=11)

    # Sensor ray lines (initialized empty)
    ray_lines = []
    if sensor_readings is not None and ray_directions is not None:
        n_rays = ray_directions.shape[0]
        for _ in range(n_rays):
            line, = ax.plot([], [], [], "y-", alpha=0.4, linewidth=0.5)
            ray_lines.append(line)

    ax.legend(loc="upper right")

    def init():
        uav_marker.set_data([], [])
        uav_marker.set_3d_properties([])
        trail_line.set_data([], [])
        trail_line.set_3d_properties([])
        time_text.set_text("")
        for rl in ray_lines:
            rl.set_data([], [])
            rl.set_3d_properties([])
        return [uav_marker, trail_line, time_text] + ray_lines

    def update(frame):
        pos = trajectory[frame]

        # UAV position
        uav_marker.set_data([pos[0]], [pos[1]])
        uav_marker.set_3d_properties([pos[2]])

        # Trail
        start = max(0, frame - trail_length)
        trail = trajectory[start:frame + 1]

        # Color trail by proximity to obstacles
        trail_line.set_data(trail[:, 0], trail[:, 1])
        trail_line.set_3d_properties(trail[:, 2])

        # Time
        time_text.set_text(f"t = {frame * dt:.2f}s  (step {frame}/{n_frames})")

        # Sensor rays
        if sensor_readings is not None and ray_directions is not None:
            for i, rl in enumerate(ray_lines):
                reading = sensor_readings[frame, i]
                end_point = pos + ray_directions[i] * reading
                rl.set_data([pos[0], end_point[0]], [pos[1], end_point[1]])
                rl.set_3d_properties([pos[2], end_point[2]])
                # Color by distance: green (far) -> red (close)
                ratio = min(reading / 5.0, 1.0)
                rl.set_color((1 - ratio, ratio, 0))
                rl.set_alpha(0.3 + 0.5 * (1 - ratio))

        return [uav_marker, trail_line, time_text] + ray_lines

    anim = animation.FuncAnimation(
        fig, update, init_func=init,
        frames=n_frames, interval=1000 / fps, blit=False,
    )

    # Save
    if output_path.endswith(".gif"):
        writer = animation.PillowWriter(fps=fps)
    else:
        writer = animation.FFMpegWriter(fps=fps, bitrate=2000)

    anim.save(output_path, writer=writer)
    print(f"Saved animation to {output_path}")
    plt.close()


def _draw_sphere(ax, center, radius, color="red", alpha=0.2, n=10):
    """Draw a wireframe sphere on a 3D axis."""
    u = np.linspace(0, 2 * np.pi, n)
    v = np.linspace(0, np.pi, n)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color=color, alpha=alpha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize UAV trajectories")
    parser.add_argument("--trajectory", type=str, required=True, help="Path to trajectory .npy file")
    parser.add_argument("--output-dir", type=str, default="results/figures")
    parser.add_argument("--index", type=int, default=0, help="Trajectory index to plot")
    parser.add_argument("--animate", action="store_true", help="Generate animated visualization")
    parser.add_argument("--output", type=str, default=None, help="Animation output file (mp4/gif)")
    parser.add_argument("--fps", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    data = np.load(args.trajectory, allow_pickle=True)

    if isinstance(data, np.ndarray) and data.dtype == object:
        # Array of trajectories
        trajectories = list(data)
        if args.index < len(trajectories):
            traj = trajectories[args.index]
            plot_3d_trajectory(traj, save_path=os.path.join(args.output_dir, "trajectory_3d.png"))
            plot_2d_topdown(traj, save_path=os.path.join(args.output_dir, "trajectory_2d.png"))

            if args.animate:
                out = args.output or os.path.join(args.output_dir, "trajectory.mp4")
                animate_trajectory(traj, output_path=out, fps=args.fps)

        if len(trajectories) > 1:
            plot_multiple_trajectories(
                trajectories[:10],
                save_path=os.path.join(args.output_dir, "multi_trajectories.png"),
            )
    else:
        # Single trajectory
        plot_3d_trajectory(data, save_path=os.path.join(args.output_dir, "trajectory_3d.png"))
        plot_2d_topdown(data, save_path=os.path.join(args.output_dir, "trajectory_2d.png"))

        if args.animate:
            out = args.output or os.path.join(args.output_dir, "trajectory.mp4")
            animate_trajectory(data, output_path=out, fps=args.fps)
