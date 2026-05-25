#!/usr/bin/env python3
"""
=============================================================================
Mobile Modular Dock — Autonomous Path Planning & Near-field Docking Simulation
南极模块化码头 — 自主路径规划与近场对接仿真 Demo

大学生创新创业训练计划：南极模块化码头连接系统
概念验证阶段二维仿真，展示 A* 全局路径规划 + 近场对接 + 可视化。

Dependencies: numpy, matplotlib, imageio (all in requirements.txt)
Run: python main.py
=============================================================================
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")  # 非交互后端，确保无 GUI 也能运行
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon
import matplotlib.patches as mpatches
import heapq
import json
import os
import warnings

warnings.filterwarnings("ignore")

# ======================== Global Constants ========================

MAP_W, MAP_H = 100, 100          # 水域地图尺寸 (grid units)
START = (10, 10)                  # 子模块起点
GOAL = (88, 82)                   # 母模块对接口中心
NEAR_FIELD_RADIUS = 15.0          # 近场对接触发距离
CAPTURE_SECTOR_RADIUS = 12.0      # 喇叭形捕获区半径
CAPTURE_HALF_ANGLE_DEG = 30       # 捕获区半角 (degrees)
INFLATION_RADIUS = 3.0            # 障碍物安全膨胀半径
MAX_SPEED = 2.0                   # 最大运动速度 (units/step)
MIN_SPEED = 0.2                   # 最小运动速度
K_HEADING = 0.3                   # 航向比例控制增益
MAX_STEPS = 600                   # 最大仿真步数
SEED = 42                         # 固定随机种子
OUTPUT_DIR = "outputs"            # 输出目录

# 障碍物定义 - 模拟浮冰、设备或不可通行区域
OBSTACLES = [
    {"type": "circle", "cx": 35, "cy": 35, "r": 9},
    {"type": "circle", "cx": 58, "cy": 52, "r": 7},
    {"type": "circle", "cx": 30, "cy": 72, "r": 8},
    {"type": "rect",   "x": 65, "y": 20, "w": 14, "h": 24},
    {"type": "circle", "cx": 78, "cy": 58, "r": 6},
    {"type": "circle", "cx": 22, "cy": 55, "r": 7},
    {"type": "circle", "cx": 72, "cy": 38, "r": 5},
]

# ======================== Helper Functions ========================


def normalize_angle(angle: float) -> float:
    """Normalize angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def heuristic(a: tuple, b: tuple) -> float:
    """Euclidean distance heuristic for A*."""
    return np.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


# ======================== Map Construction ========================


def create_map() -> np.ndarray:
    """
    Create a binary occupancy grid map.
    Returns: 2D numpy array, 0 = free, 1 = obstacle.
    """
    grid = np.zeros((MAP_W, MAP_H), dtype=np.uint8)

    for obs in OBSTACLES:
        if obs["type"] == "circle":
            cx, cy, r = obs["cx"], obs["cy"], obs["r"]
            for x in range(MAP_W):
                for y in range(MAP_H):
                    if np.sqrt((x - cx) ** 2 + (y - cy) ** 2) <= r:
                        grid[x, y] = 1

        elif obs["type"] == "rect":
            x0, y0 = obs["x"], obs["y"]
            x1, y1 = x0 + obs["w"], y0 + obs["h"]
            grid[x0:x1, y0:y1] = 1

    return grid


def inflate_obstacles(grid: np.ndarray, radius: float) -> np.ndarray:
    """
    Inflate obstacles by a safety radius to prevent paths from hugging walls.
    Uses morphological dilation via distance transform approximation.
    """
    inflated = grid.copy()
    obstacle_cells = np.argwhere(grid == 1)

    for x in range(MAP_W):
        for y in range(MAP_H):
            if grid[x, y] == 0:
                for ox, oy in obstacle_cells:
                    if np.sqrt((x - ox) ** 2 + (y - oy) ** 2) <= radius:
                        inflated[x, y] = 1
                        break

    return inflated


# ======================== A* Path Planning ========================


def astar(grid: np.ndarray, start: tuple, goal: tuple) -> list | None:
    """
    A* search on 2D grid with 8-neighbor movement.
    Args:
        grid: 2D occupancy grid (0=free, 1=obstacle)
        start: (x, y) start coordinate
        goal: (x, y) goal coordinate
    Returns:
        List of (x, y) waypoints from start to goal, or None if no path.
    """
    start_cell = (int(start[0]), int(start[1]))
    goal_cell = (int(goal[0]), int(goal[1]))

    # Validate start and goal
    if grid[start_cell] == 1:
        raise ValueError(f"Start cell {start_cell} is inside an obstacle!")
    if grid[goal_cell] == 1:
        raise ValueError(f"Goal cell {goal_cell} is inside an obstacle!")

    rows, cols = grid.shape

    # Priority queue entries: (f_score, tiebreaker, (x, y))
    open_set = []
    tiebreaker = 0
    heapq.heappush(open_set, (0.0, tiebreaker, start_cell))

    came_from: dict[tuple, tuple] = {}
    g_score: dict[tuple, float] = {start_cell: 0.0}

    # 8-neighbor moves with costs (diagonal = sqrt(2))
    moves = [
        (1, 0, 1.0),
        (-1, 0, 1.0),
        (0, 1, 1.0),
        (0, -1, 1.0),
        (1, 1, np.sqrt(2)),
        (-1, 1, np.sqrt(2)),
        (1, -1, np.sqrt(2)),
        (-1, -1, np.sqrt(2)),
    ]

    while open_set:
        _, _, current = heapq.heappop(open_set)

        if current == goal_cell:
            return reconstruct_path(came_from, current)

        for dx, dy, cost in moves:
            nx, ny = current[0] + dx, current[1] + dy

            # Boundary check
            if nx < 0 or nx >= rows or ny < 0 or ny >= cols:
                continue
            if grid[nx, ny] == 1:
                continue

            # Prevent diagonal corner-cutting through obstacles
            if abs(dx) == 1 and abs(dy) == 1:
                if (
                    grid[current[0] + dx, current[1]] == 1
                    or grid[current[0], current[1] + dy] == 1
                ):
                    continue

            neighbor = (nx, ny)
            tentative_g = g_score[current] + cost

            if neighbor not in g_score or tentative_g < g_score[neighbor]:
                g_score[neighbor] = tentative_g
                f_score = tentative_g + heuristic(neighbor, goal_cell)
                tiebreaker += 1
                heapq.heappush(open_set, (f_score, tiebreaker, neighbor))
                came_from[neighbor] = current

    return None  # No path found


def reconstruct_path(came_from: dict, current: tuple) -> list:
    """Reconstruct path from A* came_from dictionary."""
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def compute_path_length(path: list) -> float:
    """Compute total Euclidean length of a path."""
    total = 0.0
    for i in range(1, len(path)):
        total += np.sqrt(
            (path[i][0] - path[i - 1][0]) ** 2
            + (path[i][1] - path[i - 1][1]) ** 2
        )
    return total


# ======================== Capture Zone Check ========================


def is_in_capture_zone(x: float, y: float) -> bool:
    """
    Check if a point (x, y) is within the funnel-shaped capture zone
    of the mother module. The zone is a circular sector pointing from
    GOAL toward the expected approach direction (roughly toward START).
    """
    dx = x - GOAL[0]
    dy = y - GOAL[1]
    dist = np.hypot(dx, dy)

    if dist > CAPTURE_SECTOR_RADIUS:
        return False

    # Sector direction: from GOAL pointing toward START (where sub-modules come from)
    sector_dir = np.arctan2(START[1] - GOAL[1], START[0] - GOAL[0])
    point_angle = np.arctan2(dy, dx)
    angle_diff = abs(normalize_angle(point_angle - sector_dir))

    return angle_diff < np.radians(CAPTURE_HALF_ANGLE_DEG)


# ======================== Motion Simulation ========================


def simulate_motion(path: list) -> dict:
    """
    Simulate sub-module motion along the A* path, switching to near-field
    docking when close to the goal.

    Returns a dict with:
        trajectory: list of (x, y, heading, speed, mode) per step
        error_log:  list of (position_error, heading_error_deg, mode)
                    recorded during near-field phase
        near_field_start_step: step index when near-field mode began
        capture_success: whether sub-module entered capture zone
        docking_success: whether docking criteria were met
        total_steps: total simulation steps taken
    """
    x, y = float(START[0]), float(START[1])

    # Initial heading: aim toward the second waypoint (or first if only one)
    if len(path) > 1:
        heading = np.arctan2(path[1][1] - path[0][1], path[1][0] - path[0][0])
    else:
        heading = np.arctan2(GOAL[1] - START[1], GOAL[0] - START[0])

    trajectory = [(x, y, heading, MAX_SPEED, "path_following")]
    error_log = []

    waypoint_idx = 0
    near_field_entered = False
    capture_achieved = False
    docking_achieved = False
    near_field_start_step = 0

    for step in range(1, MAX_STEPS + 1):
        dist_to_goal = np.hypot(GOAL[0] - x, GOAL[1] - y)

        # ---- Near-field docking mode ----
        if dist_to_goal < NEAR_FIELD_RADIUS:
            if not near_field_entered:
                near_field_entered = True
                near_field_start_step = step

            # Speed proportional to remaining distance
            speed = MAX_SPEED * (dist_to_goal / NEAR_FIELD_RADIUS)
            speed = max(speed, MIN_SPEED)

            # Heading control: point directly toward GOAL
            desired_heading = np.arctan2(GOAL[1] - y, GOAL[0] - x)
            heading_error = normalize_angle(desired_heading - heading)
            heading += K_HEADING * heading_error
            heading = normalize_angle(heading)

            # Determine current mode label
            if is_in_capture_zone(x, y):
                capture_achieved = True
                mode = "captured"
            else:
                mode = "near_field"

            # Check docking success: position error < 1.5 AND heading error < 5 degrees
            pos_err = dist_to_goal
            head_err_deg = abs(np.degrees(normalize_angle(desired_heading - heading)))
            error_log.append((pos_err, head_err_deg, mode))

            if pos_err < 1.5 and head_err_deg < 5.0:
                docking_achieved = True
                mode = "docked"

        # ---- Path-following mode ----
        else:
            mode = "path_following"
            speed = MAX_SPEED

            # Advance waypoint index when close enough
            while waypoint_idx < len(path) - 1:
                dw = np.hypot(
                    path[waypoint_idx][0] - x, path[waypoint_idx][1] - y
                )
                if dw < 2.0:
                    waypoint_idx += 1
                else:
                    break

            # Look ahead for smoother motion
            lookahead = min(waypoint_idx + 4, len(path) - 1)
            target = path[lookahead]

            desired_heading = np.arctan2(target[1] - y, target[0] - x)
            heading_error = normalize_angle(desired_heading - heading)
            heading += K_HEADING * heading_error
            heading = normalize_angle(heading)

        # ---- Move forward ----
        x += speed * np.cos(heading)
        y += speed * np.sin(heading)

        trajectory.append((x, y, heading, speed, mode))

        if docking_achieved:
            break

    return {
        "trajectory": trajectory,
        "error_log": error_log,
        "near_field_start_step": near_field_start_step,
        "capture_success": capture_achieved,
        "docking_success": docking_achieved,
        "total_steps": len(trajectory),
    }


# ======================== Visualization ========================


def get_capture_zone_polygon() -> np.ndarray:
    """Generate polygon vertices for the funnel-shaped capture zone."""
    sector_dir = np.arctan2(START[1] - GOAL[1], START[0] - GOAL[0])
    half_angle = np.radians(CAPTURE_HALF_ANGLE_DEG)
    n_pts = 30
    angles = np.linspace(sector_dir - half_angle, sector_dir + half_angle, n_pts)
    verts = [(GOAL[0], GOAL[1])]
    for a in angles:
        verts.append(
            (GOAL[0] + CAPTURE_SECTOR_RADIUS * np.cos(a),
             GOAL[1] + CAPTURE_SECTOR_RADIUS * np.sin(a))
        )
    return np.array(verts)


def draw_map_background(ax: plt.Axes, grid: np.ndarray, inflated: np.ndarray):
    """Draw water background, obstacles, and inflation zones on an Axes."""
    # Water
    water = mpatches.Rectangle(
        (0, 0), MAP_W, MAP_H, facecolor="#E8F4FD", edgecolor="#5B9BD5", linewidth=1.5, zorder=0
    )
    ax.add_patch(water)

    # Inflation zones
    for x in range(0, MAP_W, 2):
        for y in range(0, MAP_H, 2):
            if inflated[x, y] == 1 and grid[x, y] == 0:
                rect = mpatches.Rectangle(
                    (x, y), 2, 2, facecolor="#FFD6A0", edgecolor="none", alpha=0.6, zorder=1
                )
                ax.add_patch(rect)

    # Obstacles
    for x in range(0, MAP_W, 2):
        for y in range(0, MAP_H, 2):
            if grid[x, y] == 1:
                rect = mpatches.Rectangle(
                    (x, y), 2, 2, facecolor="#8B4513", edgecolor="#5C2E00", linewidth=0.3, zorder=2
                )
                ax.add_patch(rect)


def plot_path_plan(grid: np.ndarray, inflated: np.ndarray, path: list, save_path: str):
    """Generate and save the path planning overview image."""
    fig, ax = plt.subplots(figsize=(10, 10))
    draw_map_background(ax, grid, inflated)

    # A* planned path
    if path:
        px = [p[0] for p in path]
        py = [p[1] for p in path]
        ax.plot(px, py, "g--", linewidth=2.0, label="A* Planned Path", zorder=3)

    # Capture zone
    cz_poly = get_capture_zone_polygon()
    poly = MplPolygon(
        cz_poly, facecolor="#FF6B35", edgecolor="#CC4400", linewidth=1.5,
        alpha=0.35, zorder=4, label="Capture Zone (Funnel)"
    )
    ax.add_patch(poly)

    # Start point
    ax.scatter(*START, c="lime", s=180, marker="o", edgecolors="darkgreen",
               linewidths=1.5, zorder=5, label="Start (Sub-module)")
    # Goal / Mother module
    ax.scatter(*GOAL, c="royalblue", s=200, marker="s", edgecolors="navy",
               linewidths=1.5, zorder=5, label="Goal (Mother Module)")

    # Labels
    ax.annotate("Start", START, textcoords="offset points", xytext=(-15, -18),
                fontsize=11, fontweight="bold", color="darkgreen")
    ax.annotate("Mother Module", GOAL, textcoords="offset points", xytext=(8, 8),
                fontsize=11, fontweight="bold", color="navy")

    ax.set_xlim(-2, MAP_W + 2)
    ax.set_ylim(-2, MAP_H + 2)
    ax.set_xlabel("X (m)", fontsize=12)
    ax.set_ylabel("Y (m)", fontsize=12)
    ax.set_title("A* Path Planning — Obstacle Map & Capture Zone", fontsize=14, fontweight="bold")
    ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
    ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {save_path}")


def create_animation(
    grid: np.ndarray,
    inflated: np.ndarray,
    path: list,
    trajectory: list,
    save_path: str,
):
    """
    Create a GIF animation of the sub-module's motion from start to docking.
    Frames are rendered with matplotlib and combined via imageio.
    """
    import imageio

    print("[...] Rendering animation frames...")

    frames = []
    cz_poly = get_capture_zone_polygon()

    # Down-sample for performance if too many steps
    step_stride = max(1, len(trajectory) // 180)

    for frame_idx in range(0, len(trajectory), step_stride):
        state = trajectory[frame_idx]
        x, y, heading, speed, mode = state

        fig, ax = plt.subplots(figsize=(8, 8))
        draw_map_background(ax, grid, inflated)

        # Planned path
        if path:
            px = [p[0] for p in path]
            py = [p[1] for p in path]
            ax.plot(px, py, "grey", linestyle="--", linewidth=1.0, alpha=0.5, zorder=3)

        # Executed trajectory so far
        tx = [t[0] for t in trajectory[: frame_idx + 1]]
        ty = [t[1] for t in trajectory[: frame_idx + 1]]
        ax.plot(tx, ty, "red", linewidth=1.8, alpha=0.8, zorder=4, label="Actual Trajectory")

        # Capture zone
        poly = MplPolygon(
            cz_poly, facecolor="#FF6B35", edgecolor="#CC4400", linewidth=1.2,
            alpha=0.3, zorder=4
        )
        ax.add_patch(poly)

        # Mother module
        ax.scatter(*GOAL, c="royalblue", s=160, marker="s", edgecolors="navy",
                   linewidths=1.5, zorder=5)

        # Start marker
        ax.scatter(*START, c="lime", s=80, marker="o", edgecolors="darkgreen",
                   linewidths=1, zorder=5, alpha=0.6)

        # Sub-module as an arrow showing heading
        arrow_len = 3.5
        dx = arrow_len * np.cos(heading)
        dy = arrow_len * np.sin(heading)
        ax.arrow(
            x, y, dx, dy, head_width=2.2, head_length=2.0, fc="#E74C3C", ec="#922B21",
            linewidth=1.2, zorder=6, length_includes_head=True,
        )
        ax.scatter(x, y, c="#E74C3C", s=50, zorder=7)

        # Status text overlay
        status_texts = {
            "path_following": ("Path Following", "#2E86C1"),
            "near_field": ("Near-field Docking", "#F39C12"),
            "captured": ("Captured!", "#27AE60"),
            "docked": ("Docking Success!", "#27AE60"),
        }
        if mode in status_texts:
            txt, color = status_texts[mode]
            ax.text(
                0.5, 1.02, txt, transform=ax.transAxes, fontsize=14,
                fontweight="bold", color=color, ha="center", va="bottom",
            )

        # Info text
        info = f"Step: {frame_idx}  |  Speed: {speed:.2f}  |  Heading: {np.degrees(heading):.1f}°"
        ax.text(
            0.5, -0.04, info, transform=ax.transAxes, fontsize=9,
            color="#555555", ha="center", va="top",
        )

        ax.set_xlim(-2, MAP_W + 2)
        ax.set_ylim(-2, MAP_H + 2)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_title("Modular Dock — Autonomous Docking Simulation", fontsize=13, fontweight="bold")
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=9, framealpha=0.8)

        fig.tight_layout()
        fig.canvas.draw()

        # Capture the frame as a numpy array
        frame_rgba = np.array(fig.canvas.renderer.buffer_rgba())
        # Convert RGBA to RGB
        frame_rgb = frame_rgba[:, :, :3]
        frames.append(frame_rgb)

        plt.close(fig)

    # Save GIF using imageio
    try:
        imageio.mimsave(save_path, frames, format="GIF", fps=10, loop=0)
    except Exception:
        # Fallback for newer imageio versions
        imageio.v3.imwrite(save_path, frames, extension=".gif", fps=10, loop=0)

    print(f"[OK] Saved: {save_path}  ({len(frames)} frames)")


def plot_error_curve(error_log: list, near_field_start_step: int, save_path: str):
    """
    Plot position error and heading error during the near-field docking phase.
    Two subplots sharing the x-axis (time steps).
    """
    if not error_log:
        print("[!] No near-field error data to plot.")
        return

    steps = np.arange(len(error_log))
    pos_errs = [e[0] for e in error_log]
    head_errs = [e[1] for e in error_log]
    modes = [e[2] for e in error_log]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    # --- Position Error ---
    ax1.plot(steps, pos_errs, "b-", linewidth=1.8, label="Position Error")
    ax1.axhline(y=1.5, color="r", linestyle="--", linewidth=1.2, alpha=0.7, label="Threshold (1.5)")
    # Shade mode regions
    shade_modes(ax1, steps, modes, pos_errs)
    ax1.set_ylabel("Position Error (units)", fontsize=12)
    ax1.set_title("Near-field Docking — Position Error", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # --- Heading Error ---
    ax2.plot(steps, head_errs, "darkorange", linewidth=1.8, label="Heading Error")
    ax2.axhline(y=5.0, color="r", linestyle="--", linewidth=1.2, alpha=0.7, label="Threshold (5°)")
    shade_modes(ax2, steps, modes, head_errs)
    ax2.set_xlabel(f"Time Step (near-field starts at global step {near_field_start_step})", fontsize=12)
    ax2.set_ylabel("Heading Error (deg)", fontsize=12)
    ax2.set_title("Near-field Docking — Heading Error", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved: {save_path}")


def shade_modes(ax: plt.Axes, steps: np.ndarray, modes: list, values: list):
    """Add background shading to indicate mode transitions."""
    if not modes:
        return
    mode_colors = {"near_field": "#FFF3CD", "captured": "#D4EDDA", "docked": "#A8E6CF"}

    current_mode = modes[0]
    start_idx = 0
    y_min, y_max = min(values), max(values)
    y_pad = (y_max - y_min) * 0.1 if y_max > y_min else 1.0

    for i in range(1, len(modes)):
        if modes[i] != current_mode or i == len(modes) - 1:
            color = mode_colors.get(current_mode, "none")
            if color != "none":
                ax.axvspan(steps[start_idx], steps[min(i, len(steps) - 1)],
                           alpha=0.25, color=color)
            current_mode = modes[i]
            start_idx = i


# ======================== Metrics ========================


def save_metrics(path: list, sim_result: dict, save_path: str):
    """Compute and save key performance metrics to a JSON file."""
    path_length = compute_path_length(path) if path else 0.0

    # Check if path is collision-free
    collision_free = True
    if path:
        base_grid = create_map()
        for px, py in path:
            if base_grid[int(px), int(py)] == 1:
                collision_free = False
                break

    # Final state
    final_state = sim_result["trajectory"][-1]
    fx, fy, fheading, _, _ = final_state
    final_pos_err = np.hypot(GOAL[0] - fx, GOAL[1] - fy)
    final_desired = np.arctan2(GOAL[1] - fy, GOAL[0] - fx)
    final_head_err = abs(np.degrees(normalize_angle(final_desired - fheading)))

    metrics = {
        "path_length": round(path_length, 2),
        "collision_free": collision_free,
        "capture_success": sim_result["capture_success"],
        "docking_success": sim_result["docking_success"],
        "final_position_error": round(final_pos_err, 2),
        "final_heading_error_deg": round(final_head_err, 1),
        "near_field_start_step": sim_result["near_field_start_step"],
        "total_steps": sim_result["total_steps"],
    }

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"[OK] Saved: {save_path}")
    print("\n" + "=" * 55)
    print("  Simulation Metrics")
    print("=" * 55)
    for k, v in metrics.items():
        print(f"  {k:30s} : {v}")
    print("=" * 55)


# ======================== Main Entry Point ========================


def main():
    """Main simulation pipeline."""
    np.random.seed(SEED)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("=" * 55)
    print("  Modular Dock — Path Planning & Docking Simulation")
    print("=" * 55)
    print(f"  Start: {START}  |  Goal: {GOAL}")
    print(f"  Near-field radius: {NEAR_FIELD_RADIUS}  |  Capture half-angle: {CAPTURE_HALF_ANGLE_DEG} deg")
    print(f"  Obstacles: {len(OBSTACLES)}  |  Inflation: {INFLATION_RADIUS} units")
    print("=" * 55)

    # ---- Step 1: Build map ----
    print("\n[1/6] Building occupancy grid map...")
    base_grid = create_map()
    inflated_grid = inflate_obstacles(base_grid, INFLATION_RADIUS)
    free_cells = np.sum(inflated_grid == 0)
    print(f"       Map: {MAP_W}x{MAP_H}  |  Free cells after inflation: {free_cells} / {MAP_W * MAP_H}")

    # ---- Step 2: A* path planning ----
    print("\n[2/6] Running A* path planning...")
    path = astar(inflated_grid, START, GOAL)

    if path is None:
        print("\n[ERROR] A* could not find a path! Possible reasons:")
        print("        - Obstacles completely block the route")
        print("        - Inflation radius is too large")
        print("        - Start or goal is inside an inflated obstacle")
        print("  Tip: Adjust OBSTACLES or INFLATION_RADIUS in the constants section.")
        # Generate partial outputs for debugging
        fig, ax = plt.subplots(figsize=(10, 10))
        draw_map_background(ax, base_grid, inflated_grid)
        ax.scatter(*START, c="lime", s=180, marker="o", edgecolors="darkgreen", linewidths=1.5)
        ax.scatter(*GOAL, c="royalblue", s=200, marker="s", edgecolors="navy", linewidths=1.5)
        ax.set_xlim(-2, MAP_W + 2)
        ax.set_ylim(-2, MAP_H + 2)
        ax.set_title("A* FAILED — No feasible path found", fontsize=14, fontweight="bold", color="red")
        ax.set_aspect("equal")
        fig.savefig(os.path.join(OUTPUT_DIR, "path_plan.png"), dpi=150)
        plt.close(fig)
        return

    path_len = compute_path_length(path)
    print(f"       Path found: {len(path)} waypoints  |  Length: {path_len:.2f} units")

    # ---- Step 3: Plot path plan ----
    print("\n[3/6] Generating path planning figure...")
    plot_path_plan(base_grid, inflated_grid, path, os.path.join(OUTPUT_DIR, "path_plan.png"))

    # ---- Step 4: Simulate motion ----
    print("\n[4/6] Simulating sub-module motion...")
    sim_result = simulate_motion(path)
    traj = sim_result["trajectory"]
    print(f"       Total steps: {sim_result['total_steps']}")
    print(f"       Near-field start step: {sim_result['near_field_start_step']}")
    print(f"       Capture success: {sim_result['capture_success']}")
    print(f"       Docking success: {sim_result['docking_success']}")

    # ---- Step 5: Create animation ----
    print("\n[5/6] Creating docking animation...")
    create_animation(
        base_grid, inflated_grid, path, traj,
        os.path.join(OUTPUT_DIR, "docking_animation.gif"),
    )

    # ---- Step 6: Error curves & metrics ----
    print("\n[6/6] Generating error curves & metrics...")
    error_log = sim_result["error_log"]
    if error_log:
        plot_error_curve(
            error_log, sim_result["near_field_start_step"],
            os.path.join(OUTPUT_DIR, "docking_error.png"),
        )
    else:
        print("[!] Warning: No near-field error data (sub-module may not have reached near-field zone)")

    save_metrics(path, sim_result, os.path.join(OUTPUT_DIR, "metrics.json"))

    # ---- Final summary ----
    print("\n" + "=" * 55)
    if sim_result["docking_success"]:
        print("  SIMULATION COMPLETE -- Docking successful!")
    elif sim_result["capture_success"]:
        print("  SIMULATION COMPLETE -- Captured but docking not finalized.")
    else:
        print("  SIMULATION COMPLETE -- Docking not achieved.")
    print(f"  All outputs saved to: {OUTPUT_DIR}/")
    print("=" * 55)


if __name__ == "__main__":
    main()
