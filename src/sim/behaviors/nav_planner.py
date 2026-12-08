"""High-level 2D waypoint & 5-ray LiDAR gap steering planner for biped robot."""

from dataclasses import dataclass
import math
from typing import Optional
import numpy as np

from sim.env.env_config import quat_to_yaw

# 5-Ray angles [m30, m15, 0, p15, p30] matching MuJoCo rangefinder fan
RAY_ANGLES = np.array(
    [-np.pi / 6, -np.pi / 12, 0.0, np.pi / 12, np.pi / 6], dtype=np.float32
)
STAGE3_CMD_MAX_RATE = np.array([1.49, np.inf, 5.95], dtype=np.float32)


def wrap_to_pi(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def smoothstep(start: float, end: float, value: float) -> float:
    """C1-continuous ramp from zero to one over [start, end]."""
    t = float(np.clip((value - start) / max(end - start, 1e-8), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def curriculum_lookahead(lateral_offset: float) -> float:
    """Smoothly shorten Stage 3 lookahead as the robot moves off center."""
    return 0.85 - 0.30 * smoothstep(0.12, 0.32, abs(float(lateral_offset)))


def apply_stage3_lane_command(
    command: np.ndarray, pos_xy: np.ndarray, yaw: float,
    stair_min_x: float, stair_half_w: float, max_wz: float,
) -> np.ndarray:
    """Blend obstacle steering with a smooth center-lane and stair-entry target."""
    x, y = map(float, np.asarray(pos_xy, dtype=np.float32)[:2])
    cmd = np.asarray(command, dtype=np.float32).copy()
    lane_weight = smoothstep(stair_min_x - 0.80, stair_min_x + 0.10, x)
    dx_entry = max(0.35, stair_min_x + 0.20 - x)
    target_yaw = math.atan2(-y, dx_entry)
    yaw_error = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
    cmd[2] = np.clip(float(cmd[2]) + lane_weight * yaw_error, -max_wz, max_wz)

    edge_ramp = smoothstep(stair_half_w - 0.06, stair_half_w, abs(y))
    outward_heading = max(0.0, math.copysign(1.0, y) * math.sin(yaw)) if y else 0.0
    cmd[0] *= 1.0 - edge_ramp * outward_heading
    return cmd


def slew_limit_stage3_command(
    command: np.ndarray, last_command: np.ndarray, control_dt: float,
) -> np.ndarray:
    """Limit Stage 3 forward and yaw command rates at the control timestep."""
    max_delta = STAGE3_CMD_MAX_RATE * float(control_dt)
    delta = np.clip(
        np.asarray(command, dtype=np.float32) - np.asarray(last_command, dtype=np.float32),
        -max_delta, max_delta,
    )
    return (np.asarray(last_command, dtype=np.float32) + delta).astype(np.float32)


@dataclass
class NavPlannerConfig:
    max_vx: float = 0.30
    max_vy: float = 0.06
    max_wz: float = 0.55
    safe_dist: float = 0.45
    stop_dist: float = 0.18
    goal_tol: float = 0.15
    max_range: float = 2.0
    robot_radius: float = 0.14


class LidarWaypointPlanner:
    """Computes [vx_cmd, vy_cmd, wz_cmd] for 2D waypoint navigation with gap steering."""

    def __init__(self, cfg: Optional[NavPlannerConfig] = None):
        self.cfg = cfg or NavPlannerConfig()

    def is_goal_reached(self, pos_xy: np.ndarray, goal_xy: np.ndarray) -> bool:
        """Check if 2D position is within goal_tol radius of target waypoint."""
        diff = np.asarray(goal_xy, dtype=np.float32)[:2] - np.asarray(pos_xy, dtype=np.float32)[:2]
        return bool(float(np.linalg.norm(diff)) <= self.cfg.goal_tol)

    def compute_command(
        self,
        pos_xy: np.ndarray,
        yaw: float,
        goal_xy: np.ndarray,
        lidar_ranges: Optional[np.ndarray] = None,
        continuous_steering: bool = False,
    ) -> np.ndarray:
        """Compute navigation command [vx, vy, wz] towards goal with 5-ray gap steering."""
        if self.is_goal_reached(pos_xy, goal_xy):
            return np.zeros(3, dtype=np.float32)

        p = np.asarray(pos_xy, dtype=np.float32)[:2]
        g = np.asarray(goal_xy, dtype=np.float32)[:2]
        delta = g - p
        dist = float(np.linalg.norm(delta))
        goal_bearing = wrap_to_pi(float(np.arctan2(delta[1], delta[0])) - float(yaw))

        target_steer = goal_bearing
        fwd_clearance = self.cfg.max_range
        all_blocked = False
        ranges = np.full(5, self.cfg.max_range, dtype=np.float32)
        eff_ranges = ranges.copy()

        if lidar_ranges is not None:
            flat_lidar = np.asarray(lidar_ranges, dtype=np.float32).ravel()
            if len(flat_lidar) >= 5:
                # Handle MuJoCo -1 / NaN (no obstacle) and clip to [0, max_range]
                ranges = np.where(np.isnan(flat_lidar[:5]) | (flat_lidar[:5] < 0.0), self.cfg.max_range, flat_lidar[:5])
                ranges = np.clip(ranges, 0.0, self.cfg.max_range)
                fwd_clearance = float(np.min(ranges[1:4]))  # center 3 rays (-15, 0, +15)
                all_blocked = bool(np.all(ranges < self.cfg.safe_dist))
                eff_ranges = ranges.copy()
                if self.cfg.robot_radius > 0.0:
                    for i in range(5):
                        d_i = float(ranges[i])
                        if d_i < self.cfg.safe_dist:
                            half_ang = math.asin(min(1.0, self.cfg.robot_radius / max(d_i, 1e-3)))
                            for j in range(5):
                                if i != j and abs(float(RAY_ANGLES[j] - RAY_ANGLES[i])) <= half_ang:
                                    eff_ranges[j] = min(eff_ranges[j], ranges[i])

        # Velocity scaling: hard stop when blocked ahead or boxed in on all rays
        if all_blocked or (fwd_clearance <= self.cfg.stop_dist and not continuous_steering):
            vx = 0.0
            vy = 0.0
            right_clearance = float(np.min(ranges[:2]))
            left_clearance = float(np.min(ranges[3:]))
            turn_sign = 1.0 if left_clearance >= right_clearance else -1.0
            wz = float(np.clip(turn_sign * self.cfg.max_wz * 0.5, -self.cfg.max_wz, self.cfg.max_wz))
            return np.array([vx, vy, wz], dtype=np.float32)

        if np.any(eff_ranges < self.cfg.safe_dist):
            if np.all(eff_ranges < self.cfg.safe_dist):
                right_clearance = float(np.min(ranges[:2]))
                left_clearance = float(np.min(ranges[3:]))
                target_steer = float(RAY_ANGLES[4] if left_clearance >= right_clearance else RAY_ANGLES[0])
            else:
                # Balance free space vs goal direction; penalize blocked rays (< safe_dist)
                norm_ranges = eff_ranges / max(self.cfg.max_range, 1e-4)
                ang_diffs = np.array([abs(wrap_to_pi(float(a - goal_bearing))) for a in RAY_ANGLES], dtype=np.float32)
                scores = norm_ranges - ang_diffs - 2.0 * (eff_ranges < self.cfg.safe_dist)
                if continuous_steering:
                    weights = np.exp((scores - np.max(scores)) / 0.12)
                    target_steer = float(
                        np.arctan2(np.sum(weights * np.sin(RAY_ANGLES)), np.sum(weights * np.cos(RAY_ANGLES)))
                    )
                else:
                    best_idx = int(np.argmax(scores))
                    target_steer = float(RAY_ANGLES[best_idx])

        eff_fwd_clearance = float(np.min(eff_ranges[1:4]))
        clearance_scale = float(np.clip(eff_fwd_clearance / max(self.cfg.safe_dist, 1e-4), 0.35, 1.0))
        heading_scale = max(0.0, float(np.cos(target_steer)))
        dist_scale = min(1.0, max(0.55, dist))

        vx = float(np.clip(self.cfg.max_vx * clearance_scale * heading_scale * dist_scale, 0.0, self.cfg.max_vx))
        if continuous_steering:
            vx *= smoothstep(0.0, self.cfg.stop_dist, fwd_clearance)
        vy = 0.0  # shortcut: biped forward-walking primary, lateral crab-walk disabled
        wz = float(np.clip(target_steer * 1.5, -self.cfg.max_wz, self.cfg.max_wz))

        return np.array([vx, vy, wz], dtype=np.float32)

    def compute_command_from_quat(
        self,
        pos_xy: np.ndarray,
        quat_wxyz: np.ndarray,
        goal_xy: np.ndarray,
        lidar_ranges: Optional[np.ndarray] = None,
        continuous_steering: bool = False,
    ) -> np.ndarray:
        """Compute navigation command extracting heading yaw from quaternion [w, x, y, z]."""
        yaw = float(quat_to_yaw(quat_wxyz))
        return self.compute_command(pos_xy, yaw, goal_xy, lidar_ranges, continuous_steering=continuous_steering)
