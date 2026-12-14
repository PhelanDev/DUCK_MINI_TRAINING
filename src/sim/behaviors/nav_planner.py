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
RAY_LATERAL_FACTORS = np.abs(np.sin(RAY_ANGLES[:, None] - RAY_ANGLES[None, :]))
STAGE3_CMD_MAX_RATE = np.array([1.49, np.inf, 5.95], dtype=np.float32)


def normalize_lidar_ranges(ranges: np.ndarray, max_range: float) -> np.ndarray:
    """Normalize non-returns and invalid rangefinder sentinels to max range."""
    values = np.asarray(ranges, dtype=np.float32)
    values = np.where(np.isfinite(values) & (values >= 0.0), values, max_range)
    return np.clip(values, 0.0, max_range).astype(np.float32, copy=False)


def wrap_to_pi(angle: float) -> float:
    """Wrap angle in radians to [-pi, pi]."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def smoothstep(start: float, end: float, value: float) -> float:
    """C1-continuous ramp from zero to one over [start, end]."""
    t = float(np.clip((value - start) / max(end - start, 1e-8), 0.0, 1.0))
    return t * t * (3.0 - 2.0 * t)


def _smoothstep_array(start: float, end: float, values: np.ndarray) -> np.ndarray:
    t = np.clip((values - start) / max(end - start, 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def curriculum_lookahead(lateral_offset: float) -> float:
    """Smoothly shorten Stage 3 lookahead as the robot moves off center."""
    return 0.85 - 0.30 * smoothstep(0.12, 0.32, abs(float(lateral_offset)))


def apply_stage3_lane_command(
    command: np.ndarray, pos_xy: np.ndarray, yaw: float,
    stair_min_x: float, stair_half_w: float, max_wz: float,
    lidar_ranges: Optional[np.ndarray] = None,
    fwd_clearance: Optional[float] = None,
    safe_dist: float = 0.45, stop_dist: float = 0.18,
    max_range: float = 2.0,
) -> np.ndarray:
    """Center the stair approach while giving nearby obstacle turns priority."""
    x, y = map(float, np.asarray(pos_xy, dtype=np.float32)[:2])
    cmd = np.asarray(command, dtype=np.float32).copy()
    clearance = float("inf")
    if lidar_ranges is not None:
        ranges = normalize_lidar_ranges(np.asarray(lidar_ranges).ravel()[:5], max_range)
        if ranges.size:
            clearance = float(np.min(ranges))
    if fwd_clearance is not None:
        forward = normalize_lidar_ranges(np.asarray([fwd_clearance]), max_range)
        clearance = min(clearance, float(forward[0]))
    if not np.any(cmd):
        return cmd

    lane_weight = smoothstep(stair_min_x - 1.00, stair_min_x + 0.10, x)
    brake_weight = lane_weight * smoothstep(stop_dist, safe_dist, clearance)
    dx_entry = max(0.35, stair_min_x + 0.20 - x)
    target_yaw = math.atan2(-y, dx_entry)
    yaw_error = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
    avoidance_wz = float(np.clip(cmd[2], -max_wz, max_wz))
    lane_wz = float(np.clip(avoidance_wz + lane_weight * yaw_error, -max_wz, max_wz))
    release_dist = safe_dist + (safe_dist - stop_dist)
    lane_blend = smoothstep(safe_dist, release_dist, clearance)
    cmd[2] = avoidance_wz + lane_blend * (lane_wz - avoidance_wz)

    edge_ramp = smoothstep(stair_half_w - 0.06, stair_half_w, abs(y))
    # Project both velocity commands onto the outward world-Y direction. A
    # slightly inward yaw alone does not guarantee lateral motion is safe.
    outward_sign = math.copysign(1.0, y) if y else 0.0
    outward_x = outward_sign * math.sin(yaw)
    outward_y = outward_sign * math.cos(yaw)
    lateral_motion = float(cmd[0]) * outward_x + float(cmd[1]) * outward_y
    lateral_ratio = lateral_motion / max(abs(float(cmd[0])), 1e-4)
    inward_recovery = smoothstep(0.25, 0.75, -lateral_ratio)
    # Slow near the edge during approach, even before heading turns outward;
    # release this extra braking smoothly once motion is firmly inward.
    approach_brake = 0.65 * brake_weight * (1.0 - inward_recovery)
    edge_brake = max(float(np.clip(lateral_ratio, 0.0, 1.0)), approach_brake)
    cmd[0] *= 1.0 - edge_ramp * edge_brake
    # When braking removes the last forward motion, retain an inward turn if
    # obstacle steering and the goal bearing nearly cancelled each other.
    weak_turn = 1.0 - smoothstep(0.0, 0.5 * max_wz, abs(avoidance_wz))
    recovery = edge_ramp * max(0.0, outward_x) * weak_turn
    cmd[2] += recovery * (lane_wz - cmd[2])
    # Removing inward forward motion can expose outward lateral motion. Cap
    # that drift by projecting the braked command onto the safe velocity plane.
    outward_excess = max(
        0.0,
        float(cmd[0]) * outward_x + float(cmd[1]) * outward_y - max(0.0, lateral_motion),
    )
    cmd[0] -= outward_excess * outward_x
    cmd[1] -= outward_excess * outward_y
    return cmd


def slew_limit_stage3_command(
    command: np.ndarray, last_command: np.ndarray, control_dt: float,
) -> np.ndarray:
    """Limit Stage 3 forward acceleration and yaw rates, allowing immediate deceleration."""
    cmd_arr = np.asarray(command, dtype=np.float32)
    last_arr = np.asarray(last_command, dtype=np.float32)
    max_delta = STAGE3_CMD_MAX_RATE * float(control_dt)
    min_delta = -max_delta.copy()
    if cmd_arr[0] >= 0.0 and last_arr[0] > cmd_arr[0]:
        min_delta[0] = -np.inf
    delta = np.clip(cmd_arr - last_arr, min_delta, max_delta)
    return (last_arr + delta).astype(np.float32)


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

    @classmethod
    def curriculum(cls):
        return cls(safe_dist=0.45, max_vx=0.25, max_wz=0.55, robot_radius=0.14)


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
        escape_hint: float = 0.0,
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
        obstacle_transition = max(1e-4, min(self.cfg.safe_dist, 0.05))
        eff_block = np.zeros(5, dtype=np.float32)

        if lidar_ranges is not None:
            flat_lidar = np.asarray(lidar_ranges, dtype=np.float32).ravel()
            if len(flat_lidar) >= 5:
                ranges = normalize_lidar_ranges(flat_lidar[:5], self.cfg.max_range)
                fwd_clearance = float(np.min(ranges[1:4]))  # center 3 rays (-15, 0, +15)
                all_blocked = bool(np.all(ranges < self.cfg.safe_dist))
                eff_ranges = ranges.copy()
                if continuous_steering and self.cfg.robot_radius > 0.0:
                    # Feather both distance entry and lateral footprint clearance smoothly
                    # so single-ray crossings at safe_dist or lateral boundaries never jump.
                    ray_depth = 1.0 - _smoothstep_array(
                        self.cfg.safe_dist - obstacle_transition, self.cfg.safe_dist, ranges,
                    )
                    proj_fade = 1.0 - _smoothstep_array(
                        self.cfg.safe_dist, self.cfg.safe_dist + obstacle_transition, ranges,
                    )
                    lat_margin = max(0.05, 0.5 * self.cfg.robot_radius)
                    lat_clear = ranges[:, None] * RAY_LATERAL_FACTORS - self.cfg.robot_radius
                    lat_weight = 1.0 - _smoothstep_array(0.0, lat_margin, lat_clear)
                    block_matrix = ray_depth[:, None] * lat_weight
                    geom_weight = proj_fade[:, None] * lat_weight
                    eff_block = np.max(block_matrix, axis=0)
                    projected = ranges[None, :] - geom_weight * np.maximum(0.0, ranges[None, :] - ranges[:, None])
                    eff_ranges = np.min(projected, axis=0)
                elif continuous_steering:
                    eff_block = 1.0 - _smoothstep_array(
                        self.cfg.safe_dist - obstacle_transition, self.cfg.safe_dist, ranges,
                    )
                elif self.cfg.robot_radius > 0.0:
                    for i in range(5):
                        d_i = float(ranges[i])
                        if d_i < self.cfg.safe_dist:
                            half_ang = math.asin(min(1.0, self.cfg.robot_radius / max(d_i, 1e-3)))
                            for j in range(5):
                                if i != j and abs(float(RAY_ANGLES[j] - RAY_ANGLES[i])) <= half_ang:
                                    eff_ranges[j] = min(eff_ranges[j], ranges[i])

        if continuous_steering:
            safe = float(np.float32(self.cfg.safe_dist))
            stop = float(np.float32(self.cfg.stop_dist))
            open_fraction = smoothstep(safe, safe + obstacle_transition, float(np.max(ranges)))
            stop_fraction = smoothstep(stop, stop + obstacle_transition, fwd_clearance)
            forward_open = stop_fraction * open_fraction

            obstacle_strength = max(float(np.max(eff_block)), 1.0 - forward_open)
            escape_strength = max(float(np.min(eff_block)), 1.0 - forward_open)

            norm_ranges = eff_ranges / max(self.cfg.max_range, 1e-4)
            ang_diffs = np.array(
                [abs(wrap_to_pi(float(a - goal_bearing))) for a in RAY_ANGLES],
                dtype=np.float32,
            )
            scores = norm_ranges - ang_diffs - 2.0 * eff_block
            weights = np.exp((scores - np.max(scores)) / 0.12)
            obstacle_steer = float(
                np.arctan2(
                    np.sum(weights * np.sin(RAY_ANGLES)),
                    np.sum(weights * np.cos(RAY_ANGLES)),
                )
            )
            # Pick a committed escape direction (+/-30 deg) without passing through
            # zero yaw or flipping across +/-pi branch cuts.
            right, left = ranges[:2], ranges[3:]
            side_gap = (float(left.min()) + 0.25 * float(left.max())) - (
                float(right.min()) + 0.25 * float(right.max())
            )
            if abs(side_gap) > 1e-6:
                escape_sign = math.copysign(1.0, side_gap)
            elif 1e-3 < abs(goal_bearing) < np.pi - 1e-3:
                escape_sign = math.copysign(1.0, goal_bearing)
            else:
                escape_sign = 1.0
            # Prefer the previous escape target for millimetre-scale noise.
            # Fade that preference continuously as a real opening appears.
            if abs(escape_hint) > 1e-6:
                prior = math.copysign(1.0, escape_hint)
                confidence = smoothstep(0.0, self.cfg.max_wz * 0.25, abs(escape_hint))
                keep = confidence * (1.0 - smoothstep(0.003, 0.017, abs(side_gap)))
                escape_sign += keep * (prior - escape_sign)
            escape_steer = float(RAY_ANGLES[4]) * escape_sign
            obstacle_steer = obstacle_steer + escape_strength * (escape_steer - obstacle_steer)
            target_steer = (1.0 - obstacle_strength) * goal_bearing + obstacle_strength * obstacle_steer

        # Preserve the discrete escape command for the non-continuous planner.
        if not continuous_steering and (
            all_blocked or fwd_clearance <= self.cfg.stop_dist
        ):
            vx = 0.0
            vy = 0.0
            right_clearance = float(np.min(ranges[:2]))
            left_clearance = float(np.min(ranges[3:]))
            turn_sign = 1.0 if left_clearance >= right_clearance else -1.0
            wz = float(np.clip(turn_sign * self.cfg.max_wz * 0.5, -self.cfg.max_wz, self.cfg.max_wz))
            return np.array([vx, vy, wz], dtype=np.float32)

        if not continuous_steering and np.any(eff_ranges < self.cfg.safe_dist):
            if np.all(eff_ranges < self.cfg.safe_dist):
                right_clearance = float(np.min(ranges[:2]))
                left_clearance = float(np.min(ranges[3:]))
                target_steer = float(RAY_ANGLES[4] if left_clearance >= right_clearance else RAY_ANGLES[0])
            else:
                # Keep the discrete planner's established obstacle scoring.
                norm_ranges = eff_ranges / max(self.cfg.max_range, 1e-4)
                ang_diffs = np.array([abs(wrap_to_pi(float(a - goal_bearing))) for a in RAY_ANGLES], dtype=np.float32)
                scores = norm_ranges - ang_diffs - 2.0 * (eff_ranges < self.cfg.safe_dist)
                best_idx = int(np.argmax(scores))
                target_steer = float(RAY_ANGLES[best_idx])

        eff_fwd_clearance = float(np.min(eff_ranges[1:4]))
        clearance_scale = float(np.clip(eff_fwd_clearance / max(self.cfg.safe_dist, 1e-4), 0.35, 1.0))
        heading_scale = max(0.0, float(np.cos(target_steer)))
        dist_scale = min(1.0, max(0.55, dist))

        vx = float(np.clip(self.cfg.max_vx * clearance_scale * heading_scale * dist_scale, 0.0, self.cfg.max_vx))
        if continuous_steering:
            vx *= forward_open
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
        escape_hint: float = 0.0,
    ) -> np.ndarray:
        """Compute navigation command extracting heading yaw from quaternion [w, x, y, z]."""
        yaw = float(quat_to_yaw(quat_wxyz))
        return self.compute_command(
            pos_xy, yaw, goal_xy, lidar_ranges,
            continuous_steering=continuous_steering, escape_hint=escape_hint,
        )
