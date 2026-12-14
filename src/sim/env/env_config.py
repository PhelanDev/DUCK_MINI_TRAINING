"""Reinforcement Learning Environment Configuration for MicroDuck 8-DOF (MG996R).

This module defines observation/action space dimensions, joint boundaries,
observation serialization, action scaling, velocity rate limiting,
and balanced reward calculations for bipedal locomotion.
"""

from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np

from robot.robot_spec import BASE_HEIGHT_M, JOINT_ORDER, NUM_ACTIONS, NUM_OBSERVATIONS, TOTAL_MASS_KG


class EmotionState(IntEnum):
    """10-state emotion model for MicroDuck 8-DOF head expressions."""

    NEUTRAL = 0
    HAPPY = 1
    SAD = 2
    ANGRY = 3
    SCARED = 4
    CURIOUS = 5
    SURPRISED = 6
    SLEEPY = 7
    PLAYFUL = 8
    PROUD = 9


class LocomotionMode(IntEnum):
    """Locomotion operational mode for MicroDuck 8-DOF."""

    WALK = 0
    SIT = 1
    LIE = 2


TARGET_SIT_HEIGHT: float = 0.120
TARGET_LIE_HEIGHT: float = 0.065

# Nominal sitting joint angles: (head_yaw, head_pitch, l_hip_roll, l_hip_pitch, l_knee_pitch, r_hip_roll, r_hip_pitch, r_knee_pitch)
SIT_NOMINAL_QPOS: np.ndarray = np.array(
    [0.0, 0.0, 0.0, 0.70, 1.35, 0.0, 0.70, 1.35],
    dtype=np.float32,
)

# Nominal lying joint angles: (head_yaw, head_pitch, l_hip_roll, l_hip_pitch, l_knee_pitch, r_hip_roll, r_hip_pitch, r_knee_pitch)
LIE_NOMINAL_QPOS: np.ndarray = np.array(
    [0.0, 0.0, 0.0, -0.65, 0.05, 0.0, -0.65, 0.05],
    dtype=np.float32,
)


NUM_EMOTIONS: int = 10

# Target (head_yaw, head_pitch) in radians for each expressive emotion state
EMOTION_TARGET_HEAD_POS: Dict[Union[EmotionState, int], Tuple[float, float]] = {
    EmotionState.NEUTRAL: (0.0, 0.0),
    EmotionState.HAPPY: (0.0, 0.25),
    EmotionState.SAD: (0.0, -0.30),
    EmotionState.ANGRY: (0.0, -0.15),
    EmotionState.SCARED: (0.0, 0.45),
    EmotionState.CURIOUS: (0.40, 0.10),
    EmotionState.SURPRISED: (0.0, 0.60),
    EmotionState.SLEEPY: (0.0, -0.40),
    EmotionState.PLAYFUL: (-0.35, 0.20),
    EmotionState.PROUD: (0.0, 0.35),
}

# Pre-computed lookup array for fast vectorized reward computations: shape (10, 2)
EMOTION_TARGET_HEAD_ARRAY: np.ndarray = np.array(
    [EMOTION_TARGET_HEAD_POS[EmotionState(i)] for i in range(NUM_EMOTIONS)],
    dtype=np.float32,
)


def get_emotion_one_hot(state: Union[EmotionState, int]) -> np.ndarray:
    """Generate 10-dimensional one-hot vector for given emotion state."""
    idx = int(state)
    if not (0 <= idx < NUM_EMOTIONS):
        raise ValueError(f"Emotion state index {idx} out of range [0, {NUM_EMOTIONS - 1}]")
    one_hot = np.zeros(NUM_EMOTIONS, dtype=np.float32)
    one_hot[idx] = 1.0
    return one_hot


@dataclass
class MicroDuck8DoFConfig:
    """Configuration dataclass for MicroDuck 8-DOF robot."""

    STACK_NAME: str = "cyberduck_v2"
    TARGET_MASS: float = TOTAL_MASS_KG
    POLICY_DTYPE: str = "float32"
    RANDOMIZE_HARDWARE_VARIANTS: bool = False
    TORSO_MASS_RANDOMIZATION_KG: float = 0.08
    TORSO_COM_RANDOMIZATION_M: float = 0.006

    OBS_DIM: int = NUM_OBSERVATIONS
    ACTION_DIM: int = NUM_ACTIONS
    LIDAR_RAYS: int = 0
    LIDAR_MIN_RANGE: float = 0.05

    JOINT_NAMES: List[str] = field(
        default_factory=lambda: list(JOINT_ORDER)
    )

    # Physical limits for MG996R servo joints (radians)
    JOINT_LIMITS: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "head_yaw": (-1.57, 1.57),
            "head_pitch": (-0.52, 0.78),
            "left_hip_roll": (-0.44, 0.44),
            "left_hip_pitch": (-0.87, 0.87),
            "left_knee_pitch": (0.0, 1.48),
            "right_hip_roll": (-0.44, 0.44),
            "right_hip_pitch": (-0.87, 0.87),
            "right_knee_pitch": (0.0, 1.48),
        }
    )

    # Walking-specific joint limits for stable gait (prevents over-extension)
    WALK_JOINT_LIMITS: Dict[str, Tuple[float, float]] = field(
        default_factory=lambda: {
            "head_yaw": (-1.57, 1.57),
            "head_pitch": (-0.52, 0.78),
            "left_hip_roll": (-0.38, 0.38),
            "left_hip_pitch": (-0.70, 0.50),
            "left_knee_pitch": (0.0, 0.90),
            "right_hip_roll": (-0.38, 0.38),
            "right_hip_pitch": (-0.70, 0.50),
            "right_knee_pitch": (0.0, 0.90),
        }
    )

    # Nominal standing joint angles (radians) for natural balanced posture
    # Note: MicroDuck 8-DOF has no active ankles; foot is fixed perpendicular to shin.
    # Therefore hip_pitch + knee_pitch MUST equal 0.0 (-0.15 + 0.15 = 0.0) so feet rest perfectly flat on floor!
    NOMINAL_JOINT_POS: Dict[str, float] = field(
        default_factory=lambda: {
            "head_yaw": 0.0,
            "head_pitch": 0.0,
            "left_hip_roll": 0.0,
            "left_hip_pitch": -0.15,
            "left_knee_pitch": 0.15,
            "right_hip_roll": 0.0,
            "right_hip_pitch": -0.15,
            "right_knee_pitch": 0.15,
        }
    )

    # MG996R specifications
    TORQUE_LIMIT: float = 1.0  # N.m (stall torque rating)
    MAX_VELOCITY: float = 6.0  # rad/s (~344 deg/s)
    DEFAULT_DT: float = 0.02  # 50 Hz control loop frequency

    # PD controller gains for simulated MG996R position servos
    KP: float = 13.5  # Joint position proportional gain (N*m/rad)
    KD: float = 0.9  # Joint velocity derivative gain (N*m*s/rad)

    # Obstacle avoidance parameters
    OBSTACLE_THRESHOLD: float = 0.35  # meters
    LIDAR_MAX_RANGE: float = 2.0  # meters

    # Residual action scaling (radians) per joint around nominal standing pose
    RESIDUAL_ACTION_SCALE: Dict[str, float] = field(
        default_factory=lambda: {
            "head_yaw": 0.15,
            "head_pitch": 0.15,
            "left_hip_roll": 0.38,
            "left_hip_pitch": 0.72,
            "left_knee_pitch": 0.72,
            "right_hip_roll": 0.38,
            "right_hip_pitch": 0.72,
            "right_knee_pitch": 0.72,
        }
    )

    # Balanced reward weights
    REWARD_WEIGHTS: Dict[str, float] = field(
        default_factory=lambda: {
            # Keep commanded-speed progress worth more than a slower, prettier gait.
            "tracking_lin_vel": 12.0,
            # Following slalom steering must beat the cmd_x + 0.05 speed margin.
            "tracking_ang_vel": 4.0,
            "upright": 1.5,
            "orientation_penalty": -2.0,
            "ang_vel_xy_penalty": -0.05,
            "head_pos_penalty": -1.0,
            "torque_penalty": -0.001,
            "joint_vel_penalty": -0.004,
            "joint_acc_penalty": -0.01,
            "action_rate_penalty": -0.10,
            "foot_slip_penalty": -2.5,
            "foot_flatness_penalty": -4.0,
            "backward_vel_penalty": -2.0,
            "foot_contact": 1.0,
            "double_support_penalty": -1.2,
            "obstacle_avoidance": 0.2,
            "corridor_clearance": 0.4,
            "sigma_obs": 0.3,
            "foot_clearance": 100.0,
            "target_foot_height": 0.022,
            "foot_lift_reward": 8.0,
            # Keep Stage 3 tracking below the stair-progress margin, while
            # retaining the clearance incentive needed to learn the 10mm riser.
            "stage3_tracking_lin_vel": 3.0,
            "stage3_tracking_ang_vel": 1.5,
            "stage3_foot_lift_reward": 8.0,
            "stage3_stair_flatness_scale": 0.25,
            "stage3_fall_penalty": -30.0,
            "stumble": 1.5,
            "w_centering": 1.5,
            "stair_ascent": 1.5,
            "alive_bonus": 0.05,
            "fall_penalty": -15.0,
            # Replace the walking rewards disabled by the goal's stop command.
            "goal_hold_reward": 24.0,
            "goal_reached_bonus": 100.0,
            "miss_goal_penalty": -15.0,
            # Offset the stronger yaw reward at the 0.10s standstill dwell gate.
            "standstill_penalty": -0.75,
            "stage3_pivot_penalty": -4.0,
            "feet_air_time": 4.0,
            "emotion_tracking": 0.5,
            "sitting_pose": 2.0,
            "lying_pose": 2.0,
            "joint_limit_penalty": -0.2,
            "heading_penalty": -2.0,
            "leg_pose_penalty": -0.10,
            "gait_sync": 1.2,
            "gait_imitation": 0.40,
            "forward_progress": 40.0,
            "head_ema_penalty": -0.5,
            "action_over_limit_penalty": -0.2,
        }
    )

    def __post_init__(self):
        self.low_limits = np.array(
            [self.JOINT_LIMITS[name][0] for name in self.JOINT_NAMES],
            dtype=np.float32,
        )
        self.high_limits = np.array(
            [self.JOINT_LIMITS[name][1] for name in self.JOINT_NAMES],
            dtype=np.float32,
        )
        self.walk_low_limits = np.array(
            [self.WALK_JOINT_LIMITS[name][0] for name in self.JOINT_NAMES],
            dtype=np.float32,
        )
        self.walk_high_limits = np.array(
            [self.WALK_JOINT_LIMITS[name][1] for name in self.JOINT_NAMES],
            dtype=np.float32,
        )
        self.nominal_qpos = np.array(
            [self.NOMINAL_JOINT_POS.get(name, 0.0) for name in self.JOINT_NAMES],
            dtype=np.float32,
        )
        self.action_scales = np.array(
            [self.RESIDUAL_ACTION_SCALE[name] for name in self.JOINT_NAMES],
            dtype=np.float32,
        )


# Module-level cached configuration for high-frequency simulation steps
_DEFAULT_CFG = MicroDuck8DoFConfig()

DEFAULT_ACTION_SCALES: np.ndarray = _DEFAULT_CFG.action_scales

# Global physical joint limit bounds (8, 2): column 0 = lower bound, column 1 = upper bound
JOINT_LIMITS: np.ndarray = np.stack(
    [_DEFAULT_CFG.low_limits, _DEFAULT_CFG.high_limits], axis=-1
).astype(np.float32)

# Global walking joint limit bounds (8, 2)
WALK_JOINT_LIMITS: np.ndarray = np.stack(
    [_DEFAULT_CFG.walk_low_limits, _DEFAULT_CFG.walk_high_limits], axis=-1
).astype(np.float32)

DEFAULT_NOMINAL_JOINT_POS: Dict[str, float] = {
    "head_yaw": 0.0,
    "head_pitch": 0.0,
    "left_hip_roll": 0.0,
    "left_hip_pitch": -0.15,
    "left_knee_pitch": 0.15,
    "right_hip_roll": 0.0,
    "right_hip_pitch": -0.15,
    "right_knee_pitch": 0.15,
}

DEFAULT_NOMINAL_QPOS: np.ndarray = _DEFAULT_CFG.nominal_qpos


def compute_observations(
    base_ang_vel: np.ndarray,
    proj_grav: np.ndarray,
    commands: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    last_actions: np.ndarray,
    foot_contact: np.ndarray,
    lidar_ranges: Optional[np.ndarray] = None,
    emotion_one_hot: Optional[np.ndarray] = None,
    phase_clock: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Pack raw state tensors into observation vector (37-dim nominal, 42-dim with 5-ray LiDAR, 47-dim or 52-dim with emotions).

    Dimensions:
    - Base angular velocity (3)
    - Projected gravity vector (3)
    - Velocity commands [vx, vy, wz] (3)
    - Joint positions (8)
    - Joint velocities (8)
    - Previous actions (8)
    - Feet contact sensors (4) [or feet contact (2) + phase_clock [sin, cos] (2) when phase_clock is provided]
    - Optional LiDAR rangefinder rays (5)
    - Optional Emotion state one-hot vector (10)
    Total = 37, 42, 47, or 52 dims.
    """
    fc_arr = np.asarray(foot_contact, dtype=np.float32).ravel().copy()
    if phase_clock is not None:
        p_arr = np.asarray(phase_clock, dtype=np.float32).ravel()
        if fc_arr.shape[0] >= 4:
            fc_arr[2:4] = p_arr[:2]
        elif fc_arr.shape[0] == 2:
            fc_arr = np.concatenate([fc_arr, p_arr[:2]], axis=0)

    parts = [
        np.asarray(base_ang_vel, dtype=np.float32).ravel(),
        np.asarray(proj_grav, dtype=np.float32).ravel(),
        np.asarray(commands, dtype=np.float32).ravel(),
        np.asarray(joint_pos, dtype=np.float32).ravel(),
        np.asarray(joint_vel, dtype=np.float32).ravel(),
        np.asarray(last_actions, dtype=np.float32).ravel(),
        fc_arr,
    ]
    if lidar_ranges is not None:
        parts.append(np.asarray(lidar_ranges, dtype=np.float32).ravel())
    if emotion_one_hot is not None:
        emo_arr = np.asarray(emotion_one_hot, dtype=np.float32).ravel()
        assert emo_arr.shape == (NUM_EMOTIONS,), f"Expected emotion_one_hot shape ({NUM_EMOTIONS},), got {emo_arr.shape}"
        parts.append(emo_arr)

    obs = np.concatenate(parts, axis=-1).astype(np.float32)

    expected_dim = 37 + (5 if lidar_ranges is not None else 0) + (NUM_EMOTIONS if emotion_one_hot is not None else 0)
    assert obs.shape == (expected_dim,), f"Expected observation shape ({expected_dim},), got {obs.shape}"
    return obs


def scale_actions(
    raw_actions: np.ndarray,
    cfg: Optional[MicroDuck8DoFConfig] = None,
    nominal_centered: bool = False,
    walk_clamp: bool = False,
) -> np.ndarray:
    """Scale raw normalized actions [-1, 1] into physical joint target angles.

    If nominal_centered=True, action 0.0 corresponds to nominal_qpos.
    If nominal_centered=False (default), linear mapping: -1.0 -> low_limit, +1.0 -> high_limit.
    Safely clips outputs to respect the hardware limits of each MG996R joint.
    If walk_clamp=True, outputs are clamped to WALK_JOINT_LIMITS.
    """
    if cfg is None:
        cfg = _DEFAULT_CFG

    actions = np.asarray(raw_actions, dtype=np.float32)
    clipped_actions = np.clip(actions, -1.0, 1.0)

    if not nominal_centered:
        # Linear mapping: raw -1.0 -> low_limit, +1.0 -> high_limit
        scaled = cfg.low_limits + (clipped_actions + 1.0) * 0.5 * (
            cfg.high_limits - cfg.low_limits
        )
    else:
        scaled = cfg.nominal_qpos + clipped_actions * cfg.action_scales
    low = cfg.walk_low_limits if walk_clamp else cfg.low_limits
    high = cfg.walk_high_limits if walk_clamp else cfg.high_limits
    return np.clip(scaled, low, high).astype(np.float32)


def unscale_actions(
    targets: np.ndarray,
    cfg: Optional[MicroDuck8DoFConfig] = None,
    nominal_centered: bool = False,
) -> np.ndarray:
    """Exact inverse of scale_actions: maps physical joint target angles back to [-1, 1].

    If nominal_centered=True, nominal_qpos maps to 0.0.
    If nominal_centered=False (default), low_limit -> -1.0, high_limit -> +1.0.
    Safely clips outputs to [-1.0, 1.0].
    """
    if cfg is None:
        cfg = _DEFAULT_CFG

    t = np.asarray(targets, dtype=np.float32)
    if not nominal_centered:
        span = np.maximum(cfg.high_limits - cfg.low_limits, 1e-6)
        raw = 2.0 * (t - cfg.low_limits) / span - 1.0
    else:
        raw = (t - cfg.nominal_qpos) / np.maximum(cfg.action_scales, 1e-6)
    return np.clip(raw, -1.0, 1.0).astype(np.float32)


def clip_action_rates(
    current_targets: np.ndarray,
    last_targets: np.ndarray,
    dt: float = 0.02,
    max_velocity: float = 6.0,
) -> np.ndarray:
    """Limit rate of angle target change to prevent exceeding max servo velocity.

    max_delta = max_velocity * dt.
    """
    current = np.asarray(current_targets, dtype=np.float32)
    last = np.asarray(last_targets, dtype=np.float32)

    max_delta = float(max_velocity * dt)
    delta = np.clip(current - last, -max_delta, max_delta)
    return (last + delta).astype(np.float32)


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate 3D vector v from World Frame into Body Frame using quaternion q = [w, x, y, z].

    Supports both single vector/quaternion (shape (3,) / (4,)) and
    batched arrays (shape (N, 3) / (N, 4)).
    """
    q_arr = np.asarray(q, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)

    # Conjugate quaternion: q_inv = [w, -x, -y, -z]
    qw = q_arr[..., 0:1]
    qv = -q_arr[..., 1:4]

    # t = 2 * (qv x v)
    t = 2.0 * np.cross(qv, v_arr)
    # v_body = v + qw * t + (qv x t)
    return (v_arr + qw * t + np.cross(qv, t)).astype(np.float32)


def quat_to_yaw(q: np.ndarray) -> np.ndarray:
    """Extract heading yaw angle (radians in [-pi, pi]) from quaternion q = [w, x, y, z].

    Supports single quaternion (shape (4,)) or batched array (shape (..., 4)).
    """
    q_arr = np.asarray(q, dtype=np.float32)
    w = q_arr[..., 0]
    x = q_arr[..., 1]
    y = q_arr[..., 2]
    z = q_arr[..., 3]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return np.arctan2(siny_cosp, cosy_cosp).astype(np.float32)


def compute_gait_phase(
    episode_steps: Union[int, float, np.ndarray],
    dt_control: float = 0.02,
    period: float = 0.8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute gait phase in [0, 1) and (clock_sin, clock_cos) for period T=0.8s (1.25 Hz)."""
    steps = np.asarray(episode_steps, dtype=np.float32)
    phase = np.mod(steps * float(dt_control) / float(period), 1.0).astype(np.float32)
    two_pi_phase = 2.0 * np.pi * phase
    clock_sin = np.sin(two_pi_phase).astype(np.float32)
    clock_cos = np.cos(two_pi_phase).astype(np.float32)
    return phase, clock_sin, clock_cos


def compute_reference_gait_targets(
    clock_sin: Union[float, np.ndarray],
    clock_cos: Union[float, np.ndarray],
    roll_amp: float = 0.18,
    pitch_amp: float = 0.12,
    knee_amp: float = 0.52,
) -> np.ndarray:
    """Compute phase-locked 8D reference joint targets synchronized with gait_sync."""
    c_sin = np.asarray(clock_sin, dtype=np.float32)
    c_cos = np.asarray(clock_cos, dtype=np.float32)
    is_scalar = (c_sin.ndim == 0) and (c_cos.ndim == 0)
    s_b, c_b = np.broadcast_arrays(c_sin, c_cos)
    s = np.atleast_1d(s_b).astype(np.float32)
    c = np.atleast_1d(c_b).astype(np.float32)

    l_lift = np.square(np.maximum(0.0, s))
    r_lift = np.square(np.maximum(0.0, -s))
    stance_roll = float(roll_amp)
    swing_roll = 0.5 * stance_roll
    l_roll = swing_roll * l_lift + stance_roll * r_lift
    r_roll = -stance_roll * l_lift - swing_roll * r_lift
    l_pitch = -0.15 - float(knee_amp) * l_lift + float(pitch_amp) * c
    r_pitch = -0.15 - float(knee_amp) * r_lift - float(pitch_amp) * c
    l_knee = 0.15 + float(knee_amp) * l_lift
    r_knee = 0.15 + float(knee_amp) * r_lift
    head_yaw = 0.05 * s
    head_pitch = np.full_like(s, 0.02, dtype=np.float32)

    targets = np.stack(
        [head_yaw, head_pitch, l_roll, l_pitch, l_knee, r_roll, r_pitch, r_knee],
        axis=-1,
    )
    clamped = np.clip(targets, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]).astype(np.float32)
    return clamped[0] if is_scalar else clamped


def compute_slewed_posture_target(
    alpha: Union[float, np.ndarray],
    mode: Union[int, np.ndarray, LocomotionMode],
    start_z: float = BASE_HEIGHT_M,
) -> Tuple[np.ndarray, Union[float, np.ndarray]]:
    """Interpolate target joint angles and torso height between standing and SIT/LIE posture."""
    a_arr = np.asarray(alpha, dtype=np.float32)
    m_arr = np.asarray(mode, dtype=np.int32)
    is_scalar = (a_arr.ndim == 0) and (m_arr.ndim == 0)
    a_b, m_b = np.broadcast_arrays(a_arr, m_arr)
    blend = np.clip(np.atleast_1d(a_b), 0.0, 1.0).astype(np.float32)
    modes = np.atleast_1d(m_b)

    tgt_q = np.broadcast_to(DEFAULT_NOMINAL_QPOS, (modes.shape[0], 8)).copy()
    tgt_z = np.full(modes.shape[0], float(start_z), dtype=np.float32)
    sit_mask = (modes == int(LocomotionMode.SIT))
    lie_mask = (modes == int(LocomotionMode.LIE))
    if np.any(sit_mask):
        tgt_q[sit_mask] = SIT_NOMINAL_QPOS
        tgt_z[sit_mask] = float(TARGET_SIT_HEIGHT)
    if np.any(lie_mask):
        tgt_q[lie_mask] = LIE_NOMINAL_QPOS
        tgt_z[lie_mask] = float(TARGET_LIE_HEIGHT)

    q_out = ((1.0 - blend[:, None]) * DEFAULT_NOMINAL_QPOS[None, :] + blend[:, None] * tgt_q).astype(np.float32)
    z_out = ((1.0 - blend) * float(start_z) + blend * tgt_z).astype(np.float32)
    if is_scalar:
        return q_out[0], float(z_out[0])
    return q_out, z_out


def compute_action_over_limit_penalty(
    raw_actions: np.ndarray,
    limit_threshold: float = 0.95,
) -> Union[float, np.ndarray]:
    """Penalize raw normalized actions whose magnitude exceeds limit_threshold."""
    act = np.asarray(raw_actions, dtype=np.float32)
    excess = np.maximum(0.0, np.abs(act) - float(limit_threshold))
    pen = np.sum(np.square(excess), axis=-1)
    return float(pen) if act.ndim <= 1 else pen.astype(np.float32)


def compute_battery_sag_torque_limit(
    torques: np.ndarray,
    v_in: Union[float, np.ndarray],
    k_drop: Union[float, np.ndarray],
    nominal_torque_limit: float = 1.0,
    v_nominal: float = 7.4,
    v_min: float = 5.0,
) -> Union[float, np.ndarray]:
    """Compute effective actuator torque ceiling under load-dependent battery voltage sag."""
    t_arr = np.asarray(torques, dtype=np.float32)
    load = np.sum(np.abs(t_arr), axis=-1)
    v_eff = np.maximum(float(v_min), np.asarray(v_in, dtype=np.float32) - np.asarray(k_drop, dtype=np.float32) * load)
    limit = float(nominal_torque_limit) * np.minimum(1.0, v_eff / float(v_nominal))
    return float(limit) if t_arr.ndim <= 1 else limit.astype(np.float32)


def small_angle_rotation_matrix(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Compute 3x3 Rodrigues rotation matrix for fixed per-episode IMU mounting misalignment."""
    u = np.asarray(axis, dtype=np.float32).ravel()[:3]
    norm = float(np.linalg.norm(u))
    theta = float(angle_rad)
    if norm < 1e-8 or abs(theta) < 1e-12:
        return np.eye(3, dtype=np.float32)
    u = u / norm
    K = np.array(
        [[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]],
        dtype=np.float32,
    )
    return (np.eye(3, dtype=np.float32) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)).astype(np.float32)


def ang_vel_mask(d_min: Union[float, np.ndarray]) -> np.ndarray:
    """Mask tracking_ang_vel when close to obstacles to allow robot to turn away freely.

    mask = clip((d_min - 0.25) / (0.55 - 0.25), 0.1, 1.0)
    """
    d = np.asarray(d_min, dtype=np.float32)
    return np.clip((d - 0.25) / (0.55 - 0.25), 0.1, 1.0).astype(np.float32)


def avoid_vel_penalty(
    d_min: Union[float, np.ndarray],
    d_min_dot: Union[float, np.ndarray],
    sigma_obs: float = 0.3,
) -> np.ndarray:
    """Penalize approaching obstacles with velocity towards them.

    avoid_vel_penalty = -max(0, -d_min_dot) * exp(-d_min / sigma_obs)
    """
    d = np.asarray(d_min, dtype=np.float32)
    d_dot = np.asarray(d_min_dot, dtype=np.float32)
    approach_speed = np.maximum(0.0, -d_dot)
    penalty = -approach_speed * np.exp(-d / sigma_obs)
    return penalty.astype(np.float32)


def corridor_clearance_reward(
    lidar_ranges: np.ndarray,
    max_range: float = 2.0,
    activation_dist: float = 1.2,
) -> Union[float, np.ndarray]:
    """Compute corridor clearance reward from 5-ray LiDAR.

    Awards higher reward when robot is centered between left/right obstacles and has
    an open corridor ahead. Active only when closest detected obstacle is within activation_dist.

    Args:
        lidar_ranges: Array of LiDAR ray distances, shape (..., 5) or (5,)
        max_range: Maximum ray distance for normalizing forward clearance (default 2.0m)
        activation_dist: Activation threshold distance (default 1.2m)

    Returns:
        Reward in [0, 1]: float if 1D array, np.ndarray (float32) if batched.
    """
    ranges = np.asarray(lidar_ranges, dtype=np.float32)
    is_batch = ranges.ndim > 1

    if ranges.size == 0 or ranges.shape[-1] < 5:
        if is_batch:
            return np.zeros(ranges.shape[:-1], dtype=np.float32)
        return 0.0

    d_min = np.min(ranges, axis=-1)
    active = d_min < activation_dist
    right = np.min(ranges[..., :2], axis=-1)
    center = ranges[..., 2]
    left = np.min(ranges[..., 3:5], axis=-1)

    symmetry = np.clip(1.0 - np.abs(left - right) / np.maximum(left + right, 1e-3), 0.0, 1.0)
    forward_opening = np.clip(center / float(max_range), 0.0, 1.0)
    rew = np.where(active, forward_opening * symmetry, 0.0)

    if not is_batch:
        return float(rew)
    return rew.astype(np.float32)


def compute_foot_clearance_and_stumble(
    foot_z: np.ndarray,
    foot_vel_xy: np.ndarray,
    foot_contact_forces: np.ndarray,
    target_height: float = 0.06,
) -> Tuple[Union[float, np.ndarray], Union[float, np.ndarray]]:
    """Compute foot clearance reward (ETH style) and stumble penalty.

    Args:
        foot_z: Height of feet [left, right], shape (..., 2)
        foot_vel_xy: Horizontal velocity of feet, shape (..., 2, 2)
        foot_contact_forces: 3D contact forces [Fx, Fy, Fz], shape (..., 2, 3)
        target_height: Desired swing apex height (m), default 0.06

    Returns:
        rew_clearance: Clearance reward (<= 0, penalizes low swing foot height), shape (...)
        pen_stumble: Stumble penalty (<= 0, penalizes excessive lateral impact force), shape (...)
    """
    z = np.asarray(foot_z, dtype=np.float32)
    vel = np.asarray(foot_vel_xy, dtype=np.float32)
    forces = np.asarray(foot_contact_forces, dtype=np.float32)

    is_batch = z.ndim > 1

    # Normal contact force magnitude along Z
    fz = np.abs(forces[..., 2])
    is_swing = (fz < 1.0).astype(np.float32)

    # Foot horizontal speed clipped at 1.0 m/s
    vel_xy_norm = np.clip(np.linalg.norm(vel, axis=-1), 0.0, 1.0)

    # ETH clearance penalty: - sum_feet (z - target_height)^2 * sqrt(||v_xy||) * is_swing
    height_err_sq = np.square(z - target_height)
    rew_clearance = -np.sum(height_err_sq * np.sqrt(vel_xy_norm) * is_swing, axis=-1)

    # Stumble detection: lateral impact force f_xy > 2 * |f_z| AND f_xy > 2.0 N
    f_xy = np.linalg.norm(forces[..., :2], axis=-1)
    stumble_mask = (f_xy > 2.0 * fz) & (f_xy > 2.0)
    pen_stumble = -np.sum(stumble_mask.astype(np.float32), axis=-1)

    if not is_batch:
        return float(rew_clearance), float(pen_stumble)
    return rew_clearance.astype(np.float32), pen_stumble.astype(np.float32)


def compute_foot_flatness_penalty(
    foot_pitch: np.ndarray,
    in_contact: np.ndarray,
    tol_rad: float = 0.035,
    heel_scale: float = 1.5,
    quad_scale: float = 3.0,
    swing_scale: float = 0.20,
) -> Union[float, np.ndarray]:
    """Penalize tilted feet outside a deadband, with extra weight on heel walking."""
    pitch = np.asarray(foot_pitch, dtype=np.float32)
    heel_excess = np.maximum(np.float32(0.0), -pitch - np.float32(tol_rad))
    toe_excess = np.maximum(np.float32(0.0), pitch - np.float32(tol_rad))
    per_foot = np.float32(heel_scale) * (
        heel_excess + np.float32(quad_scale) * np.square(heel_excess)
    ) + (toe_excess + np.float32(quad_scale) * np.square(toe_excess))
    contact_w = np.where(np.asarray(in_contact, dtype=bool), np.float32(1.0), np.float32(swing_scale))
    if pitch.ndim <= 1:
        return float(np.sum(per_foot * contact_w, axis=-1))
    return np.sum(per_foot * contact_w, axis=-1).astype(np.float32)


# Only strengthen speed matching above the 30 mm/s creep gate. With a settled
# 0.2125 m/s command, 4.21 preserves a full point over walking at that speed.
STAGE3_STAIR_SPEED_BONUS = 1.21


def _validate_reward_env_input(name: str, value, *, is_batch: bool, batch_size: int, dtype):
    """Validate a scalar or one-value-per-environment reward input."""
    raw = np.asarray(value)
    if dtype is bool and raw.dtype.kind != "b":
        if not np.issubdtype(raw.dtype, np.number) or not np.isfinite(raw).all():
            raise ValueError(f"{name} must contain only finite boolean values")
    values = raw.astype(dtype, copy=False) if dtype is not None else raw
    valid_shape = (
        values.ndim == 0 or (values.ndim == 1 and values.shape[0] in (1, batch_size))
        if is_batch else values.ndim == 0 or values.shape == (1,)
    )
    if not valid_shape:
        if is_batch:
            raise ValueError(
                f"{name} must be scalar or have shape ({batch_size},), got {values.shape}"
            )
        raise ValueError(f"{name} must be scalar for a single environment, got {values.shape}")
    if not is_batch and values.shape == (1,):
        return values[0]
    if is_batch and values.ndim == 1 and values.shape[0] == 1 and batch_size > 1:
        return np.broadcast_to(values, (batch_size,))
    return values


def _validate_control_dt(control_dt: float) -> float:
    message = "control_dt must be a finite positive scalar"
    try:
        value = np.asarray(control_dt, dtype=np.float64)
        if value.ndim != 0:
            raise ValueError(message)
        dt = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(message)
    return dt


def compute_rewards(
    base_lin_vel: np.ndarray,
    cmd_lin_vel: np.ndarray,
    base_ang_vel: np.ndarray,
    cmd_ang_vel: Union[float, np.ndarray],
    proj_gravity: np.ndarray,
    joint_torques: np.ndarray,
    joint_vel: np.ndarray,
    foot_contact: np.ndarray,
    lidar_ranges: Optional[np.ndarray] = None,
    actions: Optional[np.ndarray] = None,
    last_actions: Optional[np.ndarray] = None,
    weights: Optional[Dict[str, float]] = None,
    d_min: Optional[Union[float, np.ndarray]] = None,
    d_min_dot: Optional[Union[float, np.ndarray]] = None,
    foot_z: Optional[np.ndarray] = None,
    foot_vel_xy: Optional[np.ndarray] = None,
    foot_contact_forces: Optional[np.ndarray] = None,
    root_x: Optional[Union[float, np.ndarray]] = None,
    root_y: Optional[np.ndarray] = None,
    root_z: Optional[Union[float, np.ndarray]] = None,
    terrain_mode: str = "hurdles",
    feet_air_time: Optional[np.ndarray] = None,
    feet_touchdown: Optional[np.ndarray] = None,
    current_emotion: Optional[Union[int, np.ndarray, EmotionState]] = None,
    qpos_head: Optional[np.ndarray] = None,
    joint_pos: Optional[np.ndarray] = None,
    cmd_mode: Optional[Union[int, np.ndarray, LocomotionMode]] = 0,
    double_support_time: Optional[Union[float, np.ndarray]] = None,
    last_joint_vel: Optional[np.ndarray] = None,
    current_yaw: Optional[Union[float, np.ndarray]] = None,
    target_yaw: Union[float, np.ndarray] = 0.0,
    clock_sin: Optional[Union[float, np.ndarray]] = None,
    delta_root_x: Optional[Union[float, np.ndarray]] = None,
    standstill_time: Optional[Union[float, np.ndarray]] = None,
    swing_valid: Optional[np.ndarray] = None,
    return_components: bool = False,
    clock_cos: Optional[Union[float, np.ndarray]] = None,
    posture_blend: Optional[Union[float, np.ndarray]] = None,
    multiplicative_posture_reward: bool = False,
    head_err_ema: Optional[np.ndarray] = None,
    action_over_limit_threshold: Optional[float] = None,
    stair_start_x: float = 1.35,
    stair_end_x: Optional[float] = None,
    head_scan_active: Union[bool, np.ndarray] = False,
    enforce_straight_heading: Optional[Union[bool, np.ndarray]] = None,
    stair_corridor_half_w: Optional[float] = None,
    curriculum_stairs_active: Union[bool, np.ndarray] = False,
    foot_pitch: Optional[np.ndarray] = None,
    progress_gate: Optional[Union[float, np.ndarray]] = None,
    prev_root_z: Optional[Union[float, np.ndarray]] = None,
    control_dt: float = _DEFAULT_CFG.DEFAULT_DT,
    stage3_preparation_grace: Union[bool, np.ndarray] = False,
) -> Union[
    Dict[str, Union[float, np.ndarray]],
    Tuple[Dict[str, Union[float, np.ndarray]], Dict[str, Union[float, np.ndarray]]],
]:
    """Compute balanced reward terms and total reward for RL training.

    Supports both single environment (1D arrays -> float rewards) and
    batched environments (2D arrays of shape (N, ...) -> 1D arrays of shape (N,)).
    When return_components=True, returns (reward_dict, weighted_terms_dict).
    progress_gate is a [0, 1] gate computed from sustained world-X progress.
    Supplying it also scales the stair speed bonus by achieved command progress.
    prev_root_z enables ascent rewards for positive height gained this step.
    control_dt is the environment control interval used by the stair speed bonus.
    stage3_preparation_grace keeps gait shaping active during bounded runner preparation.
    None preserves legacy behavior for either optional input.
    """
    control_dt = _validate_control_dt(control_dt)
    stair_end_val = None
    if stair_end_x is not None:
        if isinstance(stair_end_x, (bool, str)):
            raise ValueError("stair_end_x must be a finite scalar")
        try:
            end_arr = np.asarray(stair_end_x, dtype=np.float64)
            if end_arr.ndim != 0 or not np.isfinite(float(end_arr)):
                raise ValueError("stair_end_x must be a finite scalar")
            stair_end_val = np.float32(float(end_arr))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("stair_end_x must be a finite scalar") from exc

    progress_values = None
    if progress_gate is not None:
        progress_values = np.asarray(progress_gate, dtype=np.float32)
        if np.any(~np.isfinite(progress_values)):
            raise ValueError("progress_gate must contain only finite values")

    prev_root_z_values = None
    if prev_root_z is not None:
        prev_root_z_values = np.asarray(prev_root_z, dtype=np.float32)
        if np.any(~np.isfinite(prev_root_z_values)):
            raise ValueError("prev_root_z must contain only finite values")
    if root_z is not None:
        root_z_values = np.asarray(root_z, dtype=np.float32)
        if np.any(~np.isfinite(root_z_values)):
            raise ValueError("root_z must contain only finite values")

    if weights is None:
        weights = _DEFAULT_CFG.REWARD_WEIGHTS

    base_lin = np.asarray(base_lin_vel, dtype=np.float32)
    cmd_lin = np.asarray(cmd_lin_vel, dtype=np.float32)
    base_ang = np.asarray(base_ang_vel, dtype=np.float32)
    grav = np.asarray(proj_gravity, dtype=np.float32)
    torques = np.asarray(joint_torques, dtype=np.float32)
    j_vel = np.asarray(joint_vel, dtype=np.float32)
    f_contact = np.asarray(foot_contact, dtype=np.float32)

    is_batch = base_lin.ndim > 1
    batch_size = base_lin.shape[0] if is_batch else 1
    for name, value in (
        ("delta_root_x", delta_root_x), ("root_x", root_x), ("root_y", root_y),
        ("clock_sin", clock_sin), ("clock_cos", clock_cos),
        ("double_support_time", double_support_time), ("standstill_time", standstill_time),
    ):
        if value is not None:
            _validate_reward_env_input(name, value, is_batch=is_batch, batch_size=batch_size, dtype=None)
    if root_x is not None and not np.isfinite(np.asarray(root_x, dtype=np.float32)).all():
        raise ValueError("root_x must contain only finite values")
    if progress_values is not None:
        progress_values = _validate_reward_env_input(
            "progress_gate", progress_values, is_batch=is_batch, batch_size=batch_size, dtype=np.float32
        )
    if prev_root_z_values is not None:
        prev_root_z_values = _validate_reward_env_input(
            "prev_root_z", prev_root_z_values, is_batch=is_batch, batch_size=batch_size, dtype=np.float32
        )
    if root_z is not None:
        root_z_values = _validate_reward_env_input(
            "root_z", root_z_values, is_batch=is_batch, batch_size=batch_size, dtype=np.float32
        )

    scan_mask = _validate_reward_env_input(
        "head_scan_active", head_scan_active, is_batch=is_batch, batch_size=batch_size, dtype=bool
    )
    stairs_active_mask = _validate_reward_env_input(
        "curriculum_stairs_active", curriculum_stairs_active,
        is_batch=is_batch, batch_size=batch_size, dtype=bool,
    )
    preparation_mask = _validate_reward_env_input(
        "stage3_preparation_grace", stage3_preparation_grace,
        is_batch=is_batch, batch_size=batch_size, dtype=bool,
    )
    straight_heading_mask = (
        None if enforce_straight_heading is None else _validate_reward_env_input(
            "enforce_straight_heading", enforce_straight_heading,
            is_batch=is_batch, batch_size=batch_size, dtype=bool,
        )
    )
    # This runner mask identifies Stage 3, excluding flat-retention episodes.
    # Preparation only relaxes gait shaping; progress and dwell guards remain separate.
    stage3_lin_weight = np.where(stairs_active_mask, weights.get("stage3_tracking_lin_vel", 3.0),
                                weights.get("tracking_lin_vel", 12.0))
    stage3_ang_weight = np.where(stairs_active_mask, weights.get("stage3_tracking_ang_vel", 1.5),
                                weights.get("tracking_ang_vel", 4.0))
    stage3_lift_weight = np.where(stairs_active_mask, weights.get("stage3_foot_lift_reward", 8.0),
                                 weights.get("foot_lift_reward", 8.0))
    on_stair_zone = None
    stair_flatness_scale = np.float32(1.0)
    if root_x is not None:
        rx_arr = np.asarray(root_x, dtype=np.float32)
        on_stair_zone = rx_arr >= np.float32(stair_start_x)
        if stair_end_val is not None:
            on_stair_zone = on_stair_zone & (rx_arr <= stair_end_val)
        stair_flatness_scale = np.where(
            stairs_active_mask & on_stair_zone,
            np.float32(weights.get("stage3_stair_flatness_scale", 0.25)), np.float32(1.0),
        )
    use_runner_contract = (
        (delta_root_x is not None)
        or (standstill_time is not None)
        or (swing_valid is not None)
    )

    if is_batch:
        n_envs = base_lin.shape[0]
        if delta_root_x is None:
            dx = np.zeros(n_envs, dtype=np.float32)
        else:
            dx_arr = np.broadcast_to(np.asarray(delta_root_x, dtype=np.float32), (n_envs,))
            dx = np.where(np.isfinite(dx_arr), dx_arr, 0.0).astype(np.float32)

        has_standstill = standstill_time is not None
        if has_standstill:
            st_arr = np.broadcast_to(np.asarray(standstill_time, dtype=np.float32), (n_envs,))
            st_pos = np.where(np.isfinite(st_arr) & (st_arr > 0.0), st_arr, 0.0).astype(np.float32)
        else:
            st_pos = None

        has_swing_valid = swing_valid is not None
        if has_swing_valid:
            sv_raw = np.asarray(swing_valid, dtype=bool)
            if sv_raw.shape == (2,):
                sv_arr = np.broadcast_to(sv_raw, (n_envs, 2))
            else:
                assert sv_raw.shape == (n_envs, 2), (
                    f"Expected swing_valid shape ({n_envs}, 2) or (2,), got {sv_raw.shape}"
                )
                sv_arr = sv_raw
        else:
            sv_arr = None
    else:
        if delta_root_x is None:
            dx = 0.0
        else:
            dx_val = float(np.asarray(delta_root_x, dtype=np.float32).item())
            dx = dx_val if np.isfinite(dx_val) else 0.0

        has_standstill = standstill_time is not None
        if has_standstill:
            st_val = float(np.asarray(standstill_time, dtype=np.float32).item())
            st_pos = st_val if (np.isfinite(st_val) and st_val > 0.0) else 0.0
        else:
            st_pos = None

        has_swing_valid = swing_valid is not None
        if has_swing_valid:
            sv_arr = np.asarray(swing_valid, dtype=bool)
            assert sv_arr.shape == (2,), f"Expected swing_valid shape (2,), got {sv_arr.shape}"
        else:
            sv_arr = None

    # Target yaw rate (around Z axis in rad/s)
    if is_batch:
        if isinstance(cmd_ang_vel, np.ndarray) and cmd_ang_vel.ndim > 1:
            cmd_yaw_rate = cmd_ang_vel[:, 2] if cmd_ang_vel.shape[-1] >= 3 else cmd_ang_vel[:, 0]
        elif isinstance(cmd_ang_vel, np.ndarray) and cmd_ang_vel.shape[0] == base_lin.shape[0]:
            cmd_yaw_rate = cmd_ang_vel
        else:
            cmd_yaw_rate = float(cmd_ang_vel)
    else:
        if hasattr(cmd_ang_vel, "__len__"):
            cmd_ang_arr = np.asarray(cmd_ang_vel, dtype=np.float32).ravel()
            cmd_yaw_rate = float(cmd_ang_arr[2] if len(cmd_ang_arr) >= 3 else cmd_ang_arr[0])
        else:
            cmd_yaw_rate = float(cmd_ang_vel)

    # Locomotion mode resolution (WALK = 0, SIT = 1, LIE = 2)
    if cmd_mode is None:
        cmd_mode = 0
    if is_batch:
        mode_arr = np.asarray(cmd_mode, dtype=np.int32)
        if mode_arr.ndim == 0:
            is_sit = np.full(base_lin.shape[0], mode_arr == int(LocomotionMode.SIT), dtype=bool)
            is_lie = np.full(base_lin.shape[0], mode_arr == int(LocomotionMode.LIE), dtype=bool)
        else:
            is_sit = (mode_arr == int(LocomotionMode.SIT))
            is_lie = (mode_arr == int(LocomotionMode.LIE))
        walk_mode_mask = (~is_sit) & (~is_lie)
    else:
        is_sit = (int(cmd_mode) == int(LocomotionMode.SIT))
        is_lie = (int(cmd_mode) == int(LocomotionMode.LIE))
        walk_mode_mask = (not is_sit) and (not is_lie)

    # Track stop/pivot speed; clip forward-walk reward at cmd_x + 0.05.
    vel_x = base_lin[..., 0]
    vel_y = base_lin[..., 1]
    cmd_x = cmd_lin[..., 0]
    cmd_y = cmd_lin[..., 1]
    if is_batch:
        vel_x_eff = np.minimum(vel_x, cmd_x + 0.05)
        fwd_reward = np.where(vel_x >= 0.0, 2.0 * vel_x_eff, 4.0 * vel_x)
        fwd_reward = np.where(cmd_x <= 0.05, -2.0 * np.abs(vel_x - cmd_x), fwd_reward)
        r_track_lin_vel = fwd_reward - 0.5 * np.square(vel_y - cmd_y)
        r_track_lin_vel = np.where(is_sit | is_lie, 0.0, r_track_lin_vel).astype(np.float32)
    else:
        vel_x_eff = min(float(vel_x), float(cmd_x) + 0.05)
        fwd_reward = 2.0 * vel_x_eff if float(vel_x) >= 0.0 else 4.0 * float(vel_x)
        if cmd_x <= 0.05:
            fwd_reward = -2.0 * abs(vel_x - cmd_x)
        r_track_lin_vel = fwd_reward - 0.5 * float((vel_y - cmd_y) ** 2)
        if is_sit or is_lie:
            r_track_lin_vel = 0.0

    # Backward velocity penalty and active walking mask
    is_walking_cmd = cmd_x > 0.05
    if is_batch:
        active_walk = is_walking_cmd & (~is_sit) & (~is_lie)
        is_backward = (vel_x < -0.01) & active_walk
        r_backward_vel = np.where(is_backward, 1.0 + 5.0 * np.abs(vel_x), 0.0).astype(np.float32)
        gate_val = np.where(vel_x < 0.0, 0.0, np.where(vel_x < 0.05, 0.2, 1.0))
        forward_gate = np.where(active_walk, gate_val, 1.0).astype(np.float32)
    else:
        active_walk = bool(is_walking_cmd) and (not is_sit) and (not is_lie)
        is_backward = (vel_x < -0.01) and active_walk
        r_backward_vel = float(1.0 + 5.0 * abs(vel_x)) if is_backward else 0.0
        if active_walk:
            if vel_x < 0.0:
                forward_gate = 0.0
            elif vel_x < 0.05:
                forward_gate = 0.2
            else:
                forward_gate = 1.0
        else:
            forward_gate = 1.0

    # Preparation relaxes minimum forward speed, never backward-motion guards.
    preparation = (
        stairs_active_mask
        & preparation_mask
        & active_walk
        & (vel_x >= 0.0)
        & (dx >= 0.0)
    )

    # Weighted world-X forward progress reward (computed once at weight 40.0)
    w_fwd_progress = float(weights.get("forward_progress", 40.0))
    if is_batch:
        eff_dx = np.where(dx > 0.0, np.where(vel_x > 0.0, dx, 0.0), 2.0 * dx)
        r_forward_progress = np.where(active_walk, w_fwd_progress * eff_dx, 0.0).astype(np.float32)
    else:
        if active_walk:
            eff_dx = (dx if float(vel_x) > 0.0 else 0.0) if dx > 0.0 else (2.0 * dx)
            r_forward_progress = float(w_fwd_progress * eff_dx)
        else:
            r_forward_progress = 0.0

    # Standstill penalty scaled by standstill_time when provided
    is_standstill = (vel_x < 0.05) & active_walk
    if is_batch:
        st_scale = (
            (1.0 + np.clip(st_pos / 0.10, 0.0, 3.0))
            if has_standstill
            else 1.0
        )
        r_standstill = np.where(is_standstill, st_scale, 0.0).astype(np.float32)
    else:
        st_scale = (
            float(1.0 + np.clip(st_pos / 0.10, 0.0, 3.0))
            if has_standstill
            else 1.0
        )
        r_standstill = st_scale if is_standstill else 0.0

    # Double support dwell penalty (> 0.12s under runner contract, > 0.20s legacy)
    # and upright scaling (0.25 under runner contract when standstill >= 0.10s or dst > 0.12s; 0.4 legacy)
    dst_thresh = (0.12 if use_runner_contract else 0.20) + 1e-6
    dwell_upright_val = 0.25 if use_runner_contract else 0.4
    if is_batch:
        if double_support_time is not None:
            dst = np.asarray(double_support_time, dtype=np.float64)
            is_double_dwell = (dst > dst_thresh) & active_walk
            r_track_lin_vel = np.where(is_double_dwell, np.minimum(0.0, r_track_lin_vel), r_track_lin_vel).astype(np.float32)
            r_double_support = np.where(is_double_dwell, 1.0, 0.0).astype(np.float32)
        else:
            is_double_dwell = np.zeros(base_lin.shape[0], dtype=bool)
            r_double_support = np.zeros(base_lin.shape[0], dtype=np.float32)

        if use_runner_contract and has_standstill:
            is_standstill_dwell = (st_pos >= 0.10 - 1e-6) & active_walk
        else:
            is_standstill_dwell = np.zeros(base_lin.shape[0], dtype=bool)
        upright_dwell_scale = np.where(is_double_dwell | is_standstill_dwell, dwell_upright_val, 1.0).astype(np.float32)
    else:
        if double_support_time is not None:
            dst = float(double_support_time)
            is_double_dwell = (dst > dst_thresh) and active_walk
            if is_double_dwell:
                r_track_lin_vel = min(0.0, r_track_lin_vel)
                r_double_support = 1.0
            else:
                r_double_support = 0.0
        else:
            is_double_dwell = False
            r_double_support = 0.0

        is_standstill_dwell = bool(
            use_runner_contract and has_standstill and (st_pos >= 0.10 - 1e-6) and active_walk
        )
        upright_dwell_scale = dwell_upright_val if (is_double_dwell or is_standstill_dwell) else 1.0

    # Feet air time reward: reward swing duration on touchdown (cyclic gait step reward)
    # Trampling guard patch: require actual forward movement vel_x >= 0.05 m/s
    if feet_air_time is not None and feet_touchdown is not None:
        air_t = np.asarray(feet_air_time, dtype=np.float32)
        td = np.asarray(feet_touchdown, dtype=np.float32)
        # Reward air time between 0.08s and 0.40s upon touchdown
        air_reward = np.clip(air_t - 0.08, 0.0, 0.40) * td
        # Active only when commanded to move and actually moving forward (vel_x >= 0.05)
        cmd_active = (np.linalg.norm(cmd_lin[..., :2], axis=-1) > 0.05).astype(np.float32)
        if is_batch:
            forward_active = ((vel_x > 0.02) | preparation).astype(np.float32)
            r_feet_air_time = np.sum(air_reward, axis=-1) * cmd_active * forward_active
        else:
            forward_active = float((vel_x > np.float32(0.02)) | preparation)
            r_feet_air_time = float(np.sum(air_reward) * cmd_active * forward_active)
    else:
        r_feet_air_time = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    # 2. Angular velocity tracking around Z axis
    ang_err_sq = np.square(base_ang[..., 2] - cmd_yaw_rate)
    r_track_ang_vel = np.exp(-ang_err_sq / 0.25)
    if d_min is not None:
        if is_batch and scan_mask.ndim > 0:
            r_track_ang_vel = r_track_ang_vel * np.where(scan_mask, np.float32(1.0), ang_vel_mask(d_min))
        elif not scan_mask:
            r_track_ang_vel = r_track_ang_vel * ang_vel_mask(d_min)

    # 3. Upright posture reward (gravity projection along body Z should be -1.0)
    grav_err_sq = (
        np.square(grav[..., 0])
        + np.square(grav[..., 1])
        + np.square(grav[..., 2] - (-1.0))
    )
    r_upright = np.exp(-grav_err_sq / 0.2)

    # Orientation tilt penalty & roll/pitch angular velocity damping
    r_orientation_penalty = 2.0 * np.square(grav[..., 0]) + 1.0 * np.square(grav[..., 1])
    r_ang_vel_xy = np.square(base_ang[..., 0]) + np.square(base_ang[..., 1])
    if is_batch:
        r_orientation_penalty = np.where(is_lie, 0.0, r_orientation_penalty).astype(np.float32)
        r_ang_vel_xy = np.where(is_lie, 0.0, r_ang_vel_xy).astype(np.float32)
    elif is_lie:
        r_orientation_penalty = 0.0
        r_ang_vel_xy = 0.0

    # 4. Energy and torque minimization penalty
    r_torque_penalty = np.sum(np.square(torques), axis=-1)

    # 5. Joint velocity smoothing penalty
    r_joint_vel_penalty = np.sum(np.square(j_vel), axis=-1)

    # Joint acceleration penalty (suppresses rapid back-and-forth oscillations)
    if last_joint_vel is not None:
        last_j_vel = np.asarray(last_joint_vel, dtype=np.float32)
        r_joint_acc_penalty = np.sum(np.square(j_vel - last_j_vel), axis=-1)
    else:
        r_joint_acc_penalty = (
            np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
        )

    # 6. Action rate penalty (protects MG996R gears against jerky policy outputs)
    if actions is not None and last_actions is not None:
        act = np.asarray(actions, dtype=np.float32)
        last_act = np.asarray(last_actions, dtype=np.float32)
        r_action_rate_penalty = np.sum(np.square(act - last_act), axis=-1)
    else:
        r_action_rate_penalty = (
            np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
        )

    # 7. Foot contact reward (khuyến khích nhấc chân luân phiên khi di chuyển TIẾN)
    # Slice [:2] so phase clock channels [2:4] cannot trigger fake single-stance rewards.
    num_contacts = np.sum(f_contact[..., :2] > 0.0, axis=-1)
    cmd_speed = np.linalg.norm(cmd_lin[..., :2], axis=-1) + np.abs(cmd_yaw_rate)
    is_moving_cmd = cmd_speed > 0.05
    turn_cmd = walk_mode_mask & (cmd_x <= 0.05) & (np.abs(cmd_yaw_rate) > np.float32(0.05))
    turn_progress = turn_cmd & (np.abs(base_ang[..., 2]) > 0.05) & (base_ang[..., 2] * cmd_yaw_rate > 0.0)
    forward_gait_gate = ((vel_x > 0.02) | turn_progress).astype(np.float32)
    if has_swing_valid:
        left_c_bool = f_contact[..., 0] > 0.0
        right_c_bool = f_contact[..., 1] > 0.0
        valid_single_support = (
            (left_c_bool & (~right_c_bool) & sv_arr[..., 1])
            | (right_c_bool & (~left_c_bool) & sv_arr[..., 0])
        )
        single_contact_walk = np.where(active_walk | turn_cmd, valid_single_support, (num_contacts == 1))
    else:
        valid_single_support = None
        single_contact_walk = (num_contacts == 1)

    r_foot_contact = np.where(
        is_moving_cmd,
        single_contact_walk.astype(np.float32) * forward_gait_gate,
        (num_contacts == 2).astype(np.float32) * 0.5,
    ).astype(np.float32)
    if is_batch:
        r_foot_contact = np.where(
            is_moving_cmd & (vel_x < -1e-4) & ~turn_progress,
            0.0,
            r_foot_contact,
        ).astype(np.float32)
    else:
        r_foot_contact = 0.0 if (is_moving_cmd and float(vel_x) < -1e-4 and not turn_progress) else float(r_foot_contact)

    # 8. Obstacle avoidance reward / penalty
    if d_min is not None and d_min_dot is not None:
        sigma = weights.get("sigma_obs", 0.3)
        r_obstacle = avoid_vel_penalty(d_min, d_min_dot, sigma_obs=sigma)
    elif lidar_ranges is not None:
        ranges = np.asarray(lidar_ranges, dtype=np.float32)
        min_dist = np.min(ranges, axis=-1)
        r_obstacle = np.where(
            min_dist < _DEFAULT_CFG.OBSTACLE_THRESHOLD,
            min_dist - _DEFAULT_CFG.OBSTACLE_THRESHOLD,
            0.0,
        ).astype(np.float32)
    else:
        r_obstacle = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    # Corridor clearance reward (active in hurdles mode with forward walk gate)
    if terrain_mode == "hurdles" and lidar_ranges is not None:
        raw_clearance = corridor_clearance_reward(lidar_ranges)
        if is_batch:
            fwd_gate = (vel_x > 0.02) & is_walking_cmd & walk_mode_mask
            r_corridor_clearance = np.where(fwd_gate, raw_clearance, 0.0).astype(np.float32)
        else:
            fwd_gate = bool((float(vel_x) > 0.02) and is_walking_cmd and walk_mode_mask)
            r_corridor_clearance = float(raw_clearance) if fwd_gate else 0.0
    else:
        r_corridor_clearance = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    # 9. Foot clearance reward, positive lift reward & stumble penalty
    if foot_z is not None and foot_vel_xy is not None and foot_contact_forces is not None:
        target_h = weights.get("target_foot_height", 0.022)
        r_clearance, r_stumble = compute_foot_clearance_and_stumble(
            foot_z=foot_z,
            foot_vel_xy=foot_vel_xy,
            foot_contact_forces=foot_contact_forces,
            target_height=target_h,
        )
        z_lift = np.asarray(foot_z, dtype=np.float32)
        fz_abs = np.abs(np.asarray(foot_contact_forces, dtype=np.float32)[..., 2])
        is_swing_lift = (fz_abs < 1.0).astype(np.float32)
        lift_prog = np.sqrt(
            np.clip((z_lift - 0.0005) / max(float(target_h) - 0.0005, 1e-4), 0.0, 1.0)
        )
        raw_lift = np.sum(lift_prog * is_swing_lift, axis=-1)
        has_stance = np.any((fz_abs >= 1.0) & (f_contact[..., :2] > 0.0), axis=-1)
        # A forward velocity spike cannot substitute for support on the stairs.
        lift_gate = ((active_walk & ((vel_x > np.float32(0.02)) | preparation)) | turn_progress)
        lift_gate &= ~stairs_active_mask | has_stance
        if is_batch:
            r_foot_lift = (raw_lift * lift_gate * r_upright).astype(np.float32)
        else:
            r_foot_lift = float(raw_lift * lift_gate * float(r_upright))
    else:
        r_clearance = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
        r_stumble = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
        r_foot_lift = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    # Foot slip penalty: penalize horizontal velocity of foot while in contact with floor
    if foot_vel_xy is not None:
        f_vel_xy = np.asarray(foot_vel_xy, dtype=np.float32)
        if foot_contact_forces is not None:
            f_forces = np.asarray(foot_contact_forces, dtype=np.float32)
            in_contact = np.abs(f_forces[..., 2]) > 1.0
        else:
            in_contact = f_contact[..., :2] > 0.5
        vel_xy_sq = np.sum(np.square(f_vel_xy), axis=-1)
        r_foot_slip_raw = np.sum(vel_xy_sq * in_contact.astype(np.float32), axis=-1)
        if is_batch:
            r_foot_slip = np.asarray(r_foot_slip_raw, dtype=np.float32)
        else:
            r_foot_slip = float(r_foot_slip_raw)
    else:
        r_foot_slip = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if foot_pitch is not None:
        in_contact_flat = (
            np.abs(np.asarray(foot_contact_forces, dtype=np.float32)[..., 2]) > np.float32(1.0)
            if foot_contact_forces is not None else (f_contact[..., :2] > np.float32(0.5))
        )
        r_foot_flatness = compute_foot_flatness_penalty(foot_pitch, in_contact_flat)
        if is_batch:
            r_foot_flatness = np.where(
                walk_mode_mask,
                r_foot_flatness * np.asarray(r_upright, dtype=np.float32),
                np.float32(0.0),
            ).astype(np.float32)
        elif not walk_mode_mask:
            r_foot_flatness = 0.0
        else:
            r_foot_flatness = float(np.float32(r_foot_flatness) * np.float32(r_upright))
    else:
        r_foot_flatness = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    r_centering = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
    if terrain_mode == "stairs" and root_y is not None:
        y_pos = np.asarray(root_y, dtype=np.float32)
        r_centering = -2.0 * np.abs(y_pos) - 1.0 * np.abs(base_lin[..., 1])
    elif stair_corridor_half_w is not None and root_y is not None and root_x is not None:
        safe_y = max(0.0, float(stair_corridor_half_w) - 0.13)
        y_pos = np.asarray(root_y, dtype=np.float32)
        rx_c = np.asarray(root_x, dtype=np.float32)
        in_approach = (rx_c >= float(stair_start_x) - 0.60).astype(np.float32)
        excess_y = np.maximum(np.float32(0.0), np.abs(y_pos) - np.float32(safe_y))
        if is_batch:
            r_centering = (-np.float32(3.0) * excess_y * in_approach).astype(np.float32)
        else:
            r_centering = float(-np.float32(3.0) * np.float32(excess_y) * np.float32(in_approach))

    # The gauntlet bonus is earned on the stairs with accepted world-X progress,
    # not by matching a slow avoidance command anywhere in the slalom.
    if np.any(stairs_active_mask) and on_stair_zone is not None:
        on_stairs = on_stair_zone
        progress_fraction = np.float32(1.0)
        speed_match_scale = np.float32(2.0)
        if progress_gate is not None:
            commanded_dx = np.maximum(cmd_x * np.float32(control_dt), np.float32(1e-6))
            progress_fraction = np.clip(dx / commanded_dx, 0.0, 1.0)
            sustained = np.clip(2.0 * progress_values - 1.0, 0.0, 1.0)
            speed_match_scale = np.float32(3.0) + np.float32(STAGE3_STAIR_SPEED_BONUS) * sustained
        if is_batch:
            speed_gate = (active_walk & (vel_x > np.float32(0.05)) & (dx > 0.0) & on_stairs).astype(np.float32)
            speed_match = speed_match_scale * np.exp(-np.square(vel_x - cmd_x) / np.float32(0.005)) * speed_gate * progress_fraction
            stair_prog = np.float32(80.0) * np.maximum(np.float32(0.0), dx) * speed_gate
            r_stair_speed_match = (speed_match + stair_prog).astype(np.float32)
        else:
            speed_gate = np.float32(
                active_walk and vel_x > np.float32(0.05) and dx > 0.0 and on_stairs
            )
            speed_match = speed_match_scale * np.exp(-np.square(np.float32(vel_x) - np.float32(cmd_x)) / np.float32(0.005)) * speed_gate * progress_fraction
            stair_prog = np.float32(80.0) * max(np.float32(0.0), np.float32(dx)) * speed_gate
            r_stair_speed_match = float(np.float32(speed_match + stair_prog))
    else:
        r_stair_speed_match = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if np.any(stairs_active_mask):
        if is_batch:
            r_stage3_pivot = (
                stairs_active_mask
                & (cmd_x <= np.float32(0.05))
                & (np.abs(cmd_yaw_rate) > np.float32(0.05))
                & ((vel_x < np.float32(0.05)) | (dx < np.float32(0.05) * np.float32(control_dt)))
            ).astype(np.float32)
        else:
            r_stage3_pivot = float(
                cmd_x <= np.float32(0.05)
                and abs(float(cmd_yaw_rate)) > np.float32(0.05)
                and (vel_x < np.float32(0.05) or dx < np.float32(0.05) * np.float32(control_dt))
            )
    else:
        r_stage3_pivot = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    # 10. Stair ascent reward (x >= stair_start_x). Curriculum stages
    # explicitly opt in; standalone stairs and legacy callers keep their reward.
    if (on_stair_zone is not None and root_z is not None
            and (terrain_mode != "curriculum" or np.any(stairs_active_mask))):
        rz = np.asarray(root_z, dtype=np.float32)
        stair_mask = on_stair_zone.astype(np.float32)
        if prev_root_z_values is None:
            # Retain the baseline for callers without height history.
            elevation_gain = np.clip(rz - (BASE_HEIGHT_M - 0.003), 0.0, 0.050)
        else:
            with np.errstate(over="ignore", invalid="ignore"):
                delta_z = rz - prev_root_z_values
            if np.any(~np.isfinite(delta_z)):
                raise ValueError("delta_z must contain only finite values")
            elevation_gain = np.clip(delta_z, 0.0, 0.050)
        r_stair_ascent = stair_mask * elevation_gain * 10.0
    else:
        r_stair_ascent = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if is_batch and stairs_active_mask.ndim > 0:
        r_centering = np.where(stairs_active_mask, r_centering, np.float32(0.0)).astype(np.float32)
        r_stair_speed_match = np.where(stairs_active_mask, r_stair_speed_match, np.float32(0.0)).astype(np.float32)
        r_stage3_pivot = np.where(stairs_active_mask, r_stage3_pivot, np.float32(0.0)).astype(np.float32)
        r_stair_ascent = np.where(stairs_active_mask, r_stair_ascent, np.float32(0.0)).astype(np.float32)

    # 11. Emotion head posture tracking reward & head position deviation penalty
    head = None
    if qpos_head is not None:
        head = np.asarray(qpos_head, dtype=np.float32)
    elif joint_pos is not None:
        head = np.asarray(joint_pos, dtype=np.float32)[..., :2]

    r_emotion = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
    r_head_pos_penalty = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if head is not None and np.any(~scan_mask):
        if current_emotion is not None:
            if is_batch:
                emo_indices = np.asarray(current_emotion, dtype=np.int32).ravel()
                target_head = EMOTION_TARGET_HEAD_ARRAY[emo_indices]
                err_sq = np.sum(np.square(head[..., :2] - target_head), axis=-1)
                r_emotion = np.exp(-err_sq / 0.15).astype(np.float32)
            else:
                emo_idx = int(current_emotion)
                target_head = EMOTION_TARGET_HEAD_ARRAY[emo_idx]
                err_sq = np.sum(np.square(head.ravel()[:2] - target_head))
                r_emotion = float(np.exp(-err_sq / 0.15))
        else:
            if is_batch:
                target_head = np.zeros((head.shape[0], 2), dtype=np.float32)
            else:
                target_head = np.zeros(2, dtype=np.float32)

        diff_yaw = head[..., 0] - target_head[..., 0]
        diff_pitch = head[..., 1] - target_head[..., 1]
        pen_head = np.square(diff_yaw) + 2.0 * np.square(diff_pitch)
        if is_batch:
            r_head_pos_penalty = pen_head.astype(np.float32)
        else:
            r_head_pos_penalty = float(pen_head)

    if np.any(scan_mask):
        if actions is not None:
            head_actions = np.asarray(actions, dtype=np.float32)[..., :2]
            scan_head_penalty = np.float32(0.25) * (
                np.square(head_actions[..., 0]) + np.float32(2.0) * np.square(head_actions[..., 1])
            )
            scan_head_penalty = np.where(walk_mode_mask, scan_head_penalty, np.float32(0.0))
        else:
            scan_head_penalty = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
        if is_batch:
            r_emotion = np.where(scan_mask, np.float32(0.0), r_emotion).astype(np.float32)
            r_head_pos_penalty = np.where(scan_mask, scan_head_penalty, r_head_pos_penalty).astype(np.float32)
        else:
            r_emotion = 0.0
            r_head_pos_penalty = float(scan_head_penalty)

    if head_err_ema is not None:
        ema_arr = np.asarray(head_err_ema, dtype=np.float32)
        raw_head_ema = np.sum(np.abs(ema_arr), axis=-1)
        r_head_ema = raw_head_ema.astype(np.float32) if is_batch else float(raw_head_ema)
    else:
        r_head_ema = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    # 12. Sitting posture and height reward
    if posture_blend is not None:
        sit_tgt_q, sit_tgt_z = compute_slewed_posture_target(posture_blend, int(LocomotionMode.SIT))
        sit_legs = sit_tgt_q[..., 2:8]
        lie_tgt_q, lie_tgt_z = compute_slewed_posture_target(posture_blend, int(LocomotionMode.LIE))
        lie_legs = lie_tgt_q[..., 2:8]
    else:
        sit_legs = SIT_NOMINAL_QPOS[2:8]
        sit_tgt_z = TARGET_SIT_HEIGHT
        lie_legs = LIE_NOMINAL_QPOS[2:8]
        lie_tgt_z = TARGET_LIE_HEIGHT

    if joint_pos is not None:
        q_legs = np.asarray(joint_pos, dtype=np.float32)[..., 2:8]
        pose_err_sq = np.sum(np.square(q_legs - sit_legs), axis=-1)
        r_sit_pose = np.exp(-pose_err_sq / 0.20)
    else:
        r_sit_pose = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if root_z is not None:
        rz = np.asarray(root_z, dtype=np.float32)
        height_err_sq = np.square(rz - sit_tgt_z)
        r_sit_height = np.exp(-height_err_sq / 0.005)
    else:
        r_sit_height = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    r_sit_raw = (r_sit_pose * r_sit_height * r_upright) if multiplicative_posture_reward else (0.5 * r_sit_pose + 0.5 * r_sit_height)
    if is_batch:
        r_sit = np.where(is_sit, r_sit_raw, 0.0).astype(np.float32)
    else:
        r_sit = float(r_sit_raw) if is_sit else 0.0

    # 13. Lying posture and height reward
    if joint_pos is not None:
        q_legs = np.asarray(joint_pos, dtype=np.float32)[..., 2:8]
        lie_pose_err_sq = np.sum(np.square(q_legs - lie_legs), axis=-1)
        r_lie_pose = np.exp(-lie_pose_err_sq / 0.20)
    else:
        r_lie_pose = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if root_z is not None:
        rz = np.asarray(root_z, dtype=np.float32)
        lie_height_err_sq = np.square(rz - lie_tgt_z)
        r_lie_height = np.exp(-lie_height_err_sq / 0.003)
    else:
        r_lie_height = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if multiplicative_posture_reward:
        lie_orient_gate = np.where(grav[..., 2] <= 0.0, np.exp(-np.square(grav[..., 1]) / 0.25), 0.0)
        r_lie_raw = r_lie_pose * r_lie_height * lie_orient_gate
    else:
        r_lie_raw = 0.5 * r_lie_pose + 0.5 * r_lie_height
    if is_batch:
        r_lie = np.where(is_lie, r_lie_raw, 0.0).astype(np.float32)
    else:
        r_lie = float(r_lie_raw) if is_lie else 0.0

    # 14. Joint limit dwelling penalty (< 5% margin from physical stop)
    r_joint_limit = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
    if joint_pos is not None:
        q = np.asarray(joint_pos, dtype=np.float32)
        low = JOINT_LIMITS[:, 0]
        high = JOINT_LIMITS[:, 1]
        rng = high - low
        margin = 0.05 * rng
        low_thresh = low + margin
        high_thresh = high - margin
        pen_low = np.maximum(0.0, low_thresh - q) / margin
        pen_high = np.maximum(0.0, q - high_thresh) / margin
        pen = pen_low + pen_high
        r_joint_limit_raw = -np.sum(np.square(pen), axis=-1)
        if is_batch:
            r_joint_limit = r_joint_limit_raw.astype(np.float32)
        else:
            r_joint_limit = float(r_joint_limit_raw)

    if clock_sin is not None or current_yaw is not None:
        if is_batch:
            is_walk_cmd = walk_mode_mask & (cmd_x > 0.05)
            r_alive = np.where(is_walk_cmd & (vel_x <= 0.02), 0.0, 1.0).astype(np.float32)
        else:
            is_walk_cmd = walk_mode_mask and (float(cmd_x) > 0.05)
            r_alive = 0.0 if (is_walk_cmd and float(vel_x) <= 0.02) else 1.0
    else:
        r_alive = np.ones(base_lin.shape[0], dtype=np.float32) if is_batch else 1.0

    # Heading penalty (locks heading yaw to target_yaw in WALK mode when straight walking is commanded)
    if current_yaw is not None:
        yaw_cur = np.asarray(current_yaw, dtype=np.float32)
        yaw_tgt = np.asarray(target_yaw, dtype=np.float32)
        yaw_diff = yaw_cur - yaw_tgt
        yaw_diff = np.arctan2(np.sin(yaw_diff), np.cos(yaw_diff))
        w_heading = weights.get("heading_penalty", -2.0)
        if is_batch:
            straight_turn_mask = (
                (np.abs(cmd_yaw_rate) < 0.05) if straight_heading_mask is None
                else straight_heading_mask
            )
            r_heading = (w_heading * np.square(yaw_diff) * walk_mode_mask * straight_turn_mask).astype(np.float32)
        else:
            straight_turn_mask = (
                bool(np.abs(cmd_yaw_rate) < 0.05) if straight_heading_mask is None
                else bool(straight_heading_mask)
            )
            r_heading = float(w_heading * np.square(yaw_diff)) if (walk_mode_mask and straight_turn_mask) else 0.0

        if d_min is not None:
            clear_scale = np.clip((np.asarray(d_min, dtype=np.float32) - 0.35) / 0.45, 0.0, 1.0)
            if is_batch:
                r_heading = (r_heading * clear_scale).astype(np.float32)
            else:
                r_heading = float(r_heading * float(np.squeeze(clear_scale)))
    else:
        r_heading = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    # Leg pose penalty (penalizes deviation from DEFAULT_NOMINAL_QPOS[2:8] in WALK mode;
    # scaled to 0.25 only during active walking with forward body speed > 0.05 and accepted dx > 0)
    if joint_pos is not None:
        q_pos = np.asarray(joint_pos, dtype=np.float32)
        q_legs = q_pos[..., 2:8]
        nom_legs = DEFAULT_NOMINAL_QPOS[2:8]
        leg_err_sq = np.sum(np.square(q_legs - nom_legs), axis=-1)
        w_leg_pose = weights.get("leg_pose_penalty", -0.10)
        if is_batch:
            leg_pose_scale = np.where(active_walk & (vel_x > 0.05) & (dx > 0.0), 0.25, 1.0)
            r_leg_pose = (w_leg_pose * leg_err_sq * walk_mode_mask * leg_pose_scale).astype(np.float32)
        else:
            # Keep the scalar branch on the same float32 threshold as the
            # vectorized branch.  Converting the value to Python float first
            # turns float32(0.05) into 0.050000000745..., incorrectly opening
            # the progress-only relaxation at the boundary.
            leg_pose_scale = 0.25 if (active_walk and vel_x > np.float32(0.05) and dx > 0.0) else 1.0
            r_leg_pose = float(w_leg_pose * leg_err_sq * leg_pose_scale) if walk_mode_mask else 0.0
    else:
        r_leg_pose = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    # Gait sync reward (rewards phase-synchronized alternating foot contact gated by forward motion)
    eff_clock_sin = clock_sin
    if eff_clock_sin is None and f_contact.shape[-1] >= 4:
        if is_batch:
            if np.any(f_contact[..., 2] != 0.0) or np.any(f_contact[..., 3] != 0.0):
                eff_clock_sin = f_contact[..., 2]
        else:
            if f_contact[2] != 0.0 or f_contact[3] != 0.0:
                eff_clock_sin = f_contact[2]

    if eff_clock_sin is not None:
        c_sin = np.asarray(eff_clock_sin, dtype=np.float32)
        left_c = np.clip(f_contact[..., 0], 0.0, 1.0)
        right_c = np.clip(f_contact[..., 1], 0.0, 1.0)
        desired_L = np.where(c_sin < 0.0, 1.0, 0.0)
        desired_R = np.where(c_sin >= 0.0, 1.0, 0.0)
        sync_score = (1.0 - np.abs(left_c - desired_L)) + (1.0 - np.abs(right_c - desired_R))
        w_gait_sync = weights.get("gait_sync", 1.2)
        if is_batch:
            fwd_gate = (((vel_x > 0.02) | preparation) & active_walk).astype(np.float32)
            mode_gate = walk_mode_mask.astype(np.float32)
            dwell_gate = (1.0 - r_double_support).astype(np.float32)
            contact_gate = ((left_c + right_c) > 0.0).astype(np.float32)
            swing_gate = (
                np.where(active_walk | turn_cmd, valid_single_support.astype(np.float32), 1.0).astype(np.float32)
                if has_swing_valid
                else 1.0
            )
            r_gait_sync = (
                w_gait_sync * sync_score * np.maximum(forward_gait_gate, preparation) * is_moving_cmd * mode_gate * dwell_gate * contact_gate * swing_gate
            ).astype(np.float32)
        else:
            fwd_gate = 1.0 if ((vel_x > np.float32(0.02) or preparation) and active_walk) else 0.0
            mode_gate = 1.0 if walk_mode_mask else 0.0
            dwell_gate = 1.0 - float(r_double_support)
            contact_gate = 1.0 if (float(left_c) + float(right_c)) > 0.0 else 0.0
            swing_gate = (
                (1.0 if bool(valid_single_support) else 0.0)
                if (has_swing_valid and (active_walk or turn_cmd))
                else 1.0
            )
            r_gait_sync = float(
                w_gait_sync * sync_score * max(forward_gait_gate, float(preparation)) * is_moving_cmd * mode_gate * dwell_gate * contact_gate * swing_gate
            )
        if clock_cos is not None and joint_pos is not None:
            q_ref = compute_reference_gait_targets(c_sin, clock_cos)
            leg_err_sq = np.sum(np.square(np.asarray(joint_pos, dtype=np.float32)[..., 2:8] - q_ref[..., 2:8]), axis=-1)
            imitation_score = np.exp(-leg_err_sq / 0.15)
            w_gait_imitation = float(weights.get("gait_imitation", 0.40))
            if is_batch:
                r_gait_imitation = (
                    w_gait_imitation * imitation_score * fwd_gate * mode_gate * contact_gate
                ).astype(np.float32)
            else:
                r_gait_imitation = float(
                    w_gait_imitation * float(imitation_score) * fwd_gate * mode_gate * contact_gate
                )
        else:
            r_gait_imitation = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
    else:
        r_gait_sync = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0
        r_gait_imitation = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if progress_gate is not None:
        progress = np.broadcast_to(progress_values, base_lin.shape[:-1])
        progress = np.clip(progress, 0.0, 1.0)
        # Preserve gait rewards for commanded pivots that are actually turning,
        # while gating stair ascent on real forward progression.
        stage3_progress_gate = np.where(stairs_active_mask & ~turn_progress, progress, np.float32(1.0))
        stage3_ascent_gate = np.where(stairs_active_mask, progress, np.float32(1.0))
        stage3_gait_gate = np.maximum(stage3_ascent_gate, preparation.astype(np.float32))
        # Gate tracking bonuses only; retain negative costs when progress stalls.
        r_track_lin_vel = np.where(
            r_track_lin_vel > 0.0, r_track_lin_vel * stage3_progress_gate, r_track_lin_vel
        )
        r_track_ang_vel = np.where(
            r_track_ang_vel > 0.0, r_track_ang_vel * stage3_progress_gate, r_track_ang_vel
        )
        r_foot_contact *= stage3_progress_gate
        r_alive *= stage3_progress_gate
        r_foot_lift *= stage3_gait_gate
        r_gait_sync *= stage3_gait_gate
        r_gait_imitation *= stage3_gait_gate
        r_feet_air_time *= stage3_gait_gate
        r_stair_ascent *= stage3_ascent_gate

    w_limit = weights.get("joint_limit_penalty", -0.2)
    limit_scale = -w_limit if w_limit < 0 else w_limit
    zero_val = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    if actions is not None and action_over_limit_threshold is not None:
        r_action_over_limit = compute_action_over_limit_penalty(
            actions, limit_threshold=float(action_over_limit_threshold)
        )
    else:
        r_action_over_limit = np.zeros(base_lin.shape[0], dtype=np.float32) if is_batch else 0.0

    raw_weighted_terms: Dict[str, Union[float, np.ndarray]] = {
        "tracking_lin_vel": stage3_lin_weight * r_track_lin_vel,
        "upright": weights.get("upright", 1.5) * r_upright * upright_dwell_scale,
        "tracking_ang_vel": forward_gate * stage3_ang_weight * r_track_ang_vel,
        "foot_contact": forward_gate * weights.get("foot_contact", 1.0) * r_foot_contact,
        "emotion_tracking": forward_gate * weights.get("emotion_tracking", 0.5) * r_emotion,
        "orientation_penalty": weights.get("orientation_penalty", -2.0) * r_orientation_penalty,
        "ang_vel_xy_penalty": weights.get("ang_vel_xy_penalty", -0.05) * r_ang_vel_xy,
        "head_pos_penalty": weights.get("head_pos_penalty", -1.0) * r_head_pos_penalty,
        "torque_penalty": weights.get("torque_penalty", -0.001) * r_torque_penalty,
        "joint_vel_penalty": weights.get("joint_vel_penalty", -0.004) * r_joint_vel_penalty,
        "joint_acc_penalty": weights.get("joint_acc_penalty", -0.01) * r_joint_acc_penalty,
        "action_rate_penalty": weights.get("action_rate_penalty", -0.10) * r_action_rate_penalty,
        "backward_vel_penalty": weights.get("backward_vel_penalty", -2.0) * r_backward_vel,
        "foot_slip_penalty": weights.get("foot_slip_penalty", -2.5) * r_foot_slip,
        "foot_flatness_penalty": weights.get("foot_flatness_penalty", -4.0) * stair_flatness_scale * r_foot_flatness,
        "obstacle_avoidance": weights.get("obstacle_avoidance", 0.2) * r_obstacle,
        "corridor_clearance": weights.get("corridor_clearance", 0.4) * r_corridor_clearance,
        "foot_clearance": weights.get("foot_clearance", 100.0) * r_clearance,
        "foot_lift_reward": stage3_lift_weight * r_foot_lift,
        "stumble": weights.get("stumble", 1.5) * r_stumble,
        "w_centering": weights.get("w_centering", 1.5) * r_centering if (terrain_mode == "stairs" or stair_corridor_half_w is not None) else zero_val,
        "stair_ascent": weights.get("stair_ascent", 0.0) * r_stair_ascent,
        "stair_speed_match": r_stair_speed_match,
        "stage3_pivot_penalty": weights.get("stage3_pivot_penalty", -4.0) * r_stage3_pivot,
        "alive_bonus": weights.get("alive_bonus", 0.05) * r_alive,
        "standstill_penalty": weights.get("standstill_penalty", -0.75) * r_standstill,
        "double_support_penalty": weights.get("double_support_penalty", -1.2) * r_double_support,
        "feet_air_time": weights.get("feet_air_time", 4.0) * r_feet_air_time,
        "sitting_pose": weights.get("sitting_pose", 2.0) * r_sit,
        "lying_pose": weights.get("lying_pose", 2.0) * r_lie,
        "joint_limit_penalty": limit_scale * r_joint_limit,
        "heading_penalty": r_heading,
        "leg_pose_penalty": r_leg_pose,
        "gait_sync": r_gait_sync,
        "gait_imitation": r_gait_imitation,
        "forward_progress": r_forward_progress,
        "head_ema_penalty": weights.get("head_ema_penalty", -0.5) * r_head_ema,
        "action_over_limit_penalty": weights.get("action_over_limit_penalty", -0.2) * r_action_over_limit,
    }

    if not is_batch:
        weighted_terms: Dict[str, Union[float, np.ndarray]] = {
            k: float(v) for k, v in raw_weighted_terms.items()
        }
        total = float(sum(weighted_terms.values()))
        reward_dict: Dict[str, Union[float, np.ndarray]] = {
            "total_reward": total,
            "tracking_lin_vel": float(r_track_lin_vel),
            "tracking_ang_vel": float(r_track_ang_vel),
            "upright": float(r_upright),
            "orientation_penalty": float(r_orientation_penalty),
            "ang_vel_xy_penalty": float(r_ang_vel_xy),
            "head_pos_penalty": float(r_head_pos_penalty),
            "torque_penalty": float(r_torque_penalty),
            "joint_vel_penalty": float(r_joint_vel_penalty),
            "joint_acc_penalty": float(r_joint_acc_penalty),
            "action_rate_penalty": float(r_action_rate_penalty),
            "backward_vel_penalty": float(weighted_terms["backward_vel_penalty"]),
            "foot_contact": float(r_foot_contact),
            "foot_slip_penalty": float(r_foot_slip),
            "foot_flatness_penalty": float(r_foot_flatness),
            "double_support_penalty": float(weighted_terms["double_support_penalty"]),
            "obstacle_avoidance": float(r_obstacle),
            "corridor_clearance": float(r_corridor_clearance),
            "foot_clearance": float(r_clearance),
            "rew_foot_clearance": float(r_clearance),
            "foot_lift_reward": float(r_foot_lift),
            "stumble": float(r_stumble),
            "pen_stumble": float(r_stumble),
            "stair_ascent": float(r_stair_ascent),
            "stair_speed_match": float(r_stair_speed_match),
            "alive_bonus": float(weighted_terms["alive_bonus"]),
            "standstill_penalty": float(weighted_terms["standstill_penalty"]),
            "feet_air_time": float(weighted_terms["feet_air_time"]),
            "emotion_tracking": float(r_emotion),
            "sitting_pose": float(r_sit),
            "r_sit": float(r_sit),
            "lying_pose": float(r_lie),
            "r_lie": float(r_lie),
            "joint_limit_penalty": float(r_joint_limit),
            "heading_penalty": float(r_heading),
            "leg_pose_penalty": float(r_leg_pose),
            "gait_sync": float(r_gait_sync),
            "gait_imitation": float(r_gait_imitation),
            "forward_progress": float(r_forward_progress),
            "head_ema_penalty": float(r_head_ema),
            "action_over_limit_penalty": float(r_action_over_limit),
        }
        return (reward_dict, weighted_terms) if return_components else reward_dict

    weighted_terms_batch: Dict[str, Union[float, np.ndarray]] = {
        k: np.asarray(v, dtype=np.float32) for k, v in raw_weighted_terms.items()
    }
    total_batch = np.zeros(base_lin.shape[0], dtype=np.float32)
    for term_arr in weighted_terms_batch.values():
        total_batch += term_arr

    reward_dict_batch: Dict[str, Union[float, np.ndarray]] = {
        "total_reward": total_batch.astype(np.float32),
        "tracking_lin_vel": r_track_lin_vel.astype(np.float32),
        "tracking_ang_vel": r_track_ang_vel.astype(np.float32),
        "upright": r_upright.astype(np.float32),
        "orientation_penalty": r_orientation_penalty.astype(np.float32),
        "ang_vel_xy_penalty": r_ang_vel_xy.astype(np.float32),
        "head_pos_penalty": r_head_pos_penalty.astype(np.float32),
        "torque_penalty": r_torque_penalty.astype(np.float32),
        "joint_vel_penalty": r_joint_vel_penalty.astype(np.float32),
        "joint_acc_penalty": r_joint_acc_penalty.astype(np.float32),
        "action_rate_penalty": r_action_rate_penalty.astype(np.float32),
        "backward_vel_penalty": weighted_terms_batch["backward_vel_penalty"],
        "foot_contact": r_foot_contact.astype(np.float32),
        "foot_slip_penalty": r_foot_slip.astype(np.float32),
        "foot_flatness_penalty": r_foot_flatness.astype(np.float32),
        "double_support_penalty": weighted_terms_batch["double_support_penalty"],
        "obstacle_avoidance": r_obstacle.astype(np.float32),
        "corridor_clearance": r_corridor_clearance.astype(np.float32),
        "foot_clearance": r_clearance.astype(np.float32),
        "rew_foot_clearance": r_clearance.astype(np.float32),
        "foot_lift_reward": r_foot_lift.astype(np.float32),
        "stumble": r_stumble.astype(np.float32),
        "pen_stumble": r_stumble.astype(np.float32),
        "stair_ascent": r_stair_ascent.astype(np.float32),
        "stair_speed_match": r_stair_speed_match.astype(np.float32),
        "alive_bonus": weighted_terms_batch["alive_bonus"],
        "standstill_penalty": weighted_terms_batch["standstill_penalty"],
        "feet_air_time": weighted_terms_batch["feet_air_time"],
        "emotion_tracking": r_emotion.astype(np.float32),
        "sitting_pose": r_sit.astype(np.float32),
        "r_sit": r_sit.astype(np.float32),
        "lying_pose": r_lie.astype(np.float32),
        "r_lie": r_lie.astype(np.float32),
        "joint_limit_penalty": r_joint_limit.astype(np.float32),
        "heading_penalty": r_heading.astype(np.float32),
        "leg_pose_penalty": r_leg_pose.astype(np.float32),
        "gait_sync": r_gait_sync.astype(np.float32),
        "gait_imitation": r_gait_imitation.astype(np.float32),
        "forward_progress": r_forward_progress.astype(np.float32),
        "head_ema_penalty": r_head_ema.astype(np.float32),
        "action_over_limit_penalty": (
            r_action_over_limit.astype(np.float32)
            if isinstance(r_action_over_limit, np.ndarray)
            else np.full(base_lin.shape[0], float(r_action_over_limit), dtype=np.float32)
        ),
    }
    return (reward_dict_batch, weighted_terms_batch) if return_components else reward_dict_batch


# ==============================================================================
# INT8 Quantization Utilities for Embedded Microcontrollers (ESP32-S3 PIE)
# ==============================================================================

# Physical maximum normalization bounds for 37-dimensional observation vector
DEFAULT_OBS_BOUNDS: np.ndarray = np.array(
    [
        # [0..2] Base angular velocity (rad/s, max ~6.0)
        6.0, 6.0, 6.0,
        # [3..5] Projected gravity (unit vector in [-1, 1])
        1.0, 1.0, 1.0,
        # [6..8] Commanded velocity [vx, vy, wz] (m/s, rad/s)
        1.0, 1.0, 1.0,
        # [9..16] Joint positions (rad) - physical travel limits of 8 MG996R servos
        1.57, 0.78, 0.44, 0.87, 1.48, 0.44, 0.87, 1.48,
        # [17..24] Joint velocities (rad/s, max ~6.0)
        6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0,
        # [25..32] Last actions (normalized target in [-1, 1])
        1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
        # [33..36] Foot contact sensors + gait phase clock [-1, 1]
        1.0, 1.0, 1.0, 1.0,
    ],
    dtype=np.float32,
)

DEFAULT_OBS_SCALES: np.ndarray = (127.0 / DEFAULT_OBS_BOUNDS).astype(np.float32)


def quantize_obs_int8(
    obs: np.ndarray,
    scale: Union[float, np.ndarray] = 127.0,
    obs_bounds: Optional[Union[float, np.ndarray]] = DEFAULT_OBS_BOUNDS,
    normalize: bool = True,
) -> np.ndarray:
    """Quantize float32 observation vector(s) into symmetric INT8 [-128, 127].

    Supports both 1D (42,) and 2D (N, 42) arrays.
    """
    obs_float = np.asarray(obs, dtype=np.float32)
    if normalize and obs_bounds is not None:
        bounds = np.asarray(obs_bounds, dtype=np.float32)
        norm_obs = np.clip(obs_float / bounds, -1.0, 1.0)
    else:
        norm_obs = obs_float
    scaled = np.round(norm_obs * scale)
    return np.clip(scaled, -128.0, 127.0).astype(np.int8)


def dequantize_obs_int8(
    obs_int8: np.ndarray,
    scale: Union[float, np.ndarray] = 127.0,
    obs_bounds: Optional[Union[float, np.ndarray]] = DEFAULT_OBS_BOUNDS,
) -> np.ndarray:
    """Dequantize INT8 observation vector(s) back to physical float32 values."""
    arr = np.asarray(obs_int8, dtype=np.float32)
    norm = arr / scale
    if obs_bounds is not None:
        bounds = np.asarray(obs_bounds, dtype=np.float32)
        return (norm * bounds).astype(np.float32)
    return norm.astype(np.float32)


def dequantize_act_int8(
    act_int8: np.ndarray,
    scale: float = 127.0,
) -> np.ndarray:
    """Dequantize INT8 policy actions [-128, 127] back to float32 targets in [-1.0, 1.0]."""
    act_arr = np.asarray(act_int8, dtype=np.float32)
    return np.clip(act_arr / scale, -1.0, 1.0).astype(np.float32)


def generate_esp32_quant_header(
    scale_obs: float = 127.0,
    scale_act: float = 127.0,
    output_path: Optional[Union[str, Path]] = None,
    obs_dim: Optional[int] = None,
) -> str:
    """Generate C/C++ header for ESP32-S3 firmware with dimensions and quantization scales."""
    actual_obs_dim = int(obs_dim) if obs_dim is not None else len(DEFAULT_OBS_BOUNDS)
    bounds = DEFAULT_OBS_BOUNDS[:actual_obs_dim]
    bounds_formatted = ", ".join(f"{b:.2f}f" for b in bounds)
    scales_formatted = ", ".join(f"{s:.4f}f" for s in (float(scale_obs) / bounds))
    lidar_rays = max(0, actual_obs_dim - 37)
    header_content = f"""#ifndef ESP32_QUANT_CONFIG_H
#define ESP32_QUANT_CONFIG_H

/**
 * MicroDuck 8-DOF (Dual ESP32-S3 Stack) - INT8 Quantization & Dimension Config
 * Automatically generated for Xtensa LX7 PIE Vector Accelerator.
 */

#define OBS_DIM {actual_obs_dim}
#define ACTION_DIM 8
#define LIDAR_RAYS {lidar_rays}

#define OBS_SCALE {float(scale_obs):.1f}f
#define ACT_SCALE {float(scale_act):.1f}f
#define OBS_INV_SCALE (1.0f / {float(scale_obs):.1f}f)
#define ACT_INV_SCALE (1.0f / {float(scale_act):.1f}f)

// Physical maximum normalization bounds for {actual_obs_dim} observation dimensions
static const float OBS_MAX_BOUNDS[OBS_DIM] = {{
    {bounds_formatted}
}};

// Effective INT8 scale per observation channel: (scale_obs / OBS_MAX_BOUNDS[i])
static const float OBS_CHANNEL_SCALES[OBS_DIM] = {{
    {scales_formatted}
}};

// Servo Joint Angle Boundaries for MG996R (Radians)
#define HEAD_YAW_MIN -1.57f
#define HEAD_YAW_MAX 1.57f
#define HEAD_PITCH_MIN -0.52f
#define HEAD_PITCH_MAX 0.78f
#define LEFT_HIP_ROLL_MIN -0.44f
#define LEFT_HIP_ROLL_MAX 0.44f
#define LEFT_HIP_PITCH_MIN -0.87f
#define LEFT_HIP_PITCH_MAX 0.87f
#define LEFT_KNEE_PITCH_MIN 0.0f
#define LEFT_KNEE_PITCH_MAX 1.48f
#define RIGHT_HIP_ROLL_MIN -0.44f
#define RIGHT_HIP_ROLL_MAX 0.44f
#define RIGHT_HIP_PITCH_MIN -0.87f
#define RIGHT_HIP_PITCH_MAX 0.87f
#define RIGHT_KNEE_PITCH_MIN 0.0f
#define RIGHT_KNEE_PITCH_MAX 1.48f

#endif // ESP32_QUANT_CONFIG_H
"""
    if output_path is not None:
        p = Path(output_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(header_content, encoding="utf-8")

    return header_content

