#!/usr/bin/env python3
"""Interactive 3D Visualizer and Pose Controller for CyberDuck V2.

Visualizes the CyberDuck V2 robot using `mujoco.viewer` with interactive
joint manipulation, preset poses (standing, squatting, stepping, bowing),
dynamic walking gait demonstration, and headless/CLI fallback support for
headless environments or remote servers.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

# Reconfigure stdout/stderr encoding to UTF-8 on Windows for safe console printing
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    # Set Windows High-DPI awareness (prevents shrunken/corrupted OpenGL viewport on laptop displays)
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            import ctypes
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

import numpy as np

# Ensure repository root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robot.robot_spec import MODEL_NAME, MODEL_PATH, NUM_ACTIONS, NUM_OBSERVATIONS
from sim.env.policy_contract import validate_model_identity
from sim.env.run_parallel_sim import resolve_v2_model_path

try:
    from sim.env.env_config import (
        _DEFAULT_CFG,
        compute_observations,
        compute_gait_phase,
        quat_to_yaw,
        DEFAULT_NOMINAL_QPOS,
        scale_actions,
        clip_action_rates,
    )
    DEFAULT_KP = _DEFAULT_CFG.KP
    DEFAULT_KD = _DEFAULT_CFG.KD
    DEFAULT_TORQUE_LIMIT = _DEFAULT_CFG.TORQUE_LIMIT
except Exception:
    _DEFAULT_CFG = None
    DEFAULT_KP = 13.5
    DEFAULT_KD = 0.9
    DEFAULT_TORQUE_LIMIT = 1.0
    compute_gait_phase = None
    quat_to_yaw = None
    DEFAULT_NOMINAL_QPOS = None

try:
    from sim.env.terrain_curriculum import (
        apply_stage,
        apply_stair_stage,
        STAGES,
        STAIR_STAGES,
        stage_goal_xy,
        get_stage_config,
        is_in_goal_zone,
        check_stage_out_of_bounds,
        stage_max_episode_steps,
    )
except Exception:
    apply_stage = None
    apply_stair_stage = None
    STAGES = []
    STAIR_STAGES = []

try:
    from sim.env.run_parallel_sim import extract_filtered_head_tof_range, extract_filtered_lidar_ranges
except Exception:
    extract_filtered_head_tof_range = None
    extract_filtered_lidar_ranges = None

try:
    from sim.behaviors.active_head_scanner import ActiveHeadScanner, rangefinder_world_hit_kwargs
    from sim.behaviors.nav_planner import (
        LidarWaypointPlanner, NavPlannerConfig, curriculum_lookahead,
        apply_stage3_lane_command, slew_limit_stage3_command,
    )
except Exception:
    ActiveHeadScanner = None
    rangefinder_world_hit_kwargs = None
    LidarWaypointPlanner = None
    NavPlannerConfig = None

try:
    import mujoco
    import mujoco.viewer
    _MUJOCO_AVAILABLE = True
except ImportError:
    _MUJOCO_AVAILABLE = False

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False

try:
    from sim.behaviors.advanced_gaits import (
        BipedalGaitGenerator,
        GaitPattern,
        AdvancedBehaviorController,
    )
    _ADVANCED_GAITS_AVAILABLE = True
except Exception:
    _ADVANCED_GAITS_AVAILABLE = False

try:
    from sim.perception.vision_tracker import (
        TargetColor,
        ColorBlobTracker,
        VisualServoingHeadController,
        render_head_camera,
    )
    _VISION_TRACKER_AVAILABLE = True
except Exception:
    _VISION_TRACKER_AVAILABLE = False


# Joint names matching MuJoCo MJCF and URDF specifications
JOINT_NAMES = [
    "head_yaw",
    "head_pitch",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee_pitch",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee_pitch",
]

# Physical joint range limits for MG996R servo actuators (in radians)
JOINT_LIMITS: Dict[str, Tuple[float, float]] = {
    "head_yaw": (-1.57, 1.57),          # ±90 deg
    "head_pitch": (-0.52, 0.78),        # -30 to +45 deg
    "left_hip_roll": (-0.44, 0.44),     # ±25 deg
    "left_hip_pitch": (-0.87, 0.87),    # ±50 deg
    "left_knee_pitch": (0.0, 1.48),     # 0 to 85 deg
    "right_hip_roll": (-0.44, 0.44),    # ±25 deg
    "right_hip_pitch": (-0.87, 0.87),   # ±50 deg
    "right_knee_pitch": (0.0, 1.48),    # 0 to 85 deg
}

# Rest height and nominal pose configuration matching training environment
RESTING_SPAWN_HEIGHT: float = 0.194


def _resolve_spawn_z(model: Any) -> float:
    """Resolve native resting root Z from MJCF qpos0, falling back to RESTING_SPAWN_HEIGHT."""
    if len(getattr(model, "qpos0", [])) >= 3 and float(model.qpos0[2]) > 0.0:
        return float(model.qpos0[2])
    return RESTING_SPAWN_HEIGHT


def _reset_viewer_robot(
    model: Any,
    data: Any,
    joint_targets: Optional[np.ndarray] = None,
    full_reset: bool = True,
) -> None:
    """Reset robot root pose at native spawn Z, joint angles, and velocities."""
    if full_reset:
        mujoco.mj_resetData(model, data)
    data.qpos[0:3] = [0.0, 0.0, _resolve_spawn_z(model)]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    if joint_targets is not None:
        data.qpos[7:15] = joint_targets
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _setup_viewer_scene(
    model_path: Union[str, Path],
    dt: float,
    stage: int,
    stairs: bool,
    pose: str,
) -> Tuple[Any, Any, np.ndarray]:
    """Load MJCF model, apply curriculum stage (including Stage 0), and spawn at native height."""
    model_str = str(resolve_v2_model_path(model_path))
    if not os.path.exists(model_str):
        raise FileNotFoundError(f"Model file not found: {model_str}")
    model = mujoco.MjModel.from_xml_path(model_str)
    model.opt.timestep = dt
    if stairs and apply_stair_stage is not None:
        apply_stair_stage(model, stage)
    else:
        apply_stage(model, stage)
    data = mujoco.MjData(model)
    mujoco.mj_setConst(model, data)
    target_pose = np.array(POSE_PRESETS.get(pose, POSE_PRESETS["stand"]), dtype=np.float32)
    _reset_viewer_robot(model, data, target_pose, full_reset=True)
    return model, data, target_pose

# Standard pose presets for testing stability and kinodynamics
POSE_PRESETS: Dict[str, List[float]] = {
    "stand": [0.0, 0.0, 0.0, -0.15, 0.15, 0.0, -0.15, 0.15],
    "squat": [0.0, 0.0, 0.0, -0.20, 0.40, 0.0, -0.20, 0.40],
    "sit": [0.0, 0.0, 0.0, 0.70, 1.35, 0.0, 0.70, 1.35],
    "lie": [0.0, 0.0, 0.0, -0.65, 0.05, 0.0, -0.65, 0.05],
    "left_step": [0.0, 0.0, -0.10, 0.30, 0.40, 0.05, -0.20, 0.10],
    "right_step": [0.0, 0.0, 0.05, -0.20, 0.10, 0.10, 0.30, 0.40],
    "bow": [0.0, 0.35, 0.0, -0.30, 0.30, 0.0, -0.30, 0.30],
}


def build_arg_parser() -> argparse.ArgumentParser:
    """Build command-line interface argument parser."""
    parser = argparse.ArgumentParser(
        description="CyberDuck V2 Interactive 3D Viewer & Kinematic Controller",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Path to CyberDuck V2 MJCF model XML file",
    )
    parser.add_argument(
        "--pose",
        type=str,
        default="stand",
        choices=list(POSE_PRESETS.keys()),
        help="Nominal pose preset to initialize robot",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Simulation run duration in seconds (None runs indefinitely)",
    )
    parser.add_argument(
        "--gait-demo",
        action="store_true",
        help="Execute dynamic periodic walking gait demonstration",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run in headless simulation mode without opening a GUI window",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive terminal command prompt to manipulate joints",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=0.002,
        help="Physics simulation timestep in seconds",
    )
    parser.add_argument(
        "--policy",
        type=str,
        default=None,
        help="Path to trained RL policy checkpoint (.pt or .onnx)",
    )
    parser.add_argument(
        "--cmd-vel",
        type=float,
        nargs=3,
        default=[0.2, 0.0, 0.0],
        metavar=("VX", "VY", "WZ"),
        help="Target velocity command [vx (m/s), vy (m/s), wz (rad/s)] for policy",
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=0,
        choices=[0, 1, 2, 3],
        help="Terrain curriculum stage (0=flat/wide, 1=low hurdles, 2=med hurdles, 3=high hurdles)",
    )
    parser.add_argument(
        "--stairs",
        action="store_true",
        help="Enable two-way bridge staircase terrain mode (no railings)",
    )
    parser.add_argument(
        "--opencv",
        action="store_true",
        help="Launch resilient OpenCV-based 3D live viewer window (immune to GPU/GLFW black-screen driver bugs)",
    )
    parser.add_argument(
        "--record",
        type=str,
        default=None,
        metavar="FILE.mp4",
        help="Record simulation video directly to an MP4 video file",
    )
    parser.add_argument(
        "--auto-reset",
        dest="auto_reset",
        action="store_true",
        default=True,
        help="Automatically reset robot to nominal standing pose when it falls",
    )
    parser.add_argument(
        "--no-auto-reset",
        dest="auto_reset",
        action="store_false",
        help="Disable automatic reset on fall",
    )
    parser.add_argument(
        "--gait",
        type=str,
        default="waddle",
        choices=["waddle", "walk", "spot_turn", "head_dance"],
        help="Bipedal gait demonstration pattern (waddle, walk, spot_turn, head_dance)",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Enable AI Vision Visual Servoing to track target using onboard head camera",
    )
    parser.add_argument(
        "--target-color",
        type=str,
        default="yellow",
        choices=["yellow", "red", "green", "blue"],
        help="Color target to track with visual servoing (default: yellow)",
    )
    parser.add_argument(
        "--legacy-observation-schema",
        type=Path,
        default=None,
        help="Verified JSON observation schema for legacy checkpoint/ONNX without embedded schema",
    )
    parser.add_argument(
        "--nav",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable active brow-ToF scanning + waypoint avoidance (default: auto when policy runs on obstacle stage)",
    )
    return parser


_SHARED_GAIT_GEN = BipedalGaitGenerator() if _ADVANCED_GAITS_AVAILABLE else None


def compute_gait_targets(t: float, frequency: float = 1.0, pattern: str = "waddle") -> np.ndarray:
    """Generate periodic joint angles for bipedal stepping demonstration."""
    if _SHARED_GAIT_GEN is not None:
        pat = GaitPattern.WADDLE
        if pattern in ("walk", "walking"):
            pat = GaitPattern.WALK
        elif pattern in ("spot_turn", "spot_turn_left", "turn"):
            pat = GaitPattern.SPOT_TURN_LEFT
        elif pattern in ("spot_turn_right",):
            pat = GaitPattern.SPOT_TURN_RIGHT
        elif pattern in ("head_dance", "dance"):
            pat = GaitPattern.HEAD_DANCE
        return _SHARED_GAIT_GEN.compute_gait(t, pattern=pat, freq=frequency)

    omega = 2.0 * math.pi * frequency
    phase = omega * t
    s = math.sin(phase)

    # Lateral weight shift: roll pelvis toward support foot
    roll_amp = 0.04
    l_roll = roll_amp * s
    r_roll = roll_amp * s

    # Leg swing: hip pitch centered around nominal -0.15 rad
    pitch_amp = 0.06
    l_pitch = -0.15 - pitch_amp * s
    r_pitch = -0.15 + pitch_amp * s

    # Knee flexion: raise swing foot centered around nominal +0.15 rad
    knee_amp = 0.10
    l_knee = 0.15 + knee_amp * max(0.0, s)
    r_knee = 0.15 + knee_amp * max(0.0, -s)

    # Head counter-motion
    head_yaw = -0.05 * s
    head_pitch = 0.02

    raw_targets = np.array([
        head_yaw,
        head_pitch,
        l_roll,
        l_pitch,
        l_knee,
        r_roll,
        r_pitch,
        r_knee,
    ], dtype=np.float32)

    # Enforce physical MG996R servo limits
    clamped_targets = np.empty_like(raw_targets)
    for i, jname in enumerate(JOINT_NAMES):
        low, high = JOINT_LIMITS[jname]
        clamped_targets[i] = np.clip(raw_targets[i], low, high)

    return clamped_targets


def apply_pd_control(
    model: Any,
    data: Any,
    target_positions: np.ndarray,
    kp: float = DEFAULT_KP,
    kd: float = DEFAULT_KD,
    torque_limit: float = DEFAULT_TORQUE_LIMIT,
) -> np.ndarray:
    """Compute and apply PD torques to simulate MG996R position servos."""
    current_positions = data.qpos[7:15]
    current_velocities = data.qvel[6:14]

    torques = kp * (target_positions - current_positions) - kd * current_velocities
    clamped_torques = np.clip(torques, -torque_limit, torque_limit)
    data.ctrl[:] = clamped_torques
    return clamped_torques


def get_robot_state(model: Any, data: Any) -> Dict[str, Any]:
    """Extract comprehensive kinodynamic state from MuJoCo data structure."""
    root_pos = np.array(data.qpos[0:3], dtype=np.float32)
    root_quat = np.array(data.qpos[3:7], dtype=np.float32)
    joint_angles = np.array(data.qpos[7:15], dtype=np.float32)
    joint_vels = np.array(data.qvel[6:14], dtype=np.float32)
    joint_torques = np.array(data.ctrl[:], dtype=np.float32)

    # Foot touch contact sensors
    left_touch = float(data.sensordata[10]) if len(data.sensordata) > 10 else 0.0
    right_touch = float(data.sensordata[11]) if len(data.sensordata) > 11 else 0.0

    # Projected gravity
    w, x, y, z = root_quat
    grav_z = 2.0 * (x * x + y * y) - 1.0

    is_stable = bool(
        root_pos[2] >= 0.130
        and grav_z < -0.81915
        and np.all(np.isfinite(data.qpos))
        and np.all(np.isfinite(data.qvel))
    )

    return {
        "root_pos": root_pos,
        "root_quat": root_quat,
        "grav_z": grav_z,
        "joint_angles": joint_angles,
        "joint_vels": joint_vels,
        "joint_torques": joint_torques,
        "left_touch": left_touch,
        "right_touch": right_touch,
        "is_stable": is_stable,
    }


def extract_viewer_observation(
    model: Any,
    data: Any,
    cmd_vel: Union[Tuple[float, float, float], List[float], np.ndarray] = (0.2, 0.0, 0.0),
    last_actions: Optional[np.ndarray] = None,
    obs_dim: Optional[int] = None,
    episode_step: int = 0,
    control_dt: float = 0.02,
    sim_step: Optional[int] = None,
    observation_schema: Optional[Dict[str, Any]] = None,
    embed_phase_clock: Optional[bool] = None,
    period: float = 0.8,
) -> np.ndarray:
    """Extract the V2 42-dimensional observation vector from MuJoCo simulation data.

    Matches the observation specification of CyberDuck V2 RL environment:
    - Base angular velocity [wx, wy, wz] (3) from gyro sensor (sensordata 3:6)
    - Projected gravity vector [gx, gy, gz] (3) from orientation quaternion (sensordata 6:10)
    - Velocity commands [vx, vy, wz] (3)
    - Joint positions [q1..q8] (8) from encoder sensors (sensordata 12:20)
    - Joint velocities [dq1..dq8] (8) from encoder velocity sensors (sensordata 20:28)
    - Previous actions [a1..a8] (8)
    - Feet contact sensors (4) from touch sensors (sensordata 10, 11, zero padded)
    - Optional LiDAR ranges (5) from rangefinder sensors (sensordata 28:33, clipped to max range)
    """
    from sim.env.policy_contract import phase_clock_for_schema, validate_observation_schema

    if sim_step is not None:
        episode_step = sim_step

    if observation_schema is not None:
        schema = validate_observation_schema(observation_schema)
        if obs_dim is not None and int(obs_dim) != schema["obs_dim"]:
            raise ValueError(f"obs_dim ({obs_dim}) conflicts with observation_schema obs_dim ({schema['obs_dim']})")
        eff_obs_dim = schema["obs_dim"]
        eff_control_dt = schema["control_dt"]
        eff_period = schema["period"]
        phase_clock = phase_clock_for_schema(schema, episode_step)
    else:
        eff_obs_dim = NUM_OBSERVATIONS if obs_dim is None else int(obs_dim)
        if eff_obs_dim != NUM_OBSERVATIONS:
            raise ValueError(f"Unsupported viewer obs_dim: {eff_obs_dim}")
        eff_control_dt = float(control_dt)
        eff_period = float(period)
        use_clock = True if embed_phase_clock is None else bool(embed_phase_clock)
        if use_clock and compute_gait_phase is not None:
            _, clock_sin, clock_cos = compute_gait_phase(
                episode_step, dt_control=eff_control_dt, period=eff_period
            )
            phase_clock = np.array([clock_sin, clock_cos], dtype=np.float32)
        else:
            phase_clock = None

    if eff_obs_dim != NUM_OBSERVATIONS:
        raise ValueError(f"V2 viewer requires {NUM_OBSERVATIONS} observations, got {eff_obs_dim}")

    if last_actions is None:
        last_actions = np.zeros(8, dtype=np.float32)
    else:
        last_actions = np.asarray(last_actions, dtype=np.float32)

    # 1. Base angular velocity (sensordata 3:6)
    base_ang_vel = np.array(data.sensordata[3:6], dtype=np.float32)

    # 2. Projected gravity from quaternion (sensordata 6:10)
    w, x, y, z = data.sensordata[6:10]
    proj_grav = np.array(
        [
            2.0 * (w * y - x * z),
            -2.0 * (w * x + y * z),
            2.0 * (x * x + y * y) - 1.0,
        ],
        dtype=np.float32,
    )

    # 3. Target velocity commands [vx, vy, wz]
    cmd = np.asarray(cmd_vel, dtype=np.float32)

    # 4. Joint positions & velocities (sensordata 12:28)
    joint_pos = np.array(data.sensordata[12:20], dtype=np.float32)
    joint_vel = np.array(data.sensordata[20:28], dtype=np.float32)

    # 5. Foot contact sensors: left (10), right (11) binarized > 0.1 N, padded to 4 dims
    left_touch = float(data.sensordata[10]) if len(data.sensordata) > 10 else 0.0
    right_touch = float(data.sensordata[11]) if len(data.sensordata) > 11 else 0.0
    foot_contact = np.array(
        [1.0 if left_touch > 0.1 else 0.0, 1.0 if right_touch > 0.1 else 0.0, 0.0, 0.0],
        dtype=np.float32,
    )

    # 6. LiDAR ranges (sensordata 28:33) only for 42-dim layout
    if eff_obs_dim != 42:
        lidar_ranges = None
    elif extract_filtered_lidar_ranges is not None:
        lidar_ranges = extract_filtered_lidar_ranges(model, data, obs_dim=eff_obs_dim, lidar_max=2.0)
    elif len(data.sensordata) >= 33:
        raw_lidar = np.array(data.sensordata[28:33], dtype=np.float32)
        lidar_ranges = np.where(raw_lidar < 0.0, 2.0, raw_lidar)
    else:
        lidar_ranges = np.full(5, 2.0, dtype=np.float32)

    return compute_observations(
        base_ang_vel=base_ang_vel,
        proj_grav=proj_grav,
        commands=cmd,
        joint_pos=joint_pos,
        joint_vel=joint_vel,
        last_actions=last_actions,
        foot_contact=foot_contact,
        lidar_ranges=lidar_ranges,
        phase_clock=phase_clock,
    )


def resolve_viewer_model_path(model_arg=None, policy_path=None) -> str:
    """Resolve a V2 MJCF and reject missing, retired, or conflicting checkpoint identity."""
    metadata = {}
    if policy_path is not None:
        p = Path(policy_path)
        if not p.exists():
            raise FileNotFoundError(f"Policy file not found: {p}")
        if p.suffix.lower() == ".onnx":
            import onnxruntime as ort
            metadata = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]).get_modelmeta().custom_metadata_map
        else:
            import torch
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            metadata = ckpt if isinstance(ckpt, dict) else {}
        normalized_metadata = dict(metadata)
        if normalized_metadata.get("model_path"):
            normalized_metadata["model_path"] = str(normalized_metadata["model_path"]).replace("\\", "/")
        validate_model_identity(normalized_metadata, MODEL_NAME)
    if model_arg is not None:
        selected = resolve_v2_model_path(model_arg)
    else:
        selected = resolve_v2_model_path(MODEL_PATH)
    if policy_path:
        print(f"[POLICY] model={selected} checkpoint={policy_path}")
    return str(selected)


def _validate_viewer_policy_dimensions(policy):
    if hasattr(policy, "get_inputs"):
        obs_width = policy.get_inputs()[0].shape[-1]
        action_width = policy.get_outputs()[0].shape[-1]
    else:
        import torch.nn as nn
        layers = [m for m in policy.modules() if isinstance(m, nn.Linear)]
        obs_width, action_width = layers[0].in_features, layers[-1].out_features
    if obs_width != NUM_OBSERVATIONS or action_width != NUM_ACTIONS:
        raise ValueError(f"Unsupported viewer policy dimensions: obs={obs_width}, actions={action_width}")
    return int(obs_width)


def _attach_viewer_policy_schema(policy: Any, obs_width: int, legacy_observation_schema: Optional[Dict[str, Any]], require_schema: bool) -> Any:
    from sim.env.policy_contract import validate_observation_schema

    metadata = dict(getattr(policy, "_model_metadata", {}))
    raw_schema = metadata.get("observation_schema")
    if raw_schema is None and legacy_observation_schema is None:
        if require_schema:
            raise ValueError("Legacy policy has no observation_schema; provide an explicit verified legacy schema")
        policy._observation_schema = None
        return policy
    try:
        parsed = json.loads(raw_schema) if isinstance(raw_schema, str) else (raw_schema if raw_schema is not None else legacy_observation_schema)
        schema = validate_observation_schema(parsed)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid policy observation_schema") from exc
    if schema["obs_dim"] != obs_width:
        raise ValueError(f"observation_schema obs_dim ({schema['obs_dim']}) disagrees with policy input width ({obs_width})")
    if schema["obs_dim"] != NUM_OBSERVATIONS:
        raise ValueError(f"V2 viewer policies require {NUM_OBSERVATIONS} observations")
    policy._observation_schema = schema
    return policy


def load_viewer_policy(
    policy_path: Union[str, Path],
    obs_dim: int = NUM_OBSERVATIONS,
    action_dim: int = 8,
    legacy_observation_schema: Optional[Dict[str, Any]] = None,
    require_schema: bool = False,
) -> Any:
    """Load trained RL policy from PyTorch (.pt) or ONNX (.onnx) file.

    Returns:
        torch.nn.Module (eval mode) for PyTorch checkpoints,
        or onnxruntime.InferenceSession for ONNX models.
    """
    p_path = Path(policy_path).resolve()
    if not p_path.exists():
        raise FileNotFoundError(f"Policy file not found at {p_path}")
    resolve_viewer_model_path(policy_path=p_path)

    suffix = p_path.suffix.lower()
    if suffix == ".onnx":
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError(
                "onnxruntime is required to load .onnx policies. Run: pip install onnxruntime"
            ) from e
        session = ort.InferenceSession(str(p_path), providers=["CPUExecutionProvider"])
        obs_width = _validate_viewer_policy_dimensions(session)
        session._model_metadata = dict(session.get_modelmeta().custom_metadata_map)
        return _attach_viewer_policy_schema(session, obs_width, legacy_observation_schema, require_schema)

    from tools.robot.export_policy import load_actor_from_checkpoint
    actor = load_actor_from_checkpoint(p_path, obs_dim=obs_dim, action_dim=action_dim)
    obs_width = _validate_viewer_policy_dimensions(actor)
    actor.eval()
    return _attach_viewer_policy_schema(actor, obs_width, legacy_observation_schema, require_schema)



def policy_step(policy: Any, obs: np.ndarray) -> np.ndarray:
    """Execute single inference forward pass with observation vector.

    Args:
        policy: Loaded policy (torch.nn.Module or onnxruntime.InferenceSession).
        obs: Observation vector of shape (obs_dim,) or (1, obs_dim).

    Returns:
        np.ndarray: Normalized action vector of shape (8,) bounded in [-1.0, 1.0].
    """
    obs_arr = np.asarray(obs, dtype=np.float32)
    if obs_arr.ndim == 1:
        obs_arr = obs_arr.reshape(1, -1)

    expected_dim = None
    if hasattr(policy, "get_inputs"):
        try:
            shape = policy.get_inputs()[0].shape
            if shape and isinstance(shape[-1], int):
                expected_dim = shape[-1]
        except Exception:
            expected_dim = None
    elif hasattr(policy, "modules"):
        for m in policy.modules():
            if hasattr(m, "in_features"):
                expected_dim = m.in_features
                break

    if obs_arr.shape[-1] != NUM_OBSERVATIONS:
        raise ValueError(f"V2 viewer requires {NUM_OBSERVATIONS} observations, got {obs_arr.shape[-1]}")
    if expected_dim is not None and expected_dim > 0:
        schema = getattr(policy, "_observation_schema", None)
        if schema is not None and obs_arr.shape[-1] != schema["obs_dim"]:
            raise ValueError(f"Policy observation mismatch: {obs_arr.shape[-1]} vs {schema['obs_dim']}")
        if obs_arr.shape[-1] != expected_dim:
            raise ValueError(f"Policy observation mismatch: {obs_arr.shape[-1]} vs {expected_dim}")

    # Check for ONNX Runtime session
    if hasattr(policy, "run") and hasattr(policy, "get_inputs"):
        input_name = policy.get_inputs()[0].name
        output = policy.run(None, {input_name: obs_arr})[0]
        actions = np.asarray(output, dtype=np.float32).ravel()
    else:
        # PyTorch model
        import torch
        with torch.no_grad():
            obs_tensor = torch.from_numpy(obs_arr)
            from tools.robot.export_policy import policy_actor_forward
            if hasattr(policy, "forward_actor"):
                out = policy.forward_actor(obs_tensor)
            else:
                out = policy_actor_forward(policy, obs_tensor)
            actions = out.cpu().numpy().ravel().astype(np.float32)

    if actions.shape != (8,) or not np.isfinite(actions).all():
        raise ValueError("Invalid policy action shape or non-finite action")
    return np.clip(actions, -1.0, 1.0).astype(np.float32)


def _maybe_hot_reload_policy(
    policy_path: Optional[Union[str, Path]],
    current_policy: Any,
    last_mtime: float,
    last_check_wall: float,
    check_interval: float = 1.0,
    now: Optional[float] = None,
    legacy_observation_schema: Optional[Dict[str, Any]] = None,
    require_schema: bool = False,
) -> Tuple[Any, float, float]:
    """Check if policy file on disk has updated mtime and hot-reload weights.

    Throttles stat calls to at most once per `check_interval` seconds. Safely falls
    back to current_policy on any exception (e.g. file lock, half-written checkpoint).
    """
    now_t = time.time() if now is None else float(now)
    if not policy_path or current_policy is None or (now_t - last_check_wall) < check_interval:
        return (current_policy, last_mtime, last_check_wall)

    try:
        mtime = os.path.getmtime(str(policy_path))
        if mtime > last_mtime:
            if require_schema or legacy_observation_schema is not None:
                new_policy = load_viewer_policy(
                    policy_path,
                    legacy_observation_schema=legacy_observation_schema,
                    require_schema=require_schema,
                )
            else:
                new_policy = load_viewer_policy(policy_path)
            current_model = getattr(current_policy, "_model_metadata", {})
            new_model = getattr(new_policy, "_model_metadata", {})
            if current_model and new_model and current_model != new_model:
                raise ValueError("Hot-reload model metadata changed; reopen the viewer")
            current_schema = getattr(current_policy, "_observation_schema", None)
            new_schema = getattr(new_policy, "_observation_schema", None)
            if current_schema != new_schema:
                raise ValueError("Hot-reload observation_schema changed; reopen the viewer")
            print(f"\n[HOT-RELOAD] Đã tải trọng số policy mới từ {policy_path} (mtime={mtime:.1f})")
            return (new_policy, mtime, now_t)
        return (current_policy, last_mtime, now_t)
    except Exception as exc:
        print(f"[HOT-RELOAD] Keeping last valid policy: {exc}")
        return (current_policy, last_mtime, now_t)


def _step_viewer_policy_control(
    policy: Any,
    model: Any,
    data: Any,
    cmd_vel: Union[Tuple[float, float, float], List[float], np.ndarray],
    last_actions: np.ndarray,
    last_targets: np.ndarray,
    episode_step: int,
    control_dt: float,
    head_scan: Optional[Tuple[float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    schema = getattr(policy, "_observation_schema", None)
    obs = extract_viewer_observation(
        model,
        data,
        cmd_vel=cmd_vel,
        last_actions=last_actions,
        obs_dim=schema["obs_dim"] if schema is not None else NUM_OBSERVATIONS,
        episode_step=episode_step,
        control_dt=control_dt,
        observation_schema=schema,
    )
    actions = policy_step(policy, obs)
    scaled_targets = scale_actions(actions, _DEFAULT_CFG, nominal_centered=True)
    if head_scan is not None:
        scaled_targets[0], scaled_targets[1] = head_scan
    max_vel = _DEFAULT_CFG.MAX_VELOCITY if _DEFAULT_CFG else 6.0
    targets = clip_action_rates(scaled_targets, last_targets, dt=control_dt, max_velocity=max_vel)
    return targets, targets, actions


def _init_viewer_nav_context(
    model: Any,
    policy: Any,
    use_nav: Optional[bool],
    nav_goal_xy: Optional[Tuple[float, float]] = None,
    control_dt: float = 0.02,
    stage: int = 0,
) -> Dict[str, Any]:
    """Build active brow-ToF scanner & planner context for viewer navigation."""
    tof_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "site_head_tof")
    tof_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "head_tof")
    tof_sensor_adr = int(model.sensor_adr[tof_sensor_id]) if tof_sensor_id != -1 else -1

    has_active_pillars = False
    stair_gids = []
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname.startswith("pillar_") and float(model.geom_pos[gid, 2]) > 0.0:
            has_active_pillars = True
        if ("stair" in gname or "platform" in gname or gname == "floor_exit") and float(model.geom_pos[gid, 2] + model.geom_size[gid, 2]) > 0.0:
            stair_gids.append(gid)

    has_active_stairs = bool(stair_gids)
    stair_min_x = float(min(model.geom_pos[g, 0] - model.geom_size[g, 0] for g in stair_gids)) if stair_gids else 0.08
    stair_max_x = float(max(model.geom_pos[g, 0] + model.geom_size[g, 0] for g in stair_gids)) if stair_gids else 1.10
    stair_half_w = float(min(model.geom_size[g, 1] for g in stair_gids)) if stair_gids else 0.45

    enabled = bool(use_nav) if use_nav is not None else bool(policy is not None and has_active_pillars)
    can_scan = enabled and (ActiveHeadScanner is not None) and (LidarWaypointPlanner is not None) and (tof_sensor_adr >= 0)
    stage3_active = bool(can_scan and has_active_pillars and has_active_stairs)
    stage2_active = bool(can_scan and has_active_pillars and not has_active_stairs and int(stage) == 2)
    smooth_nav_active = bool(stage3_active or stage2_active)
    return {
        "enabled": can_scan,
        "scanner": ActiveHeadScanner(max_range_m=2.0) if ActiveHeadScanner is not None else None,
        "planner": (
            LidarWaypointPlanner(
                NavPlannerConfig.curriculum()
                if smooth_nav_active else NavPlannerConfig(safe_dist=0.75, max_vx=0.25, max_wz=0.55)
            )
            if (LidarWaypointPlanner is not None and NavPlannerConfig is not None)
            else None
        ),
        "tof_site_id": tof_site_id,
        "tof_sensor_adr": tof_sensor_adr,
        "nav_goal_xy": tuple(nav_goal_xy) if nav_goal_xy is not None else stage_goal_xy(stage),
        "stage": int(stage),
        "stage_cfg": get_stage_config(stage),
        "goal_hold_steps": 0,
        "goal_hold_required_steps": max(1, int(round(1.0 / float(control_dt)))),
        "in_goal_zone": False,
        "goal_reached": False,
        "out_of_bounds": False,
        "fail_reason": None,
        "task_status": "WALK" if policy is not None else "STANDBY",
        "command": (0.0, 0.0, 0.0),
        "head_scan": None,
        "max_episode_steps": stage_max_episode_steps(stage),
        "stage2_active": stage2_active,
        "stage3_active": stage3_active,
        "stair_min_x": stair_min_x,
        "stair_max_x": stair_max_x,
        "stair_half_w": stair_half_w,
        "last_stage3_cmd": np.zeros(3, dtype=np.float32),
        "stage3_escape_yaw": 0.0,
        "control_dt": float(control_dt),
    }


def _reset_viewer_nav_state(nav_ctx: Dict[str, Any]) -> None:
    """Clear navigation scan memory and Stage 3 command history on reset."""
    if nav_ctx.get("scanner") is not None:
        nav_ctx["scanner"].reset()
    if "last_stage3_cmd" in nav_ctx:
        nav_ctx["last_stage3_cmd"][:] = 0.0
        nav_ctx["stage3_escape_yaw"] = 0.0
    nav_ctx.update(goal_hold_steps=0, in_goal_zone=False, goal_reached=False,
                   out_of_bounds=False, fail_reason=None, task_status="WALK",
                   command=(0.0, 0.0, 0.0), head_scan=None)


def _update_viewer_goal_grade(model, data, nav_ctx, base_cmd_vel) -> str:
    """Grade one policy control tick and stop the command throughout the goal hold."""
    if nav_ctx["goal_reached"]:
        nav_ctx["task_status"] = "PASS"
        return "PASS"
    x, y = map(float, data.qpos[:2])
    edge_oob, corridor_oob = check_stage_out_of_bounds(
        x, y, nav_ctx["stage_cfg"], stair_min_x=nav_ctx["stair_min_x"],
        stair_max_x=nav_ctx["stair_max_x"], stair_half_w=nav_ctx["stair_half_w"],
    )
    if edge_oob or corridor_oob:
        nav_ctx["out_of_bounds"] = True
        nav_ctx["fail_reason"] = "OUT_OF_BOUNDS"
    elif not get_robot_state(model, data)["is_stable"]:
        nav_ctx["fail_reason"] = "FALLEN"
    if nav_ctx["fail_reason"] is not None:
        nav_ctx.update(in_goal_zone=False, goal_hold_steps=0,
                       command=(0.0, 0.0, 0.0), head_scan=None)
        status = "FAIL:" + nav_ctx["fail_reason"]
    elif is_in_goal_zone(x, y, nav_ctx["stage_cfg"]):
        nav_ctx["in_goal_zone"] = True
        nav_ctx["goal_hold_steps"] += 1
        nav_ctx["command"] = (0.0, 0.0, 0.0)
        nav_ctx["head_scan"] = None
        nav_ctx["last_stage3_cmd"][:] = 0.0
        nav_ctx["stage3_escape_yaw"] = 0.0
        nav_ctx["goal_reached"] = nav_ctx["goal_hold_steps"] >= nav_ctx["goal_hold_required_steps"]
        status = "PASS" if nav_ctx["goal_reached"] else "HOLD"
    else:
        nav_ctx.update(in_goal_zone=False, goal_hold_steps=0, command=tuple(base_cmd_vel))
        status = "WALK"
    nav_ctx["task_status"] = status
    return status


def _read_viewer_tof(model: Any, data: Any, nav_ctx: Dict[str, Any]) -> float:
    """Read filtered brow ToF range in meters."""
    if extract_filtered_head_tof_range is None or nav_ctx["tof_sensor_adr"] < 0:
        return 2.0
    return float(
        extract_filtered_head_tof_range(
            model,
            data,
            lidar_max=2.0,
            site_id=nav_ctx["tof_site_id"],
            sensor_adr=nav_ctx["tof_sensor_adr"],
        )
    )


def _step_viewer_nav(
    model: Any,
    data: Any,
    nav_ctx: Dict[str, Any],
    sim_time_s: float,
    base_cmd_vel: Tuple[float, float, float],
) -> Tuple[Tuple[float, float, float], Optional[Tuple[float, float]], float]:
    """Update active ToF sweep buffer and compute obstacle-avoidance velocity command."""
    tof_m = _read_viewer_tof(model, data, nav_ctx)
    if nav_ctx.get("in_goal_zone") or nav_ctx.get("goal_reached") or nav_ctx.get("fail_reason"):
        return (0.0, 0.0, 0.0), None, tof_m
    if not nav_ctx["enabled"]:
        return tuple(float(x) for x in base_cmd_vel), None, tof_m

    pos_xy = np.asarray(data.qpos[:2], dtype=np.float32)
    yaw = float(quat_to_yaw(data.qpos[3:7]))
    head_yaw = float(data.sensordata[12]) if len(data.sensordata) > 13 else 0.0
    head_pitch = float(data.sensordata[13]) if len(data.sensordata) > 13 else 0.0
    stage3_active = bool(nav_ctx.get("stage3_active", False))
    stage2_active = bool(nav_ctx.get("stage2_active", False))
    smooth_nav = stage3_active or stage2_active
    ray_kwargs = {}
    site_id = int(nav_ctx.get("tof_site_id", -1))
    if (
        smooth_nav
        and site_id >= 0
        and rangefinder_world_hit_kwargs is not None
        and hasattr(data, "site_xpos")
        and hasattr(data, "site_xmat")
    ):
        ray_kwargs = rangefinder_world_hit_kwargs(
            tof_m, float(getattr(nav_ctx["scanner"], "max_range_m", 2.0)),
            data.site_xpos[site_id], data.site_xmat[site_id], yaw + head_yaw,
        )
    nav_ctx["scanner"].update(
        head_yaw, head_pitch, tof_m, sim_time_s, pos_xy=pos_xy, yaw=yaw, **ray_kwargs
    )
    rays = nav_ctx["scanner"].get_virtual_rays(sim_time_s, pos_xy=pos_xy, yaw=yaw)
    if smooth_nav:
        lookahead = curriculum_lookahead(float(pos_xy[1]))
        goal_arr = np.asarray(nav_ctx["nav_goal_xy"], dtype=np.float32)[:2]
        eff_goal = (
            np.array([min(float(goal_arr[0]), float(pos_xy[0]) + lookahead), float(goal_arr[1])], dtype=np.float32)
            if float(goal_arr[0]) > float(pos_xy[0]) else goal_arr
        )
        planner_kwargs = {"throttle_near_goal": False} if stage2_active else {}
        nav_cmd = nav_ctx["planner"].compute_command_from_quat(
            pos_xy=pos_xy,
            quat_wxyz=np.asarray(data.qpos[3:7], dtype=np.float32),
            goal_xy=eff_goal,
            lidar_ranges=rays,
            continuous_steering=True,
            escape_hint=nav_ctx.get("stage3_escape_yaw", 0.0),
            **planner_kwargs,
        )
        nav_ctx["stage3_escape_yaw"] = float(nav_cmd[2]) if nav_cmd[0] <= 1e-5 else 0.0
        if stage3_active:
            cfg = nav_ctx["planner"].cfg
            nav_cmd = apply_stage3_lane_command(
                nav_cmd, pos_xy, yaw, nav_ctx["stair_min_x"], nav_ctx["stair_half_w"],
                cfg.max_wz, lidar_ranges=rays, safe_dist=cfg.safe_dist,
                stop_dist=cfg.stop_dist, max_range=cfg.max_range,
            )
        nav_cmd = slew_limit_stage3_command(nav_cmd, nav_ctx["last_stage3_cmd"], nav_ctx.get("control_dt", 0.02))
        nav_ctx["last_stage3_cmd"][:] = nav_cmd
    else:
        nav_cmd = nav_ctx["planner"].compute_command_from_quat(
            pos_xy=np.asarray(data.qpos[:2], dtype=np.float32),
            quat_wxyz=np.asarray(data.qpos[3:7], dtype=np.float32),
            goal_xy=np.asarray(nav_ctx["nav_goal_xy"], dtype=np.float32),
            lidar_ranges=rays,
        )
    head_scan = nav_ctx["scanner"].desired_head_angles("SCAN_NAV", sim_time_s)
    return (float(nav_cmd[0]), float(nav_cmd[1]), float(nav_cmd[2])), head_scan, tof_m


def _render_tof_laser(viewer: Any, data: Any, nav_ctx: Dict[str, Any], tof_m: float) -> None:
    """Draw a live 3D ToF rangefinder beam inside passive MuJoCo viewer user_scn."""
    sid = int(nav_ctx.get("tof_site_id", -1))
    user_scn = getattr(viewer, "user_scn", None)
    if sid < 0 or user_scn is None:
        return
    origin = np.array(data.site_xpos[sid], dtype=np.float64)
    direction = np.array(data.site_xmat[sid], dtype=np.float64).reshape(3, 3)[:, 2]
    beam_len = float(np.clip(tof_m, 0.04, 2.0))
    end_pt = origin + beam_len * direction
    rgba = (
        np.array([1.0, 0.25, 0.12, 0.95], dtype=np.float32)
        if beam_len < 1.20
        else np.array([0.0, 0.95, 1.0, 0.85], dtype=np.float32)
    )
    user_scn.ngeom = 0
    if user_scn.maxgeom < 1:
        return
    geom = user_scn.geoms[0]
    mujoco.mjv_initGeom(
        geom,
        type=mujoco.mjtGeom.mjGEOM_LINE,
        size=np.zeros(3, dtype=np.float64),
        pos=np.zeros(3, dtype=np.float64),
        mat=np.eye(3, dtype=np.float64).ravel(),
        rgba=rgba,
    )
    mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 3.0, origin, end_pt)
    user_scn.ngeom = 1


def run_simulation_headless(
    model_path: Optional[Union[str, Path]] = None,
    pose: str = "stand",
    duration: float = 1.0,
    gait_demo: bool = False,
    policy_path: Optional[Union[str, Path]] = None,
    cmd_vel: Union[Tuple[float, float, float], List[float], np.ndarray] = (0.2, 0.0, 0.0),
    dt: float = 0.002,
    verbose: bool = False,
    stage: int = 0,
    stairs: bool = False,
    auto_reset: bool = True,
    gait: str = "waddle",
    track: bool = False,
    target_color: str = "yellow",
    legacy_observation_schema: Optional[Dict[str, Any]] = None,
    use_nav: Optional[bool] = None,
) -> Dict[str, Any]:
    """Execute a headless simulation without GUI window for verification and testing."""
    if not _MUJOCO_AVAILABLE:
        raise RuntimeError("MuJoCo library is not available in current environment.")

    model_path = resolve_viewer_model_path(model_path, policy_path)
    policy = (
        load_viewer_policy(policy_path, legacy_observation_schema=legacy_observation_schema, require_schema=True)
        if policy_path
        else None
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model, data, target_pose = _setup_viewer_scene(model_path, dt, stage, stairs, pose)

    total_steps = int(max(1, duration / dt))
    sim_time = 0.0

    policy_schema = getattr(policy, "_observation_schema", None) if policy is not None else None
    control_dt = float(policy_schema["control_dt"]) if policy_schema is not None else 0.02
    decimation = max(1, int(round(control_dt / dt)))
    policy_episode_step = 0
    last_actions = np.zeros(8, dtype=np.float32)
    last_targets = np.array(data.qpos[7:15], dtype=np.float32)
    targets = target_pose
    nav_ctx = _init_viewer_nav_context(model, policy, use_nav, control_dt=control_dt, stage=stage)
    eff_cmd_vel = tuple(float(x) for x in cmd_vel)
    run_failure = None
    run_oob = False

    # Setup visual servoing if requested
    blob_tracker = ColorBlobTracker(target_color) if (track and _VISION_TRACKER_AVAILABLE) else None
    servo_ctrl = VisualServoingHeadController() if (track and _VISION_TRACKER_AVAILABLE) else None
    cam_renderer = None
    if track and _VISION_TRACKER_AVAILABLE:
        try:
            cam_renderer = mujoco.Renderer(model, height=120, width=160)
        except Exception:
            cam_renderer = None

    for step_idx in range(total_steps):
        if policy is not None:
            if step_idx % decimation == 0:
                _update_viewer_goal_grade(model, data, nav_ctx, cmd_vel)
                run_failure = run_failure or nav_ctx["fail_reason"]
                run_oob = run_oob or nav_ctx["out_of_bounds"]
                eff_cmd_vel, head_scan, _ = _step_viewer_nav(model, data, nav_ctx, sim_time, cmd_vel)
                targets, last_targets, last_actions = _step_viewer_policy_control(
                    policy,
                    model,
                    data,
                    eff_cmd_vel,
                    last_actions,
                    last_targets,
                    policy_episode_step,
                    control_dt,
                    head_scan=head_scan,
                )
                policy_episode_step += 1
        elif gait_demo:
            targets = compute_gait_targets(sim_time, pattern=gait)
            if blob_tracker is not None and servo_ctrl is not None and cam_renderer is not None:
                try:
                    rgb = render_head_camera(model, data, camera_name="head_camera", renderer=cam_renderer)
                    res = blob_tracker.track(rgb)
                    y_tgt, p_tgt = servo_ctrl.update(res["norm_x"], res["norm_y"], res["detected"], dt=dt)
                    targets[0] = y_tgt
                    targets[1] = p_tgt
                except Exception:
                    pass
        else:
            targets = target_pose

        apply_pd_control(model, data, targets)
        mujoco.mj_step(model, data)
        sim_time += dt

        if policy is not None and auto_reset and step_idx % decimation == 0:
            state = get_robot_state(model, data)
            if nav_ctx["out_of_bounds"] or not state["is_stable"]:
                run_failure = run_failure or nav_ctx["fail_reason"] or "FALLEN"
                run_oob = run_oob or nav_ctx["out_of_bounds"]
                _reset_viewer_robot(model, data, target_pose, full_reset=False)
                policy_episode_step = 0
                last_actions = np.zeros(8, dtype=np.float32)
                last_targets = np.array(target_pose, dtype=np.float32)
                _reset_viewer_nav_state(nav_ctx)

    state = get_robot_state(model, data)
    if policy is not None and not nav_ctx["goal_reached"]:
        edge_oob, corridor_oob = check_stage_out_of_bounds(
            data.qpos[0], data.qpos[1], nav_ctx["stage_cfg"],
            stair_min_x=nav_ctx["stair_min_x"], stair_max_x=nav_ctx["stair_max_x"],
            stair_half_w=nav_ctx["stair_half_w"],
        )
        if edge_oob or corridor_oob:
            nav_ctx["out_of_bounds"] = True
            nav_ctx["fail_reason"] = "OUT_OF_BOUNDS"
        elif not state["is_stable"]:
            nav_ctx["fail_reason"] = nav_ctx["fail_reason"] or "FALLEN"
        nav_ctx["fail_reason"] = nav_ctx["fail_reason"] or run_failure or "MISSED_GOAL"
    task_status = ("PASS" if nav_ctx["goal_reached"] else "FAIL:" + nav_ctx["fail_reason"]
                   if nav_ctx["fail_reason"] else "STABLE" if state["is_stable"] else "STANDBY")
    return {
        "completed_steps": total_steps,
        "sim_time": sim_time,
        "final_root_z": float(state["root_pos"][2]),
        "final_joint_angles": state["joint_angles"],
        "is_stable": state["is_stable"],
        "left_touch": state["left_touch"],
        "right_touch": state["right_touch"],
        "goal_reached": bool(nav_ctx["goal_reached"]),
        "out_of_bounds": bool(nav_ctx["out_of_bounds"] or run_oob),
        "fail_reason": nav_ctx["fail_reason"],
        "task_status": task_status,
        "final_x": float(data.qpos[0]),
        "final_y": float(data.qpos[1]),
    }


def configure_viewer_camera(
    viewer_cam: Any,
    lookat: Tuple[float, float, float] = (0.0, 0.0, 0.15),
    distance: float = 1.2,
    azimuth: float = 135.0,
    elevation: float = -20.0,
) -> None:
    """Configure default viewer camera view angles to prevent black screen on hybrid GPUs.

    Explicitly sets focus point, distance, azimuth, and elevation for MuJoCo passive viewer.
    """
    viewer_cam.lookat[:] = list(lookat)
    viewer_cam.distance = distance
    viewer_cam.azimuth = azimuth
    viewer_cam.elevation = elevation


def run_interactive_viewer(
    model_path: Optional[Union[str, Path]] = None,
    pose: str = "stand",
    duration: Optional[float] = None,
    gait_demo: bool = False,
    policy_path: Optional[Union[str, Path]] = None,
    cmd_vel: Union[Tuple[float, float, float], List[float], np.ndarray] = (0.2, 0.0, 0.0),
    dt: float = 0.002,
    stage: int = 0,
    stairs: bool = False,
    auto_reset: bool = True,
    gait: str = "waddle",
    track: bool = False,
    target_color: str = "yellow",
    legacy_observation_schema: Optional[Dict[str, Any]] = None,
    use_nav: Optional[bool] = None,
):
    """Launch passive 3D MuJoCo viewer or fall back to headless/CLI mode."""
    if not _MUJOCO_AVAILABLE:
        print("[LỖI] Không tìm thấy thư viện mujoco. Vui lòng cài đặt: pip install mujoco")
        return

    model_path = resolve_viewer_model_path(model_path, policy_path)
    policy = (
        load_viewer_policy(policy_path, legacy_observation_schema=legacy_observation_schema, require_schema=True)
        if policy_path
        else None
    )
    if not os.path.exists(model_path):
        print(f"[LỖI] Không tìm thấy tệp mô hình: {model_path}")
        return

    model, data, target_qpos = _setup_viewer_scene(model_path, dt, stage, stairs, pose)

    print("=" * 70)
    print("  MICRODUCK 8-DOF (MG996R) - TRỰC QUAN HÓA 3D & KIỂM THỬ TƯ THẾ")
    print("=" * 70)
    print(f"  Mô hình      : {model_path}")
    print(f"  Tư thế gốc   : {pose}")
    if stage > 0 and STAGES and stage < len(STAGES):
        print(f"  Curriculum   : {STAGES[stage].description}")
    elif stage > 0:
        print(f"  Curriculum   : Stage {stage}")
    if policy_path:
        print(f"  Chế độ điều khiển: RL Policy Brain ({policy_path})")
        print(f"  Lệnh vận tốc     : vx={cmd_vel[0]:.2f} m/s, vy={cmd_vel[1]:.2f} m/s, wz={cmd_vel[2]:.2f} rad/s")
    else:
        print(f"  Chế độ bước  : {'Gait Demo (chu kỳ đi bộ sinh động)' if gait_demo else 'Static Pose'}")
    print(f"  Số khớp      : {len(JOINT_NAMES)} (2 đầu, 6 chân)")
    print("  Điều khiển   : PD position control mô phỏng servo MG996R")
    print("=" * 70)

    # Attempt to launch passive GUI viewer
    try:
        with mujoco.viewer.launch_passive(
            model, data, show_left_ui=False, show_right_ui=False
        ) as viewer:
            # Set explicit camera orientation to prevent black screen / uninitialized view on hybrid GPUs
            configure_viewer_camera(viewer.cam)
            # Track the robot base so the duck stays centered in view as it moves
            duck_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
            if duck_body_id == -1:
                duck_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
            if duck_body_id != -1:
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = duck_body_id
                viewer.cam.distance = 1.6
                viewer.cam.elevation = -20.0
                viewer.cam.azimuth = 135.0

            # Render visual geoms (0: environment, 1: dynamic, 2: visual meshes, 3: stairs/terrain with transparent robot hulls)
            viewer.opt.geomgroup[0] = 1
            viewer.opt.geomgroup[1] = 1
            viewer.opt.geomgroup[2] = 1
            viewer.opt.geomgroup[3] = 1
            viewer.opt.sitegroup[2] = 1
            viewer.opt.sitegroup[4] = 0
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = 0
            policy_schema = getattr(policy, "_observation_schema", None) if policy is not None else None
            control_dt = float(policy_schema["control_dt"]) if policy_schema is not None else 0.02
            nav_ctx = _init_viewer_nav_context(model, policy, use_nav, control_dt=control_dt, stage=stage)
            last_tof_m = _read_viewer_tof(model, data, nav_ctx)
            _render_tof_laser(viewer, data, nav_ctx, last_tof_m)
            viewer.sync()

            start_wall_time = time.time()
            sim_time = 0.0
            step_count = 0

            policy_mtime = 0.0
            last_reload_check = 0.0
            if policy_path and os.path.exists(str(policy_path)):
                try:
                    policy_mtime = os.path.getmtime(str(policy_path))
                    last_reload_check = time.time()
                except Exception:
                    pass
            decimation = max(1, int(round(control_dt / dt)))
            policy_episode_step = 0
            last_actions = np.zeros(8, dtype=np.float32)
            last_targets = np.array(data.qpos[7:15], dtype=np.float32)
            targets = target_qpos

            while viewer.is_running():
                step_start = time.time()
                elapsed = time.time() - start_wall_time

                if duration is not None and elapsed >= duration:
                    print(f"\n[THÔNG BÁO] Đã hoàn thành thời gian chạy mô phỏng ({duration}s).")
                    break

                if policy is not None:
                    if step_count % decimation == 0:
                        policy, policy_mtime, last_reload_check = _maybe_hot_reload_policy(
                            policy_path,
                            policy,
                            policy_mtime,
                            last_reload_check,
                            legacy_observation_schema=legacy_observation_schema,
                            require_schema=True,
                        )
                        _update_viewer_goal_grade(model, data, nav_ctx, cmd_vel)
                        eff_cmd_vel, head_scan, last_tof_m = _step_viewer_nav(model, data, nav_ctx, sim_time, cmd_vel)
                        targets, last_targets, last_actions = _step_viewer_policy_control(
                            policy,
                            model,
                            data,
                            eff_cmd_vel,
                            last_actions,
                            last_targets,
                            policy_episode_step,
                            control_dt,
                            head_scan=head_scan,
                        )
                        policy_episode_step += 1
                elif gait_demo:
                    targets = compute_gait_targets(elapsed, pattern=gait)
                    if step_count % decimation == 0:
                        last_tof_m = _read_viewer_tof(model, data, nav_ctx)
                else:
                    targets = target_qpos
                    if step_count % decimation == 0:
                        last_tof_m = _read_viewer_tof(model, data, nav_ctx)

                apply_pd_control(model, data, targets)
                mujoco.mj_step(model, data)
                sim_time += dt
                step_count += 1

                if policy is not None and auto_reset and step_count % decimation == 0:
                    state = get_robot_state(model, data)
                    if nav_ctx["goal_reached"] or nav_ctx["out_of_bounds"] or not state["is_stable"]:
                        status = nav_ctx["task_status"] if nav_ctx["fail_reason"] or nav_ctx["goal_reached"] else "FAIL:FALLEN"
                        label = ("ĐẠT ĐÍCH" if nav_ctx["goal_reached"] else
                                 "THẤT BẠI: RA KHỎI ĐƯỜNG CHẠY" if nav_ctx["out_of_bounds"] else "THẤT BẠI: NGÃ")
                        print(f"\n[{label}] Goal={nav_ctx['nav_goal_xy']} | {status}", flush=True)
                        _reset_viewer_robot(model, data, target_qpos, full_reset=False)
                        policy_episode_step = 0
                        last_actions = np.zeros(8, dtype=np.float32)
                        last_targets = np.array(target_qpos, dtype=np.float32)
                        _reset_viewer_nav_state(nav_ctx)
                if step_count % 10 == 0:
                    last_tof_m = _read_viewer_tof(model, data, nav_ctx)
                    _render_tof_laser(viewer, data, nav_ctx, last_tof_m)
                    viewer.sync()
                if step_count % 250 == 0:
                    state = get_robot_state(model, data)
                    status_str = "ỔN ĐỊNH" if state["is_stable"] else "MẤT THĂNG BẰNG"
                    print(
                        f"\r[T={elapsed:5.1f}s] Chiều cao z={state['root_pos'][2]:.3f}m | "
                        f"Goal={nav_ctx['nav_goal_xy']} | {nav_ctx['task_status']} | "
                        f"Trạng thái: {status_str} | ToF={last_tof_m:.2f}m | Chạm sàn: L={state['left_touch']:.1f} N, R={state['right_touch']:.1f} N",
                        end="",
                        flush=True,
                    )

                # Regulate to real-time playback
                time_until_next_step = dt - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)

            print("\n[THÔNG BÁO] Đã đóng cửa sổ 3D viewer.")

    except Exception as e:
        print(f"\n[LƯU Ý] Không thể mở giao diện GLFW/OpenGL ({e}).")
        print("[CHUYỂN ĐỔI] Tự động chuyển sang chế độ hiển thị 3D OpenCV trực tiếp (OpenCV Direct Viewer)...")
        if _CV2_AVAILABLE:
            run_opencv_viewer(
                model_path=model_path,
                pose=pose,
                duration=duration,
                gait_demo=gait_demo,
                policy_path=policy_path,
                cmd_vel=cmd_vel,
                dt=dt,
                stage=stage,
                stairs=stairs,
                auto_reset=auto_reset,
                gait=gait,
                track=track,
                target_color=target_color,
                legacy_observation_schema=legacy_observation_schema,
                use_nav=use_nav,
            )
            return

        print("[CHUYỂN ĐỔI] Chuyển tiếp sang chế độ mô phỏng không giao diện (Headless CLI Mode)...")
        test_duration = duration if duration is not None else 3.0
        metrics = run_simulation_headless(
            model_path=model_path,
            pose=pose,
            duration=test_duration,
            gait_demo=gait_demo,
            policy_path=policy_path,
            cmd_vel=cmd_vel,
            dt=dt,
            stage=stage,
            stairs=stairs,
            auto_reset=auto_reset,
            gait=gait,
            track=track,
            target_color=target_color,
            legacy_observation_schema=legacy_observation_schema,
            use_nav=use_nav,
        )
        print(f"  Tổng bước chạy      : {metrics['completed_steps']}")
        print(f"  Thời gian mô phỏng  : {metrics['sim_time']:.2f} s")
        print(f"  Độ cao thân cuối    : {metrics['final_root_z']:.4f} m (mức chuẩn ~0.20m)")
        print(f"  Độ vững vật lý      : {'ĐẠT (Thăng bằng)' if metrics['is_stable'] else 'KHÔNG ĐẠT'}")
        print(f"  Lực tiếp xúc sàn    : Chân trái = {metrics['left_touch']:.2f} N, Chân phải = {metrics['right_touch']:.2f} N")


def run_opencv_viewer(
    model_path: Optional[Union[str, Path]] = None,
    pose: str = "stand",
    duration: Optional[float] = None,
    gait_demo: bool = False,
    policy_path: Optional[Union[str, Path]] = None,
    cmd_vel: Union[Tuple[float, float, float], List[float], np.ndarray] = (0.2, 0.0, 0.0),
    dt: float = 0.002,
    stage: int = 0,
    stairs: bool = False,
    record_path: Optional[Union[str, Path]] = None,
    auto_reset: bool = True,
    gait: str = "waddle",
    track: bool = False,
    target_color: str = "yellow",
    legacy_observation_schema: Optional[Dict[str, Any]] = None,
    use_nav: Optional[bool] = None,
) -> None:
    """Launch resilient 3D viewer using MuJoCo offscreen Renderer + OpenCV native window.

    100% immune to Windows High-DPI scaling, GLFW multi-threading,
    and AMD/Intel hybrid GPU OpenGL driver context bugs.
    """
    if not _MUJOCO_AVAILABLE:
        print("[LỖI] Không tìm thấy thư viện mujoco.")
        return
    if not _CV2_AVAILABLE:
        print("[LỖI] Không tìm thấy thư viện opencv-python (cv2).")
        return

    model_path = resolve_viewer_model_path(model_path, policy_path)
    policy = (
        load_viewer_policy(policy_path, legacy_observation_schema=legacy_observation_schema, require_schema=True)
        if policy_path
        else None
    )
    if not os.path.exists(model_path):
        print(f"[LỖI] Không tìm thấy tệp mô hình: {model_path}")
        return

    model, data, target_qpos = _setup_viewer_scene(model_path, dt, stage, stairs, pose)

    # Tracking camera (supports both base_link and canonical trunk_base)
    cam = mujoco.MjvCamera()
    duck_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if duck_body_id == -1:
        duck_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
    if duck_body_id != -1:
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = duck_body_id
        cam.distance = 1.6
        cam.elevation = -20.0
        cam.azimuth = 135.0
    else:
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.0, 0.0, 0.20]
        cam.distance = 1.6
        cam.elevation = -20.0
        cam.azimuth = 135.0

    scene_opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(scene_opt)
    scene_opt.geomgroup[0] = 1
    scene_opt.geomgroup[1] = 1
    scene_opt.geomgroup[2] = 1
    scene_opt.geomgroup[3] = 1
    scene_opt.sitegroup[2] = 1
    renderer = mujoco.Renderer(model, 480, 640)
    policy_schema = getattr(policy, "_observation_schema", None) if policy is not None else None
    control_dt = float(policy_schema["control_dt"]) if policy_schema is not None else 0.02
    nav_ctx = _init_viewer_nav_context(model, policy, use_nav, control_dt=control_dt, stage=stage)

    policy_mtime = 0.0
    last_reload_check = 0.0
    if policy_path and os.path.exists(str(policy_path)):
        try:
            policy_mtime = os.path.getmtime(str(policy_path))
            last_reload_check = time.time()
        except Exception:
            pass
    decimation = max(1, int(round(control_dt / dt)))
    policy_episode_step = 0
    last_actions = np.zeros(8, dtype=np.float32)
    last_targets = np.array(data.qpos[7:15], dtype=np.float32)
    targets = target_qpos

    video_writer = None
    if record_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(record_path), fourcc, 30, (640, 480))

    win_name = "CyberDuck V2 - 3D Live Viewer (OpenCV Engine)"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    print("=" * 70)
    print("  MICRODUCK 8-DOF - 3D LIVE VIEWER (OPENCV DIRECT ENGINE)")
    print("=" * 70)
    print(f"  Mô hình      : {model_path}")
    print(f"  Curriculum   : Stage {stage}")
    if policy_path:
        print(f"  Bộ não RL    : {policy_path}")
    print("  Phím tắt điều khiển:")
    print("    [ESC] hoặc [q] : Thoát chương trình")
    print("    [SPACE]         : Tạm dừng / Tiếp tục mô phỏng")
    print("    [r]             : Đặt lại trạng thái ban đầu")
    print("=" * 70)

    start_wall_time = time.time()
    sim_time = 0.0
    step_count = 0
    paused = False
    current_gait = gait

    blob_tracker = ColorBlobTracker(target_color) if (track and _VISION_TRACKER_AVAILABLE) else None
    servo_ctrl = VisualServoingHeadController() if (track and _VISION_TRACKER_AVAILABLE) else None
    cam_renderer = None
    if track and _VISION_TRACKER_AVAILABLE:
        try:
            cam_renderer = mujoco.Renderer(model, height=120, width=160)
        except Exception:
            cam_renderer = None

    try:
        while True:
            t0 = time.time()
            elapsed = time.time() - start_wall_time

            if duration is not None and elapsed >= duration:
                print(f"\n[THÔNG BÁO] Đã hoàn thành thời gian chạy mô phỏng ({duration}s).")
                break

            if not paused:
                if policy is not None:
                    policy, policy_mtime, last_reload_check = _maybe_hot_reload_policy(
                        policy_path,
                        policy,
                        policy_mtime,
                        last_reload_check,
                        legacy_observation_schema=legacy_observation_schema,
                        require_schema=True,
                    )
                steps_per_frame = int(round(1.0 / (30.0 * dt)))
                for _ in range(steps_per_frame):
                    if policy is not None:
                        if step_count % decimation == 0:
                            _update_viewer_goal_grade(model, data, nav_ctx, cmd_vel)
                            eff_cmd_vel, head_scan, _ = _step_viewer_nav(model, data, nav_ctx, sim_time, cmd_vel)
                            targets, last_targets, last_actions = _step_viewer_policy_control(
                                policy,
                                model,
                                data,
                                eff_cmd_vel,
                                last_actions,
                                last_targets,
                                policy_episode_step,
                                control_dt,
                                head_scan=head_scan,
                            )
                            policy_episode_step += 1
                    elif gait_demo:
                        targets = compute_gait_targets(sim_time, pattern=current_gait)
                        if blob_tracker is not None and servo_ctrl is not None and cam_renderer is not None:
                            try:
                                rgb_cam = render_head_camera(model, data, camera_name="head_camera", renderer=cam_renderer)
                                blob_res = blob_tracker.track(rgb_cam)
                                y_t, p_t = servo_ctrl.update(blob_res["norm_x"], blob_res["norm_y"], blob_res["detected"], dt=dt)
                                targets[0] = y_t
                                targets[1] = p_t
                            except Exception:
                                pass
                    else:
                        targets = target_qpos

                    apply_pd_control(model, data, targets)
                    mujoco.mj_step(model, data)
                    sim_time += dt
                    step_count += 1

                    if policy is not None and auto_reset and step_count % decimation == 0:
                        state = get_robot_state(model, data)
                        if nav_ctx["goal_reached"] or nav_ctx["out_of_bounds"] or not state["is_stable"]:
                            status = nav_ctx["task_status"] if nav_ctx["fail_reason"] or nav_ctx["goal_reached"] else "FAIL:FALLEN"
                            label = ("ĐẠT ĐÍCH" if nav_ctx["goal_reached"] else
                                     "THẤT BẠI: RA KHỎI ĐƯỜNG CHẠY" if nav_ctx["out_of_bounds"] else "THẤT BẠI: NGÃ")
                            print(f"\n[{label}] Goal={nav_ctx['nav_goal_xy']} | {status}", flush=True)
                            _reset_viewer_robot(model, data, target_qpos, full_reset=False)
                            policy_episode_step = 0
                            last_actions = np.zeros(8, dtype=np.float32)
                            last_targets = np.array(target_qpos, dtype=np.float32)
                            _reset_viewer_nav_state(nav_ctx)

            renderer.update_scene(data, cam, scene_option=scene_opt)
            rgb_frame = renderer.render()
            bgr_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)

            state = get_robot_state(model, data)
            tof_m = _read_viewer_tof(model, data, nav_ctx)
            hud_color = (0, 255, 0) if state["is_stable"] else (0, 0, 255)
            cv2.putText(
                bgr_frame,
                f"Goal: {nav_ctx['nav_goal_xy']} | {nav_ctx['task_status']}",
                (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, hud_color, 1,
            )
            cv2.putText(
                bgr_frame,
                f"CyberDuck V2 (Stage {stage})",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                bgr_frame,
                f"SimTime: {sim_time:.2f}s | CoM Z: {state['root_pos'][2]:.3f}m | ToF: {tof_m:.2f}m | {'STABLE' if state['is_stable'] else 'FALLEN'}",
                (20, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                hud_color,
                1,
            )
            cv2.putText(
                bgr_frame,
                f"Feet: L={state['left_touch']:.1f}N, R={state['right_touch']:.1f}N | Controls: [W]=Gait, [S]=Stand, [1..4]=Poses, [R]=Reset",
                (20, 460),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
            )

            if video_writer:
                video_writer.write(bgr_frame)

            cv2.imshow(win_name, bgr_frame)
            key = cv2.waitKey(1) & 0xFF
            if key in [27, ord("q")]:
                break
            elif key == ord(" "):
                paused = not paused
            elif key in [ord("w"), ord("g")]:
                gait_demo = not gait_demo
                if gait_demo:
                    policy = None
                print(f"[ĐIỀU KHIỂN] {'BẬT' if gait_demo else 'TẮT'} chế độ bước đi (Gait Demo).")
            elif key == ord("s"):
                gait_demo = False
                target_qpos = np.array(POSE_PRESETS["stand"], dtype=np.float32)
                print("[ĐIỀU KHIỂN] Chuyển sang tư thế ĐỨNG THẲNG (Stand).")
            elif key == ord("1"):
                gait_demo = False
                target_qpos = np.array(POSE_PRESETS["stand"], dtype=np.float32)
                print("[ĐIỀU KHIỂN] Chọn tư thế [1]: ĐỨNG THẲNG (Stand).")
            elif key == ord("2"):
                gait_demo = False
                target_qpos = np.array(POSE_PRESETS["squat"], dtype=np.float32)
                print("[ĐIỀU KHIỂN] Chọn tư thế [2]: NGỒI XỔM (Squat).")
            elif key == ord("3"):
                gait_demo = False
                target_qpos = np.array(POSE_PRESETS["sit"], dtype=np.float32)
                print("[ĐIỀU KHIỂN] Chọn tư thế [3]: NGỒI BỆT (Sit).")
            elif key == ord("4"):
                gait_demo = False
                target_qpos = np.array(POSE_PRESETS["lie"], dtype=np.float32)
                print("[ĐIỀU KHIỂN] Chọn tư thế [4]: NẰM (Lie).")
            elif key == ord("r"):
                _reset_viewer_robot(model, data, target_qpos, full_reset=True)
                _reset_viewer_nav_state(nav_ctx)
                policy_episode_step = 0
                last_actions = np.zeros(8, dtype=np.float32)
                last_targets = np.array(target_qpos, dtype=np.float32)
                sim_time = 0.0

            try:
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

            render_took = time.time() - t0
            time_left = (1.0 / 30.0) - render_took
            if time_left > 0:
                time.sleep(time_left)

    finally:
        if video_writer:
            video_writer.release()
            print(f"[OK] Đã lưu video tại: {record_path}")
        cv2.destroyAllWindows()
        print("\n[THÔNG BÁO] Đã đóng cửa sổ 3D OpenCV Viewer.")


def run_interactive_cli(
    model_path: Union[str, Path] = MODEL_PATH,
    dt: float = 0.002,
):
    """Run interactive text-based terminal prompt for manual joint testing."""
    if not _MUJOCO_AVAILABLE:
        print("[LỖI] Thư viện mujoco chưa được cài đặt.")
        return

    model_path = resolve_v2_model_path(model_path)
    model = mujoco.MjModel.from_xml_path(str(model_path))
    model.opt.timestep = dt
    data = mujoco.MjData(model)

    # Nominal reset
    _reset_viewer_robot(model, data, full_reset=True)
    current_targets = np.array(POSE_PRESETS["stand"], dtype=np.float32)

    print("\n" + "=" * 60)
    print("  MICRODUCK 8-DOF - ĐIỀU KHIỂN KHỚP TƯƠNG TÁC DÒNG LỆNH")
    print("=" * 60)
    print("Các lệnh khả dụng:")
    print("  pose <stand|squat|left_step|right_step|bow> : Đặt tư thế mẫu")
    print("  set <tên_khớp> <góc_radian>                 : Đặt góc cho khớp")
    print("  status                                      : In trạng thái CoM và các khớp")
    print("  step <số_bước>                              : Chạy n bước mô phỏng")
    print("  reset                                       : Đặt lại vị trí robot")
    print("  help                                        : In trợ giúp")
    print("  quit / exit                                 : Thoát chương trình")
    print("=" * 60)

    while True:
        try:
            cmd_line = input("\n[CyberDuck-V2] >> ").strip()
            if not cmd_line:
                continue

            parts = cmd_line.split()
            cmd = parts[0].lower()

            if cmd in ["quit", "exit", "q"]:
                print("Tạm biệt!")
                break

            elif cmd == "pose":
                if len(parts) < 2 or parts[1] not in POSE_PRESETS:
                    print(f"Tư thế hợp lệ: {', '.join(POSE_PRESETS.keys())}")
                    continue
                preset_name = parts[1]
                current_targets = np.array(POSE_PRESETS[preset_name], dtype=np.float32)
                for _ in range(100):
                    apply_pd_control(model, data, current_targets)
                    mujoco.mj_step(model, data)
                print(f"[OK] Đã chuyển sang tư thế '{preset_name}'.")

            elif cmd == "set":
                if len(parts) < 3:
                    print("Cú pháp: set <tên_khớp> <góc_radian>")
                    continue
                jname = parts[1]
                if jname not in JOINT_NAMES:
                    print(f"Khớp không hợp lệ. Danh sách: {', '.join(JOINT_NAMES)}")
                    continue
                try:
                    val = float(parts[2])
                except ValueError:
                    print("Giá trị góc phải là số thực.")
                    continue

                low, high = JOINT_LIMITS[jname]
                if not (low <= val <= high):
                    print(f"[CẢNH BÁO] Góc {val:.3f} vượt quá giới hạn [{low}, {high}]. Đang kẹp lại.")
                    val = float(np.clip(val, low, high))

                idx = JOINT_NAMES.index(jname)
                current_targets[idx] = val
                for _ in range(100):
                    apply_pd_control(model, data, current_targets)
                    mujoco.mj_step(model, data)
                print(f"[OK] Đã đặt khớp '{jname}' = {val:.3f} rad ({math.degrees(val):.1f}°).")

            elif cmd == "status":
                state = get_robot_state(model, data)
                print("-" * 50)
                print(f"Tọa độ gốc (root CoM) : x={state['root_pos'][0]:.3f}, y={state['root_pos'][1]:.3f}, z={state['root_pos'][2]:.3f} m")
                print(f"Độ vững              : {'ỔN ĐỊNH' if state['is_stable'] else 'MẤT THĂNG BẰNG'}")
                print(f"Tiếp xúc sàn         : Trái={state['left_touch']:.1f} N | Phải={state['right_touch']:.1f} N")
                print("Góc các khớp hiện tại:")
                for i, name in enumerate(JOINT_NAMES):
                    ang = state["joint_angles"][i]
                    tgt = current_targets[i]
                    print(f"  - {name:<17}: góc={ang:+.3f} rad ({math.degrees(ang):+5.1f}°) [mục tiêu={tgt:+.3f}]")
                print("-" * 50)

            elif cmd == "step":
                steps = int(parts[1]) if len(parts) > 1 else 100
                for _ in range(steps):
                    apply_pd_control(model, data, current_targets)
                    mujoco.mj_step(model, data)
                print(f"[OK] Đã mô phỏng {steps} bước ({steps * dt:.3f}s).")

            elif cmd == "reset":
                _reset_viewer_robot(model, data, full_reset=True)
                current_targets = np.array(POSE_PRESETS["stand"], dtype=np.float32)
                print("[OK] Đã đặt lại toàn bộ trạng thái robot về mặc định.")

            elif cmd == "help":
                print("Lệnh: pose <tên>, set <khớp> <rad>, status, step <n>, reset, quit")

            else:
                print(f"Không nhận diện được lệnh '{cmd}'. Gõ 'help' để xem danh sách lệnh.")

        except (KeyboardInterrupt, EOFError):
            print("\nĐã hủy.")
            break


def main() -> int:
    """Main CLI entry point."""
    parser = build_arg_parser()
    args = parser.parse_args()
    legacy_schema = (
        json.loads(args.legacy_observation_schema.read_text(encoding="utf-8"))
        if getattr(args, "legacy_observation_schema", None)
        else None
    )

    if args.interactive:
        run_interactive_cli(model_path=resolve_viewer_model_path(args.model), dt=args.dt)
    elif args.headless:
        print("[CHẾ ĐỘ HEADLESS] Đang chạy kiểm thử mô phỏng không giao diện...")
        run_duration = args.duration if args.duration is not None else 2.0
        metrics = run_simulation_headless(
            model_path=args.model,
            pose=args.pose,
            duration=run_duration,
            gait_demo=args.gait_demo,
            policy_path=args.policy,
            cmd_vel=tuple(args.cmd_vel),
            dt=args.dt,
            stage=args.stage,
            stairs=args.stairs,
            auto_reset=args.auto_reset,
            gait=args.gait,
            track=args.track,
            target_color=args.target_color,
            legacy_observation_schema=legacy_schema,
            use_nav=args.nav,
        )
        print("Kết quả mô phỏng:")
        print(f"  - Tổng số bước      : {metrics['completed_steps']}")
        print(f"  - Thời gian mô phỏng: {metrics['sim_time']:.2f} s")
        print(f"  - Độ cao CoM cuối   : {metrics['final_root_z']:.4f} m")
        print(f"  - Trạng thái vững   : {'ỔN ĐỊNH' if metrics['is_stable'] else 'MẤT CÂN BẰNG'}")
        print(f"  - Lực tiếp xúc chân : Trái={metrics['left_touch']:.2f} N, Phải={metrics['right_touch']:.2f} N")
    elif args.opencv or args.record:
        run_opencv_viewer(
            model_path=args.model,
            pose=args.pose,
            duration=args.duration,
            gait_demo=args.gait_demo,
            policy_path=args.policy,
            cmd_vel=tuple(args.cmd_vel),
            dt=args.dt,
            stage=args.stage,
            stairs=args.stairs,
            record_path=args.record,
            auto_reset=args.auto_reset,
            gait=args.gait,
            track=args.track,
            target_color=args.target_color,
            legacy_observation_schema=legacy_schema,
            use_nav=args.nav,
        )
    else:
        run_interactive_viewer(
            model_path=args.model,
            pose=args.pose,
            duration=args.duration,
            gait_demo=args.gait_demo,
            policy_path=args.policy,
            cmd_vel=tuple(args.cmd_vel),
            dt=args.dt,
            stage=args.stage,
            stairs=args.stairs,
            auto_reset=args.auto_reset,
            gait=args.gait,
            track=args.track,
            target_color=args.target_color,
            legacy_observation_schema=legacy_schema,
            use_nav=args.nav,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
