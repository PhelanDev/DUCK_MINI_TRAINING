"""Pure-PyTorch CyberDuck V2 37D/48D Isaac Lab contract (no isaaclab dependency)."""

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch

from robot.robot_spec import (
    BASE_HEIGHT_M, CONTROL_DT_S, JOINT_ORDER, KD_NM_S_PER_RAD, KP_NM_PER_RAD,
    MAX_SPEED_RAD_S, MAX_TORQUE_NM, MODEL_NAME, NUM_ACTIONS, NUM_OBSERVATIONS, PHYSICS_DT_S,
)
from sim.env.env_config import _DEFAULT_CFG

@dataclass(frozen=True)
class IsaacContractSpec:
    model_name: str = MODEL_NAME
    joint_names: Tuple[str, ...] = JOINT_ORDER
    foot_body_names: Tuple[str, str] = ("left_foot", "right_foot")
    obs_dim: int = NUM_OBSERVATIONS
    critic_obs_dim: int = NUM_OBSERVATIONS + 11
    action_dim: int = NUM_ACTIONS
    sim_dt: float = PHYSICS_DT_S
    decimation: int = 10
    control_dt: float = CONTROL_DT_S
    gait_period: float = 0.8
    max_episode_steps: int = 500
    base_height_m: float = BASE_HEIGHT_M
    walk_min_z: float = 0.140
    contact_force_threshold_n: float = 0.1
    kp: float = KP_NM_PER_RAD
    kd: float = KD_NM_S_PER_RAD
    torque_limit: float = MAX_TORQUE_NM
    max_velocity: float = MAX_SPEED_RAD_S
    armature: float = 0.005
    joint_damping: float = 0.25
    joint_friction: float = 0.008
    nominal_joint_pos: Tuple[float, ...] = tuple(float(x) for x in _DEFAULT_CFG.nominal_qpos)
    action_scales: Tuple[float, ...] = tuple(float(x) for x in _DEFAULT_CFG.action_scales)
    joint_lower: Tuple[float, ...] = tuple(float(x) for x in _DEFAULT_CFG.low_limits)
    joint_upper: Tuple[float, ...] = tuple(float(x) for x in _DEFAULT_CFG.high_limits)

ISAAC_CONTRACT = IsaacContractSpec()

def quat_rotate_inverse_torch(q_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qw, qv = q_wxyz[..., 0:1], -q_wxyz[..., 1:4]
    t = 2.0 * torch.linalg.cross(qv, v, dim=-1)
    return v + qw * t + torch.linalg.cross(qv, t, dim=-1)

def compute_sole_clearance_torch(
    foot_body_pos_w: torch.Tensor, foot_body_quat_wxyz: torch.Tensor, floor_z: torch.Tensor,
) -> torch.Tensor:
    """Measure the CyberDuck sole-box clearance above Isaac's flat ground plane."""
    dtype, device = foot_body_pos_w.dtype, foot_body_pos_w.device
    signs = torch.tensor(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=dtype, device=device,
    )
    center = torch.tensor([0.004, 0.0, -0.004], dtype=dtype, device=device)
    half_size = torch.tensor([0.041, 0.023, 0.006], dtype=dtype, device=device)
    local_corners = center + signs * half_size
    corner_vec = local_corners.reshape(1, 1, 8, 3)
    q = foot_body_quat_wxyz
    qv = q[..., 1:4].unsqueeze(-2)
    t = 2.0 * torch.linalg.cross(qv, corner_vec.expand(*q.shape[:-1], 8, 3), dim=-1)
    rotated = corner_vec + q[..., 0, None, None] * t + torch.linalg.cross(qv, t, dim=-1)
    world_z = foot_body_pos_w[..., 2, None] + rotated[..., 2]
    local_floor_z = floor_z.reshape(-1, 1, 1)
    return torch.clamp((world_z - local_floor_z).amin(dim=-1), min=0.0)

def projected_gravity_torch(q_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q_wxyz[..., 0], q_wxyz[..., 1], q_wxyz[..., 2], q_wxyz[..., 3]
    return torch.stack((2.0 * (w * y - x * z), -2.0 * (w * x + y * z), 2.0 * (x * x + y * y) - 1.0), dim=-1)

def compute_foot_pitch_torch(foot_quat_wxyz: torch.Tensor) -> torch.Tensor:
    """World sole pitch, matching MuJoCo's asin(-geom_rotation[2, 0])."""
    return torch.asin(torch.clamp(projected_gravity_torch(foot_quat_wxyz)[..., 0], -1.0, 1.0))

def compute_gait_phase_torch(episode_steps: torch.Tensor, dt_control: float = CONTROL_DT_S, period: float = 0.8) -> Tuple[torch.Tensor, torch.Tensor]:
    phase = torch.remainder(episode_steps.float() * float(dt_control) / float(period), 1.0)
    angle = (2.0 * math.pi) * phase
    return torch.sin(angle), torch.cos(angle)

def scale_and_rate_limit_actions_torch(
    raw_actions: torch.Tensor, last_targets: torch.Tensor, nominal_qpos: torch.Tensor,
    action_scales: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor,
    dt: float = CONTROL_DT_S, max_velocity: float = MAX_SPEED_RAD_S,
) -> torch.Tensor:
    scaled = torch.clamp(nominal_qpos + torch.clamp(raw_actions, -1.0, 1.0) * action_scales, lower, upper)
    max_delta = float(max_velocity * dt)
    return last_targets + torch.clamp(scaled - last_targets, -max_delta, max_delta)

def compute_pd_torques_torch(
    target_pos: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor,
    kp: float = KP_NM_PER_RAD, kd: float = KD_NM_S_PER_RAD, torque_limit: float = MAX_TORQUE_NM,
    v_in: Optional[torch.Tensor] = None, k_drop: Optional[torch.Tensor] = None,
    v_nominal: float = 7.4, v_min: float = 5.0,
) -> torch.Tensor:
    torques = kp * (target_pos - joint_pos) - kd * joint_vel
    if v_in is not None and k_drop is not None:
        v_eff = torch.clamp(v_in - k_drop * torques.abs().sum(dim=-1, keepdim=True), min=float(v_min))
        eff_lim = float(torque_limit) * torch.clamp(v_eff / float(v_nominal), max=1.0)
    else:
        eff_lim = torch.as_tensor(float(torque_limit), dtype=torques.dtype, device=torques.device)
    return torch.clamp(torques, min=-eff_lim, max=eff_lim)

def pack_actor_obs_37(
    base_ang_vel: torch.Tensor, proj_grav: torch.Tensor, commands: torch.Tensor,
    joint_pos: torch.Tensor, joint_vel: torch.Tensor, last_actions: torch.Tensor,
    foot_contact_forces_z: torch.Tensor, episode_steps: torch.Tensor,
    contact_thresh: float = 0.1, dt_control: float = CONTROL_DT_S, period: float = 0.8,
) -> torch.Tensor:
    contact_bin = (foot_contact_forces_z > float(contact_thresh)).to(dtype=base_ang_vel.dtype)
    sin_t, cos_t = compute_gait_phase_torch(episode_steps, dt_control=dt_control, period=period)
    phase = torch.stack((sin_t.to(base_ang_vel.dtype), cos_t.to(base_ang_vel.dtype)), dim=-1)
    return torch.cat((base_ang_vel, proj_grav, commands, joint_pos, joint_vel, last_actions, contact_bin, phase), dim=-1)

def pack_critic_obs_48(
    actor_obs_clean: torch.Tensor, base_lin_vel_body: torch.Tensor, foot_contact_forces_z: torch.Tensor,
    terrain_height_at_feet: Optional[torch.Tensor] = None, nearest_obs_dist: Optional[torch.Tensor] = None,
    nearest_obs_rel_xy: Optional[torch.Tensor] = None, stage_norm: float = 0.0,
) -> torch.Tensor:
    n, dev, dt = actor_obs_clean.shape[0], actor_obs_clean.device, actor_obs_clean.dtype
    t_h = torch.zeros((n, 2), dtype=dt, device=dev) if terrain_height_at_feet is None else terrain_height_at_feet
    obs_d = torch.full((n, 1), 2.0, dtype=dt, device=dev) if nearest_obs_dist is None else nearest_obs_dist.reshape(n, 1)
    obs_xy = torch.tensor([2.0, 0.0], dtype=dt, device=dev).unsqueeze(0).expand(n, 2) if nearest_obs_rel_xy is None else nearest_obs_rel_xy
    stage_t = torch.full((n, 1), float(stage_norm), dtype=dt, device=dev)
    packed = torch.cat((actor_obs_clean, base_lin_vel_body, foot_contact_forces_z, t_h, obs_d, obs_xy, stage_t), dim=-1)
    return torch.nan_to_num(packed, nan=0.0, posinf=100.0, neginf=-100.0)

def compute_terminations_torch(
    root_z: torch.Tensor, proj_grav_z: torch.Tensor, joint_pos: torch.Tensor, base_lin_vel_x: torch.Tensor,
    episode_steps: torch.Tensor, tilt_exceed_count: torch.Tensor,
    max_episode_steps: int = 500, walk_min_z: float = 0.140, finite_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    finite = torch.isfinite(root_z) & torch.isfinite(proj_grav_z) & torch.isfinite(joint_pos).all(dim=-1) & torch.isfinite(base_lin_vel_x)
    if finite_mask is not None:
        finite = finite & finite_mask
    sitting_legs = (joint_pos[:, 4] > 0.9) | (joint_pos[:, 7] > 0.9)
    walk_moving = (episode_steps > 1) & (base_lin_vel_x >= 0.03) & (~sitting_legs)
    z_thresh = torch.where(walk_moving, torch.full_like(root_z, min(0.130, float(walk_min_z))), torch.where(sitting_legs, torch.full_like(root_z, 0.160), torch.full_like(root_z, float(walk_min_z))))
    exceeding_tilt = (proj_grav_z > -0.707) & finite
    new_tilt_count = torch.where(exceeding_tilt, tilt_exceed_count + 1, torch.zeros_like(tilt_exceed_count))
    tilt_fallen = exceeding_tilt & ((proj_grav_z > -0.50) | (episode_steps <= 1) | (new_tilt_count >= 2))
    fallen = (root_z < z_thresh) | tilt_fallen | (~finite)
    return fallen, (episode_steps >= int(max_episode_steps)) & (~fallen), new_tilt_count

def compute_locomotion_rewards_torch(
    base_lin_vel_body: torch.Tensor, base_ang_vel_body: torch.Tensor, proj_grav: torch.Tensor,
    commands: torch.Tensor, joint_pos: torch.Tensor, joint_vel: torch.Tensor, last_joint_vel: torch.Tensor,
    torques: torch.Tensor, actions: torch.Tensor, last_actions: torch.Tensor, foot_contact_binary: torch.Tensor,
    foot_vel_xy: torch.Tensor, feet_air_time: torch.Tensor, feet_touchdown: torch.Tensor, delta_root_x: torch.Tensor,
    clock_sin: torch.Tensor, clock_cos: torch.Tensor, fallen: torch.Tensor,
    double_support_time: Optional[torch.Tensor] = None, standstill_time: Optional[torch.Tensor] = None,
    weights: Optional[Dict[str, float]] = None, sole_clearance: Optional[torch.Tensor] = None,
    foot_contact_forces_z: Optional[torch.Tensor] = None, foot_pitch: Optional[torch.Tensor] = None,
    curriculum_stairs_active: bool | torch.Tensor = False, root_x: Optional[torch.Tensor] = None,
    root_z: Optional[torch.Tensor] = None, stair_start_x: float = 1.35,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    w = _DEFAULT_CFG.REWARD_WEIGHTS if weights is None else weights
    dev, dt = base_lin_vel_body.device, base_lin_vel_body.dtype
    vx, vy = base_lin_vel_body[:, 0], base_lin_vel_body[:, 1]
    delta_root_x = torch.where(torch.isfinite(delta_root_x), delta_root_x, 0.0)
    cmd_x, cmd_y, cmd_yaw = commands[:, 0], commands[:, 1], commands[:, 2]
    active_walk = cmd_x > 0.05
    stage3 = torch.as_tensor(curriculum_stairs_active, dtype=torch.bool, device=dev)
    lin_weight = torch.where(stage3, float(w.get("stage3_tracking_lin_vel", 3.0)), float(w.get("tracking_lin_vel", 12.0)))
    ang_weight = torch.where(stage3, float(w.get("stage3_tracking_ang_vel", 1.5)), float(w.get("tracking_ang_vel", 4.0)))
    lift_weight = torch.where(stage3, float(w.get("stage3_foot_lift_reward", 8.0)), float(w.get("foot_lift_reward", 8.0)))
    on_stairs = torch.zeros_like(active_walk) if root_x is None else stage3 & (root_x >= float(stair_start_x))
    fwd_reward = torch.where(active_walk, torch.where(vx >= 0.0, 2.0 * torch.minimum(vx, cmd_x + 0.05), 4.0 * vx), -2.0 * (vx - cmd_x).abs())
    r_track_lin = fwd_reward - 0.5 * (vy - cmd_y).square()
    is_double_dwell = (double_support_time > 0.12 + 1e-6) & active_walk if double_support_time is not None else torch.zeros_like(active_walk)
    r_track_lin = torch.where(is_double_dwell, torch.minimum(r_track_lin, torch.zeros_like(r_track_lin)), r_track_lin)
    forward_gate = torch.where(active_walk, torch.where(vx < 0.0, 0.0, torch.where(vx < 0.05, 0.2, 1.0)), 1.0)
    eff_dx = torch.where(delta_root_x > 0.0, torch.where(vx > 0.0, delta_root_x, 0.0), 2.0 * delta_root_x)
    st_scale = (1.0 + torch.clamp(standstill_time.clamp(min=0.0) / 0.10, 0.0, 3.0)) if standstill_time is not None else torch.ones_like(vx)
    standstill_dwell = ((standstill_time >= 0.10 - 1e-6) & active_walk) if standstill_time is not None else torch.zeros_like(active_walk)
    upright_scale = torch.where(is_double_dwell | standstill_dwell, 0.25, 1.0)
    r_upright_pose = torch.exp(-(proj_grav[:, 0].square() + proj_grav[:, 1].square() + (proj_grav[:, 2] + 1.0).square()) / 0.2)
    r_upright = r_upright_pose * upright_scale
    is_moving_cmd = (commands[:, :2].norm(dim=-1) + cmd_yaw.abs()) > 0.05
    turn_cmd = (cmd_x <= 0.05) & (cmd_yaw.abs() > 0.05)
    turn_progress = turn_cmd & (base_ang_vel_body[:, 2].abs() > 0.05) & (base_ang_vel_body[:, 2] * cmd_yaw > 0.0)
    num_c = (foot_contact_binary > 0.0).sum(dim=-1)
    r_fc = torch.where(is_moving_cmd, (num_c == 1).to(dt) * ((vx > 0.02) | turn_progress).to(dt), (num_c == 2).to(dt) * 0.5)
    r_fc = torch.where(is_moving_cmd & (vx < -1e-4) & ~turn_progress, 0.0, r_fc)
    r_air = (torch.clamp(feet_air_time - 0.08, 0.0, 0.40) * feet_touchdown).sum(dim=-1) * (commands[:, :2].norm(dim=-1) > 0.05).to(dt) * (vx > 0.02).to(dt)
    nom = torch.tensor(ISAAC_CONTRACT.nominal_joint_pos, dtype=dt, device=dev)
    lo, hi = torch.tensor(ISAAC_CONTRACT.joint_lower, dtype=dt, device=dev), torch.tensor(ISAAC_CONTRACT.joint_upper, dtype=dt, device=dev)
    margin = 0.05 * (hi - lo)
    lim_pen = (torch.clamp((lo + margin) - joint_pos, min=0.0) + torch.clamp(joint_pos - (hi - margin), min=0.0)) / margin
    leg_scale = torch.where(active_walk & (vx > 0.05) & (delta_root_x > 0.0), 0.25, 1.0)
    sync = (1.0 - (foot_contact_binary[:, 0] - (clock_sin < 0.0).to(dt)).abs()) + (1.0 - (foot_contact_binary[:, 1] - (clock_sin >= 0.0).to(dt)).abs())
    imit_gate = ((vx > 0.02) & active_walk).to(dt) * ((foot_contact_binary.sum(dim=-1)) > 0.0).to(dt)
    gait_gate = ((vx > 0.02) | turn_progress).to(dt) * is_moving_cmd.to(dt) * (num_c > 0).to(dt) * (1.0 - is_double_dwell.to(dt))
    l_lift, r_lift = torch.clamp(clock_sin, min=0.0).square(), torch.clamp(-clock_sin, min=0.0).square()
    ref_legs = torch.stack((0.09 * l_lift + 0.18 * r_lift, -0.15 - 0.52 * l_lift + 0.12 * clock_cos, 0.15 + 0.52 * l_lift, -0.18 * l_lift - 0.09 * r_lift, -0.15 - 0.52 * r_lift - 0.12 * clock_cos, 0.15 + 0.52 * r_lift), dim=-1)
    r_imit = torch.exp(-(joint_pos[:, 2:8] - ref_legs).square().sum(dim=-1) / 0.15)
    if sole_clearance is not None:
        target_h = float(w.get("target_foot_height", 0.022))
        lift_prog = torch.sqrt(torch.clamp((sole_clearance - 0.0005) / max(target_h - 0.0005, 1e-4), min=0.0, max=1.0))
        is_swing_lift = (foot_contact_binary <= 0.0).to(dt) if foot_contact_forces_z is None else (foot_contact_forces_z.abs() < 1.0).to(dt)
        raw_lift = (lift_prog * is_swing_lift).sum(dim=-1)
        lift_gate = ((active_walk & (vx > 0.02)) | turn_progress).to(dt)
        r_foot_lift = raw_lift * lift_gate * r_upright_pose
    else:
        r_foot_lift = torch.zeros_like(vx)
    r_flatness = torch.zeros_like(vx)
    if foot_pitch is not None:
        heel = torch.clamp(-foot_pitch - 0.035, min=0.0)
        toe = torch.clamp(foot_pitch - 0.035, min=0.0)
        contact = foot_contact_binary > 0.5 if foot_contact_forces_z is None else foot_contact_forces_z.abs() > 1.0
        per_foot = 1.5 * (heel + 3.0 * heel.square()) + toe + 3.0 * toe.square()
        r_flatness = (per_foot * torch.where(contact, 1.0, 0.20)).sum(dim=-1) * r_upright_pose
    flatness_scale = torch.where(on_stairs, float(w.get("stage3_stair_flatness_scale", 0.25)), 1.0)
    stair_gate = (on_stairs & active_walk & (vx > 0.05) & (delta_root_x > 0.0)).to(dt)
    stair_speed = (2.0 * torch.exp(-(vx - cmd_x).square() / 0.005) + 80.0 * delta_root_x.clamp(min=0.0)) * stair_gate
    ascent = torch.zeros_like(vx) if root_z is None else on_stairs.to(dt) * (root_z - (BASE_HEIGHT_M - 0.003)).clamp(0.0, 0.050) * 10.0
    fall_weight = torch.where(stage3, float(w.get("stage3_fall_penalty", -30.0)), float(w.get("fall_penalty", -15.0)))
    terms: Dict[str, torch.Tensor] = {
        "tracking_lin_vel": lin_weight * r_track_lin,
        "upright": float(w.get("upright", 1.5)) * r_upright,
        "tracking_ang_vel": forward_gate * ang_weight * torch.exp(-(base_ang_vel_body[:, 2] - cmd_yaw).square() / 0.25),
        "foot_contact": forward_gate * float(w.get("foot_contact", 1.0)) * r_fc,
        "orientation_penalty": float(w.get("orientation_penalty", -2.0)) * (2.0 * proj_grav[:, 0].square() + proj_grav[:, 1].square()),
        "ang_vel_xy_penalty": float(w.get("ang_vel_xy_penalty", -0.05)) * (base_ang_vel_body[:, 0].square() + base_ang_vel_body[:, 1].square()),
        "head_pos_penalty": float(w.get("head_pos_penalty", -1.0)) * (joint_pos[:, 0].square() + 2.0 * joint_pos[:, 1].square()),
        "torque_penalty": float(w.get("torque_penalty", -0.001)) * torques.square().sum(dim=-1),
        "joint_vel_penalty": float(w.get("joint_vel_penalty", -0.004)) * joint_vel.square().sum(dim=-1),
        "joint_acc_penalty": float(w.get("joint_acc_penalty", -0.01)) * (joint_vel - last_joint_vel).square().sum(dim=-1),
        "action_rate_penalty": float(w.get("action_rate_penalty", -0.10)) * (actions - last_actions).square().sum(dim=-1),
        "backward_vel_penalty": float(w.get("backward_vel_penalty", -2.0)) * torch.where((vx < -0.01) & active_walk, 1.0 + 5.0 * vx.abs(), 0.0),
        "foot_slip_penalty": float(w.get("foot_slip_penalty", -2.5)) * (foot_vel_xy.square().sum(dim=-1) * (foot_contact_binary > 0.5).to(dt)).sum(dim=-1),
        "foot_flatness_penalty": float(w.get("foot_flatness_penalty", -4.0)) * flatness_scale * r_flatness,
        "foot_lift_reward": lift_weight * r_foot_lift,
        "stair_speed_match": stair_speed,
        "stair_ascent": float(w.get("stair_ascent", 0.0)) * ascent,
        "alive_bonus": float(w.get("alive_bonus", 0.05)) * torch.where(active_walk & (vx <= 0.02), 0.0, 1.0),
        "standstill_penalty": float(w.get("standstill_penalty", -0.75)) * torch.where((vx < 0.05) & active_walk, st_scale, 0.0),
        "double_support_penalty": float(w.get("double_support_penalty", -1.2)) * is_double_dwell.to(dt),
        "feet_air_time": float(w.get("feet_air_time", 4.0)) * r_air,
        "joint_limit_penalty": -abs(float(w.get("joint_limit_penalty", -0.2))) * lim_pen.square().sum(dim=-1),
        "leg_pose_penalty": float(w.get("leg_pose_penalty", -0.10)) * (joint_pos[:, 2:8] - nom[2:8]).square().sum(dim=-1) * leg_scale,
        "gait_sync": float(w.get("gait_sync", 1.2)) * sync * gait_gate,
        "gait_imitation": float(w.get("gait_imitation", 0.40)) * r_imit * imit_gate,
        "forward_progress": torch.where(active_walk, float(w.get("forward_progress", 40.0)) * eff_dx, 0.0),
        "fall_penalty": torch.where(fallen, fall_weight, 0.0),
    }
    return sum(terms.values()), terms
