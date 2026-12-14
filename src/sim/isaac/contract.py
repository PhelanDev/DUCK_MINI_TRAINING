"""Pure-PyTorch CyberDuck V2 37D/48D Isaac Lab contract (no isaaclab dependency)."""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import torch

from robot.robot_spec import (
    BASE_HEIGHT_M, CONTROL_DT_S, JOINT_ORDER, KD_NM_S_PER_RAD, KP_NM_PER_RAD,
    MAX_SPEED_RAD_S, MAX_TORQUE_NM, MODEL_NAME, NUM_ACTIONS, NUM_OBSERVATIONS, PHYSICS_DT_S,
)
from sim.env.env_config import _DEFAULT_CFG
from sim.isaac.rewards import compute_locomotion_rewards_torch as compute_locomotion_rewards_torch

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
