"""Pure-PyTorch locomotion rewards for the Isaac contract."""

from typing import Dict, Optional, Tuple

import torch

from robot.robot_spec import BASE_HEIGHT_M
from sim.env.env_config import _DEFAULT_CFG, STAGE3_STAIR_SPEED_BONUS


def _batch_input(name: str, value, reference: torch.Tensor, *, mask=False) -> torch.Tensor:
    if mask:
        raw = torch.as_tensor(value, device=reference.device)
        if raw.dtype != torch.bool and (raw.is_floating_point() or raw.is_complex()) and not torch.isfinite(raw).all():
            raise ValueError(f"{name} must contain only finite boolean values")
        values = raw.to(dtype=torch.bool)
    else:
        values = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    if values.ndim > 1 or (values.ndim == 1 and values.shape[0] not in (1, reference.shape[0])):
        raise ValueError(f"{name} must be scalar or have shape ({reference.shape[0]},), got {tuple(values.shape)}")
    return values.expand_as(reference)


def _finite_batch_input(name: str, value: float | torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    values = _batch_input(name, value, reference)
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    return values


def _validate_control_dt(control_dt: float, *, device: torch.device) -> float:
    message = "control_dt must be a finite positive scalar"
    try:
        value = torch.as_tensor(control_dt, dtype=torch.float64, device=device)
        if value.ndim != 0:
            raise ValueError(message)
        dt = float(value.item())
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not torch.isfinite(value).item() or dt <= 0.0:
        raise ValueError(message)
    return dt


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
    stair_end_x: Optional[float] = None,
    progress_gate: Optional[float | torch.Tensor] = None,
    prev_root_z: Optional[float | torch.Tensor] = None,
    control_dt: float = _DEFAULT_CFG.DEFAULT_DT,
    stage3_preparation_grace: bool | torch.Tensor = False,
    swing_valid: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Compute batched locomotion rewards using the runner's optional Stage 3 inputs."""
    w = _DEFAULT_CFG.REWARD_WEIGHTS if weights is None else weights
    dev, dt = base_lin_vel_body.device, base_lin_vel_body.dtype
    control_dt = _validate_control_dt(control_dt, device=dev)
    stair_end_val = None
    if stair_end_x is not None:
        if isinstance(stair_end_x, (bool, str)):
            raise ValueError("stair_end_x must be a finite scalar")
        try:
            end_t = torch.as_tensor(stair_end_x, dtype=torch.float64, device=dev)
            if end_t.ndim != 0 or not torch.isfinite(end_t).item():
                raise ValueError("stair_end_x must be a finite scalar")
            stair_end_val = float(end_t.item())
        except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
            raise ValueError("stair_end_x must be a finite scalar") from exc
    vx, vy = base_lin_vel_body[:, 0], base_lin_vel_body[:, 1]
    delta_root_x = _batch_input("delta_root_x", delta_root_x, vx)
    delta_root_x = torch.where(torch.isfinite(delta_root_x), delta_root_x, 0.0)
    clock_sin = _batch_input("clock_sin", clock_sin, vx)
    clock_cos = _batch_input("clock_cos", clock_cos, vx)
    if root_x is not None:
        root_x = _finite_batch_input("root_x", root_x, vx)
    if double_support_time is not None:
        double_support_time = _batch_input("double_support_time", double_support_time, vx)
    if standstill_time is not None:
        standstill_time = _batch_input("standstill_time", standstill_time, vx)
    cmd_x, cmd_y, cmd_yaw = commands[:, 0], commands[:, 1], commands[:, 2]
    active_walk = cmd_x > 0.05
    stage3 = _batch_input("curriculum_stairs_active", curriculum_stairs_active, vx, mask=True)
    preparation_grace = _batch_input("stage3_preparation_grace", stage3_preparation_grace, vx, mask=True)
    fallen_mask = _batch_input("fallen", fallen, vx, mask=True)
    preparation = (
        stage3 & preparation_grace
        & active_walk & (vx >= 0.0) & (delta_root_x >= 0.0)
    )
    lin_weight = torch.where(stage3, float(w.get("stage3_tracking_lin_vel", 3.0)), float(w.get("tracking_lin_vel", 12.0)))
    ang_weight = torch.where(stage3, float(w.get("stage3_tracking_ang_vel", 1.5)), float(w.get("tracking_ang_vel", 4.0)))
    lift_weight = torch.where(stage3, float(w.get("stage3_foot_lift_reward", 8.0)), float(w.get("foot_lift_reward", 8.0)))
    if root_x is None:
        on_stairs = torch.zeros_like(active_walk)
    else:
        on_stairs = stage3 & (root_x >= float(stair_start_x))
        if stair_end_val is not None:
            on_stairs = on_stairs & (root_x <= stair_end_val)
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
    forward_gait = (vx > 0.02) | turn_progress
    forward_or_preparing = (vx > 0.02) | preparation
    contacts = foot_contact_binary > 0.0
    num_c = contacts.sum(dim=-1)
    single_contact = num_c == 1
    sync_swing_gate = torch.ones_like(single_contact)
    if swing_valid is not None:
        swing = torch.as_tensor(swing_valid, dtype=torch.bool, device=dev)
        if swing.shape not in ((2,), contacts.shape):
            raise ValueError(f"swing_valid must have shape (2,) or {tuple(contacts.shape)}")
        supported_swing = single_contact & (swing & ~contacts).any(dim=-1)
        single_contact = torch.where(active_walk | turn_cmd, supported_swing, single_contact)
        sync_swing_gate = ~(active_walk | turn_cmd) | supported_swing
    r_fc = torch.where(is_moving_cmd, (single_contact & forward_gait).to(dt), (num_c == 2).to(dt) * 0.5)
    r_fc = torch.where(is_moving_cmd & (vx < -1e-4) & ~turn_progress, 0.0, r_fc)
    r_air = (torch.clamp(feet_air_time - 0.08, 0.0, 0.40) * feet_touchdown).sum(dim=-1) * (commands[:, :2].norm(dim=-1) > 0.05) * forward_or_preparing
    nom = torch.tensor(_DEFAULT_CFG.nominal_qpos, dtype=dt, device=dev)
    lo = torch.tensor(_DEFAULT_CFG.low_limits, dtype=dt, device=dev)
    hi = torch.tensor(_DEFAULT_CFG.high_limits, dtype=dt, device=dev)
    margin = 0.05 * (hi - lo)
    lim_pen = (torch.clamp((lo + margin) - joint_pos, min=0.0) + torch.clamp(joint_pos - (hi - margin), min=0.0)) / margin
    leg_scale = torch.where(active_walk & (vx > 0.05) & (delta_root_x > 0.0), 0.25, 1.0)
    sync = (1.0 - (foot_contact_binary[:, 0] - (clock_sin < 0.0).to(dt)).abs()) + (1.0 - (foot_contact_binary[:, 1] - (clock_sin >= 0.0).to(dt)).abs())
    imit_gate = forward_or_preparing & active_walk & (num_c > 0)
    gait_gate = (forward_gait | preparation) & is_moving_cmd & (num_c > 0) & ~is_double_dwell & sync_swing_gate
    l_lift, r_lift = torch.clamp(clock_sin, min=0.0).square(), torch.clamp(-clock_sin, min=0.0).square()
    ref_legs = torch.stack((0.09 * l_lift + 0.18 * r_lift, -0.15 - 0.52 * l_lift + 0.12 * clock_cos, 0.15 + 0.52 * l_lift, -0.18 * l_lift - 0.09 * r_lift, -0.15 - 0.52 * r_lift - 0.12 * clock_cos, 0.15 + 0.52 * r_lift), dim=-1)
    r_imit = torch.exp(-(joint_pos[:, 2:8] - ref_legs).square().sum(dim=-1) / 0.15)
    if sole_clearance is not None:
        target_h = float(w.get("target_foot_height", 0.022))
        lift_prog = torch.sqrt(torch.clamp((sole_clearance - 0.0005) / max(target_h - 0.0005, 1e-4), min=0.0, max=1.0))
        is_swing_lift = (foot_contact_binary <= 0.0).to(dt) if foot_contact_forces_z is None else (foot_contact_forces_z.abs() < 1.0).to(dt)
        has_stance = (num_c > 0) if foot_contact_forces_z is None else (
            (foot_contact_forces_z.abs() >= 1.0) & contacts
        ).any(dim=-1)
        raw_lift = (lift_prog * is_swing_lift).sum(dim=-1)
        lift_gate = ((active_walk & forward_or_preparing) | turn_progress) & (~stage3 | has_stance)
        r_foot_lift = raw_lift * lift_gate * r_upright_pose
    else:
        r_foot_lift = torch.zeros_like(vx)
    contact = foot_contact_binary > 0.5 if foot_contact_forces_z is None else foot_contact_forces_z.abs() > 1.0
    r_flatness = torch.zeros_like(vx)
    if foot_pitch is not None:
        heel = torch.clamp(-foot_pitch - 0.035, min=0.0)
        toe = torch.clamp(foot_pitch - 0.035, min=0.0)
        per_foot = 1.5 * (heel + 3.0 * heel.square()) + toe + 3.0 * toe.square()
        r_flatness = (per_foot * torch.where(contact, 1.0, 0.20)).sum(dim=-1) * r_upright_pose
    flatness_scale = torch.where(on_stairs, float(w.get("stage3_stair_flatness_scale", 0.25)), 1.0)
    stair_gate = (on_stairs & active_walk & (vx > 0.05) & (delta_root_x > 0.0)).to(dt)
    commanded_fraction = 1.0
    speed_match_scale = 2.0
    stage3_progress = torch.ones_like(vx)
    stage3_ascent_progress = stage3_progress
    stage3_gait_progress = stage3_progress
    if progress_gate is not None:
        progress = _finite_batch_input("progress_gate", progress_gate, vx).clamp(0.0, 1.0)
        stage3_progress = torch.where(stage3 & ~turn_progress, progress, 1.0)
        stage3_ascent_progress = torch.where(stage3, progress, 1.0)
        stage3_gait_progress = torch.where(preparation, 1.0, stage3_ascent_progress)
        commanded_dx = (cmd_x * float(control_dt)).clamp_min(1e-6)
        commanded_fraction = (delta_root_x / commanded_dx).clamp(0.0, 1.0)
        speed_match_scale = 3.0 + STAGE3_STAIR_SPEED_BONUS * (2.0 * progress - 1.0).clamp_min(0.0)
        r_track_lin = torch.where(r_track_lin > 0.0, r_track_lin * stage3_progress, r_track_lin)
    stair_speed = (speed_match_scale * torch.exp(-(vx - cmd_x).square() / 0.005) * commanded_fraction
                   + 80.0 * delta_root_x.clamp_min(0.0)) * stair_gate
    prev_height = None if prev_root_z is None else _finite_batch_input("prev_root_z", prev_root_z, vx)
    ascent = torch.zeros_like(vx)
    if root_z is not None:
        height = _finite_batch_input("root_z", root_z, vx)
        delta_z = height - (BASE_HEIGHT_M - 0.003) if prev_height is None else height - prev_height
        if prev_height is not None and not torch.isfinite(delta_z).all():
            raise ValueError("delta_z must contain only finite values")
        ascent = on_stairs * delta_z.clamp(0.0, 0.050) * 10.0
    r_stage3_pivot = (
        stage3 & (cmd_x <= 0.05) & (cmd_yaw.abs() > 0.05)
        & ((vx < 0.05) | (delta_root_x < 0.05 * float(control_dt)))
    ).to(dt)
    fall_weight = torch.where(stage3, float(w.get("stage3_fall_penalty", -30.0)), float(w.get("fall_penalty", -15.0)))
    terms: Dict[str, torch.Tensor] = {
        "tracking_lin_vel": lin_weight * r_track_lin,
        "upright": float(w.get("upright", 1.5)) * r_upright,
        "tracking_ang_vel": forward_gate * ang_weight * torch.exp(-(base_ang_vel_body[:, 2] - cmd_yaw).square() / 0.25) * stage3_progress,
        "foot_contact": forward_gate * float(w.get("foot_contact", 1.0)) * r_fc * stage3_progress,
        "orientation_penalty": float(w.get("orientation_penalty", -2.0)) * (2.0 * proj_grav[:, 0].square() + proj_grav[:, 1].square()),
        "ang_vel_xy_penalty": float(w.get("ang_vel_xy_penalty", -0.05)) * (base_ang_vel_body[:, 0].square() + base_ang_vel_body[:, 1].square()),
        "head_pos_penalty": float(w.get("head_pos_penalty", -1.0)) * (joint_pos[:, 0].square() + 2.0 * joint_pos[:, 1].square()),
        "torque_penalty": float(w.get("torque_penalty", -0.001)) * torques.square().sum(dim=-1),
        "joint_vel_penalty": float(w.get("joint_vel_penalty", -0.004)) * joint_vel.square().sum(dim=-1),
        "joint_acc_penalty": float(w.get("joint_acc_penalty", -0.01)) * (joint_vel - last_joint_vel).square().sum(dim=-1),
        "action_rate_penalty": float(w.get("action_rate_penalty", -0.10)) * (actions - last_actions).square().sum(dim=-1),
        "backward_vel_penalty": float(w.get("backward_vel_penalty", -2.0)) * torch.where((vx < -0.01) & active_walk, 1.0 + 5.0 * vx.abs(), 0.0),
        "foot_slip_penalty": float(w.get("foot_slip_penalty", -2.5)) * (foot_vel_xy.square().sum(dim=-1) * contact.to(dt)).sum(dim=-1),
        "foot_flatness_penalty": float(w.get("foot_flatness_penalty", -4.0)) * flatness_scale * r_flatness,
        "foot_lift_reward": lift_weight * r_foot_lift * stage3_gait_progress,
        "stair_speed_match": stair_speed,
        "stair_ascent": float(w.get("stair_ascent", 0.0)) * ascent * stage3_ascent_progress,
        "stage3_pivot_penalty": float(w.get("stage3_pivot_penalty", -4.0)) * r_stage3_pivot,
        "alive_bonus": float(w.get("alive_bonus", 0.05)) * torch.where(active_walk & (vx <= 0.02), 0.0, 1.0) * stage3_progress,
        "standstill_penalty": float(w.get("standstill_penalty", -0.75)) * torch.where((vx < 0.05) & active_walk, st_scale, 0.0),
        "double_support_penalty": float(w.get("double_support_penalty", -1.2)) * is_double_dwell.to(dt),
        "feet_air_time": float(w.get("feet_air_time", 4.0)) * r_air * stage3_gait_progress,
        "joint_limit_penalty": -abs(float(w.get("joint_limit_penalty", -0.2))) * lim_pen.square().sum(dim=-1),
        "leg_pose_penalty": float(w.get("leg_pose_penalty", -0.10)) * (joint_pos[:, 2:8] - nom[2:8]).square().sum(dim=-1) * leg_scale,
        "gait_sync": float(w.get("gait_sync", 1.2)) * sync * gait_gate * stage3_gait_progress,
        "gait_imitation": float(w.get("gait_imitation", 0.40)) * r_imit * imit_gate * stage3_gait_progress,
        "forward_progress": torch.where(active_walk, float(w.get("forward_progress", 40.0)) * eff_dx, 0.0),
        "fall_penalty": torch.where(fallen_mask, fall_weight, 0.0),
    }
    for name, term in terms.items():
        if term.shape != (base_lin_vel_body.shape[0],):
            raise ValueError(f"{name} must return one reward per environment, got {tuple(term.shape)}")
    return sum(terms.values()), terms
