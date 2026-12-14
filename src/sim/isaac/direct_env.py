"""Isaac Lab DirectRLEnv implementation (with graceful fallback when isaaclab is absent)."""

from typing import Any, Dict, Sequence, Tuple
import torch

from robot.robot_spec import BASE_HEIGHT_M, JOINT_ORDER
from sim.isaac.contract import (
    ISAAC_CONTRACT, compute_gait_phase_torch, compute_locomotion_rewards_torch,
    compute_sole_clearance_torch, compute_foot_pitch_torch,
    compute_pd_torques_torch, compute_terminations_torch, pack_actor_obs_37,
    pack_critic_obs_48, projected_gravity_torch, scale_and_rate_limit_actions_torch,
)
from sim.isaac.robot_cfg import make_cyberduck_v2_articulation_cfg

try:
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation, ArticulationCfg
    from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.sensors import ContactSensor, ContactSensorCfg
    from isaaclab.sim import SimulationCfg
    from isaaclab.utils import configclass
    ISAACLAB_AVAILABLE = True
except ImportError:
    ISAACLAB_AVAILABLE = False

_MISSING_ISAAC_MSG = (
    "Isaac Lab (`isaaclab`) is not installed in this Python environment. "
    "See docs/isaac_v2_migration.md for installation and parity instructions."
)


def advance_foot_contacts(feet_air_time, previous_contact, contact, control_dt):
    """Advance per-foot air-time state and preserve elapsed time on touchdown."""
    if feet_air_time.shape != previous_contact.shape or contact.shape != previous_contact.shape:
        raise ValueError("foot air-time and contact tensors must have matching shapes")
    if feet_air_time.ndim != 2 or feet_air_time.shape[1] != 2:
        raise ValueError("foot contact tensors must have shape (N, 2)")
    dt = torch.as_tensor(control_dt, dtype=feet_air_time.dtype, device=feet_air_time.device)
    if dt.ndim != 0 or not torch.isfinite(dt).item() or dt.item() <= 0.0:
        raise ValueError("control_dt must be a finite positive scalar")
    current = contact.to(dtype=torch.bool)
    previous = previous_contact.to(dtype=torch.bool)
    touchdown = ~previous & current
    elapsed_at_touchdown = torch.where(touchdown, feet_air_time, torch.zeros_like(feet_air_time))
    updated_air_time = torch.where(current, torch.zeros_like(feet_air_time), feet_air_time + dt)
    return updated_air_time, touchdown, elapsed_at_touchdown

if ISAACLAB_AVAILABLE:
    @configclass
    class CyberDuckV2EnvCfg(DirectRLEnvCfg):
        decimation: int = ISAAC_CONTRACT.decimation
        episode_length_s: float = ISAAC_CONTRACT.max_episode_steps * ISAAC_CONTRACT.control_dt
        action_space: int = ISAAC_CONTRACT.action_dim
        observation_space: int = ISAAC_CONTRACT.obs_dim
        state_space: int = ISAAC_CONTRACT.critic_obs_dim
        sim: SimulationCfg = SimulationCfg(dt=ISAAC_CONTRACT.sim_dt, render_interval=ISAAC_CONTRACT.decimation)
        scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=64, env_spacing=1.5, replicate_physics=True)
        robot_cfg: ArticulationCfg = make_cyberduck_v2_articulation_cfg()
        contact_sensor: ContactSensorCfg = ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot/(left_foot|right_foot)", history_length=3, track_air_time=True
        )
        max_action_delay_steps: int = 0
        zero_cmd_prob: float = 0.1
        turn_in_place_prob: float = 0.1
        obs_gyro_noise_std: float = 0.05
        obs_grav_noise_std: float = 0.02
        obs_joint_pos_noise_std: float = 0.01
        obs_joint_vel_noise_std: float = 0.05

    class CyberDuckV2Env(DirectRLEnv):
        cfg: CyberDuckV2EnvCfg

        def __init__(self, cfg: CyberDuckV2EnvCfg, render_mode: str | None = None, **kwargs: Any):
            super().__init__(cfg, render_mode, **kwargs)
            self._joint_ids, _ = self.robot.find_joints(list(JOINT_ORDER), preserve_order=True)
            self._foot_body_ids, _ = self.robot.find_bodies(["left_foot", "right_foot"], preserve_order=True)
            self._sensor_foot_ids, _ = self.contact_sensor.find_bodies(["left_foot", "right_foot"], preserve_order=True)
            n, dev = self.num_envs, self.device
            self._nom_q = torch.tensor(ISAAC_CONTRACT.nominal_joint_pos, dtype=torch.float32, device=dev)
            self._act_scales = torch.tensor(ISAAC_CONTRACT.action_scales, dtype=torch.float32, device=dev)
            self._j_lo = torch.tensor(ISAAC_CONTRACT.joint_lower, dtype=torch.float32, device=dev)
            self._j_hi = torch.tensor(ISAAC_CONTRACT.joint_upper, dtype=torch.float32, device=dev)
            self.commands = torch.zeros((n, 3), dtype=torch.float32, device=dev)
            self.last_actions = torch.zeros((n, 8), dtype=torch.float32, device=dev)
            self.raw_actions = torch.zeros((n, 8), dtype=torch.float32, device=dev)
            self.last_targets = self._nom_q.unsqueeze(0).repeat(n, 1)
            self.target_positions = self.last_targets.clone()
            self.last_torques = torch.zeros((n, 8), dtype=torch.float32, device=dev)
            self.last_joint_vel = torch.zeros((n, 8), dtype=torch.float32, device=dev)
            self.prev_root_x = torch.zeros(n, dtype=torch.float32, device=dev)
            self.episode_steps = torch.zeros(n, dtype=torch.long, device=dev)
            self.tilt_exceed_count = torch.zeros(n, dtype=torch.long, device=dev)
            self.standstill_time = torch.zeros(n, dtype=torch.float32, device=dev)
            self.double_support_time = torch.zeros(n, dtype=torch.float32, device=dev)
            self.prev_contact = torch.ones((n, 2), dtype=torch.bool, device=dev)
            self.feet_air_time = torch.zeros((n, 2), dtype=torch.float32, device=dev)
            self._last_fallen = torch.zeros(n, dtype=torch.bool, device=dev)
            delay_len = max(1, int(self.cfg.max_action_delay_steps) + 1)
            self.action_delay_buffer = torch.zeros((n, delay_len, 8), dtype=torch.float32, device=dev)
            self.env_action_delay = torch.zeros(n, dtype=torch.long, device=dev)

        def _setup_scene(self) -> None:
            self.robot = Articulation(self.cfg.robot_cfg)
            self.contact_sensor = ContactSensor(self.cfg.contact_sensor)
            sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
            self.scene.clone_environments(copy_from_source=False)
            self.scene.articulations["robot"] = self.robot
            self.scene.sensors["contact_sensor"] = self.contact_sensor
            light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
            light_cfg.func("/World/Light", light_cfg)

        def _pre_physics_step(self, actions: torch.Tensor) -> None:
            self.raw_actions = actions.clone()
            if self.cfg.max_action_delay_steps > 0:
                self.action_delay_buffer[:, 1:, :] = self.action_delay_buffer[:, :-1, :].clone()
                self.action_delay_buffer[:, 0, :] = actions
                exec_act = self.action_delay_buffer[torch.arange(self.num_envs, device=self.device), self.env_action_delay]
            else:
                exec_act = actions
            self.target_positions = scale_and_rate_limit_actions_torch(
                exec_act, self.last_targets, self._nom_q, self._act_scales, self._j_lo, self._j_hi
            )
            self.last_targets = self.target_positions.clone()
            self.prev_root_x = self.robot.data.root_pos_w[:, 0].clone()
            self.last_joint_vel = self.robot.data.joint_vel[:, self._joint_ids].clone()

        def _apply_action(self) -> None:
            self.last_torques = compute_pd_torques_torch(self.target_positions, self.robot.data.joint_pos[:, self._joint_ids], self.robot.data.joint_vel[:, self._joint_ids])
            self.robot.set_joint_effort_target(self.last_torques, joint_ids=self._joint_ids)

        def _get_dones(self) -> Tuple[torch.Tensor, torch.Tensor]:
            self.episode_steps += 1
            grav = projected_gravity_torch(self.robot.data.root_quat_w)
            fallen, time_outs, self.tilt_exceed_count = compute_terminations_torch(
                self.robot.data.root_pos_w[:, 2], grav[:, 2], self.robot.data.joint_pos[:, self._joint_ids],
                self.robot.data.root_lin_vel_b[:, 0], self.episode_steps, self.tilt_exceed_count,
            )
            self._last_fallen = fallen
            return fallen, time_outs

        def _get_rewards(self) -> torch.Tensor:
            f_z = self.contact_sensor.data.net_forces_w[:, self._sensor_foot_ids, 2].clamp(min=0.0)
            c_bin = (f_z > ISAAC_CONTRACT.contact_force_threshold_n).float()
            c_bool = c_bin > 0.5
            self.feet_air_time, touchdown, touchdown_air_time = advance_foot_contacts(
                self.feet_air_time, self.prev_contact, c_bool, ISAAC_CONTRACT.control_dt
            )
            self.prev_contact = c_bool
            self.double_support_time = torch.where(c_bool[:, 0] & c_bool[:, 1], self.double_support_time + ISAAC_CONTRACT.control_dt, torch.zeros_like(self.double_support_time))
            self.standstill_time = torch.where(self.robot.data.root_lin_vel_b[:, 0] < 0.04, self.standstill_time + ISAAC_CONTRACT.control_dt, torch.zeros_like(self.standstill_time))
            dx = (self.robot.data.root_pos_w[:, 0] - self.prev_root_x).clamp(-0.02, 0.02)
            s_t, c_t = compute_gait_phase_torch(self.episode_steps)
            sole_clearance = compute_sole_clearance_torch(
                self.robot.data.body_pos_w[:, self._foot_body_ids],
                self.robot.data.body_quat_w[:, self._foot_body_ids],
                self.scene.env_origins[:, 2],
            )
            rew, _ = compute_locomotion_rewards_torch(
                self.robot.data.root_lin_vel_b, self.robot.data.root_ang_vel_b,
                projected_gravity_torch(self.robot.data.root_quat_w), self.commands,
                self.robot.data.joint_pos[:, self._joint_ids], self.robot.data.joint_vel[:, self._joint_ids],
                self.last_joint_vel, self.last_torques, self.raw_actions, self.last_actions,
                c_bin, self.robot.data.body_lin_vel_w[:, self._foot_body_ids, :2],
                touchdown_air_time, touchdown.float(), dx, s_t, c_t, self._last_fallen,
                double_support_time=self.double_support_time, standstill_time=self.standstill_time,
                sole_clearance=sole_clearance, foot_contact_forces_z=f_z,
                foot_pitch=compute_foot_pitch_torch(self.robot.data.body_quat_w[:, self._foot_body_ids]),
            )
            self.last_actions = self.raw_actions.clone()
            return rew

        def _get_observations(self) -> Dict[str, torch.Tensor]:
            ang = self.robot.data.root_ang_vel_b
            grav = projected_gravity_torch(self.robot.data.root_quat_w)
            jpos = self.robot.data.joint_pos[:, self._joint_ids]
            jvel = self.robot.data.joint_vel[:, self._joint_ids]
            f_z = self.contact_sensor.data.net_forces_w[:, self._sensor_foot_ids, 2].clamp(min=0.0)
            clean_obs = pack_actor_obs_37(ang, grav, self.commands, jpos, jvel, self.last_actions, f_z, self.episode_steps)
            critic_obs = pack_critic_obs_48(clean_obs, self.robot.data.root_lin_vel_b, f_z)
            noisy = clean_obs.clone()
            noisy[:, 0:3] += torch.randn_like(noisy[:, 0:3]) * self.cfg.obs_gyro_noise_std
            noisy[:, 3:6] += torch.randn_like(noisy[:, 3:6]) * self.cfg.obs_grav_noise_std
            noisy[:, 9:17] += torch.randn_like(noisy[:, 9:17]) * self.cfg.obs_joint_pos_noise_std
            noisy[:, 17:25] += torch.randn_like(noisy[:, 17:25]) * self.cfg.obs_joint_vel_noise_std
            return {"policy": noisy, "critic": critic_obs}

        def _reset_idx(self, env_ids: Sequence[int] | None) -> None:
            if env_ids is None:
                env_ids = self.robot._ALL_INDICES
            super()._reset_idx(env_ids)
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            m = ids.numel()
            root_state = self.robot.data.default_root_state[ids].clone()
            root_state[:, :3] = self.scene.env_origins[ids]
            root_state[:, 2] += float(BASE_HEIGHT_M)
            root_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)
            root_state[:, 7:] = 0.0
            self.robot.write_root_state_to_sim(root_state, ids)
            jpos = torch.clamp(self._nom_q.unsqueeze(0).repeat(m, 1) + (torch.rand((m, 8), device=self.device) * 0.06 - 0.03), self._j_lo, self._j_hi)
            self.robot.write_joint_state_to_sim(jpos, torch.zeros_like(jpos), self._joint_ids, ids)
            self.episode_steps[ids], self.tilt_exceed_count[ids] = 0, 0
            self.last_actions[ids], self.raw_actions[ids] = 0.0, 0.0
            self.last_targets[ids], self.target_positions[ids] = jpos, jpos
            self.prev_root_x[ids] = root_state[:, 0]
            self.standstill_time[ids], self.double_support_time[ids], self.feet_air_time[ids] = 0.0, 0.0, 0.0
            self.prev_contact[ids], self.action_delay_buffer[ids] = True, 0.0
            if self.cfg.max_action_delay_steps > 0:
                self.env_action_delay[ids] = torch.randint(0, int(self.cfg.max_action_delay_steps) + 1, (m,), device=self.device)
            cmds = torch.stack((torch.rand(m, device=self.device) * 0.30, torch.rand(m, device=self.device) * 0.16 - 0.08, torch.rand(m, device=self.device) * 1.0 - 0.5), dim=-1)
            p = torch.rand(m, device=self.device)
            cmds[p < self.cfg.zero_cmd_prob] = 0.0
            cmds[(p >= self.cfg.zero_cmd_prob) & (p < self.cfg.zero_cmd_prob + self.cfg.turn_in_place_prob), :2] = 0.0
            self.commands[ids] = cmds
else:
    class CyberDuckV2EnvCfg:  # pragma: no cover
        def __init__(self, *args: Any, **kwargs: Any): raise ImportError(_MISSING_ISAAC_MSG)
    class CyberDuckV2Env:  # pragma: no cover
        def __init__(self, *args: Any, **kwargs: Any): raise ImportError(_MISSING_ISAAC_MSG)
