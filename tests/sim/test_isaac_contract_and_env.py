"""Parity, boundary, checkpoint-bridge, and CLI contract tests for CyberDuck V2 Isaac Lab stack."""

from contextlib import closing
import subprocess
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch

from robot.robot_spec import BASE_HEIGHT_M, ISAAC_URDF_PATH, JOINT_ORDER, MODEL_NAME, REPO_ROOT
from sim.env.env_config import _DEFAULT_CFG, compute_rewards
from sim.env.run_parallel_sim import ParallelSimRunner
from sim.env.symmetry import mirror_actions_8, mirror_critic_obs, mirror_obs
from tools.robot.export_policy import export_onnx, policy_actor_forward, prepare_target_exports


def test_isaac_contract_matches_live_mujoco_runner_parity():
    from sim.isaac.contract import (
        ISAAC_CONTRACT,
        compute_gait_phase_torch,
        compute_pd_torques_torch,
        pack_actor_obs_37,
        pack_critic_obs_48,
        projected_gravity_torch,
        scale_and_rate_limit_actions_torch,
    )

    rng = np.random.default_rng(7)
    with closing(ParallelSimRunner(num_envs=2, stage=0, friction_range=(1.2, 1.2))) as runner:
        obs_np = runner.reset()
        critic_np = runner.get_privileged_obs(raw_obs=obs_np)
        last_targets = torch.tensor(runner.last_targets, dtype=torch.float32)

        for _ in range(5):
            raw_act_np = rng.uniform(-1.0, 1.0, size=(2, 8)).astype(np.float32)
            raw_act_t = torch.tensor(raw_act_np, dtype=torch.float32)

            # Check action scaling + rate limit parity before runner.step updates last_targets
            scaled_t = scale_and_rate_limit_actions_torch(
                raw_act_t,
                last_targets,
                torch.tensor(ISAAC_CONTRACT.nominal_joint_pos, dtype=torch.float32),
                torch.tensor(ISAAC_CONTRACT.action_scales, dtype=torch.float32),
                torch.tensor(ISAAC_CONTRACT.joint_lower, dtype=torch.float32),
                torch.tensor(ISAAC_CONTRACT.joint_upper, dtype=torch.float32),
            )
            obs_np, _, _, _ = runner.step(raw_act_np)
            np.testing.assert_allclose(scaled_t.numpy(), runner.last_targets, atol=1e-5)
            last_targets = scaled_t

            # Check PD torque parity (nominal and battery-sag)
            jpos = torch.tensor(np.array([d.qpos[7:15] for d in runner.datas]), dtype=torch.float32)
            jvel = torch.tensor(np.array([d.qvel[6:14] for d in runner.datas]), dtype=torch.float32)
            torques_t = compute_pd_torques_torch(scaled_t, jpos, jvel)
            expected_torques = np.clip(
                13.5 * (scaled_t.numpy() - jpos.numpy()) - 0.9 * jvel.numpy(),
                -1.0,
                1.0,
            )
            np.testing.assert_allclose(torques_t.numpy(), expected_torques, atol=1e-5)

            v_in = torch.tensor([[6.8], [7.2]], dtype=torch.float32)
            k_drop = torch.tensor([[0.3], [0.2]], dtype=torch.float32)
            sag_t = compute_pd_torques_torch(scaled_t, jpos, jvel, v_in=v_in, k_drop=k_drop)
            assert torch.all(sag_t.abs() <= 1.0 + 1e-6)

            # Check projected gravity, phase clock, 37D actor obs, and 48D critic obs
            quats = torch.tensor(np.array([d.sensordata[6:10] for d in runner.datas]), dtype=torch.float32)
            grav_t = projected_gravity_torch(quats)
            np.testing.assert_allclose(grav_t.numpy(), obs_np[:, 3:6], atol=1e-5)

            steps_t = torch.tensor(runner.episode_steps, dtype=torch.float32)
            s_t, c_t = compute_gait_phase_torch(steps_t)
            np.testing.assert_allclose(s_t.numpy(), obs_np[:, 35], atol=1e-5)
            np.testing.assert_allclose(c_t.numpy(), obs_np[:, 36], atol=1e-5)

            ang_vel = torch.tensor(np.array([d.sensordata[3:6] for d in runner.datas]), dtype=torch.float32)
            cmds = torch.tensor(runner.commands, dtype=torch.float32)
            q_sens = torch.tensor(np.array([d.sensordata[12:20] for d in runner.datas]), dtype=torch.float32)
            qd_sens = torch.tensor(np.array([d.sensordata[20:28] for d in runner.datas]), dtype=torch.float32)
            last_act = torch.tensor(runner.last_actions, dtype=torch.float32)
            f_z = torch.tensor(np.array([d.sensordata[10:12] for d in runner.datas]), dtype=torch.float32)

            actor_t = pack_actor_obs_37(ang_vel, grav_t, cmds, q_sens, qd_sens, last_act, f_z, steps_t)
            np.testing.assert_allclose(actor_t.numpy(), obs_np, atol=1e-5)

            critic_np = runner.get_privileged_obs(raw_obs=obs_np)
            lin_vel_body = torch.tensor(critic_np[:, 37:40], dtype=torch.float32)
            critic_t = pack_critic_obs_48(actor_t, lin_vel_body, f_z)
            np.testing.assert_allclose(critic_t[:, :42].numpy(), critic_np[:, :42], atol=1e-5)
            assert critic_t.shape == (2, 48)


def test_isaac_contract_boundaries_and_terminations():
    from sim.isaac.contract import (
        ISAAC_CONTRACT,
        compute_gait_phase_torch,
        compute_terminations_torch,
        pack_actor_obs_37,
        scale_and_rate_limit_actions_torch,
    )

    # Contact threshold: 0.10 -> 0.0, 0.1001 -> 1.0; step=0 -> [0.0, 1.0]
    zeros_3 = torch.zeros((1, 3))
    zeros_8 = torch.zeros((1, 8))
    obs0 = pack_actor_obs_37(
        zeros_3, torch.tensor([[0.0, 0.0, -1.0]]), zeros_3,
        zeros_8, zeros_8, zeros_8,
        torch.tensor([[0.10, 0.1001]]),
        torch.tensor([0.0]),
    )
    assert obs0[0, 33].item() == 0.0
    assert obs0[0, 34].item() == 1.0
    assert obs0[0, 35].item() == pytest.approx(0.0, abs=1e-6)
    assert obs0[0, 36].item() == pytest.approx(1.0, abs=1e-6)

    # Zero-command clock still advances with episode_steps
    s1, c1 = compute_gait_phase_torch(torch.tensor([1.0]))
    assert s1.item() != 0.0 or c1.item() != 1.0

    # Rate limit: 6.0 rad/s * 0.02s = 0.12 rad max step
    nom = torch.tensor(ISAAC_CONTRACT.nominal_joint_pos, dtype=torch.float32)
    scales = torch.tensor(ISAAC_CONTRACT.action_scales, dtype=torch.float32)
    lo = torch.tensor(ISAAC_CONTRACT.joint_lower, dtype=torch.float32)
    hi = torch.tensor(ISAAC_CONTRACT.joint_upper, dtype=torch.float32)
    targets = scale_and_rate_limit_actions_torch(torch.ones((1, 8)), nom.unsqueeze(0), nom, scales, lo, hi)
    np.testing.assert_allclose((targets[0] - nom).numpy(), np.minimum(scales.numpy(), 0.12), atol=1e-6)

    # Terminations: mild tilt hysteresis (1 tick ok, 2 ticks fall), severe tilt immediate, NaN falls, timeout false if fallen
    q_ok = torch.zeros((4, 8))
    root_z = torch.tensor([0.20, 0.20, 0.20, 0.20])
    grav_z = torch.tensor([-0.60, -0.45, -0.95, float("nan")])  # mild, severe, upright, NaN
    vx = torch.tensor([0.10, 0.10, 0.10, 0.10])
    steps = torch.tensor([10, 10, 500, 500])
    tilt_cnt = torch.tensor([0, 0, 0, 0])

    fallen1, timeouts1, tilt_cnt1 = compute_terminations_torch(root_z, grav_z, q_ok, vx, steps, tilt_cnt)
    assert fallen1.tolist() == [False, True, False, True]
    assert timeouts1.tolist() == [False, False, True, False]
    assert tilt_cnt1.tolist() == [1, 1, 0, 0]

    fallen2, _, _ = compute_terminations_torch(root_z, grav_z, q_ok, vx, steps, tilt_cnt1)
    assert fallen2[0].item() is True


def test_touchdown_rewards_elapsed_air_time_once_per_foot():
    from sim.isaac.contract import ISAAC_CONTRACT, compute_locomotion_rewards_torch
    from sim.isaac.direct_env import advance_foot_contacts

    air = torch.zeros(2, 2)
    previous = torch.ones(2, 2, dtype=torch.bool)
    walking = torch.tensor([[0.18, 0., 0.]] * 2)
    joints = torch.zeros(2, 8)
    for tick in range(12):
        contact = torch.tensor([[tick >= 10, True], [True, tick >= 4]])
        air, touchdown, elapsed = advance_foot_contacts(air, previous, contact, ISAAC_CONTRACT.control_dt)
        previous = contact
        _, terms = compute_locomotion_rewards_torch(
            walking, torch.zeros_like(walking), torch.tensor([[0., 0., -1.]] * 2), walking,
            joints, joints, joints, joints, joints, joints, contact.float(), torch.zeros(2, 2, 2),
            elapsed, touchdown.float(), torch.full((2,), 0.0036), torch.zeros(2), torch.ones(2),
            torch.zeros(2, dtype=torch.bool),
        )
        torch.testing.assert_close(terms["feet_air_time"], torch.tensor([0.48 if tick == 10 else 0., 0.]))
    assert not air.any()


def test_isaac_rewards_and_symmetry_compatibility():
    from sim.isaac.contract import ISAAC_CONTRACT, compute_locomotion_rewards_torch

    n = 3
    # Row 0: walking forward cleanly; Row 1: standing still while commanded; Row 2: backward/fallen
    lin_vel = torch.tensor([[0.25, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.20, 0.0, 0.0]])
    ang_vel = torch.zeros((n, 3))
    proj_grav = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0], [0.6, 0.0, -0.8]])
    cmds = torch.tensor([[0.25, 0.0, 0.0]] * n)
    nom = torch.tensor(ISAAC_CONTRACT.nominal_joint_pos, dtype=torch.float32).unsqueeze(0).repeat(n, 1)
    jvel = torch.zeros((n, 8))
    torques = torch.zeros((n, 8))
    actions = torch.zeros((n, 8))
    contact = torch.tensor([[1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    foot_vel_xy = torch.zeros((n, 2, 2))
    air_time = torch.tensor([[0.0, 0.15], [0.0, 0.0], [0.0, 0.0]])
    touchdown = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    dx = torch.tensor([0.005, 0.0, -0.004])
    sin_t = torch.tensor([-1.0, 0.0, 0.5])
    cos_t = torch.tensor([0.0, 1.0, 0.8])
    fallen = torch.tensor([False, False, True])

    rew, terms = compute_locomotion_rewards_torch(
        lin_vel, ang_vel, proj_grav, cmds, nom, jvel, jvel, torques, actions, actions,
        contact, foot_vel_xy, air_time, touchdown, dx, sin_t, cos_t, fallen,
    )
    assert rew.shape == (n,)
    assert torch.isfinite(rew).all()
    assert rew[0] > rew[1] > rew[2]
    assert "fall_penalty" in terms

    # Verify symmetry involution on 37D actor, 48D critic, and 8D actions
    obs37 = torch.randn((4, 37))
    crit48 = torch.randn((4, 48))
    act8 = torch.randn((4, 8))
    torch.testing.assert_close(mirror_obs(mirror_obs(obs37)), obs37)
    torch.testing.assert_close(mirror_critic_obs(mirror_critic_obs(crit48)), crit48)
    torch.testing.assert_close(mirror_actions_8(mirror_actions_8(act8)), act8)

    # Also verify scalar baseline compute_rewards agrees on sign for walk vs backward
    ref_walk = compute_rewards(
        base_lin_vel=lin_vel[0].numpy(),
        cmd_lin_vel=cmds[0].numpy(),
        base_ang_vel=ang_vel[0].numpy(),
        cmd_ang_vel=cmds[0, 2].numpy(),
        proj_gravity=proj_grav[0].numpy(),
        joint_torques=torques[0].numpy(),
        joint_vel=jvel[0].numpy(),
        foot_contact=np.array([1.0, 0.0, -1.0, 0.0], dtype=np.float32),
        joint_pos=nom[0].numpy(),
        actions=actions[0].numpy(),
        last_actions=actions[0].numpy(),
        foot_vel_xy=foot_vel_xy[0].numpy(),
        feet_air_time=air_time[0].numpy(),
        feet_touchdown=touchdown[0].numpy(),
        delta_root_x=float(dx[0]),
        clock_sin=-1.0,
        clock_cos=0.0,
    )
    assert ref_walk["total_reward"] > 0.0
    assert rew[0].item() == pytest.approx(ref_walk["total_reward"], abs=1e-4)


def test_isaac_and_mujoco_lift_reward_parity_at_stage0_clearance_band():
    from sim.env.env_config import compute_reference_gait_targets
    from sim.isaac.contract import compute_locomotion_rewards_torch, compute_sole_clearance_torch

    foot_pos = torch.tensor([[[0.0, 0.0, 0.032], [0.0, 0.0, 0.032]]])
    foot_quat = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
    measured_clearance = compute_sole_clearance_torch(foot_pos, foot_quat, torch.zeros(1))
    torch.testing.assert_close(measured_clearance, torch.full((1, 2), 0.022), atol=1e-6, rtol=0.0)

    n = 2
    base_lin = np.array([[0.20, 0.0, 0.0], [0.185, 0.0, 0.0]], dtype=np.float32)
    commands = np.array([[0.20, 0.0, 0.0]] * n, dtype=np.float32)
    base_ang = np.zeros((n, 3), dtype=np.float32)
    gravity = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n, 1))
    joints = compute_reference_gait_targets(np.full(n, 0.8), np.full(n, 0.6))
    zeros8 = np.zeros((n, 8), dtype=np.float32)
    contact = np.tile(np.array([0.0, 1.0], dtype=np.float32), (n, 1))
    contact4 = np.tile(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), (n, 1))
    foot_vel = np.array([[[0.25, 0.0], [0.06, 0.0]], [[0.25, 0.0], [0.08, 0.0]]], dtype=np.float32)
    foot_force = np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]]] * n, dtype=np.float32)
    clearance = np.array([[0.0106, 0.0], [0.0155, 0.0]], dtype=np.float32)

    np_total, np_terms = compute_rewards(
        base_lin_vel=base_lin, cmd_lin_vel=commands, base_ang_vel=base_ang,
        cmd_ang_vel=np.zeros(n, dtype=np.float32), proj_gravity=gravity,
        joint_torques=zeros8, joint_vel=zeros8, joint_pos=joints,
        foot_contact=contact4, foot_z=clearance, foot_vel_xy=foot_vel,
        foot_contact_forces=foot_force, delta_root_x=base_lin[:, 0] * 0.02,
        clock_sin=np.full(n, 0.8, dtype=np.float32), clock_cos=np.full(n, 0.6, dtype=np.float32),
        return_components=True,
    )
    torch_total, torch_terms = compute_locomotion_rewards_torch(
        torch.from_numpy(base_lin), torch.from_numpy(base_ang), torch.from_numpy(gravity),
        torch.from_numpy(commands), torch.from_numpy(joints), torch.from_numpy(zeros8),
        torch.from_numpy(zeros8), torch.from_numpy(zeros8), torch.from_numpy(zeros8),
        torch.from_numpy(zeros8), torch.from_numpy(contact), torch.from_numpy(foot_vel),
        torch.zeros((n, 2)), torch.zeros((n, 2)), torch.from_numpy(base_lin[:, 0] * 0.02),
        torch.full((n,), 0.8), torch.full((n,), 0.6), torch.zeros(n, dtype=torch.bool),
        weights=_DEFAULT_CFG.REWARD_WEIGHTS, sole_clearance=torch.from_numpy(clearance),
        foot_contact_forces_z=torch.from_numpy(foot_force[..., 2]),
    )

    assert torch.isfinite(torch_total).all()
    np.testing.assert_allclose(torch_terms["tracking_lin_vel"].numpy(), np_terms["tracking_lin_vel"], atol=1e-6)
    np.testing.assert_allclose(torch_terms["foot_lift_reward"].numpy(), np_terms["foot_lift_reward"], atol=1e-6)
    assert torch_terms["foot_lift_reward"][1] > torch_terms["foot_lift_reward"][0]
    assert np_total["total_reward"][1] > np_total["total_reward"][0]


@pytest.mark.parametrize("weights", [None, {}])
def test_stop_pivot_and_forward_rewards_match_scalar_batch_and_torch(weights):
    from sim.env.env_config import compute_reference_gait_targets
    from sim.isaac.contract import compute_locomotion_rewards_torch

    threshold = np.float32(0.05)
    cmds = np.array([
        [0.0, 0.0, 0.0], [0.0, 0.0, 0.30], [0.0, 0.0, 0.30],
        [0.0, 0.0, 0.30], [0.0, 0.0, 0.30], [0.0, 0.0, 0.30],
        [threshold, 0.01, 0.30], [np.nextafter(threshold, np.float32(np.inf)), 0.0, 0.0],
        [0.20, 0.0, 0.0],
    ], dtype=np.float32)
    n = len(cmds)
    lin = np.zeros((n, 3), dtype=np.float32)
    lin[:, 0] = [0.03, 0.0, 0.10, 0.0, 0.0, 0.0, 0.03, 0.03, 0.15]
    ang = np.zeros_like(lin)
    ang[:, 2] = [0.0, 0.30, 0.30, -0.30, threshold, np.nextafter(threshold, np.float32(np.inf)), 0.30, 0.0, 0.0]
    zeros8 = np.zeros((n, 8), dtype=np.float32)
    zeros = np.zeros(n, dtype=np.float32)
    contacts = np.tile([0.0, 1.0], (n, 1)).astype(np.float32)
    phase_s, phase_c = np.full(n, 0.8, dtype=np.float32), np.full(n, 0.6, dtype=np.float32)
    joints = compute_reference_gait_targets(phase_s, phase_c)
    args = dict(
        base_lin_vel=lin, cmd_lin_vel=cmds[:, :2], base_ang_vel=ang, cmd_ang_vel=cmds[:, 2],
        proj_gravity=np.tile([0.0, 0.0, -1.0], (n, 1)).astype(np.float32),
        joint_torques=zeros8, joint_vel=zeros8, joint_pos=joints,
        foot_contact=contacts, foot_vel_xy=np.zeros((n, 2, 2), dtype=np.float32),
        feet_air_time=np.zeros((n, 2), dtype=np.float32), feet_touchdown=np.zeros((n, 2), dtype=np.float32),
        delta_root_x=zeros, clock_sin=phase_s, clock_cos=phase_c,
        standstill_time=np.where(lin[:, 0] < threshold, 0.10, 0.0).astype(np.float32),
    )
    _, batch_terms = compute_rewards(**args, weights=weights, return_components=True)
    tensor = torch.from_numpy
    _, terms = compute_locomotion_rewards_torch(
        tensor(lin), tensor(ang), tensor(args["proj_gravity"]), tensor(cmds), tensor(joints),
        tensor(zeros8), tensor(zeros8), tensor(zeros8), tensor(zeros8), tensor(zeros8),
        tensor(contacts), tensor(args["foot_vel_xy"]), tensor(args["feet_air_time"]), tensor(args["feet_touchdown"]),
        tensor(zeros), tensor(phase_s), tensor(phase_c), torch.zeros(n, dtype=torch.bool), weights=weights,
        standstill_time=tensor(args["standstill_time"]),
    )
    keys = ("tracking_lin_vel", "tracking_ang_vel", "standstill_penalty", "foot_contact", "gait_sync", "gait_imitation")
    for key in keys:
        np.testing.assert_allclose(terms[key].numpy(), batch_terms[key], atol=1e-6, err_msg=key)
        assert terms[key].dtype == torch.float32
    for i in range(n):
        _, scalar_terms = compute_rewards(**{k: v[i] for k, v in args.items()}, weights=weights, return_components=True)
        for key in keys:
            assert scalar_terms[key] == pytest.approx(batch_terms[key][i], abs=1e-6), (i, key)
    assert terms["tracking_lin_vel"][0] < 0.0
    assert terms["foot_contact"][1] > 0.0
    assert terms["gait_sync"][1] > 0.0
    assert terms["gait_imitation"][2] == 0.0
    assert terms["gait_imitation"][-1] == pytest.approx(0.40)


@pytest.mark.parametrize("weights", [None, {}])
def test_tracking_ang_vel_weight_matches_numpy_and_isaac_contract(weights):
    from sim.env.env_config import compute_reference_gait_targets
    from sim.isaac.contract import compute_locomotion_rewards_torch

    assert _DEFAULT_CFG.REWARD_WEIGHTS["tracking_ang_vel"] == pytest.approx(4.0)
    base_lin = np.array([[0.20, 0.0, 0.0]], dtype=np.float32)
    cmd_lin = np.array([[0.20, 0.0, 0.0]], dtype=np.float32)
    base_ang = np.array([[0.0, 0.0, 0.10]], dtype=np.float32)
    commands = np.array([[0.20, 0.0, 0.30]], dtype=np.float32)
    gravity = np.array([[0.0, 0.0, -1.0]], dtype=np.float32)
    zeros8 = np.zeros((1, 8), dtype=np.float32)
    contacts = np.array([[1.0, 0.0]], dtype=np.float32)
    foot_vel_xy = np.zeros((1, 2, 2), dtype=np.float32)
    air_time = np.zeros((1, 2), dtype=np.float32)
    touchdown = np.zeros((1, 2), dtype=np.float32)
    delta_x = np.zeros(1, dtype=np.float32)
    phase_s = np.array([0.8], dtype=np.float32)
    phase_c = np.array([0.6], dtype=np.float32)
    joints = compute_reference_gait_targets(phase_s, phase_c)

    _, numpy_terms = compute_rewards(
        base_lin_vel=base_lin,
        cmd_lin_vel=cmd_lin,
        base_ang_vel=base_ang,
        cmd_ang_vel=commands[:, 2],
        proj_gravity=gravity,
        joint_torques=zeros8,
        joint_vel=zeros8,
        joint_pos=joints,
        foot_contact=contacts,
        foot_vel_xy=foot_vel_xy,
        feet_air_time=air_time,
        feet_touchdown=touchdown,
        delta_root_x=delta_x,
        clock_sin=phase_s,
        clock_cos=phase_c,
        weights=weights,
        return_components=True,
    )
    tensor = torch.from_numpy
    _, torch_terms = compute_locomotion_rewards_torch(
        tensor(base_lin), tensor(base_ang), tensor(gravity), tensor(commands), tensor(joints),
        tensor(zeros8), tensor(zeros8), tensor(zeros8), tensor(zeros8), tensor(zeros8),
        tensor(contacts), tensor(foot_vel_xy), tensor(air_time), tensor(touchdown),
        tensor(delta_x), tensor(phase_s), tensor(phase_c), torch.zeros(1, dtype=torch.bool),
        weights=weights,
    )

    expected = 4.0 * np.exp(-((0.10 - 0.30) ** 2) / 0.25)
    assert numpy_terms["tracking_ang_vel"][0] == pytest.approx(expected, abs=1e-6)
    assert torch_terms["tracking_ang_vel"][0].item() == pytest.approx(expected, abs=1e-6)
    np.testing.assert_allclose(
        torch_terms["tracking_ang_vel"].numpy(), numpy_terms["tracking_ang_vel"], atol=1e-6,
    )


def test_isaac_contract_stays_within_two_hundred_fifty_lines():
    # Include sole-clearance geometry and foot-lift reward parity in the size budget.
    assert len((REPO_ROOT / "src/sim/isaac/contract.py").read_text().splitlines()) <= 250


def test_robot_asset_spec_prevents_common_isaac_import_bugs():
    from sim.isaac.robot_cfg import build_robot_asset_spec

    spec = build_robot_asset_spec()
    assert spec["asset_path"] == str(ISAAC_URDF_PATH)
    assert ISAAC_URDF_PATH.is_file()
    assert spec["fix_base"] is False
    assert spec["merge_fixed_joints"] is False
    assert spec["activate_contact_sensors"] is True
    assert spec["urdf_joint_drive"] == {"stiffness": 0.0, "damping": 0.0}
    assert spec["init_pos"] == (0.0, 0.0, BASE_HEIGHT_M)
    act = spec["actuator"]
    assert act["joint_names_expr"] == list(JOINT_ORDER)
    assert act["armature"] == 0.005
    assert act["damping"] == 0.25
    assert act["friction"] == 0.008
    assert act["effort_limit"] == 1.0
    assert act["velocity_limit"] == 6.0


def test_direct_env_graceful_fallback_without_isaaclab():
    import sim.isaac.direct_env as direct_env

    if not direct_env.ISAACLAB_AVAILABLE:
        with pytest.raises(ImportError, match="isaac_v2_migration.md"):
            direct_env.CyberDuckV2EnvCfg()
        with pytest.raises(ImportError, match="isaac_v2_migration.md"):
            direct_env.CyberDuckV2Env(None)


def test_rsl_rl_checkpoint_bridge_roundtrips_to_onnx_and_esp32_preflight(tmp_path):
    from sim.isaac.checkpoint_bridge import convert_rsl_rl_checkpoint

    raw_ckpt = {
        "model_state_dict": {
            "actor.0.weight": torch.randn(256, 37) * 0.05,
            "actor.0.bias": torch.zeros(256),
            "actor.2.weight": torch.randn(256, 256) * 0.05,
            "actor.2.bias": torch.zeros(256),
            "actor.4.weight": torch.randn(8, 256) * 0.05,
            "actor.4.bias": torch.zeros(8),
            "std": torch.full((8,), 0.2),
        },
        "actor_obs_normalizer": {
            "_mean": torch.zeros(1, 37),
            "_var": torch.ones(1, 37) * 0.5,
            "count": 1024.0,
        },
        "iter": 400,
    }
    out_pt = tmp_path / "cyberduck_v2_isaac_ppo.pt"
    converted = convert_rsl_rl_checkpoint(raw_ckpt, output_path=out_pt)
    assert converted["model_name"] == MODEL_NAME
    assert converted["obs_dim"] == 37
    assert converted["critic_obs_dim"] == 48
    assert converted["action_dim"] == 8
    assert converted["observation_schema"]["version"] == 2
    assert out_pt.is_file()

    prepared = prepare_target_exports({"rpi5": out_pt, "esp32": out_pt})
    actor = prepared["rpi5"]
    onnx_path = tmp_path / "policy.onnx"
    export_onnx(out_pt, onnx_path)

    sample = np.random.default_rng(1).standard_normal((3, 37)).astype(np.float32)
    with torch.no_grad():
        pt_out = policy_actor_forward(actor, torch.from_numpy(sample)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"obs": sample})[0]
    np.testing.assert_allclose(ort_out, pt_out, atol=1e-5)

    bad_ckpt = {
        "model_state_dict": {
            "actor.0.weight": torch.zeros(256, 42),
            "actor.0.bias": torch.zeros(256),
            "actor.2.weight": torch.zeros(256, 256),
            "actor.2.bias": torch.zeros(256),
            "actor.4.weight": torch.zeros(8, 256),
            "actor.4.bias": torch.zeros(8),
        }
    }
    with pytest.raises(ValueError, match="37"):
        convert_rsl_rl_checkpoint(bad_ckpt)


def test_train_isaac_verify_asset_cli():
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "src" / "tools" / "train" / "train_isaac.py"), "--verify-asset"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"stderr:\n{res.stderr}\nstdout:\n{res.stdout}"
    assert "PASS" in res.stdout
