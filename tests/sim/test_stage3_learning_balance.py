"""Stage 3 must prefer supported stair traversal to the first-riser attractor."""

import math

import mujoco
import numpy as np
import pytest
import torch

from sim.behaviors.nav_planner import apply_stage3_lane_command, slew_limit_stage3_command
from sim.env.env_config import _DEFAULT_CFG, compute_reference_gait_targets, compute_rewards
from sim.env.run_parallel_sim import ParallelSimRunner
from sim.isaac.contract import compute_foot_pitch_torch, compute_locomotion_rewards_torch
from tools.train import train_ppo as ppo


def gait(vx, x, *, heel=-0.314, active=True, progress=1.0, gain=0.0, prepare=False):
    return dict(
        base_lin_vel=np.array([vx, 0, 0], np.float32),
        cmd_lin_vel=np.array([0.20, 0, 0], np.float32),
        base_ang_vel=np.zeros(3, np.float32), cmd_ang_vel=np.float32(0),
        proj_gravity=np.array([0, 0, -1], np.float32),
        joint_torques=np.zeros(8, np.float32), joint_vel=np.zeros(8, np.float32),
        joint_pos=compute_reference_gait_targets(0.8, 0.6),
        foot_contact=np.array([0, 1], np.float32),
        foot_z=np.array([0.022, 0], np.float32),
        feet_air_time=np.array([0.0, 0.16], np.float32),
        feet_touchdown=np.array([False, True]),
        foot_vel_xy=np.array([[0.25, 0], [0.06, 0]], np.float32),
        foot_contact_forces=np.array([[0, 0, 0], [0, 0, 12]], np.float32),
        foot_pitch=np.array([0, heel], np.float32),
        root_x=np.float32(x), root_y=np.float32(0), root_z=np.float32(0.222),
        prev_root_z=np.float32(0.222 - gain), progress_gate=np.float32(progress),
        stage3_preparation_grace=prepare, control_dt=0.02,
        delta_root_x=np.float32(vx * 0.02), double_support_time=np.float32(0),
        standstill_time=np.float32(0.30 if vx == 0 else 0.02),
        swing_valid=np.array([True, False]), clock_sin=np.float32(0.8), clock_cos=np.float32(0.6),
        terrain_mode="curriculum", curriculum_stairs_active=active, stair_start_x=1.55,
    )


def batch_gait(cases):
    common = {"terrain_mode", "stair_start_x", "control_dt"}
    return {key: cases[0][key] if key in common else np.stack([case[key] for case in cases])
            for key in cases[0]}


def isaac_gait_rewards(batch, weights, *, fallen=False):
    def tensor(key):
        return torch.as_tensor(batch[key])

    zeros8 = torch.zeros_like(tensor("joint_pos"))
    zeros2 = torch.zeros_like(tensor("foot_contact"))
    commands = torch.column_stack((tensor("cmd_lin_vel")[:, :2], tensor("cmd_ang_vel")))
    total, terms = compute_locomotion_rewards_torch(
        tensor("base_lin_vel"), tensor("base_ang_vel"), tensor("proj_gravity"), commands,
        tensor("joint_pos"), tensor("joint_vel"), zeros8, tensor("joint_torques"),
        zeros8, zeros8, tensor("foot_contact"), tensor("foot_vel_xy"),
        tensor("feet_air_time") if "feet_air_time" in batch else zeros2,
        tensor("feet_touchdown") if "feet_touchdown" in batch else zeros2,
        tensor("delta_root_x"), tensor("clock_sin"), tensor("clock_cos"),
        torch.full((commands.shape[0],), fallen, dtype=torch.bool),
        double_support_time=tensor("double_support_time"), standstill_time=tensor("standstill_time"),
        sole_clearance=tensor("foot_z"), foot_contact_forces_z=tensor("foot_contact_forces")[..., 2],
        foot_pitch=tensor("foot_pitch"), curriculum_stairs_active=tensor("curriculum_stairs_active"),
        root_x=tensor("root_x"), root_z=tensor("root_z"), stair_start_x=batch["stair_start_x"],
        progress_gate=tensor("progress_gate"), prev_root_z=tensor("prev_root_z"),
        stage3_preparation_grace=tensor("stage3_preparation_grace"), control_dt=batch["control_dt"],
        swing_valid=tensor("swing_valid"), weights=weights,
    )
    assert total.shape == (commands.shape[0],)
    assert all(value.shape == total.shape for value in terms.values())
    return total.numpy(), {key: value.numpy() for key, value in terms.items()}


def isaac_gait_terms(batch, weights):
    return isaac_gait_rewards(batch, weights, fallen=True)[1]


@pytest.mark.parametrize("weights,margin", [(None, 1.0), ({}, 0.65)])
def test_climb_margin_with_settled_runner_commands(weights, margin):
    runner = ParallelSimRunner(num_envs=2, num_threads=1, stage=3, terrain_mode="curriculum")
    try:
        flat = gait(0.20, 1.0, heel=-0.04)
        climb = gait(0.16, 1.90, gain=0.001)
        for data, case in zip(runner.datas, (flat, climb)):
            data.qpos[:2] = [case["root_x"], 0.0]
            data.qpos[3:7] = [1, 0, 0, 0]
        for _ in range(10):
            runner.update_nav_commands([0, 1], lidar_obs=np.full((2, 5), 2.0, np.float32))
        np.testing.assert_allclose(runner.commands[:, 0], 0.2125, atol=1e-6)
        for flat_vx in (0.20, 0.2125):
            flat_case = gait(flat_vx, 1.0, heel=-0.04)
            batch = batch_gait([flat_case, climb])
            batch["cmd_lin_vel"][:, :2] = runner.commands[:, :2]
            batch["cmd_ang_vel"] = runner.commands[:, 2]
            batch["control_dt"] = runner.control_dt
            reward, terms = compute_rewards(**batch, weights=weights, return_components=True)
            torch_total, torch_terms = isaac_gait_rewards(batch, weights)
            np.testing.assert_array_equal(torch_terms["fall_penalty"], 0)
            np.testing.assert_allclose(torch_total, reward["total_reward"], atol=3e-6)
            assert all(value.shape == (2,) for value in terms.values())
            for total in (torch_total, reward["total_reward"]):
                assert total[1] - total[0] >= margin
    finally:
        runner.close()


@pytest.mark.parametrize("weights", [None, {}])
def test_climbing_with_rigid_ankle_heel_cost_beats_flat_stop_and_rebound(weights):
    flat = gait(0.20, 1.0, heel=-0.04)
    climb = gait(0.16, 1.90, gain=0.001)
    stop = gait(0.0, 1.56, heel=0.0, progress=0.0)
    rebound = gait(-0.02, 1.60, progress=0.0)
    rewards = [compute_rewards(**args, weights=weights, return_components=True)
               for args in (flat, climb, stop, rebound)]
    margin = 1.0 if weights is None else 0.65
    assert rewards[1][0]["total_reward"] >= rewards[0][0]["total_reward"] + margin
    assert rewards[1][1]["stair_ascent"] == pytest.approx(0.015 if weights is None else 0.0, abs=1e-6)
    assert rewards[2][1]["stair_ascent"] == 0.0
    assert rewards[2][0]["total_reward"] <= 0.0
    assert rewards[3][0]["total_reward"] > -4.0
    # The rebound still loses every movement-gated reward and pays the full
    # backward penalty. Only Stage 3's oversized tracking slope is corrected.
    assert rewards[3][1]["tracking_lin_vel"] == pytest.approx(-0.24)
    assert rewards[3][1]["backward_vel_penalty"] == pytest.approx(-2.2)
    assert rewards[3][1]["tracking_ang_vel"] == rewards[3][1]["foot_lift_reward"] == 0
    assert rewards[3][1]["stair_speed_match"] == 0
    assert _DEFAULT_CFG.REWARD_WEIGHTS["stage3_fall_penalty"] <= -30


@pytest.mark.parametrize("weights", [None, {}])
def test_stage3_masks_and_float32_entry_boundary_match_scalar_and_batch(weights):
    threshold = np.float32(1.55)
    xs = [np.nextafter(threshold, np.float32(-np.inf)), threshold,
          np.nextafter(threshold, np.float32(np.inf)), threshold]
    cases = [gait(0.16, x, active=(i != 3), progress=0.5, gain=0.001) for i, x in enumerate(xs)]
    scalar = [compute_rewards(**case, weights=weights, return_components=True) for case in cases]
    batch = batch_gait(cases)
    reward, terms = compute_rewards(**batch, weights=weights, return_components=True)
    isaac = isaac_gait_terms(batch, weights)
    np.testing.assert_allclose(reward["total_reward"], [s[0]["total_reward"] for s in scalar], atol=2e-6)
    assert reward["total_reward"].dtype == np.float32
    for key, value in terms.items():
        np.testing.assert_allclose(value, [s[1][key] for s in scalar], atol=2e-6, err_msg=key)
        assert value.dtype == np.float32
    assert terms["foot_flatness_penalty"][1] == pytest.approx(terms["foot_flatness_penalty"][0] * 0.25)
    assert terms["foot_flatness_penalty"][3] == pytest.approx(terms["foot_flatness_penalty"][0])
    np.testing.assert_allclose(terms["tracking_lin_vel"], [0.48, 0.48, 0.48, 3.84], atol=1e-6)
    np.testing.assert_array_equal(terms["stair_speed_match"] > 0.0, [False, True, True, False])
    for key in ("stair_speed_match", "stair_ascent", "foot_flatness_penalty", "tracking_lin_vel"):
        np.testing.assert_allclose(isaac[key], terms[key], atol=2e-6, err_msg=key)


@pytest.mark.parametrize("weights", [None, {}])
@pytest.mark.parametrize("invalid_dx", [None, np.nan, np.inf, -np.inf])
def test_stage3_shared_terms_match_torch_for_mixed_batch(weights, invalid_dx):
    climb = gait(0.16, 1.90, progress=0.5, gain=0.001)
    rebound = gait(-0.02, 1.60, progress=0.0, gain=-0.001, prepare=True)
    retention = gait(0.20, 1.60, active=False, progress=0.0, gain=0.001, prepare=True)
    stop = gait(0.0, 1.56, progress=0.0)
    prepare = gait(0.0, 1.56, progress=0.0, gain=0.001, prepare=True)
    pivot = gait(0.0, 1.56, progress=0.0)
    pivot.update(cmd_lin_vel=np.zeros(3, np.float32), cmd_ang_vel=np.float32(0.25),
                 base_ang_vel=np.array([0, 0, 0.25], np.float32))
    creep = gait(0.16, 1.90, progress=0.0, gain=0.001)
    creep["delta_root_x"] = np.float32(0.0)
    invalid_swing = gait(0.16, 1.90, progress=0.5)
    invalid_swing["swing_valid"][:] = False
    cases = (climb, rebound, retention, stop, prepare, pivot, creep, invalid_swing)
    for case in cases:
        case.update(feet_air_time=np.array([0, 0.16], np.float32),
                    feet_touchdown=np.array([False, True]))
    batch = batch_gait(cases)
    batch["control_dt"] = 0.04
    if invalid_dx is not None:
        batch["delta_root_x"][0] = invalid_dx
    numpy_reward, numpy_terms = compute_rewards(**batch, weights=weights, return_components=True)
    torch_total, terms = isaac_gait_rewards(batch, weights, fallen=False)
    for key in ("tracking_lin_vel", "tracking_ang_vel", "foot_lift_reward", "foot_flatness_penalty",
                "backward_vel_penalty", "stair_speed_match", "stair_ascent", "gait_sync",
                "gait_imitation", "feet_air_time", "alive_bonus", "foot_contact", "forward_progress",
                "stage3_pivot_penalty"):
        np.testing.assert_allclose(terms[key], numpy_terms[key], atol=2e-6, err_msg=key)
        assert terms[key].dtype == np.float32
    np.testing.assert_allclose(torch_total, numpy_reward["total_reward"], atol=3e-6)
    assert terms["stage3_pivot_penalty"][5] == pytest.approx(-4.0)
    assert terms["stage3_pivot_penalty"][2] == 0.0
    assert isaac_gait_terms(batch, weights)["fall_penalty"].tolist() == [-30, -30, -15, -30, -30, -30, -30, -30]
    assert terms["stair_speed_match"][0] == pytest.approx(
        3.0 * math.exp(-0.04 ** 2 / 0.005) * 0.4 + 80.0 * 0.0032 if invalid_dx is None else 0.0
    )
    assert terms["tracking_lin_vel"][1] == pytest.approx(-0.24)
    for key in ("foot_lift_reward", "gait_sync", "gait_imitation", "feet_air_time"):
        assert terms[key][4] > 0.0
        assert terms[key][1] == terms[key][3] == terms[key][6] == 0.0
    assert terms["tracking_ang_vel"][5] == pytest.approx(1.5)
    assert terms["alive_bonus"][2] == pytest.approx(0.05)
    assert terms["stair_ascent"][4] == 0.0
    assert terms["gait_sync"][7] == terms["foot_contact"][7] == 0.0


@pytest.mark.parametrize("key,value", [
    ("progress_gate", np.nan),
    ("prev_root_z", np.inf),
    ("progress_gate", np.zeros((2, 1), np.float32)),
    ("delta_root_x", np.zeros((2, 1), np.float32)),
    ("root_x", np.zeros((2, 1), np.float32)),
    ("clock_sin", np.zeros((2, 1), np.float32)),
    ("clock_cos", np.zeros((2, 1), np.float32)),
    ("double_support_time", np.zeros((2, 1), np.float32)),
    ("standstill_time", np.zeros((2, 1), np.float32)),
    ("curriculum_stairs_active", np.ones((2, 1), dtype=bool)),
    ("stage3_preparation_grace", np.ones((2, 1), dtype=bool)),
    ("curriculum_stairs_active", np.nan),
    ("curriculum_stairs_active", np.array([1.0, np.inf], np.float32)),
    ("stage3_preparation_grace", np.nan),
    ("stage3_preparation_grace", np.array([np.nan, 1.0], np.float32)),
])
def test_stage3_reward_inputs_reject_nonfinite_or_incompatible_values(key, value):
    batch = batch_gait([gait(0.16, 1.90), gait(0.16, 1.90)])
    batch[key] = value
    with pytest.raises(ValueError):
        compute_rewards(**batch, return_components=True)
    with pytest.raises(ValueError, match=key):
        isaac_gait_terms(batch, None)


@pytest.mark.parametrize('vx', [0.0, np.float32(0.02), np.nextafter(np.float32(0.02), np.float32(1)), 0.03])
def test_airborne_preparation_gets_no_lift_reward_and_pivot_z_oscillation_gets_no_ascent(vx):
    prepare_air = gait(vx, 1.56, progress=0.0, prepare=True)
    prepare_air['delta_root_x'] = np.float32(0.0)
    prepare_air["foot_contact"] = np.array([0.0, 0.0], np.float32)
    prepare_air["foot_contact_forces"] = np.zeros((2, 3), np.float32)
    prepare_air["foot_z"] = np.array([0.022, 0.022], np.float32)

    prepare_stance = gait(0.0, 1.56, progress=0.0, prepare=True)

    pivot_z = gait(0.0, 1.56, progress=0.0, gain=0.001)
    pivot_z.update(
        cmd_lin_vel=np.zeros(3, np.float32),
        cmd_ang_vel=np.float32(0.25),
        base_ang_vel=np.array([0.0, 0.0, 0.25], np.float32),
    )

    _, scalar_air = compute_rewards(**prepare_air, return_components=True)
    _, scalar_pivot = compute_rewards(**pivot_z, return_components=True)
    assert scalar_air["foot_lift_reward"] == 0.0
    assert scalar_pivot["stair_ascent"] == 0.0

    batch = batch_gait([prepare_air, prepare_stance, pivot_z])
    np_rew, np_terms = compute_rewards(**batch, return_components=True)
    torch_tot, torch_terms = isaac_gait_rewards(batch, None, fallen=False)

    np.testing.assert_allclose(torch_tot, np_rew["total_reward"], atol=3e-6)
    assert np_terms["foot_lift_reward"][0] == torch_terms["foot_lift_reward"][0] == 0.0
    assert 0.0 < np_terms["foot_lift_reward"][1] <= 8.0
    assert np_terms["stair_ascent"][2] == torch_terms["stair_ascent"][2] == 0.0
    assert np_terms["tracking_ang_vel"][2] > 0.0 and torch_terms["tracking_ang_vel"][2] > 0.0
    assert np_terms["foot_contact"][2] > 0.0 and torch_terms["foot_contact"][2] > 0.0


def test_stage3_stance_and_slip_use_the_measured_support_force():
    cases = []
    for force in (0.4, 1.0, 1.1):
        case = gait(0.03, 1.56, progress=0.0, prepare=True)
        case['foot_contact_forces'][1, 2] = force
        case['foot_vel_xy'][1, 0] = 0.60
        cases.append(case)
    batch = batch_gait(cases)
    _, terms = compute_rewards(**batch, return_components=True)
    _, torch_terms = isaac_gait_rewards(batch, None)
    for backend in (terms, torch_terms):
        np.testing.assert_allclose(backend['foot_lift_reward'], [0.0, 8.0, 8.0], atol=1e-6)
        np.testing.assert_allclose(backend['foot_slip_penalty'], [0.0, 0.0, -0.9], atol=1e-6)


@pytest.mark.parametrize("control_dt", [np.nan, np.inf, -np.inf, 0.0, -0.02, [0.02]])
def test_stage3_reward_inputs_reject_invalid_control_dt_in_both_backends(control_dt):
    batch = batch_gait([gait(0.16, 1.90), gait(0.16, 1.90)])
    batch["control_dt"] = control_dt
    with pytest.raises(ValueError, match="control_dt must be a finite positive scalar"):
        compute_rewards(**batch, return_components=True)
    with pytest.raises(ValueError, match="control_dt must be a finite positive scalar"):
        isaac_gait_terms(batch, None)


def test_stage3_mixed_spawns_include_supported_climb_without_riser_overlap():
    runner = ParallelSimRunner(num_envs=96, num_threads=1, stage=3, terrain_mode="curriculum",
                               stage3_mixed_spawn=True, randomize_pillars=False)
    try:
        positions = np.array([d.qpos[:3] for d in runner.datas])
        on_tread = positions[:, 2] > 0.207
        assert on_tread.sum() >= 15
        assert not np.any((positions[:, 0] > 1.58) & (positions[:, 0] <= 1.70))
        for i in np.flatnonzero(on_tread):
            data = runner.datas[i]
            assert positions[i, 2] == pytest.approx(0.212 if positions[i, 0] < 1.92 else 0.222)
            for foot_idx, gid in enumerate((runner.left_foot_gid, runner.right_foot_gid)):
                corners = data.geom_xpos[gid] + runner._sole_pts_local[foot_idx] @ data.geom_xmat[gid].reshape(3, 3).T
                # Each complete sole is on its support tread, with room for a swing.
                support = "stair_step_1" if positions[i, 0] < 1.92 else "stair_step_2"
                sid = mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_GEOM, support)
                assert corners[:, 0].min() > runner.model.geom_pos[sid, 0] - runner.model.geom_size[sid, 0]
                assert corners[:, 0].max() < runner.model.geom_pos[sid, 0] + runner.model.geom_size[sid, 0]
            assert min((c.dist for c in data.contact), default=0) > -0.002
        _, _, done, _ = runner.step_arrays(np.zeros((96, 8), np.float32))
        assert not done.any()
    finally:
        runner.close()


def test_stage3_runner_enters_stair_reward_region_before_leading_foot_hits(monkeypatch):
    import sim.env.run_parallel_sim as sim
    calls = []
    original = sim.compute_rewards
    monkeypatch.setattr(sim, "compute_rewards", lambda **kw: (calls.append(kw) or original(**kw)))
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum")
    try:
        runner.step_arrays(np.zeros((1, 8), np.float32))
        reward_inputs = calls[-1]
        assert reward_inputs["stair_start_x"] == pytest.approx(1.55)
        assert reward_inputs["progress_gate"].shape == (1,)
        assert reward_inputs["progress_gate"].dtype == np.float32
        assert reward_inputs["prev_root_z"] is runner.prev_root_z
        assert reward_inputs["control_dt"] == pytest.approx(runner.control_dt)
        assert reward_inputs["stage3_preparation_grace"] is runner.stage3_preparation_grace
    finally:
        runner.close()


@pytest.mark.parametrize("stage,retention,expected", [(0, False, -15), (1, False, -15),
                                                     (2, False, -15), (3, False, -30), (3, True, -15)])
def test_actual_runner_fall_penalty_uses_episode_mask(monkeypatch, stage, retention, expected):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=stage, terrain_mode="curriculum")
    try:
        runner.ep_flat_retention[0] = retention

        def tilt(*_args):
            d = runner.datas[0]
            d.qpos[3:7] = [math.cos(0.6), math.sin(0.6), 0, 0]
            mujoco.mj_forward(runner.model, d)

        monkeypatch.setattr(runner, "_step_subrange", tilt)
        _, _, done, info = runner.step_arrays(np.zeros((1, 8), np.float32))
        assert done[0]
        assert info["reward_components"]["fall_penalty"] == expected
    finally:
        runner.close()


def test_isaac_world_sole_pitch_matches_mujoco_geometry():
    runner = ParallelSimRunner(num_envs=3, num_threads=1)
    try:
        for d, angle in zip(runner.datas, [-0.4, 0.0, 0.4]):
            d.qpos[3:7] = [math.cos(angle / 2), 0, math.sin(angle / 2), 0]
            mujoco.mj_forward(runner.model, d)
        body_ids = runner.model.geom_bodyid[[runner.left_foot_gid, runner.right_foot_gid]]
        quats = torch.tensor(np.stack([d.xquat[body_ids] for d in runner.datas]), dtype=torch.float32)
        np.testing.assert_allclose(compute_foot_pitch_torch(quats).numpy(), runner._extract_foot_pitches(), atol=1e-6)
    finally:
        runner.close()


def test_stage3_refresh_leaves_at_least_half_the_layout_for_full_episode():
    from tools.train.train_ppo import effective_pillar_refresh_interval
    assert effective_pillar_refresh_interval(5, 256, 1200, "curriculum", 3) == 10
    assert effective_pillar_refresh_interval(20, 256, 1200, "curriculum", 3) == 20
    assert effective_pillar_refresh_interval(5, 256, 1500, "curriculum", 2) == 12
    assert effective_pillar_refresh_interval(20, 256, 1500, "curriculum", 2) == 20
    assert effective_pillar_refresh_interval(1, 8, 900, "curriculum", 1) == 1
    assert effective_pillar_refresh_interval(1, 8, 500, "flat", 3) == 1


def test_stage3_training_refresh_preserves_late_starting_traversal(monkeypatch, tmp_path):
    resets, goals = [], []
    original = ppo.ParallelSimRunner

    class Runner(original):
        def __init__(self, *args, **kwargs):
            self.ticks = self.age = 0
            self.recording = False
            super().__init__(*args, **kwargs)
            self.recording = True

        def reset(self, *args, **kwargs):
            if self.recording:
                resets.append(self.ticks)
            self.age = 0
            return super().reset(*args, **kwargs)

        def step_arrays(self, actions):
            self.ticks += 1
            self.age += 1
            # A failure at tick 300 starts a 1109-step successful episode.
            first_fall = self.ticks == 300
            goal = self.age == 1109
            if goal:
                goals.append(self.ticks)
            done = first_fall or goal
            if done:
                self.age = 0
            obs = self.get_observations()
            terminal = self.get_privileged_obs(raw_obs=obs, env_indices=[0])
            return obs, np.zeros(1, np.float32), np.array([done]), dict(
                tracking_lin_vel=0.4, time_outs=np.array([goal]),
                terminal_critic_obs=terminal if goal else terminal[:0],
            )

    monkeypatch.setattr(ppo, "ParallelSimRunner", Runner)
    monkeypatch.setattr(ppo, "evaluate_deterministic_rollout", lambda **kw: (1.8, 2.0))
    result = ppo.train_ppo(
        num_envs=1, rollout_steps=256, max_iterations=6, num_epochs=0,
        start_stage=3, pillar_refresh_interval=5, randomize_pillars=True,
        save_path=tmp_path / "refresh.pt", symmetry_coef=0,
        device="cpu", verbose=False,
    )
    assert result["success"]
    assert resets == [0]
    assert goals == [1409]


def test_stage3_failed_goal_is_visible_alongside_tilt_count(monkeypatch, tmp_path, capsys):
    original = ppo.ParallelSimRunner.step_arrays

    def missing_goal(self, actions):
        obs, rewards, dones, info = original(self, actions)
        info["terminal_reason_counts"] = dict(tilt=2, miss=7)
        return obs, rewards, dones, info

    monkeypatch.setattr(ppo.ParallelSimRunner, "step_arrays", missing_goal)
    result = ppo.train_ppo(num_envs=1, rollout_steps=1, max_iterations=1,
                           save_path=tmp_path / "miss.pt", dry_run=True, device="cpu", verbose=True)
    assert "Fail(z/t/y/e/c): 0/2/0/0/0 | Miss: 7" in capsys.readouterr().out
    assert result["metrics"]["terminal_reason_counts"] == dict(tilt=2, miss=7)


def test_stage3_planner_has_no_unforced_yaw_and_keeps_slew_bound():
    command = np.array([0.22, 0, 0], np.float32)
    for x in (1.55, 1.65, 1.7, 2.21):
        lane = apply_stage3_lane_command(command, np.array([x, 0]), 0, 1.7, 0.45, 0.55)
        np.testing.assert_array_equal(lane, command)
    slam = apply_stage3_lane_command(command, np.array([1.7, 0]), 0.8, 1.7, 0.45, 0.55)
    assert slam[2] == pytest.approx(-0.55)
    slewed = slew_limit_stage3_command(slam, np.zeros(3, np.float32), 0.02)
    assert abs(slewed[2]) <= 0.119001


@pytest.mark.parametrize("terrain,version", [("curriculum", 16), ("flat", 7)])
def test_stage3_protocol_upgrade_never_compares_incompatible_scores(terrain, version):
    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, terrain, 37, True, stage=3)
    # Stage 3 v15 and v16 share reward weights but use different lane guidance.
    old = dict(protocol, version=version - 1)
    previous = dict(stage=3, protocol=old, det_distance_x=3.8, det_reward=10000, det_success_rate=1)
    candidate = dict(previous, protocol=protocol, det_distance_x=1.6, det_reward=1, det_success_rate=0)
    assert ppo.select_deterministic_candidate(candidate, previous)[0]
    assert protocol["version"] == version
    assert ppo.select_deterministic_candidate(previous, candidate) == (False, "incompatible_evaluation_protocol")
    for field in ("max_steps", "friction", "control_dt", "max_action_delay"):
        other = dict(previous, protocol=dict(old, **{field: old[field] + 1}))
        assert ppo.select_deterministic_candidate(candidate, other) == (False, "incompatible_evaluation_protocol")


def test_stage3_pivot_at_vx_above_005_pays_penalty_and_gets_no_gait_lift_in_both_backends():
    pivot_zero = gait(0.0, 1.0, progress=0.0)
    pivot_zero.update(
        cmd_lin_vel=np.zeros(3, np.float32),
        cmd_ang_vel=np.float32(0.55),
        base_ang_vel=np.array([0.0, 0.0, 0.55], np.float32),
        standstill_time=np.float32(0.0),
    )
    pivot_creep_vx = gait(0.051, 1.0, progress=0.0)
    pivot_creep_vx.update(
        cmd_lin_vel=np.array([0.04, 0.0, 0.0], np.float32),
        cmd_ang_vel=np.float32(0.55),
        base_ang_vel=np.array([0.0, 0.0, 0.55], np.float32),
        delta_root_x=np.float32(0.0),
        standstill_time=np.float32(0.0),
    )
    cases = [pivot_zero, pivot_creep_vx]
    scalar = [compute_rewards(**c, return_components=True) for c in cases]
    batch = batch_gait(cases)
    np_rew, np_terms = compute_rewards(**batch, return_components=True)
    torch_tot, torch_terms = isaac_gait_rewards(batch, None, fallen=False)

    np.testing.assert_allclose(np_rew["total_reward"], [s[0]["total_reward"] for s in scalar], atol=2e-6)
    np.testing.assert_allclose(torch_tot, np_rew["total_reward"], atol=3e-6)
    for key in ("stage3_pivot_penalty", "foot_lift_reward", "gait_sync", "tracking_ang_vel", "foot_contact"):
        np.testing.assert_allclose(np_terms[key], [s[1][key] for s in scalar], atol=2e-6, err_msg=key)
        np.testing.assert_allclose(torch_terms[key], np_terms[key], atol=2e-6, err_msg=key)
    np.testing.assert_allclose(np_terms["stage3_pivot_penalty"], [-4.0, -4.0], atol=1e-6)
    np.testing.assert_array_equal(np_terms["foot_lift_reward"], 0.0)
    np.testing.assert_array_equal(np_terms["gait_sync"], 0.0)
    assert np.all(np_rew["total_reward"] < 0.5)
    assert np.all(np_terms["tracking_ang_vel"] > 0.0)
    assert np.all(np_terms["foot_contact"] > 0.0)


def test_stage3_stair_ascent_uses_high_water_mark_and_excludes_floor_exit(monkeypatch):
    import sim.env.run_parallel_sim as sim

    calls = []
    original = sim.compute_rewards
    monkeypatch.setattr(sim, "compute_rewards", lambda **kw: (calls.append(kw) or original(**kw)))

    runner = ParallelSimRunner(
        num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum", randomize_pillars=False,
    )
    try:
        assert runner.stair_end_x == pytest.approx(3.16, abs=1e-6)
        monkeypatch.setattr(runner, "_nav_active", lambda: False)
        runner.commands[:] = [0.18, 0.0, 0.0]
        dt = runner.control_dt
        d = runner.datas[0]
        d.qpos[:3] = [1.85, 0.0, 0.212]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qvel[:] = 0.0
        d.qvel[0] = 0.18
        mujoco.mj_forward(runner.model, d)
        runner.prev_root_x[0] = 1.85
        runner.prev_root_z[0] = 0.212

        z_offsets = [0.0, 0.025, -0.025, 0.025]
        idx = {"i": 0}

        def move(*_args):
            dz = z_offsets[idx["i"]]
            idx["i"] += 1
            d.qpos[0] += 0.18 * dt
            d.qpos[2] += dz
            d.qvel[0] = 0.18
            mujoco.mj_forward(runner.model, d)

        monkeypatch.setattr(runner, "_step_subrange", move)
        ascent_vals = []
        for _ in z_offsets:
            _, _, done, info = runner.step_arrays(np.zeros((1, 8), np.float32))
            assert not done[0]
            assert info["invalid_displacement_count"] == 0
            ascent_vals.append(info["reward_components"]["stair_ascent"])

        assert calls[-1]["stair_end_x"] == pytest.approx(3.16, abs=1e-6)
        assert ascent_vals[1] > 0.0
        assert ascent_vals[2] == 0.0
        assert ascent_vals[3] == 0.0
    finally:
        runner.close()

    # Verify scalar NumPy, batch NumPy, and PyTorch all exclude floor_exit when stair_end_x=3.16.
    on_stair = gait(0.18, 2.00, progress=1.0, gain=0.005)
    on_stair["stair_end_x"] = 3.16
    on_exit = gait(0.18, 3.30, progress=1.0, gain=0.005)
    on_exit["stair_end_x"] = 3.16
    cases = [on_stair, on_exit]
    scalar = [compute_rewards(**c, return_components=True) for c in cases]
    batch = {
        k: cases[0][k] if k in ("terrain_mode", "stair_start_x", "stair_end_x", "control_dt")
        else np.stack([c[k] for c in cases])
        for k in cases[0]
    }
    np_rew, np_terms = compute_rewards(**batch, return_components=True)

    def _t(key):
        return torch.as_tensor(batch[key])

    zeros8 = torch.zeros_like(_t("joint_pos"))
    zeros2 = torch.zeros_like(_t("foot_contact"))
    commands = torch.column_stack((_t("cmd_lin_vel")[:, :2], _t("cmd_ang_vel")))
    torch_tot, torch_terms = compute_locomotion_rewards_torch(
        _t("base_lin_vel"), _t("base_ang_vel"), _t("proj_gravity"), commands,
        _t("joint_pos"), _t("joint_vel"), zeros8, _t("joint_torques"),
        zeros8, zeros8, _t("foot_contact"), _t("foot_vel_xy"),
        _t("feet_air_time"), _t("feet_touchdown"), _t("delta_root_x"),
        _t("clock_sin"), _t("clock_cos"), torch.zeros(2, dtype=torch.bool),
        double_support_time=_t("double_support_time"), standstill_time=_t("standstill_time"),
        sole_clearance=_t("foot_z"), foot_contact_forces_z=_t("foot_contact_forces")[..., 2],
        foot_pitch=_t("foot_pitch"), curriculum_stairs_active=_t("curriculum_stairs_active"),
        root_x=_t("root_x"), root_z=_t("root_z"), stair_start_x=batch["stair_start_x"],
        stair_end_x=batch["stair_end_x"], progress_gate=_t("progress_gate"),
        prev_root_z=_t("prev_root_z"), stage3_preparation_grace=_t("stage3_preparation_grace"),
        control_dt=batch["control_dt"], swing_valid=_t("swing_valid"),
    )
    torch_np = {k: v.numpy() for k, v in torch_terms.items()}

    np.testing.assert_allclose(np_rew["total_reward"], [s[0]["total_reward"] for s in scalar], atol=2e-6)
    np.testing.assert_allclose(torch_tot.numpy(), np_rew["total_reward"], atol=3e-6)
    for key in ("stair_speed_match", "stair_ascent", "foot_flatness_penalty"):
        np.testing.assert_allclose(np_terms[key], [s[1][key] for s in scalar], atol=2e-6, err_msg=key)
        np.testing.assert_allclose(torch_np[key], np_terms[key], atol=2e-6, err_msg=key)
    assert np_terms["stair_speed_match"][0] > 0.0 and np_terms["stair_speed_match"][1] == 0.0
    assert np_terms["stair_ascent"][0] > 0.0 and np_terms["stair_ascent"][1] == 0.0
    assert np_terms["foot_flatness_penalty"][1] == pytest.approx(np_terms["foot_flatness_penalty"][0] * 4.0)
