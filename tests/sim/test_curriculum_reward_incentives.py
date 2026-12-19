"""Curriculum reward incentives and checkpoint compatibility boundaries."""

import math

import mujoco
import numpy as np
import pytest
import torch

from sim.env.env_config import _DEFAULT_CFG, compute_reference_gait_targets, compute_rewards
from sim.env.run_parallel_sim import ParallelSimRunner
from sim.env.terrain_curriculum import get_stage_config, stage_max_episode_steps
from sim.isaac.contract import compute_locomotion_rewards_torch
from tools.train import train_ppo as ppo


def walking_inputs(vx, clearance=0.022, heel=None, slip=None, effort=0.0):
    """A valid lifted swing; faster walking can carry a larger heel/slip cost."""
    return dict(
        base_lin_vel=np.array([vx, 0, 0], dtype=np.float32),
        cmd_lin_vel=np.array([0.20, 0, 0], dtype=np.float32),
        base_ang_vel=np.zeros(3, dtype=np.float32), cmd_ang_vel=np.float32(0),
        proj_gravity=np.array([0, 0, -1], dtype=np.float32),
        joint_torques=np.full(8, effort, dtype=np.float32),
        joint_vel=np.full(8, effort, dtype=np.float32),
        joint_pos=compute_reference_gait_targets(0.8, 0.6),
        foot_contact=np.array([0, 1], dtype=np.float32),
        foot_z=np.array([clearance, 0], dtype=np.float32),
        foot_vel_xy=np.array([[0.25, 0], [vx * 0.3 if slip is None else slip, 0]], dtype=np.float32),
        foot_contact_forces=np.array([[0, 0, 0], [0, 0, 12]], dtype=np.float32),
        foot_pitch=np.array([0, (-0.08 if vx >= 0.20 else -0.04) if heel is None else heel], dtype=np.float32),
        delta_root_x=np.float32(vx * 0.02), double_support_time=np.float32(0),
        swing_valid=np.array([True, False]), clock_sin=np.float32(0.8), clock_cos=np.float32(0.6),
    )


@pytest.mark.parametrize("weights", [None, {}])
def test_command_speed_beats_slow_gait_despite_extra_heel_and_slip_cost(weights):
    slow, fast = [walking_inputs(vx) for vx in (0.11, 0.20)]
    scalar = [compute_rewards(**args, weights=weights)["total_reward"] for args in (slow, fast)]
    batch = compute_rewards(**{k: np.stack([slow[k], fast[k]]) for k in slow}, weights=weights)
    np.testing.assert_allclose(batch["total_reward"], scalar, atol=2e-6)
    assert batch["total_reward"].dtype == np.float32
    assert scalar[1] - scalar[0] >= 1.8
    assert _DEFAULT_CFG.REWARD_WEIGHTS["foot_flatness_penalty"] == -4.0
    assert _DEFAULT_CFG.REWARD_WEIGHTS["foot_slip_penalty"] == -2.5
    assert _DEFAULT_CFG.REWARD_WEIGHTS["miss_goal_penalty"] >= _DEFAULT_CFG.REWARD_WEIGHTS["fall_penalty"]


def test_15mm_swing_beats_low_clearance_after_small_speed_and_effort_costs():
    low = walking_inputs(0.20, clearance=0.0106, heel=-0.08, slip=0.06, effort=0.20)
    high = walking_inputs(0.185, clearance=0.0155, heel=-0.09, slip=0.08, effort=0.50)
    low_reward, low_terms = compute_rewards(**low, return_components=True)
    high_reward, high_terms = compute_rewards(**high, return_components=True)

    assert _DEFAULT_CFG.REWARD_WEIGHTS["foot_lift_reward"] == 8.0
    assert high_terms["foot_lift_reward"] - low_terms["foot_lift_reward"] >= 1.0
    assert high_reward["total_reward"] - low_reward["total_reward"] >= 0.5
    assert high_terms["tracking_lin_vel"] < low_terms["tracking_lin_vel"]
    assert high_terms["foot_flatness_penalty"] < low_terms["foot_flatness_penalty"]
    assert high_terms["foot_slip_penalty"] < low_terms["foot_slip_penalty"]


@pytest.mark.parametrize("weights", [None, {}])
def test_stronger_steering_reward_keeps_standstill_dwell_unprofitable(weights):
    cases = []
    for dwell in (0.10, 0.14, 0.30):
        args = walking_inputs(0.0, clearance=0.0, heel=0.0, slip=0.0)
        args.update(standstill_time=np.float32(dwell), foot_contact=np.ones(2, dtype=np.float32))
        cases.append(args)
    scalar = [compute_rewards(**args, weights=weights)["total_reward"] for args in cases]
    batch = compute_rewards(**{k: np.stack([args[k] for args in cases]) for k in cases[0]}, weights=weights)
    np.testing.assert_allclose(batch["total_reward"], scalar, atol=1e-6)
    assert scalar[0] <= 0.0
    assert np.all(np.diff(scalar) <= 0.0)


@pytest.mark.parametrize("weights", [None, {}])
@pytest.mark.parametrize("turn_sign", [-1, 1])
def test_stage2_slalom_turn_beats_overspeed_straight_into_nearby_pillar(weights, turn_sign):
    cases = []
    for vx, wz in ((0.123, turn_sign * 0.55), (0.2125, 0.0)):
        args = walking_inputs(vx, heel=0.0, slip=0.0)
        args.update(
            cmd_lin_vel=np.array([0.123, 0, 0], dtype=np.float32),
            cmd_ang_vel=np.float32(turn_sign * 0.55),
            base_ang_vel=np.array([0, 0, wz], dtype=np.float32),
            d_min=np.float32(0.30), d_min_dot=np.float32(-vx),
            root_x=np.float32(0.60), root_z=np.float32(0.202),
            terrain_mode="curriculum", curriculum_stairs_active=False,
            head_scan_active=True,  # Stage 2 runner follows the active navigation planner.
        )
        cases.append(args)

    scalar = [compute_rewards(**args, weights=weights, return_components=True) for args in cases]
    batch_args = {k: np.stack([args[k] for args in cases]) for k in cases[0]
                  if k not in ("terrain_mode", "curriculum_stairs_active")}
    batch, terms = compute_rewards(
        **batch_args, terrain_mode="curriculum", curriculum_stairs_active=False,
        weights=weights, return_components=True,
    )
    np.testing.assert_allclose(batch["total_reward"], [r[0]["total_reward"] for r in scalar], atol=2e-6)
    assert batch["total_reward"].dtype == np.float32
    assert batch["total_reward"][0] - batch["total_reward"][1] >= 1.5
    # The anti-cheating raw formula and overspeed cap keep their existing contract.
    np.testing.assert_allclose(batch["tracking_lin_vel"], [2 * 0.123, 2 * (0.123 + 0.05)], atol=1e-7)
    assert terms["tracking_lin_vel"][1] - terms["tracking_lin_vel"][0] == pytest.approx(1.20)
    assert terms["tracking_ang_vel"][0] - terms["tracking_ang_vel"][1] >= 2.8


@pytest.mark.parametrize("batch_size", [None, 1, 3])
@pytest.mark.parametrize("terrain,active,expected", [
    ("curriculum", False, 0.0), ("curriculum", np.bool_(False), 0.0),
    ("curriculum", True, 0.21), ("stairs", None, 0.21),
    ("stairs", False, 0.21), ("stairs", True, 0.21), (None, None, 0.21),
])
def test_stair_ascent_respects_scalar_curriculum_mask_without_breaking_stairs(
    batch_size, terrain, active, expected
):
    args = walking_inputs(0.20)
    args.update(root_x=np.float32(1.75), root_z=np.float32(0.220))
    if batch_size is not None:
        args = {k: np.stack([v] * batch_size) for k, v in args.items()}
    if terrain is not None:
        args["terrain_mode"] = terrain
    if active is not None:
        args["curriculum_stairs_active"] = active
    rewards, terms = compute_rewards(**args, return_components=True)
    np.testing.assert_allclose(rewards["stair_ascent"], expected, atol=1e-6)
    np.testing.assert_allclose(terms["stair_ascent"], 1.5 * expected, atol=1e-6)
    if batch_size is not None:
        assert rewards["stair_ascent"].shape == (batch_size,)
        assert rewards["stair_ascent"].dtype == np.float32


def test_stair_ascent_respects_mixed_curriculum_batch_mask():
    args = walking_inputs(0.20)
    args.update(root_x=np.float32(1.75), root_z=np.float32(0.220))
    batch_args = {k: np.stack([v] * 3) for k, v in args.items()}
    rewards, terms = compute_rewards(
        **batch_args, terrain_mode="curriculum",
        curriculum_stairs_active=np.array([False, True, False]), return_components=True,
    )
    np.testing.assert_allclose(rewards["stair_ascent"], [0.0, 0.21, 0.0], atol=1e-6)
    np.testing.assert_allclose(terms["stair_ascent"], [0.0, 0.315, 0.0], atol=1e-6)


@pytest.mark.parametrize("stage", [0, 3])
@pytest.mark.parametrize("cmd_x", [0.18, 0.20, 0.22, 0.25])
def test_goal_hold_covers_new_walking_reward_scale(stage, cmd_x):
    # Include the tracking clip, saturated lift/air time, and stair speed/progress
    # bonuses. Sample between command and clip because the stair bonus peaks inside.
    common = dict(
        terrain_mode="curriculum", curriculum_stairs_active=(stage == 3),
        root_x=np.float32(2.54 if stage == 3 else 1.0), root_y=np.float32(0.0),
        root_z=np.float32(0.202 + max(0.0, get_stage_config(stage).stair_step_h) * 3),
        stair_start_x=1.65,
    )
    walking = []
    for vx in np.linspace(cmd_x, cmd_x + 0.05, 101):
        args = walking_inputs(vx, clearance=0.022, heel=0.0, slip=0.0)
        args.update(
            **common, cmd_lin_vel=np.array([cmd_x, 0, 0], dtype=np.float32),
            feet_air_time=np.array([0.48, 0.48], dtype=np.float32),
            feet_touchdown=np.array([0, 1], dtype=np.float32),
        )
        _, terms = compute_rewards(**args, return_components=True)
        # Dropping every cost gives an upper bound for this fully rewarded gait.
        walking.append(sum(max(0.0, v) for v in terms.values()))

    standing = walking_inputs(0.0, clearance=0.0, heel=0.0, slip=0.0)
    standing.update(
        **common,
        cmd_lin_vel=np.zeros(3, dtype=np.float32),
        foot_contact=np.array([1, 1, 0, 0], dtype=np.float32),
        foot_contact_forces=np.array([[0, 0, 6], [0, 0, 6]], dtype=np.float32),
        foot_vel_xy=np.zeros((2, 2), dtype=np.float32),
        swing_valid=np.array([False, False]),
        delta_root_x=np.float32(0.0),
    )
    stand_reward = compute_rewards(**standing)["total_reward"]
    required_hold_steps = round(1.0 / _DEFAULT_CFG.DEFAULT_DT)
    goal_reward = stand_reward + _DEFAULT_CFG.REWARD_WEIGHTS["goal_hold_reward"] * required_hold_steps

    assert _DEFAULT_CFG.REWARD_WEIGHTS["goal_hold_reward"] == 24.0
    assert goal_reward >= max(walking)


@pytest.mark.parametrize("weights", [None, {}])
def test_speed_incentive_keeps_scalar_batch_isaac_clip_and_dwell_contract(weights):
    vx = np.array([0.11, 0.20, 0.25, 0.80, 0.20, -0.11], dtype=np.float32)
    n = len(vx)
    lin = np.zeros((n, 3), dtype=np.float32)
    lin[:, 0] = vx
    cmd = np.tile(np.array([0.20, 0, 0], dtype=np.float32), (n, 1))
    zeros8 = np.zeros((n, 8), dtype=np.float32)
    contact = np.tile(np.array([0, 1], dtype=np.float32), (n, 1))
    dwell = np.array([0, 0, 0, 0, 0.13, 0.13], dtype=np.float32)
    args = dict(
        base_lin_vel=lin, cmd_lin_vel=cmd, base_ang_vel=np.zeros_like(lin),
        cmd_ang_vel=np.zeros(n, dtype=np.float32),
        proj_gravity=np.tile(np.array([0, 0, -1], dtype=np.float32), (n, 1)),
        joint_torques=zeros8, joint_vel=zeros8, foot_contact=contact,
        delta_root_x=vx * np.float32(0.02), double_support_time=dwell,
    )
    _, batch = compute_rewards(**args, weights=weights, return_components=True)
    t = torch.from_numpy
    _, isaac = compute_locomotion_rewards_torch(
        t(lin), t(args["base_ang_vel"]), t(args["proj_gravity"]), t(cmd),
        t(zeros8), t(zeros8), t(zeros8), t(zeros8), t(zeros8), t(zeros8), t(contact),
        torch.zeros(n, 2, 2), torch.zeros(n, 2), torch.zeros(n, 2),
        t(args["delta_root_x"]), torch.zeros(n), torch.ones(n), torch.zeros(n, dtype=torch.bool),
        double_support_time=t(dwell), weights=weights,
    )
    track = batch["tracking_lin_vel"]
    np.testing.assert_allclose(isaac["tracking_lin_vel"].numpy(), track, atol=1e-6)
    for i in range(n):
        _, scalar = compute_rewards(**{k: v[i] for k, v in args.items()}, weights=weights,
                                    return_components=True)
        assert scalar["tracking_lin_vel"] == pytest.approx(track[i], abs=1e-6)
    assert track[1] - track[0] >= 2.0
    assert track[2] == track[3]  # cmd_x + 0.05 cap still blocks speed diving.
    assert track[4] == 0.0 and track[5] < 0.0  # Dwell zeros only positive tracking.


@pytest.mark.parametrize("fast", [False, True])
def test_goal_hold_beats_slow_walking_and_completion_beats_missed_timeout(monkeypatch, fast):
    horizon = stage_max_episode_steps(0)
    runner = ParallelSimRunner(num_envs=3, num_threads=1, terrain_mode="curriculum",
                               max_episode_steps=horizon)
    try:
        for data, x, vx in zip(runner.datas, (2.0, 0.8, 0.0), (0.0, 0.11, 0.0)):
            data.qpos[:3] = [x, 0, 0.202]
            data.qpos[3:7] = [1, 0, 0, 0]
            data.qvel[:] = 0
            data.qvel[0] = vx
            mujoco.mj_forward(runner.model, data)
        runner.prev_root_x[:] = [2.0, 0.8, 0.0]
        runner.commands[:] = [0.20, 0, 0]
        runner.ep_base_walk_vx[:] = 0.20
        runner.episode_steps[:] = horizon - runner.goal_hold_required_steps
        assert runner.goal_hold_required_steps == 50

        def scripted_step(*args):
            runner.datas[1].qpos[0] += 0.11 * runner.control_dt
            for data in runner.datas:
                mujoco.mj_forward(runner.model, data)

        extract = runner._extract_obs

        def scripted_obs(i):
            obs = extract(i)
            obs[33:35] = [0, 1] if i == 1 else [1, 1]
            return obs

        clearance = np.array([[0, 0], [0.022, 0], [0, 0]], dtype=np.float32)
        forces = np.zeros((3, 2, 3), dtype=np.float32)
        forces[..., 2] = [[6, 6], [0, 12], [6, 6]]
        foot_vel = np.zeros((3, 2, 2), dtype=np.float32)
        foot_vel[1, 0, 0] = 0.25
        monkeypatch.setattr(runner, "_step_subrange", scripted_step)
        monkeypatch.setattr(runner, "_extract_obs", scripted_obs)
        monkeypatch.setattr(runner, "_extract_foot_pitches", lambda: np.zeros((3, 2), dtype=np.float32))
        monkeypatch.setattr(runner, "_extract_foot_dynamics", lambda: (clearance, foot_vel, forces))
        monkeypatch.setattr(runner, "_compute_sole_clearance", lambda: clearance)
        rewards = []
        for tick in range(50):
            _, reward, done, info = runner.step(np.zeros((3, 8), dtype=np.float32), fast=fast)
            rewards.append(reward.copy())
            assert done.tolist() == [tick == 49] * 3
            if tick < 49:
                np.testing.assert_array_equal(runner.commands[0], 0)
            terms = info["reward_components"] if fast else info[0]["reward_components"]
            assert terms["goal_reached_bonus"] == (pytest.approx(100 / 3) if fast and tick == 49
                                                    else 100 if tick == 49 else 0)
        rewards = np.array(rewards)
        # Interrupted dwell receives no hold payout; completion cashes out the
        # accumulated one-second shaping and still beats a timeout walk overall.
        assert rewards[-1, 0] > rewards[-1, 1] + 100
        assert rewards[:, 0].sum() > rewards[:, 1].sum() + 200
        discounted = (rewards * (0.99 ** np.arange(50))[:, None]).sum(axis=0)
        assert discounted[0] > discounted[1] + 100
        if fast:
            assert info["goal_reached"].tolist() == [True, False, False]
            assert info["missed_goal"].tolist() == [False, True, True]
        else:
            assert info[2]["reward_components"]["goal_hold_reward"] == 0.0
            assert info[1]["reward_components"]["miss_goal_penalty"] == -15.0
    finally:
        runner.close()


@pytest.mark.parametrize("stage", range(4))
def test_stage_horizon_fits_command_speed_with_hold_and_startup_margin(stage):
    cfg = get_stage_config(stage)
    dt = _DEFAULT_CFG.DEFAULT_DT
    # Even the slowest sampled forward command allows 2s to accelerate/steer.
    required_steps = math.ceil((cfg.goal_x - cfg.goal_half_x) / (0.18 * dt))
    assert required_steps + round(3.0 / dt) < stage_max_episode_steps(stage)


@pytest.mark.parametrize("stage", range(4))
@pytest.mark.parametrize("terrain", ["curriculum", "flat", "stairs", "hurdles"])
def test_reward_protocol_migrates_once_without_comparing_old_scores(terrain, stage):
    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, terrain, 37, True, stage=stage)
    curriculum_version = 16 if stage == 3 else 17 if stage == 2 else 13
    assert protocol["version"] == (curriculum_version if terrain == "curriculum" else 7)
    assert protocol["reward_weights"] == _DEFAULT_CFG.REWARD_WEIGHTS
    old_protocol = {k: v for k, v in protocol.items() if k != "reward_weights"}
    old_protocol["version"] -= 1
    previous = dict(stage=stage, protocol=old_protocol, det_distance_x=1.9, det_reward=1000)
    candidate = dict(previous, protocol=protocol, det_distance_x=1.7, det_reward=1)
    assert ppo.select_deterministic_candidate(candidate, previous)[0]
    assert ppo.select_deterministic_candidate(previous, candidate) == (False, "incompatible_evaluation_protocol")
    assert not ppo.select_deterministic_candidate(dict(candidate, det_reward=0), candidate)[0]
    for key in ("tracking_lin_vel", "tracking_ang_vel", "standstill_penalty", "foot_lift_reward", "goal_hold_reward",
                "goal_reached_bonus", "miss_goal_penalty"):
        changed = dict(protocol, reward_weights=dict(protocol["reward_weights"]))
        changed["reward_weights"][key] += 1
        assert ppo.select_deterministic_candidate(dict(candidate, protocol=changed), candidate) == (
            False, "incompatible_evaluation_protocol")


@pytest.mark.parametrize("field", ["max_steps", "goal_hold_s", "foot_flatness_penalty", "max_action_delay"])
def test_reward_migration_preserves_v7_goal_horizon_and_physics_identity(field):
    protocol = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True)
    old = {k: v for k, v in protocol.items() if k != "reward_weights"}
    old["version"] = 7
    old[field] += 1
    previous = dict(stage=0, protocol=old, det_distance_x=1.9, det_reward=1000)
    candidate = dict(previous, protocol=protocol)
    assert ppo.select_deterministic_candidate(candidate, previous) == (False, "incompatible_evaluation_protocol")


def test_protocol_records_a_snapshot_of_actual_reward_weights(monkeypatch):
    original = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True)
    monkeypatch.setitem(_DEFAULT_CFG.REWARD_WEIGHTS, "tracking_lin_vel", 13.0)
    changed = ppo.deterministic_eval_protocol(ppo.DEFAULT_MODEL_PATH, "curriculum", 37, True)
    assert original["reward_weights"]["tracking_lin_vel"] == 12.0
    assert changed["reward_weights"]["tracking_lin_vel"] == 13.0


def test_resume_migrates_v8_best_to_new_reward_protocol(monkeypatch, tmp_path):
    monkeypatch.setattr(ppo, "evaluate_deterministic_rollout", lambda **kw: (1.8, 2.0))
    options = dict(num_envs=1, rollout_steps=1, num_epochs=0, max_iterations=1,
                   save_path=tmp_path / "reward_ppo.pt", device="cpu", verbose=False)
    ppo.train_ppo(**options)
    best_path = tmp_path / "reward_best.pt"
    old = torch.load(best_path, weights_only=False)
    old_weights = dict(old["best_selection"]["protocol"]["reward_weights"])
    old_weights.update(tracking_ang_vel=1.5, standstill_penalty=-0.5,
                       foot_lift_reward=2.5, goal_hold_reward=14.0)
    old["best_selection"]["protocol"] = dict(
        old["best_selection"]["protocol"], version=8, reward_weights=old_weights
    )
    old["best_selection"]["det_reward"] = 1000
    torch.save(old, best_path)
    monkeypatch.setattr(ppo, "evaluate_deterministic_rollout", lambda **kw: (1.7, 1.0))
    ppo.train_ppo(**options, resume=True)
    best = torch.load(best_path, weights_only=False)
    latest = torch.load(options["save_path"], weights_only=False)
    assert best["iterations"] == 2 and best["best_selection"]["det_reward"] == 1.0
    assert best["evaluation_protocol"]["version"] == 13
    assert best["best_selection"]["protocol"] == latest["best_selection"]["protocol"] == latest["evaluation_protocol"]
