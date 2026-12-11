"""The Stage 2 gait must receive a learnable first-riser transfer task."""

import mujoco
import numpy as np
import pytest
import torch

from sim.env.env_config import MicroDuck8DoFConfig, compute_rewards
from sim.env.run_parallel_sim import ParallelSimRunner
from sim.isaac.contract import compute_locomotion_rewards_torch
from test_curriculum_reward_incentives import walking_inputs


def transfer_gait(vx, clearance, effort):
    args = walking_inputs(vx, clearance=clearance, heel=-0.10, slip=0.08, effort=effort)
    args.update(root_x=np.float32(1.60), root_z=np.float32(0.202),
                terrain_mode="curriculum", curriculum_stairs_active=True, stair_start_x=1.55)
    return args


@pytest.mark.parametrize("weights", [None, {}])
def test_stage3_retains_clearance_margin_when_transfer_costs_speed_and_effort(weights):
    low = transfer_gait(0.20, 0.0106, 0.20)
    high = transfer_gait(0.17, 0.018, 0.80)
    low_reward = compute_rewards(**low, weights=weights)["total_reward"]
    high_reward = compute_rewards(**high, weights=weights)["total_reward"]
    assert high_reward >= low_reward + 0.75


@pytest.mark.parametrize("size", [1, 3])
def test_transfer_lift_matches_numpy_scalar_batch_and_torch(size):
    cases = [transfer_gait(0.17, h, 0.8) for h in (0.0106, 0.018, 0.022)[:size]]
    batch = {k: np.stack([a[k] for a in cases]) for k in cases[0]
             if k not in ("terrain_mode", "stair_start_x")}
    _, terms = compute_rewards(**batch, terrain_mode="curriculum", stair_start_x=1.55,
                               return_components=True)
    scalars = [compute_rewards(**a, return_components=True)[1]["foot_lift_reward"] for a in cases]
    np.testing.assert_allclose(terms["foot_lift_reward"], scalars, atol=2e-6)
    assert terms["foot_lift_reward"].dtype == np.float32
    t = lambda k: torch.as_tensor(batch[k])
    zeros = torch.zeros((size, 8))
    _, tt = compute_locomotion_rewards_torch(
        t("base_lin_vel"), t("base_ang_vel"), t("proj_gravity"), t("cmd_lin_vel"),
        t("joint_pos"), t("joint_vel"), zeros, zeros, zeros, zeros, t("foot_contact"),
        t("foot_vel_xy"), torch.zeros((size, 2)), torch.zeros((size, 2)), t("delta_root_x"),
        t("clock_sin"), t("clock_cos"), torch.zeros(size, dtype=torch.bool),
        sole_clearance=t("foot_z"), foot_contact_forces_z=t("foot_contact_forces")[..., 2],
        curriculum_stairs_active=t("curriculum_stairs_active"), root_x=t("root_x"),
        stair_start_x=1.55,
    )
    np.testing.assert_allclose(tt["foot_lift_reward"].numpy(), scalars, atol=2e-6)
    if size == 3:
        assert scalars[1] - scalars[0] >= 1.0


def test_mixed_resets_practice_floor_to_first_riser_as_well_as_treads():
    runner = ParallelSimRunner(num_envs=128, num_threads=1, stage=3, terrain_mode="curriculum",
                               stage3_mixed_spawn=True, randomize_pillars=False)
    try:
        runner.rng = np.random.default_rng(123)
        runner.reset()
        positions = np.array([d.qpos[:3] for d in runner.datas])
        transfer = (positions[:, 0] >= 1.54) & (positions[:, 0] <= 1.58)
        tread = positions[:, 2] > 0.207
        assert transfer.sum() >= 10
        assert tread.sum() >= 10
        for i in np.flatnonzero(transfer):
            d = runner.datas[i]
            assert d.qpos[2] == pytest.approx(0.202)
            assert min((c.dist for c in d.contact), default=0) > -0.002
            for foot, gid in enumerate((runner.left_foot_gid, runner.right_foot_gid)):
                corners = d.geom_xpos[gid] + runner._sole_pts_local[foot] @ d.geom_xmat[gid].reshape(3, 3).T
                assert corners[:, 0].max() < runner.stair_min_x
        _, _, done, _ = runner.step_arrays(np.zeros((128, 8), np.float32))
        assert not done[transfer | tread].any()
    finally:
        runner.close()


@pytest.mark.parametrize("obs_dim,decimation", [(37, 10), (42, 5)])
def test_reset_clears_tilt_debounce_without_changing_interfaces(obs_dim, decimation):
    runner = ParallelSimRunner(num_envs=2, num_threads=1, stage=3, terrain_mode="curriculum",
                               cfg=MicroDuck8DoFConfig(OBS_DIM=obs_dim), decimation=decimation)
    try:
        runner.tilt_exceed_count[:] = [3, 7]
        obs = runner.reset_env(0)
        assert runner.tilt_exceed_count.tolist() == [0, 7]
        assert obs.shape == (obs_dim,)
        assert runner.action_dim == 8
        assert runner.get_privileged_obs().shape == (2, obs_dim + 11)
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [False, True])
def test_transfer_completion_is_reported_without_becoming_full_course_success(monkeypatch, fast):
    runner = ParallelSimRunner(num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum")
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *_: None)
        d = runner.datas[0]
        runner.episode_start_x[0] = 1.56
        d.qpos[:3] = [3.70, 0, 0.202]
        d.qpos[3:7] = [1, 0, 0, 0]
        mujoco.mj_forward(runner.model, d)
        runner.goal_hold_steps[0] = runner.goal_hold_required_steps - 1
        _, _, done, info = runner.step(np.zeros((1, 8), np.float32), fast=fast)
        assert done[0]
        assert runner.get_success_rate() == 0
        cohort = runner.get_stage3_cohort_metrics()
        assert cohort["transfer"]["episodes"] == 1
        assert cohort["transfer"]["success_rate"] == 1
        assert cohort["full"]["episodes"] == 0
    finally:
        runner.close()


def test_short_drills_cannot_evict_full_course_outcomes_and_stage_change_clears_them(monkeypatch):
    runner = ParallelSimRunner(num_envs=2, num_threads=1, stage=3, terrain_mode="curriculum")
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *_: None)
        for index, start in ((0, 0.0), (1, 1.56)):
            d = runner.datas[index]
            d.qpos[:3] = [3.70, 0, 0.202]
            d.qpos[3:7] = [1, 0, 0, 0]
            runner.episode_start_x[index] = start
            runner.goal_hold_steps[index] = runner.goal_hold_required_steps - 1
            mujoco.mj_forward(runner.model, d)
        runner.step_arrays(np.zeros((2, 8), np.float32))
        assert runner.get_success_rate() == 1
        # More than the shared outcome window's capacity of short drill failures.
        for _ in range(runner.completed_episode_outcomes.maxlen + 1):
            runner.completed_episode_outcomes.append((1.56, 1.65, True, False))
            runner.completed_stage3_cohorts["transfer"].append(
                dict(distance_x=0.09, terminal_x=1.65, success=False, tilt=True))
        assert runner.get_success_rate() == 1
        cohorts = runner.get_stage3_cohort_metrics()
        assert cohorts["full"]["episodes"] == 1
        assert cohorts["transfer"]["success_rate"] == 0
        runner.set_stage(2)
        assert all(row["episodes"] == 0 for row in runner.get_stage3_cohort_metrics().values())
    finally:
        runner.close()
