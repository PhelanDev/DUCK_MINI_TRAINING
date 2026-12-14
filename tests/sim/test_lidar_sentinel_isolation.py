import numpy as np
import pytest

from sim.behaviors.nav_planner import (
    LidarWaypointPlanner,
    NavPlannerConfig,
    apply_stage3_lane_command,
)


NO_RETURN_RAYS = np.array([np.nan, np.inf, -np.inf, -1.0, 1.25], dtype=np.float32)


def test_planner_and_stage3_lane_treat_lidar_sentinels_as_no_return():
    planner = LidarWaypointPlanner(NavPlannerConfig(max_range=1.25))
    pos_xy = np.array([1.5, 0.2], dtype=np.float32)
    goal_xy = np.array([2.0, 0.0], dtype=np.float32)
    clear_rays = np.full(5, 1.25, dtype=np.float32)

    sentinel_command = planner.compute_command(pos_xy, 0.0, goal_xy, NO_RETURN_RAYS)
    clear_command = planner.compute_command(pos_xy, 0.0, goal_xy, clear_rays)
    np.testing.assert_allclose(sentinel_command, clear_command)

    lane_kwargs = dict(stair_min_x=1.75, stair_half_w=0.45, max_wz=0.55)
    sentinel_lane = apply_stage3_lane_command(
        sentinel_command, pos_xy, 0.0, lidar_ranges=NO_RETURN_RAYS,
        fwd_clearance=np.inf, **lane_kwargs,
    )
    clear_lane = apply_stage3_lane_command(
        clear_command, pos_xy, 0.0, lidar_ranges=clear_rays,
        fwd_clearance=1.25, **lane_kwargs,
    )
    np.testing.assert_allclose(sentinel_lane, clear_lane)


def test_runner_lidar_extraction_normalizes_all_no_return_sentinels():
    from types import SimpleNamespace

    from sim.env.run_parallel_sim import extract_filtered_lidar_ranges

    sensordata = np.zeros(33, dtype=np.float32)
    sensordata[28:33] = NO_RETURN_RAYS
    ranges = extract_filtered_lidar_ranges(
        None, SimpleNamespace(sensordata=sensordata), lidar_max=1.25, site_ids=[]
    )

    np.testing.assert_array_equal(ranges, np.full(5, 1.25, dtype=np.float32))


def _make_runner():
    from sim.env.run_parallel_sim import ParallelSimRunner

    return ParallelSimRunner(
        num_envs=3,
        num_threads=1,
        terrain_mode="curriculum",
        stage=3,
        use_nav_planner=True,
        nav_planner_cfg=NavPlannerConfig(max_range=1.25),
    )


def test_update_nav_commands_isolates_mixed_lidar_sentinels_by_row():
    runner = _make_runner()
    try:
        runner.ep_flat_retention[:] = False
        lidar_obs = np.array(
            [NO_RETURN_RAYS, [1.25] * 5, [1.25] * 5], dtype=np.float32
        )

        runner.update_nav_commands(env_indices=[0, 1, 2], lidar_obs=lidar_obs)

        assert np.isfinite(runner.commands).all()
        np.testing.assert_allclose(runner.commands[0], runner.commands[1])
        np.testing.assert_allclose(runner.commands[1], runner.commands[2])
    finally:
        runner.close()


def test_step_arrays_isolates_diverged_row_with_mixed_lidar_sentinels(monkeypatch):
    runner = _make_runner()
    try:
        runner.ep_flat_retention[:] = False
        lidar_rows = [
            NO_RETURN_RAYS.copy(),
            np.full(5, 1.25, dtype=np.float32),
            np.full(5, 1.25, dtype=np.float32),
        ]
        for scanner, rays in zip(runner.head_scanners, lidar_rows):
            monkeypatch.setattr(
                scanner,
                scanner.get_virtual_rays.__name__,
                lambda now_s, pos_xy=None, yaw=None, rays=rays: rays.copy(),
            )

        runner.datas[0].qvel[0] = np.nan

        def frozen_physics(indices, targets):
            runner.datas[0].qvel[0] = 0.0

        monkeypatch.setattr(runner, runner._step_subrange.__name__, frozen_physics)
        observations, rewards, dones, _ = runner.step_arrays(
            np.zeros((runner.num_envs, runner.action_dim), dtype=np.float32)
        )

        assert dones.tolist() == [True, False, False]
        assert np.isfinite(observations[1:]).all()
        assert np.isfinite(rewards[1:]).all()
        np.testing.assert_allclose(runner.commands[1], runner.commands[2])
    finally:
        runner.close()


@pytest.mark.parametrize(
    "sentinel",
    [np.nan, np.inf, -np.inf, -1.0],
    ids=["nan", "positive-infinity", "negative-infinity", "negative-range"],
)
def test_step_arrays_treats_head_tof_sentinels_as_no_return(monkeypatch, sentinel):
    runner = _make_runner()
    try:
        sensor_adr = runner.head_tof_sensor_adr
        assert sensor_adr >= 0

        # Keep the physical state unchanged so only the raw rangefinder value
        # is under test; normal stepping would refresh the MuJoCo sensor.
        monkeypatch.setattr(
            runner, runner._step_subrange.__name__, lambda indices, targets: None
        )
        runner.datas[0].sensordata[sensor_adr] = sentinel

        assert runner.get_head_tof_range(0) == pytest.approx(runner.cfg.LIDAR_MAX_RANGE)

        observations, rewards, dones, _ = runner.step_arrays(
            np.zeros((runner.num_envs, runner.action_dim), dtype=np.float32)
        )

        assert dones.tolist() == [False, False, False]
        assert np.isfinite(observations).all()
        assert np.isfinite(rewards).all()
    finally:
        runner.close()


def test_step_arrays_still_terminates_for_nonfinite_control(monkeypatch):
    runner = _make_runner()
    try:
        monkeypatch.setattr(
            runner, runner._step_subrange.__name__, lambda indices, targets: None
        )
        runner.datas[0].ctrl[0] = np.nan

        _, _, dones, _ = runner.step_arrays(
            np.zeros((runner.num_envs, runner.action_dim), dtype=np.float32)
        )

        assert dones.tolist() == [True, False, False]
    finally:
        runner.close()


def test_physics_refresh_cannot_hide_corrupt_controls_or_non_range_sensors():
    runner = _make_runner()
    try:
        before = runner.datas[2].time
        runner.datas[0].ctrl[0] = np.nan
        runner.datas[1].sensordata[0] = np.inf
        for data in runner.datas:
            data.sensordata[runner.head_tof_sensor_adr] = -np.inf
        obs, rewards, dones, info = runner.step_arrays(np.zeros((3, runner.action_dim), np.float32))
        assert dones.tolist() == [True, True, False]
        assert runner.datas[2].time == pytest.approx(before + runner.control_dt)
        assert info["primary_terminal_reason"].tolist() == ["diverged", "diverged", ""]
        np.testing.assert_array_equal(rewards[:2], -30)
        assert np.isfinite(obs).all() and np.isfinite(rewards).all()
    finally:
        runner.close()


@pytest.mark.parametrize("axis,invalid", [(0, np.nan), (1, np.inf), (2, -np.inf)])
def test_previous_command_diverges_even_when_navigation_replaces_it(monkeypatch, axis, invalid):
    runner = _make_runner()
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *_: None)
        runner.commands[0, axis] = invalid
        for d in runner.datas[:2]:
            d.sensordata[runner.head_tof_sensor_adr] = np.nan
        obs, rewards, dones, info = runner.step_arrays(np.zeros((3, 8), np.float32))
        assert dones.tolist() == [True, False, False]
        assert info["primary_terminal_reason"].tolist() == ["diverged", "", ""]
        assert info["failure_termination"].tolist() == dones.tolist()
        assert rewards[0] == -30
        assert np.isfinite(obs).all() and np.isfinite(rewards).all()
        assert runner.completed_stage3_cohorts["full"][-1]["terminal_reason"] == "diverged"
        np.testing.assert_allclose(runner.commands[1], runner.commands[2])
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [True, False])
def test_invalid_distance_is_excluded_without_dropping_failure(monkeypatch, fast):
    runner = _make_runner()
    try:
        runner.datas[0].qpos[:2] = np.nan
        actions = np.zeros((3, 8), np.float32)
        _, rewards, dones, info = runner.step(actions, fast=fast)
        assert dones.tolist() == [True, False, False] and rewards[0] == -30
        distance = info["terminal_distances_x"][0] if fast else info[0]["distance_x"]
        assert np.isfinite(distance)
        if not fast:
            assert np.isfinite(info[0]["episode_distance_y"])
        assert runner.get_mean_distance_x() == runner.get_mean_distance_y() == 0
        assert runner.get_stage3_cohort_stats()["full"]["valid_distances"] == 0

        monkeypatch.setattr(runner, "_step_subrange", lambda *_: None)
        runner.datas[1].qpos[0] = 0.7
        runner.episode_steps[1] = runner.max_episode_steps - 1
        runner.datas[2].qpos[:2] = runner.nav_goal_xy
        runner.goal_hold_steps[2] = runner.goal_hold_required_steps - 1
        runner.step(actions, fast=fast)
        expected_distance = (0.7 + runner.nav_goal_xy[0]) / 2
        assert runner.get_mean_distance_x() == pytest.approx(expected_distance)
        assert runner.get_success_rate() == pytest.approx(1 / 3)
        for table in (runner.get_stage3_cohort_metrics(), runner.get_stage3_cohort_stats()):
            row = table["full"]
            assert row["episodes"] == 3 and row["valid_distances"] == 2
            assert row["success_rate"] == pytest.approx(1 / 3)
            assert row["distance_x"] == row["terminal_x"] == pytest.approx(expected_distance)
        assert runner.get_stage3_cohort_stats()["full"]["terminal_reason_counts"]["diverged"] == 1
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("axis,invalid", [(0, np.inf), (1, -np.inf), (2, np.nan)])
def test_corrupt_history_cannot_complete_goal_hold(monkeypatch, fast, axis, invalid):
    runner = _make_runner()
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda *_: None)
        for data in runner.datas[:2]:
            data.qpos[:2] = runner.nav_goal_xy
        runner.in_goal_zone[:2] = True
        runner.goal_hold_steps[:2] = runner.goal_hold_required_steps - 1
        runner.last_stage3_commands[0, axis] = invalid
        obs, rewards, dones, info = runner.step(np.zeros((3, 8), np.float32), fast=fast)
        reasons = info['primary_terminal_reason'] if fast else [row['primary_terminal_reason'] for row in info]
        assert list(reasons[:2]) == ['diverged', 'goal']
        assert dones.tolist() == [True, True, False]
        assert np.isfinite(obs).all() and rewards[0] == -30 and rewards[1] > 0
        full = runner.get_stage3_cohort_stats()['full']
        assert full['valid_distances'] == 1 and full['success_rate'] == 0.5
    finally:
        runner.close()


@pytest.mark.parametrize("fast", [True, False])
def test_resume_nav_corrupt_last_stage3_command_diverges_and_sanitizes_terminal_obs(
    monkeypatch, fast,
):
    runner = _make_runner()
    try:
        runner.ep_flat_retention[:] = False
        runner.in_goal_zone[0] = True
        runner.goal_hold_steps[0] = 3
        runner.datas[0].qpos[0] = float(runner.nav_goal_xy[0]) - 0.35
        runner.datas[0].qpos[1] = 0.0
        runner.last_stage3_commands[0, 2] = np.nan

        monkeypatch.setattr(runner, "_step_subrange", lambda *_: None)
        obs, rewards, dones, info = runner.step(
            np.zeros((runner.num_envs, runner.action_dim), dtype=np.float32), fast=fast
        )

        assert dones.tolist() == [True, False, False]
        assert rewards[0] == -30
        assert np.isfinite(obs).all()
        assert np.isfinite(rewards).all()
        if fast:
            assert info["primary_terminal_reason"][0] == "diverged"
        else:
            assert info[0]["primary_terminal_reason"] == "diverged"
            assert np.isfinite(info[0]["terminal_obs"]).all()
            assert np.isfinite(info[0]["terminal_critic_obs"]).all()
    finally:
        runner.close()


@pytest.mark.parametrize("corrupt_field", ["stage3_rolling_progress", "feet_air_time", "qacc"])
def test_nonfinite_stage3_history_air_time_and_qacc_isolate_single_row(
    monkeypatch, corrupt_field,
):
    runner = _make_runner()
    try:
        runner.ep_flat_retention[:] = False
        monkeypatch.setattr(runner, "_step_subrange", lambda *_: None)
        if corrupt_field == "stage3_rolling_progress":
            runner.stage3_rolling_progress[0] = np.nan
        elif corrupt_field == "feet_air_time":
            runner.feet_air_time[0, 0] = np.nan
        else:
            runner.datas[0].qacc[0] = np.inf

        obs, rewards, dones, info = runner.step_arrays(
            np.zeros((runner.num_envs, runner.action_dim), dtype=np.float32)
        )

        assert dones.tolist() == [True, False, False]
        assert rewards[0] == -30
        assert info["primary_terminal_reason"].tolist() == ["diverged", "", ""]
        assert np.isfinite(obs).all()
        assert np.isfinite(rewards).all()
        stats = runner.get_stage3_cohort_stats()["full"]
        assert stats["episodes"] == 1
        assert stats["valid_distances"] == 0
        assert stats["terminal_reason_counts"]["diverged"] == 1
    finally:
        runner.close()


def test_rms_ignores_nonfinite_rows_and_preserves_healthy_stats(monkeypatch, tmp_path):
    import torch
    from tools.train import train_ppo as ppo

    rms = ppo.RunningMeanStd(shape=3)
    rms.update(np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]], dtype=np.float32))
    expected_mean = rms.mean.copy()
    expected_var = rms.var.copy()
    expected_count = rms.count

    rms.update(np.array([[np.nan, 0.0, 0.0], [np.inf, 1.0, 2.0]], dtype=np.float32))
    np.testing.assert_allclose(rms.mean, expected_mean)
    np.testing.assert_allclose(rms.var, expected_var)
    assert rms.count == expected_count

    rms.update(np.array([[np.nan, 10.0, 10.0], [5.0, 6.0, 7.0]], dtype=np.float32))
    assert rms.count == pytest.approx(expected_count + 1.0)
    assert np.isfinite(rms.mean).all() and np.isfinite(rms.var).all()

    original_step = ppo.ParallelSimRunner.step_arrays

    def corrupt_critic_row(self, actions):
        next_obs, rewards, dones, info = original_step(self, actions)
        next_obs[0, 0] = np.nan
        return next_obs, rewards, dones, info

    monkeypatch.setattr(ppo.ParallelSimRunner, "step_arrays", corrupt_critic_row)
    save_path = tmp_path / "rms_safe.pt"
    ppo.train_ppo(
        num_envs=3, rollout_steps=1, max_iterations=1, dry_run=True,
        start_stage=3, terrain_mode="curriculum", symmetry_coef=0.1,
        device="cpu", verbose=False, save_path=save_path,
    )
    ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
    for rms_key in ("obs_rms", "critic_obs_rms"):
        assert np.isfinite(ckpt[rms_key]["mean"]).all()
        assert np.isfinite(ckpt[rms_key]["var"]).all()
