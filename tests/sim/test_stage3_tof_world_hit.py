"""Regression coverage for brow-site ToF projection and legacy scanner callers."""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from sim.behaviors.active_head_scanner import ActiveHeadScanner, RAY_ANGLES_RAD
from sim.env.env_config import quat_to_yaw
from sim.env.run_parallel_sim import ParallelSimRunner, extract_filtered_head_tof_range


@pytest.fixture
def stage3_runner():
    runner = ParallelSimRunner(
        stage=3, terrain_mode="curriculum", randomize_pillars=True,
        num_envs=1, num_threads=1,
    )
    try:
        runner.rng = np.random.default_rng(123)
        runner.reset()
        yield runner
    finally:
        runner.close()


def _set_d1_pose(runner):
    data = runner.datas[0]
    data.qpos[:] = runner.model.qpos0
    data.qpos[:3] = [1.031, -0.255, 0.202]
    yaw = -0.4
    data.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
    data.qpos[7:15] = runner.cfg.nominal_qpos
    runner.head_scanners[0].reset()
    mujoco.mj_forward(runner.model, data)
    return data


def test_stage3_viewer_tof_projection_and_braking_match_runner(stage3_runner):
    from tools.robot import interactive_viewer as viewer

    runner = stage3_runner
    data = _set_d1_pose(runner)
    data.qpos[0] = 1.036
    mujoco.mj_forward(runner.model, data)
    ctx = viewer._init_viewer_nav_context(runner.model, None, True, stage=3)
    ctx["last_stage3_cmd"][:] = runner.last_stage3_commands[0] = [0.2, 0, 0]
    yaw = float(quat_to_yaw(data.qpos[3:7]))
    now = 0.0
    viewer_cmd, _, _ = viewer._step_viewer_nav(runner.model, data, ctx, now, (0.2, 0, 0))
    tof = extract_filtered_head_tof_range(
        runner.model, data, lidar_max=runner.cfg.LIDAR_MAX_RANGE,
        site_id=runner.head_tof_site_id, sensor_adr=runner.head_tof_sensor_adr,
    )
    runner.update_nav_commands(env_indices=[0])
    np.testing.assert_array_equal(ctx["scanner"]._ranges, runner.head_scanners[0]._ranges)
    assert ctx["scanner"]._timestamps == runner.head_scanners[0]._timestamps
    for viewer_hit, runner_hit in zip(ctx["scanner"]._world_hits, runner.head_scanners[0]._world_hits):
        if viewer_hit is None:
            assert runner_hit is None
        else:
            np.testing.assert_allclose(viewer_hit, runner_hit, atol=1e-10)
    np.testing.assert_array_equal(
        ctx["scanner"].get_virtual_rays(now, data.qpos[:2], yaw),
        runner.head_scanners[0].get_virtual_rays(now, data.qpos[:2], yaw),
    )
    np.testing.assert_allclose(viewer_cmd, runner.commands[0], atol=1e-7)


def test_stage3_seed123_d1_hit_matches_mujoco_pillar_surface(stage3_runner):
    runner = stage3_runner
    data = _set_d1_pose(runner)
    site_pos = data.site_xpos[runner.head_tof_site_id].copy()
    site_dir = data.site_xmat[runner.head_tof_site_id].reshape(3, 3)[:, 2].copy()
    geom_id = np.array([-1], dtype=np.int32)
    ray_range = mujoco.mj_ray(
        runner.model, data, site_pos, site_dir, None, 1,
        int(runner.model.site_bodyid[runner.head_tof_site_id]), geom_id,
    )
    assert mujoco.mj_id2name(
        runner.model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id[0])
    ) == "pillar_l3_right"
    rng_m = runner.get_head_tof_range(0)
    assert rng_m == pytest.approx(ray_range, abs=1e-12)
    true_hit = (site_pos + rng_m * site_dir)[:2]
    scanner = runner.head_scanners[0]
    stored_hit = scanner._world_hits[2]
    assert stored_hit is not None
    assert np.linalg.norm(stored_hit - true_hit) < 0.002
    distance_from_base = float(np.linalg.norm(true_hit - data.qpos[:2]))
    assert distance_from_base == pytest.approx(0.230515, abs=0.002)
    assert rng_m == pytest.approx(0.180228, abs=0.002)
    rays = scanner.get_virtual_rays(0.0, data.qpos[:2], float(quat_to_yaw(data.qpos[3:7])))
    assert rays[2] == pytest.approx(distance_from_base, abs=1e-6)


def test_stage3_runner_stores_nonaligned_site_hit_and_queries_base_distance(stage3_runner):
    runner = stage3_runner
    data = _set_d1_pose(runner)
    site_id = runner.head_tof_site_id
    site_pos = data.site_xpos[site_id].copy()
    site_angle = 0.25
    sin_angle, cos_angle = math.sin(site_angle), math.cos(site_angle)
    data.site_xmat[site_id] = np.array(
        [0.0, -sin_angle, cos_angle, 0.0, cos_angle, sin_angle, -1.0, 0.0, 0.0]
    )

    rng_m = runner.get_head_tof_range(0)
    site_dir = data.site_xmat[site_id].reshape(3, 3)[:, 2]
    expected_hit = (site_pos + rng_m * site_dir)[:2]
    scanner = runner.head_scanners[0]
    stored_hit = scanner._world_hits[2]
    assert 0.0 < rng_m < runner.cfg.LIDAR_MAX_RANGE
    assert np.linalg.norm(site_pos[:2] - data.qpos[:2]) > 0.01
    base_heading = float(quat_to_yaw(data.qpos[3:7])) + float(data.sensordata[12])
    site_heading = math.atan2(float(site_dir[1]), float(site_dir[0]))
    heading_delta = math.atan2(
        math.sin(site_heading - base_heading), math.cos(site_heading - base_heading)
    )
    assert abs(heading_delta) > 0.1
    assert stored_hit is not None
    np.testing.assert_allclose(stored_hit, expected_hit, atol=1e-7)

    distance_from_base = float(np.linalg.norm(expected_hit - data.qpos[:2]))
    rays = scanner.get_virtual_rays(
        0.0, data.qpos[:2], float(quat_to_yaw(data.qpos[3:7]))
    )
    body_yaw = float(quat_to_yaw(data.qpos[3:7]))
    hit_angle = math.atan2(
        float(expected_hit[1] - data.qpos[1]),
        float(expected_hit[0] - data.qpos[0]),
    )
    relative_angle = math.atan2(
        math.sin(hit_angle - body_yaw), math.cos(hit_angle - body_yaw)
    )
    query_idx = int(np.argmin(np.abs(RAY_ANGLES_RAD - relative_angle)))
    assert rays[query_idx] == pytest.approx(distance_from_base, abs=1e-6)


@pytest.mark.parametrize("with_pose", [False, True])
def test_explicit_world_hit_is_stored_without_reprojection(with_pose):
    scanner = ActiveHeadScanner()
    hit = np.array([1.2, -0.3, 0.4], dtype=np.float64)
    kwargs = {"pos_xy": np.array([0.0, 0.0]), "yaw": 0.5} if with_pose else {}
    scanner.update(0.0, 0.25, 0.5, 1.0, hit_world_xy=hit, **kwargs)
    np.testing.assert_array_equal(scanner._world_hits[2], hit[:2])
    assert scanner._ranges[2] == np.float32(0.5 * math.cos(0.25))
    assert scanner._timestamps[2] == 1.0


@pytest.mark.parametrize("offset_deg,cleared", [(0.0, True), (2.9, True), (3.1, False)])
@pytest.mark.parametrize("origin_override,angle_override", [(True, True), (True, False), (False, True), (False, False)])
def test_clear_ray_uses_site_origin_and_angle_with_independent_fallbacks(
    offset_deg, cleared, origin_override, angle_override,
):
    scanner = ActiveHeadScanner()
    hit = np.array([1.0, 0.0])
    origin = np.array([0.0, 1.0]) if origin_override else np.zeros(2)
    ray_angle = math.atan2(float(hit[1] - origin[1]), float(hit[0] - origin[0]))
    ray_angle += math.radians(offset_deg)
    yaw = 0.7 if angle_override else ray_angle
    scanner.update(0.0, 0.0, 0.5, 1.0, pos_xy=np.zeros(2), yaw=yaw, hit_world_xy=hit)
    scanner.update(
        0.0, 0.0, 2.0, 1.1, pos_xy=np.zeros(2), yaw=yaw,
        ray_origin_xy=origin if origin_override else None,
        ray_world_angle=ray_angle if angle_override else None,
    )
    if cleared:
        assert scanner._world_hits[2] is None
        assert scanner._ranges[2] == 2.0
        assert scanner._timestamps[2] == 1.1
    else:
        np.testing.assert_array_equal(scanner._world_hits[2], hit)
        assert scanner._ranges[2] == 0.5
        assert scanner._timestamps[2] == 1.0


@pytest.mark.parametrize("pose", [{}, {"pos_xy": np.zeros(2)}, {"yaw": 0.0}])
def test_clear_ray_overrides_work_without_complete_base_pose(pose):
    scanner = ActiveHeadScanner()
    hit = np.array([1.0, 0.0])
    origin = np.array([0.0, 1.0])
    scanner.update(0.0, 0.0, 0.5, 1.0, hit_world_xy=hit)

    scanner.update(
        0.0, 0.0, 2.0, 1.1, **pose,
        ray_origin_xy=origin, ray_world_angle=math.pi / 2,
    )

    np.testing.assert_array_equal(scanner._world_hits[2], hit)
    assert scanner._ranges[2] == 0.5
    assert scanner._timestamps[2] == 1.0


def test_clear_ray_at_site_origin_clears_even_when_base_is_elsewhere():
    scanner = ActiveHeadScanner()
    hit = np.array([1.0, 1.0])
    scanner.update(0.0, 0.0, 0.5, 1.0, pos_xy=np.zeros(2), yaw=0.0, hit_world_xy=hit)
    scanner.update(
        0.0, 0.0, 2.0, 1.1, pos_xy=np.zeros(2), yaw=0.0,
        ray_origin_xy=hit, ray_world_angle=-math.pi,
    )
    assert scanner._world_hits[2] is None


@pytest.mark.parametrize("pose", [{}, {"pos_xy": np.array([1.2, -0.3]), "yaw": -0.4}])
def test_none_world_hit_preserves_exact_legacy_state(pose):
    legacy, explicit = ActiveHeadScanner(), ActiveHeadScanner()
    for yaw, pitch, distance, now in [
        (0.0, 0.25, 0.6, 1.0), (math.pi / 6, 0.0, 0.8, 1.1),
        (-math.pi / 6, 0.0, np.nan, 1.2), (0.0, 0.45, 0.1, 1.3),
        (1.2, 0.0, 0.1, 1.4), (math.pi / 6, 0.0, 2.0, 1.5),
    ]:
        legacy.update(yaw, pitch, distance, now, **pose)
        explicit.update(
            yaw, pitch, distance, now, **pose,
            hit_world_xy=None, ray_origin_xy=None, ray_world_angle=None,
        )
        np.testing.assert_array_equal(explicit._ranges, legacy._ranges)
        assert explicit._timestamps == legacy._timestamps
        for actual, expected in zip(explicit._world_hits, legacy._world_hits):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(
            explicit.get_virtual_rays(now, **pose), legacy.get_virtual_rays(now, **pose)
        )


@pytest.mark.parametrize("stage,mode,site_id", [(1, "curriculum", 0), (3, "flat", 0), (3, "curriculum", -1)])
def test_runner_outside_stage3_site_path_keeps_exact_legacy_projection(stage, mode, site_id):
    data = SimpleNamespace(
        qpos=np.array([1.2, -0.3, 0.2, 1.0, 0.0, 0.0, 0.0]),
        sensordata=np.zeros(29),
        site_xpos=np.array([[1.25, -0.2885, 0.3]]),
        site_xmat=np.eye(3).reshape(1, 9),
    )
    data.sensordata[[12, 13, 28]] = [0.1, 0.25, 0.6]
    scanner = ActiveHeadScanner()
    runner = SimpleNamespace(
        model=None, cfg=SimpleNamespace(LIDAR_MAX_RANGE=2.0), datas=[data],
        terrain_mode=mode, curriculum_stage=stage, head_tof_site_id=site_id,
        head_tof_sensor_adr=28, episode_steps=[10], control_dt=0.02,
        head_scanners=[scanner],
    )
    legacy = ActiveHeadScanner()
    legacy.update(0.1, 0.25, 0.6, 0.2, pos_xy=np.asarray(data.qpos[:2], dtype=np.float32), yaw=0.0)
    assert ParallelSimRunner.get_head_tof_range(runner, 0) == 0.6
    np.testing.assert_array_equal(scanner._ranges, legacy._ranges)
    np.testing.assert_array_equal(scanner._world_hits[2], legacy._world_hits[2])
    assert scanner._timestamps == legacy._timestamps


def test_stage3_runner_clear_ray_passes_site_origin_and_world_direction():
    diagonal = math.sqrt(0.5)
    data = SimpleNamespace(
        qpos=np.array([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
        sensordata=np.zeros(29),
        site_xpos=np.array([[0.0, 1.0, 0.3]]),
        site_xmat=np.array([[diagonal, 0.0, diagonal, diagonal, 0.0, -diagonal, 0.0, 1.0, 0.0]]),
    )
    data.sensordata[28] = 2.0
    scanner = ActiveHeadScanner()
    scanner.update(
        0.0, 0.0, 0.5, 0.0, pos_xy=data.qpos[:2], yaw=0.0,
        hit_world_xy=np.array([1.0, 0.0]),
    )
    runner = SimpleNamespace(
        model=None, cfg=SimpleNamespace(LIDAR_MAX_RANGE=2.0), datas=[data],
        terrain_mode="curriculum", curriculum_stage=3, head_tof_site_id=0,
        head_tof_sensor_adr=28, episode_steps=[10], control_dt=0.02,
        head_scanners=[scanner],
    )
    assert ParallelSimRunner.get_head_tof_range(runner, 0) == 2.0
    assert scanner._world_hits[2] is None
    assert scanner._timestamps[2] == 0.2


@pytest.mark.parametrize("horiz", [0.0, 1e-6, np.nextafter(1e-6, np.inf)])
def test_nearly_vertical_site_ray_angle_uses_exact_horizontal_cutoff(horiz):
    captured = {}

    def capture_update(*args, **kwargs):
        captured.update(kwargs)

    vertical = math.sqrt(1.0 - horiz * horiz)
    data = SimpleNamespace(
        qpos=np.array([0.0, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
        sensordata=np.zeros(29),
        site_xpos=np.array([[0.05, 0.0115, 0.3]]),
        site_xmat=np.array([[1.0, 0.0, 0.0, 0.0, vertical, horiz, 0.0, -horiz, vertical]]),
    )
    data.sensordata[[12, 28]] = [0.1, 2.0]
    runner = SimpleNamespace(
        model=None, cfg=SimpleNamespace(LIDAR_MAX_RANGE=2.0), datas=[data],
        terrain_mode="curriculum", curriculum_stage=3, head_tof_site_id=0,
        head_tof_sensor_adr=28, episode_steps=[0], control_dt=0.02,
        head_scanners=[SimpleNamespace(update=capture_update)],
    )
    assert ParallelSimRunner.get_head_tof_range(runner, 0) == 2.0
    expected_angle = math.pi / 2 if horiz > 1e-6 else 0.1
    assert captured["ray_world_angle"] == pytest.approx(expected_angle, abs=1e-12)
    assert captured["hit_world_xy"] is None
    np.testing.assert_array_equal(captured["ray_origin_xy"], data.site_xpos[0, :2])
    assert captured["ray_origin_xy"].dtype == np.float64


@pytest.mark.parametrize("head_yaw,pitch", [(1.2, 0.0), (0.0, 0.36), (np.nan, 0.0), (0.0, np.inf)])
def test_explicit_hit_does_not_bypass_fov_or_pitch_filter(head_yaw, pitch):
    scanner = ActiveHeadScanner()
    scanner.update(head_yaw, pitch, 0.5, 1.0, hit_world_xy=np.array([1.0, 0.0]))
    assert all(hit is None for hit in scanner._world_hits)
    assert scanner._timestamps == [None] * 5


def test_explicit_hit_retains_ttl_boundary_and_copies_site_buffer():
    scanner = ActiveHeadScanner(ttl_s=0.5)
    hit = np.array([0.75, 0.0])
    scanner.update(0.0, 0.0, 0.7, 1.0, hit_world_xy=hit)
    hit[:] = [3.0, 3.0]
    assert scanner.get_virtual_rays(1.5, np.zeros(2), 0.0)[2] == 0.75
    assert scanner.get_virtual_rays(np.nextafter(1.5, np.inf), np.zeros(2), 0.0)[2] == 2.0


@pytest.mark.parametrize("pitch", [15.0, 20.0])
def test_real_stage3_stairs_remain_filtered(stage3_runner, pitch):
    runner = stage3_runner
    data = runner.datas[0]
    angle = math.radians(pitch)
    data.qpos[:] = runner.model.qpos0
    data.qpos[:3] = [1.50, 0.0, 0.195]
    data.qpos[3:7] = [math.cos(angle / 2.0), 0.0, math.sin(angle / 2.0), 0.0]
    mujoco.mj_forward(runner.model, data)
    raw = float(data.sensordata[runner.head_tof_sensor_adr])
    z_hit = data.site_xpos[runner.head_tof_site_id, 2] + raw * data.site_xmat[runner.head_tof_site_id, 8]
    assert 0.0 < raw < 2.0
    assert z_hit <= 0.045
    assert runner.get_head_tof_range(0) == 2.0
    assert all(hit is None for hit in runner.head_scanners[0]._world_hits)


@pytest.mark.parametrize("z_hit", [np.nextafter(0.045, -np.inf), 0.045, np.nextafter(0.045, np.inf)])
def test_stair_filter_retains_exact_height_boundary(z_hit):
    data = SimpleNamespace(
        sensordata=np.array([0.5]), site_xpos=np.array([[0.0, 0.0, z_hit]]),
        site_xmat=np.array([[0.0] * 9]),
    )
    expected = 2.0 if z_hit <= 0.045 else 0.5
    assert extract_filtered_head_tof_range(None, data, site_id=0, sensor_adr=0) == expected
