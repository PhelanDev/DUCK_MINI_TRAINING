"""TDD tests for ActiveHeadScanner virtual 5-ray sweeping perception and planner integration."""

import math
import numpy as np
import pytest


def test_active_head_scanner_projection_floor_filter_ttl_and_fov():
    from sim.behaviors.active_head_scanner import RAY_ANGLES_RAD, ActiveHeadScanner

    assert RAY_ANGLES_RAD.dtype == np.float32
    np.testing.assert_allclose(
        RAY_ANGLES_RAD,
        np.array([-math.pi / 6, -math.pi / 12, 0.0, math.pi / 12, math.pi / 6], dtype=np.float32),
        atol=1e-6,
    )

    scanner = ActiveHeadScanner(ttl_s=2.0, max_range_m=2.0, floor_pitch_cutoff_rad=0.35)
    np.testing.assert_allclose(scanner.get_virtual_rays(0.0), np.full(5, 2.0, dtype=np.float32))

    # 1. Valid tilted reading projects horizontally with cos(head_pitch)
    scanner.update(head_yaw_rad=0.0, head_pitch_rad=0.25, tof_range_m=1.0, now_s=1.0)
    rays = scanner.get_virtual_rays(1.1)
    assert rays.dtype == np.float32
    assert rays.shape == (5,)
    assert rays[2] == pytest.approx(math.cos(0.25), abs=1e-5)

    # 2. Floor pitch rejection: head_pitch_rad > 0.35 must ignore the sample completely
    scanner.update(head_yaw_rad=0.0, head_pitch_rad=0.45, tof_range_m=0.20, now_s=1.2)
    assert scanner.get_virtual_rays(1.2)[2] == pytest.approx(math.cos(0.25), abs=1e-5)

    # 3. Out-of-FOV yaw > deg2rad(37.5) outside outer bins must be ignored
    scanner.update(head_yaw_rad=1.2, head_pitch_rad=0.0, tof_range_m=0.30, now_s=1.3)
    np.testing.assert_allclose(scanner.get_virtual_rays(1.3)[[0, 1, 3, 4]], 2.0)

    # 4. Invalid/out-of-range readings (<0, NaN, >=max_range_m) normalize to max_range_m
    scanner.update(head_yaw_rad=math.pi / 6, head_pitch_rad=0.0, tof_range_m=-1.0, now_s=1.4)
    scanner.update(head_yaw_rad=-math.pi / 6, head_pitch_rad=0.0, tof_range_m=float("nan"), now_s=1.4)
    assert scanner.get_virtual_rays(1.4)[4] == pytest.approx(2.0)
    assert scanner.get_virtual_rays(1.4)[0] == pytest.approx(2.0)

    # 5. TTL expiration > 2.0 s reverts stale bin back to max_range_m
    assert scanner.get_virtual_rays(3.01)[2] == pytest.approx(2.0)


def test_active_head_scanner_modes_and_waypoint_planner_handoff():
    from sim.behaviors.active_head_scanner import ActiveHeadScanner
    from sim.behaviors.nav_planner import LidarWaypointPlanner, NavPlannerConfig

    scanner = ActiveHeadScanner()
    yaw, pitch = scanner.desired_head_angles("SCAN_NAV", now_s=0.25)
    assert yaw == pytest.approx(0.52 * math.sin(2.0 * math.pi * 0.75 * 0.25), abs=1e-5)
    assert pitch == pytest.approx(0.0)

    iyaw, ipitch = scanner.desired_head_angles("INTERACT", now_s=0.5, target_norm_xy=(3.0, -3.0))
    assert -1.57 <= iyaw <= 1.57
    assert -0.52 <= ipitch <= 0.78

    # Obstacles in left/center bins steer planner right cleanly
    scanner.update(head_yaw_rad=0.0, head_pitch_rad=0.0, tof_range_m=0.30, now_s=1.0)
    scanner.update(head_yaw_rad=-math.pi / 12, head_pitch_rad=0.0, tof_range_m=0.28, now_s=1.05)
    planner = LidarWaypointPlanner(NavPlannerConfig())
    cmd = planner.compute_command(
        pos_xy=np.zeros(2, dtype=np.float32),
        yaw=0.0,
        goal_xy=np.array([2.0, 0.0], dtype=np.float32),
        lidar_ranges=scanner.get_virtual_rays(1.1),
    )
    assert cmd.shape == (3,)
    assert np.all(np.isfinite(cmd))
    assert abs(float(cmd[2])) > 0.0


def test_active_head_scanner_default_ttl_is_one_second():
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner()
    scanner.update(0.0, 0.0, 0.5, 1.0)
    assert scanner.ttl_s == 1.0
    assert scanner.get_virtual_rays(2.0)[2] == pytest.approx(0.5)
    assert scanner.get_virtual_rays(np.nextafter(2.0, np.inf))[2] == 2.0


@pytest.mark.parametrize("body_yaw", [0.0, math.pi / 2, -2.7])
def test_active_head_scanner_world_hits_follow_translation_and_rotation(body_yaw):
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner()
    pos = np.array([1.25, -0.5], dtype=np.float32)
    head_yaw = 0.1
    pitch = 0.25
    projected = math.cos(pitch)
    scanner.update(head_yaw, pitch, 1.0, 1.0, pos_xy=pos, yaw=body_yaw)
    direction = np.array([math.cos(body_yaw + head_yaw), math.sin(body_yaw + head_yaw)])
    moved_pos = pos + 0.25 * direction

    rays = scanner.get_virtual_rays(1.1, pos_xy=moved_pos, yaw=body_yaw + head_yaw + math.pi / 6)
    expected = np.full(5, 2.0, dtype=np.float32)
    expected[0] = projected - 0.25
    np.testing.assert_allclose(rays, expected, atol=1e-6)
    assert rays.dtype == np.float32
    assert rays.shape == (5,)


@pytest.mark.parametrize(
    "body_yaw,expected_bin",
    [(-math.pi / 6, 4), (math.radians(-65), 4), (math.radians(-70), None), (math.pi, None)],
)
def test_active_head_scanner_reprojected_hits_respect_fov_and_front(body_yaw, expected_bin):
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner()
    pos = np.zeros(2, dtype=np.float32)
    scanner.update(0.0, 0.0, 0.8, 1.0, pos_xy=pos, yaw=0.0)
    expected = np.full(5, 2.0, dtype=np.float32)
    if expected_bin is not None:
        expected[expected_bin] = 0.8
    np.testing.assert_allclose(scanner.get_virtual_rays(1.1, pos_xy=pos, yaw=body_yaw), expected)


def test_active_head_scanner_world_hits_expire_per_bin_and_reset():
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner(ttl_s=0.5)
    pos = np.zeros(2, dtype=np.float32)
    scanner.update(0.0, 0.0, 0.5, 1.0, pos_xy=pos, yaw=0.0)
    scanner.update(math.pi / 6, 0.0, 0.75, 1.25, pos_xy=pos, yaw=0.0)
    np.testing.assert_allclose(scanner.get_virtual_rays(1.5, pos, 0.0)[[2, 4]], [0.5, 0.75])
    np.testing.assert_allclose(
        scanner.get_virtual_rays(np.nextafter(1.5, np.inf), pos, 0.0)[[2, 4]], [2.0, 0.75]
    )
    np.testing.assert_allclose(scanner.get_virtual_rays(1.8, pos, 0.0), 2.0)
    scanner.reset()
    np.testing.assert_allclose(scanner.get_virtual_rays(1.3, pos, 0.0), 2.0)
    np.testing.assert_allclose(scanner.get_virtual_rays(1.3), 2.0)


@pytest.mark.parametrize("clear_range", [2.0, 3.0, -1.0, np.nan, np.inf])
def test_active_head_scanner_clear_reading_removes_only_its_world_slot(clear_range):
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner()
    pos = np.zeros(2, dtype=np.float32)
    scanner.update(0.0, 0.0, 0.5, 1.0, pos_xy=pos, yaw=0.0)
    scanner.update(math.pi / 6, 0.0, 0.75, 1.0, pos_xy=pos, yaw=0.0)
    scanner.update(0.0, 0.0, clear_range, 1.1, pos_xy=pos, yaw=0.0)
    expected = np.array([2.0, 2.0, 2.0, 2.0, 0.75], dtype=np.float32)
    np.testing.assert_allclose(scanner.get_virtual_rays(1.2, pos, 0.0), expected)
    np.testing.assert_allclose(scanner.get_virtual_rays(1.2), expected)


@pytest.mark.parametrize("near_bin,far_bin", [(0, 4), (4, 0)])
def test_active_head_scanner_reprojection_keeps_nearest_hit_per_bin(near_bin, far_bin):
    from sim.behaviors.active_head_scanner import ActiveHeadScanner, RAY_ANGLES_RAD

    scanner = ActiveHeadScanner()
    pos = np.zeros(2, dtype=np.float32)
    for idx, distance in [(near_bin, 0.4), (far_bin, 0.8)]:
        angle = float(RAY_ANGLES_RAD[idx])
        world_hit = np.array([distance, 0.0])
        scan_pos = world_hit - distance * np.array([math.cos(angle), math.sin(angle)])
        scanner.update(angle, 0.0, distance, 1.0, pos_xy=scan_pos, yaw=0.0)
    expected = np.array([2.0, 2.0, 0.4, 2.0, 2.0], dtype=np.float32)
    np.testing.assert_allclose(scanner.get_virtual_rays(1.1, pos, 0.0), expected, atol=1e-6)


@pytest.mark.parametrize("distance", [0.0, np.nextafter(2.0, 0.0)])
def test_active_head_scanner_world_projection_keeps_finite_hit_boundaries(distance):
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner()
    pos = np.zeros(2, dtype=np.float32)
    scanner.update(0.0, 0.0, distance, 1.0, pos_xy=pos, yaw=0.0)
    assert scanner.get_virtual_rays(1.1, pos, 0.0)[2] == pytest.approx(distance)
    assert scanner.get_virtual_rays(1.1, np.array([0.25, 0.0]), 0.0)[2] == pytest.approx(
        distance - 0.25 if distance >= 0.25 else 2.0
    )
    np.testing.assert_allclose(scanner.get_virtual_rays(1.1, np.array([-3.0, 0.0]), 0.0), 2.0)


@pytest.mark.parametrize("pose_kwargs", [{}, {"pos_xy": np.array([3.0, 4.0])}, {"yaw": math.pi}])
def test_active_head_scanner_missing_pose_keeps_exact_body_bin_behavior(pose_kwargs):
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner(ttl_s=2.0)
    legacy = ActiveHeadScanner(ttl_s=2.0)
    for head_yaw, pitch, distance, now in [
        (0.0, 0.25, 0.6, 1.0),
        (math.pi / 6, 0.0, 0.8, 1.1),
        (-math.pi / 6, 0.0, np.nan, 1.2),
        (0.0, 0.45, 0.1, 1.3),
        (1.2, 0.0, 0.1, 1.4),
    ]:
        scanner.update(head_yaw, pitch, distance, now, **pose_kwargs)
        legacy.update(head_yaw, pitch, distance, now)
        np.testing.assert_array_equal(
            scanner.get_virtual_rays(now, **pose_kwargs), legacy.get_virtual_rays(now)
        )
    np.testing.assert_array_equal(scanner.get_virtual_rays(3.2, **pose_kwargs), legacy.get_virtual_rays(3.2))


@pytest.mark.parametrize("pose_kwargs", [{}, {"pos_xy": np.array([3.0, 4.0])}, {"yaw": math.pi}])
def test_active_head_scanner_missing_query_pose_uses_original_scanned_bin(pose_kwargs):
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner()
    scanner.update(0.0, 0.25, 0.6, 1.0, pos_xy=np.array([1.0, 2.0]), yaw=math.pi / 2)
    expected = np.full(5, 2.0, dtype=np.float32)
    expected[2] = 0.6 * math.cos(0.25)
    np.testing.assert_array_equal(scanner.get_virtual_rays(1.1, **pose_kwargs), expected)


def test_active_head_scanner_pose_less_update_does_not_refresh_old_world_hit():
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner()
    pos = np.zeros(2, dtype=np.float32)
    scanner.update(0.0, 0.0, 0.5, 1.0, pos_xy=pos, yaw=0.0)
    scanner.update(0.0, 0.0, 0.75, 1.1)
    assert scanner.get_virtual_rays(1.2)[2] == pytest.approx(0.75)
    np.testing.assert_allclose(scanner.get_virtual_rays(1.2, pos, 0.0), 2.0)


def test_viewer_nav_passes_current_pose_to_scanner_update_and_query(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from tools.robot import interactive_viewer

    body_yaw = 0.4
    data = SimpleNamespace(
        qpos=np.array([1.25, -0.5, 0.2, math.cos(body_yaw / 2), 0.0, 0.0, math.sin(body_yaw / 2)]),
        sensordata=np.zeros(14),
    )
    data.sensordata[12:14] = [0.1, 0.2]
    scanner = Mock()
    scanner.get_virtual_rays.return_value = np.array([2.0, 2.0, 0.5, 2.0, 2.0], dtype=np.float32)
    scanner.desired_head_angles.return_value = (0.3, 0.0)
    planner = Mock()
    planner.compute_command_from_quat.return_value = np.array([0.1, 0.0, -0.2])
    nav_ctx = {"enabled": True, "scanner": scanner, "planner": planner, "nav_goal_xy": (4.5, 0.0)}
    monkeypatch.setattr(interactive_viewer, "_read_viewer_tof", lambda *args: 0.5)

    cmd, head_scan, tof = interactive_viewer._step_viewer_nav(None, data, nav_ctx, 1.25, (0.2, 0.0, 0.0))

    assert scanner.update.call_args.args == (0.1, 0.2, 0.5, 1.25)
    assert scanner.get_virtual_rays.call_args.args == (1.25,)
    for call in [scanner.update.call_args, scanner.get_virtual_rays.call_args]:
        np.testing.assert_array_equal(call.kwargs["pos_xy"], np.array([1.25, -0.5], dtype=np.float32))
        assert call.kwargs["pos_xy"].dtype == np.float32
        assert type(call.kwargs["yaw"]) is float
        assert call.kwargs["yaw"] == pytest.approx(body_yaw)
    np.testing.assert_array_equal(
        planner.compute_command_from_quat.call_args.kwargs["lidar_ranges"], scanner.get_virtual_rays.return_value
    )
    assert cmd == pytest.approx((0.1, 0.0, -0.2))
    assert head_scan == (0.3, 0.0)
    assert tof == 0.5


def test_active_head_scanner_off_ray_clear_preserves_nearby_world_hit():
    from sim.behaviors.active_head_scanner import ActiveHeadScanner

    scanner = ActiveHeadScanner()
    pos = np.array([0.5, 0.0], dtype=np.float32)
    scanner.update(head_yaw_rad=0.0, head_pitch_rad=0.0, tof_range_m=0.25, now_s=1.0, pos_xy=pos, yaw=0.0)
    scanner.update(head_yaw_rad=0.10, head_pitch_rad=0.0, tof_range_m=2.0, now_s=1.02, pos_xy=pos, yaw=0.0)
    assert scanner.get_virtual_rays(1.04, pos, 0.0)[2] == pytest.approx(0.25, abs=1e-5)

    scanner.update(head_yaw_rad=0.02, head_pitch_rad=0.0, tof_range_m=2.0, now_s=1.06, pos_xy=pos, yaw=0.0)
    assert scanner.get_virtual_rays(1.08, pos, 0.0)[2] == pytest.approx(2.0, abs=1e-5)
