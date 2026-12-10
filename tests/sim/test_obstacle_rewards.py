"""Tests for obstacle anti-stuck rewards: command relaxation and approach-velocity penalty."""

from pathlib import Path
import sys
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sim.env.env_config import (
    ang_vel_mask,
    avoid_vel_penalty,
    compute_rewards,
    MicroDuck8DoFConfig,
)
from sim.env.run_parallel_sim import DuckParallelSim


def test_ang_mask_values():
    """Verify angular velocity relaxation mask values across distance thresholds."""
    # d_danger = 0.25, d_safe = 0.55
    d_samples = np.array([0.60, 0.55, 0.40, 0.25, 0.10], dtype=np.float32)
    masks = ang_vel_mask(d_samples)

    assert pytest.approx(float(masks[0]), abs=1e-5) == 1.0
    assert pytest.approx(float(masks[1]), abs=1e-5) == 1.0
    assert pytest.approx(float(masks[2]), abs=1e-5) == 0.5
    assert pytest.approx(float(masks[3]), abs=1e-5) == 0.1
    assert pytest.approx(float(masks[4]), abs=1e-5) == 0.1


def test_avoid_penalty_zero_when_receding():
    """Verify that avoid_vel_penalty is zero when moving away from obstacles (d_min_dot > 0)."""
    d_min = np.array([0.2, 0.5, 0.8], dtype=np.float32)
    d_min_dot = np.array([0.1, 0.3, 0.5], dtype=np.float32)  # Positive = moving away

    penalties = avoid_vel_penalty(d_min, d_min_dot, sigma_obs=0.3)
    assert np.allclose(penalties, 0.0)


def test_avoid_penalty_stronger_when_closer():
    """Verify that approaching obstacles at the same speed is penalized more severely closer to the obstacle."""
    d_close = np.array([0.2], dtype=np.float32)
    d_far = np.array([0.8], dtype=np.float32)
    d_dot = np.array([-0.3], dtype=np.float32)  # Approaching speed 0.3 m/s

    pen_close = avoid_vel_penalty(d_close, d_dot, sigma_obs=0.3)
    pen_far = avoid_vel_penalty(d_far, d_dot, sigma_obs=0.3)

    assert pen_close[0] < 0.0
    assert pen_far[0] < 0.0
    # Penalty closer to obstacle is more negative (larger magnitude)
    assert pen_close[0] < pen_far[0]
    assert abs(pen_close[0]) > abs(pen_far[0])


def test_compute_rewards_backward_compatible():
    """Verify compute_rewards backward compatibility when d_min and d_min_dot are omitted."""
    cfg = MicroDuck8DoFConfig()
    base_lin = np.array([0.2, 0.0, 0.0], dtype=np.float32)
    cmd_lin = np.array([0.2, 0.0, 0.0], dtype=np.float32)
    base_ang = np.array([0.0, 0.0, 0.1], dtype=np.float32)
    cmd_ang = 0.1
    grav = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    torques = np.zeros(8, dtype=np.float32)
    j_vel = np.zeros(8, dtype=np.float32)
    f_contact = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    lidar = np.ones(5, dtype=np.float32) * 1.5

    # Run without d_min, d_min_dot
    out_orig = compute_rewards(
        base_lin_vel=base_lin,
        cmd_lin_vel=cmd_lin,
        base_ang_vel=base_ang,
        cmd_ang_vel=cmd_ang,
        proj_gravity=grav,
        joint_torques=torques,
        joint_vel=j_vel,
        foot_contact=f_contact,
        lidar_ranges=lidar,
        weights=cfg.REWARD_WEIGHTS,
    )

    # Run with d_min=None, d_min_dot=None explicitly
    out_explicit = compute_rewards(
        base_lin_vel=base_lin,
        cmd_lin_vel=cmd_lin,
        base_ang_vel=base_ang,
        cmd_ang_vel=cmd_ang,
        proj_gravity=grav,
        joint_torques=torques,
        joint_vel=j_vel,
        foot_contact=f_contact,
        lidar_ranges=lidar,
        weights=cfg.REWARD_WEIGHTS,
        d_min=None,
        d_min_dot=None,
    )

    assert pytest.approx(out_orig["total_reward"]) == out_explicit["total_reward"]
    assert pytest.approx(out_orig["obstacle_avoidance"]) == out_explicit["obstacle_avoidance"]
    assert pytest.approx(out_orig["tracking_ang_vel"]) == out_explicit["tracking_ang_vel"]


def test_stage3_pivot_reward_is_below_forward_stair_progress_reward():
    cfg = MicroDuck8DoFConfig()
    common = dict(
        base_ang_vel=np.array([0.0, 0.0, 0.275], dtype=np.float32),
        proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        joint_torques=np.zeros(8, dtype=np.float32),
        joint_vel=np.zeros(8, dtype=np.float32),
        foot_contact=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
        weights=cfg.REWARD_WEIGHTS,
        terrain_mode="curriculum",
        curriculum_stairs_active=True,
    )
    pivot = compute_rewards(
        **common,
        base_lin_vel=np.zeros(3, dtype=np.float32),
        cmd_lin_vel=np.zeros(3, dtype=np.float32),
        cmd_ang_vel=0.275,
        delta_root_x=0.0,
        standstill_time=0.0,
        swing_valid=np.zeros(2, dtype=bool),
    )
    climb = compute_rewards(
        **{**common, "base_ang_vel": np.zeros(3, dtype=np.float32)},
        base_lin_vel=np.array([0.18, 0.0, 0.0], dtype=np.float32),
        cmd_lin_vel=np.array([0.18, 0.0, 0.0], dtype=np.float32),
        cmd_ang_vel=0.0,
        root_x=1.75,
        root_z=0.23,
        delta_root_x=0.0036,
        standstill_time=0.0,
        swing_valid=np.zeros(2, dtype=bool),
        stair_start_x=1.65,
    )
    # Stage 3 restores yaw weight 4 -> 1.5, so this pivot loses another 2.5.
    assert pivot["total_reward"] == pytest.approx(-0.95, abs=1e-5)
    assert climb["total_reward"] > pivot["total_reward"]


def test_parallel_sim_tracks_d_min_and_d_min_dot():
    """Verify DuckParallelSim calculates d_min and d_min_dot across steps."""
    sim = DuckParallelSim(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        decimation=1,
    )
    sim.reset()
    assert hasattr(sim, "prev_d_min")
    assert sim.prev_d_min is not None
    assert sim.prev_d_min.shape == (2,)

    actions = np.zeros((2, 8), dtype=np.float32)
    _, _, _, infos = sim.step(actions)
    assert hasattr(sim, "d_min")
    assert hasattr(sim, "d_min_dot")
    assert sim.d_min.shape == (2,)
    assert sim.d_min_dot.shape == (2,)


def test_lidar_pomdp_d_min_ignores_rear_obstacle():
    """Verify that when LiDAR is active, d_min is derived from LiDAR perception rather than rear obstacles."""
    import mujoco

    model_path = REPO_ROOT / "src" / "robot" / "cyberduck_v2.xml"
    sim = DuckParallelSim(
        model_path=str(model_path),
        num_envs=1,
        decimation=1,
        stage=2,
    )
    # Move front/lateral obstacles/pillars/stairs far away (> 5m), keeping rear obstacle at x = -0.75m
    front_obstacle_names = [
        "obstacle_front", "obstacle_left", "obstacle_right",
        "pillar_l1_left", "pillar_l1_right", "pillar_l2_center", "pillar_l3_left", "pillar_l3_right",
        "stair_step_1", "stair_step_2", "stair_step_3", "stair_platform",
    ]
    for name in front_obstacle_names:
        gid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid != -1:
            sim.model.geom_pos[gid, 0] = 10.0
            sim.model.geom_pos[gid, 1] = 10.0

    obs = sim.reset()
    # Forward-facing brow head_tof + ActiveHeadScanner ignore rear obstacle at x=-0.75m (reads clear 2.0m)
    assert sim.obs_dim == 37
    assert sim.get_head_tof_range(0) == pytest.approx(2.0, abs=1e-4)
    np.testing.assert_allclose(sim.head_scanners[0].get_virtual_rays(0.0), 2.0, atol=1e-4)
    assert sim.d_min[0] == pytest.approx(sim._compute_d_min(0), abs=1e-4)

    # Step simulation with zero actions
    actions = np.zeros((1, 8), dtype=np.float32)
    next_obs, rewards, dones, infos = sim.step(actions)
    assert next_obs.shape == (1, 37)
    assert sim.get_head_tof_range(0) == pytest.approx(2.0, abs=1e-4)


def test_stair_ascent_reward_calculation():
    """Verify stair ascent elevation reward calculation and zone thresholding."""
    cfg = MicroDuck8DoFConfig()
    assert "stair_ascent" in cfg.REWARD_WEIGHTS
    assert cfg.REWARD_WEIGHTS["stair_ascent"] == 1.5

    base_lin = np.array([0.2, 0.0, 0.0], dtype=np.float32)
    cmd_lin = np.array([0.2, 0.0, 0.0], dtype=np.float32)
    base_ang = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    grav = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    torques = np.zeros(8, dtype=np.float32)
    j_vel = np.zeros(8, dtype=np.float32)
    f_contact = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)

    # 1. Single env: Before stairs (x = 1.0m < 1.35m) -> 0 reward even if elevated
    rew_before = compute_rewards(
        base_lin_vel=base_lin,
        cmd_lin_vel=cmd_lin,
        base_ang_vel=base_ang,
        cmd_ang_vel=0.0,
        proj_gravity=grav,
        joint_torques=torques,
        joint_vel=j_vel,
        foot_contact=f_contact,
        weights=cfg.REWARD_WEIGHTS,
        root_x=1.0,
        root_z=0.200,
    )
    assert "stair_ascent" in rew_before
    assert pytest.approx(rew_before["stair_ascent"]) == 0.0

    # 1b. Single env: Flat walking in stairs zone (x = 1.40m, z = 0.197m <= 0.199m nominal) -> 0 reward
    rew_flat = compute_rewards(
        base_lin_vel=base_lin,
        cmd_lin_vel=cmd_lin,
        base_ang_vel=base_ang,
        cmd_ang_vel=0.0,
        proj_gravity=grav,
        joint_torques=torques,
        joint_vel=j_vel,
        foot_contact=f_contact,
        weights=cfg.REWARD_WEIGHTS,
        root_x=1.40,
        root_z=0.197,
    )
    assert pytest.approx(rew_flat["stair_ascent"]) == 0.0

    # 2. Single env: On stairs (x = 1.40m >= 1.35m), elevated by 0.020m relative to 0.199m baseline (z = 0.219m)
    # elevation_gain = 0.219 - 0.199 = 0.020m -> r_stair = 0.020 * 10.0 = 0.20
    rew_on_stairs = compute_rewards(
        base_lin_vel=base_lin,
        cmd_lin_vel=cmd_lin,
        base_ang_vel=base_ang,
        cmd_ang_vel=0.0,
        proj_gravity=grav,
        joint_torques=torques,
        joint_vel=j_vel,
        foot_contact=f_contact,
        weights=cfg.REWARD_WEIGHTS,
        root_x=1.40,
        root_z=0.219,
    )
    assert pytest.approx(rew_on_stairs["stair_ascent"]) == 0.20
    # Difference in total reward should reflect weight * r_stair_ascent = 1.5 * 0.20 = 0.30
    diff_total = rew_on_stairs["total_reward"] - rew_before["total_reward"]
    assert pytest.approx(diff_total, abs=1e-5) == 0.30

    # 3. Single env: Elevation clipping at max 0.050m (z = 0.275m -> gain 0.076m clipped to 0.050m)
    rew_clipped = compute_rewards(
        base_lin_vel=base_lin,
        cmd_lin_vel=cmd_lin,
        base_ang_vel=base_ang,
        cmd_ang_vel=0.0,
        proj_gravity=grav,
        joint_torques=torques,
        joint_vel=j_vel,
        foot_contact=f_contact,
        weights=cfg.REWARD_WEIGHTS,
        root_x=1.50,
        root_z=0.275,
    )
    assert pytest.approx(rew_clipped["stair_ascent"]) == 0.50

    # 4. Batched envs:
    b_lin = np.zeros((3, 3), dtype=np.float32)
    b_cmd = np.zeros((3, 3), dtype=np.float32)
    b_ang = np.zeros((3, 3), dtype=np.float32)
    b_grav = np.tile(grav, (3, 1))
    b_torques = np.zeros((3, 8), dtype=np.float32)
    b_j_vel = np.zeros((3, 8), dtype=np.float32)
    b_f_contact = np.tile(f_contact, (3, 1))
    root_x_batch = np.array([1.0, 1.40, 1.64], dtype=np.float32)
    root_z_batch = np.array([0.200, 0.214, 0.259], dtype=np.float32)

    rew_batch = compute_rewards(
        base_lin_vel=b_lin,
        cmd_lin_vel=b_cmd,
        base_ang_vel=b_ang,
        cmd_ang_vel=0.0,
        proj_gravity=b_grav,
        joint_torques=b_torques,
        joint_vel=b_j_vel,
        foot_contact=b_f_contact,
        weights=cfg.REWARD_WEIGHTS,
        root_x=root_x_batch,
        root_z=root_z_batch,
    )
    assert isinstance(rew_batch["stair_ascent"], np.ndarray)
    assert rew_batch["stair_ascent"].shape == (3,)
    # Env 0: x < 1.35 -> 0.0
    # Env 1: x >= 1.35, z = 0.214 -> (0.214 - 0.199) * 10 = 0.15
    # Env 2: x >= 1.35, z = 0.259 -> min(0.060, 0.050) * 10 = 0.50
    np.testing.assert_allclose(rew_batch["stair_ascent"], [0.0, 0.15, 0.50], atol=1e-5)


def test_compute_d_min_with_slalom_radii():
    """Verify DuckParallelSim._compute_d_min subtracts individual pillar radii accurately."""
    import mujoco

    sim = DuckParallelSim(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=1,
        decimation=1,
        stage=2,
    )
    slalom_names = [
        "pillar_l1_left", "pillar_l1_right", "pillar_l2_center",
        "pillar_l3_left", "pillar_l3_right", "pillar_back",
    ]
    for name in slalom_names:
        gid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid != -1, f"Missing geom {name} in model"
        assert gid in sim.obstacle_geom_ids, f"{name} (gid={gid}) not in sim.obstacle_geom_ids"

    # Test pillar_l2_center (pos=[0.80, 0.08, 0.15], radius=0.07)
    l2_gid = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l2_center")
    l2_pos = sim.model.geom_pos[l2_gid, :2].copy()
    l2_radius = sim.model.geom_size[l2_gid, 0]
    assert pytest.approx(l2_radius, abs=1e-4) == 0.07

    # Position robot 0.20m away from pillar_l2_center center along X
    # Move all other obstacles far away to isolate pillar_l2_center
    for gid in sim.obstacle_geom_ids:
        if gid != l2_gid:
            sim.model.geom_pos[gid, 0] = 50.0
            sim.model.geom_pos[gid, 1] = 50.0

    sim.datas[0].qpos[0] = l2_pos[0] + 0.20
    sim.datas[0].qpos[1] = l2_pos[1]

    d_min_single = sim._compute_d_min(env_idx=0)
    # Expected: 0.20 - 0.07 = 0.13
    assert pytest.approx(d_min_single, abs=1e-4) == 0.13

    # Test batched version
    d_min_batch = sim._compute_d_min()
    assert pytest.approx(float(d_min_batch[0]), abs=1e-4) == 0.13

    # Inside cylinder: distance to center 0.03 < radius 0.07 -> should clip to 0.0
    sim.datas[0].qpos[0] = l2_pos[0] + 0.03
    sim.datas[0].qpos[1] = l2_pos[1]
    assert pytest.approx(sim._compute_d_min(env_idx=0), abs=1e-4) == 0.0


def test_head_tof_filter_ignores_stage3_stairs_when_pitched_forward():
    import mujoco
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        stage=3,
        terrain_mode="curriculum",
        randomize_pillars=False,
        num_envs=1,
        num_threads=1,
    )
    try:
        runner.reset()
        d = runner.datas[0]
        for pitch_deg in (15.0, 20.0):
            pr = float(np.radians(pitch_deg))
            d.qpos[:] = runner.model.qpos0
            d.qpos[0], d.qpos[1], d.qpos[2] = 1.50, 0.0, 0.195
            d.qpos[3:7] = [np.cos(pr / 2.0), 0.0, np.sin(pr / 2.0), 0.0]
            mujoco.mj_forward(runner.model, d)
            assert runner.get_head_tof_range(0) == pytest.approx(2.0, abs=1e-4)

        d.qpos[:] = runner.model.qpos0
        d.qpos[0], d.qpos[1], d.qpos[2] = 0.60, 0.086, 0.202
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(runner.model, d)
        assert runner.get_head_tof_range(0) < 1.0
    finally:
        runner.close()


def test_curriculum_stair_corridor_centering_and_speed_match_rewards():
    cfg = MicroDuck8DoFConfig()
    base = dict(
        base_lin_vel=np.array([0.20, 0.0, 0.0], dtype=np.float32),
        cmd_lin_vel=np.array([0.20, 0.0, 0.0], dtype=np.float32),
        base_ang_vel=np.zeros(3, dtype=np.float32),
        cmd_ang_vel=0.0,
        proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        joint_torques=np.zeros(8, dtype=np.float32),
        joint_vel=np.zeros(8, dtype=np.float32),
        foot_contact=np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
        weights=cfg.REWARD_WEIGHTS,
        root_x=1.50,
        root_y=0.45,
        root_z=0.202,
        terrain_mode="curriculum",
        delta_root_x=0.004,
        stair_start_x=1.65,
        return_components=True,
    )

    r_def, wt_def = compute_rewards(**base)
    assert wt_def["w_centering"] == pytest.approx(0.0)
    assert wt_def["stair_speed_match"] == pytest.approx(0.0)

    _, wt_edge = compute_rewards(**base, stair_corridor_half_w=0.45)
    assert wt_edge["w_centering"] < -0.5

    r_safe, wt_safe = compute_rewards(
        **{**base, "root_y": 0.25}, stair_corridor_half_w=0.45, curriculum_stairs_active=True
    )
    assert wt_safe["w_centering"] == pytest.approx(0.0)

    r_slow, wt_slow = compute_rewards(
        **{
            **base,
            "base_lin_vel": np.array([0.10, 0.0, 0.0], dtype=np.float32),
            "root_y": 0.25,
            "delta_root_x": 0.002,
        },
        stair_corridor_half_w=0.45,
        curriculum_stairs_active=True,
    )
    assert wt_safe["stair_speed_match"] == pytest.approx(0.0)
    assert wt_slow["stair_speed_match"] == pytest.approx(0.0)

    r_on, wt_on = compute_rewards(
        **{**base, "root_x": 1.75, "root_y": 0.0},
        stair_corridor_half_w=0.45,
        curriculum_stairs_active=True,
    )
    assert wt_on["stair_speed_match"] > wt_safe["stair_speed_match"] + 0.2
    _, wt_on_slow = compute_rewards(
        **{
            **base,
            "root_x": 1.75,
            "root_y": 0.0,
            "base_lin_vel": np.array([0.10, 0.0, 0.0], dtype=np.float32),
            "delta_root_x": 0.002,
        },
        stair_corridor_half_w=0.45,
        curriculum_stairs_active=True,
    )
    assert wt_on["stair_speed_match"] > wt_on_slow["stair_speed_match"] + 1.5

    r_batch, wt_batch = compute_rewards(
        base_lin_vel=np.array([[0.20, 0.0, 0.0], [0.10, 0.0, 0.0]], dtype=np.float32),
        cmd_lin_vel=np.array([[0.20, 0.0, 0.0], [0.20, 0.0, 0.0]], dtype=np.float32),
        base_ang_vel=np.zeros((2, 3), dtype=np.float32),
        cmd_ang_vel=np.zeros(2, dtype=np.float32),
        proj_gravity=np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (2, 1)),
        joint_torques=np.zeros((2, 8), dtype=np.float32),
        joint_vel=np.zeros((2, 8), dtype=np.float32),
        foot_contact=np.tile(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32), (2, 1)),
        weights=cfg.REWARD_WEIGHTS,
        root_x=np.array([1.75, 1.50], dtype=np.float32),
        root_y=np.array([0.0, 0.45], dtype=np.float32),
        root_z=np.array([0.202, 0.202], dtype=np.float32),
        terrain_mode="curriculum",
        delta_root_x=np.array([0.004, 0.002], dtype=np.float32),
        stair_start_x=1.65,
        stair_corridor_half_w=0.45,
        curriculum_stairs_active=True,
        return_components=True,
    )
    assert float(r_batch["total_reward"][0]) == pytest.approx(r_on["total_reward"], abs=1e-5)
    assert float(wt_batch["stair_speed_match"][0]) == pytest.approx(wt_on["stair_speed_match"], abs=1e-5)
    assert float(wt_batch["w_centering"][1]) == pytest.approx(wt_edge["w_centering"], abs=1e-5)


@pytest.mark.parametrize("batch_size", [None, 1, 3])
@pytest.mark.parametrize(
    "root_x,dx,velocity,expected",
    [
        (1.10, 0.002, 0.10, 0.0),
        (None, 0.002, 0.10, 0.0),
        (np.nextafter(np.float32(1.65), np.float32(-np.inf)), 0.002, 0.10, 0.0),
        (np.float32(1.65), 0.002, 0.10, 2.16),
        (np.nextafter(np.float32(1.65), np.float32(np.inf)), 0.002, 0.10, 2.16),
        (1.75, 0.0, 0.10, 0.0),
        (1.75, -0.002, 0.10, 0.0),
        (1.75, np.nan, 0.10, 0.0),
        (1.75, np.inf, 0.10, 0.0),
        (1.75, 0.002, np.float32(0.05), 0.0),
        (1.75, 0.002, np.nextafter(np.float32(0.05), np.float32(np.inf)), 2.16),
    ],
)
def test_stair_speed_bonus_requires_stair_location_and_valid_world_progress(
    batch_size, root_x, dx, velocity, expected
):
    """A slow local command or body-frame motion cannot earn a stair bonus on the flat."""
    def vector(values):
        values = np.asarray(values, dtype=np.float32)
        return values if batch_size is None else np.tile(values, (batch_size, 1))

    def scalar(value):
        return value if batch_size is None else np.full(batch_size, value, dtype=np.float32)

    rewards, terms = compute_rewards(
        base_lin_vel=vector([velocity, 0.0, 0.0]),
        cmd_lin_vel=vector([velocity, 0.0, 0.0]),
        base_ang_vel=vector([0.0, 0.0, 0.0]),
        cmd_ang_vel=scalar(0.0),
        proj_gravity=vector([0.0, 0.0, -1.0]),
        joint_torques=vector([0.0] * 8),
        joint_vel=vector([0.0] * 8),
        foot_contact=vector([1.0, 0.0, 0.0, 1.0]),
        root_x=None if root_x is None else scalar(root_x),
        delta_root_x=scalar(dx),
        stair_start_x=1.65,
        terrain_mode="curriculum",
        curriculum_stairs_active=True,
        return_components=True,
    )
    np.testing.assert_allclose(terms["stair_speed_match"], expected, atol=1e-6)
    assert np.all(np.isfinite(rewards["total_reward"]))
    if batch_size is not None:
        assert terms["stair_speed_match"].shape == (batch_size,)
        assert terms["stair_speed_match"].dtype == np.float32


@pytest.mark.parametrize("stage", range(4))
def test_gauntlet_reward_options_do_not_leak_into_earlier_stages(monkeypatch, stage):
    import sim.env.run_parallel_sim as sim

    captured = {}
    original = sim.compute_rewards

    def capture(**kwargs):
        captured.update(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(sim, "compute_rewards", capture)
    runner = sim.ParallelSimRunner(
        stage=stage, terrain_mode="curriculum", num_envs=1, num_threads=1
    )
    try:
        runner.rng = np.random.default_rng(0)
        runner.reset()
        runner.step_arrays(np.zeros((1, 8), dtype=np.float32))
        assert captured["curriculum_stairs_active"] is (stage == 3)
        assert captured["stair_corridor_half_w"] == (runner.stair_half_w if stage == 3 else None)
    finally:
        runner.close()
