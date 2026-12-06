"""Tests for 4-map terrain curriculum, 6-streak & swing-clearance promotion, tall pillars, and studio arena."""

from pathlib import Path
import sys
import inspect
import math
from unittest.mock import Mock
import numpy as np
import pytest
import mujoco

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sim.env.terrain_curriculum import (
    ALL_PILLAR_NAMES,
    FRONT_SLALOM_PILLARS,
    STAGES,
    STAGE_MIN_DISTANCE_X,
    apply_stage,
    next_stage,
    next_stair_stage,
)

STAIR_GEOMS = ["stair_step_1", "stair_step_2", "stair_step_3", "stair_platform"]
ARENA_WALLS = ["arena_wall_east", "arena_wall_west", "arena_wall_north", "arena_wall_south"]


def test_stage_dataclass_fields():
    s = STAGES[0]
    assert hasattr(s, "stage_id")
    assert hasattr(s, "pillar_scale")
    assert hasattr(s, "stair_step_h")
    assert hasattr(s, "description")
    assert not hasattr(s, "hurdle_z")
    assert len(STAGES) == 4


def test_stage0_submerges_stairs_below_floor():
    """Stage 0 [Map 0] is pure flat floor: 0 pillars and 0 stairs."""
    model = mujoco.MjModel.from_xml_path("src/robot/cyberduck_v2.xml")
    apply_stage(model, stage=0)

    for s_name in STAIR_GEOMS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, s_name)
        assert gid != -1
        top_z = model.geom_pos[gid, 2] + model.geom_size[gid, 2]
        assert top_z <= 0.0
    for p_name in ALL_PILLAR_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p_name)
        assert model.geom_pos[gid, 2] <= -0.5


def test_apply_stage_separates_four_dedicated_maps():
    """Verify Stage 0 (flat), Stage 1 (stairs only), Stage 2 (16 tall pillars), Stage 3 (gauntlet)."""
    model = mujoco.MjModel.from_xml_path("src/robot/cyberduck_v2.xml")

    def get_top_z(name: str) -> float:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        assert gid != -1
        half_h = model.geom_size[gid, 1] if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CYLINDER else model.geom_size[gid, 2]
        return float(model.geom_pos[gid, 2] + half_h)

    # Stage 1 [Map 1]: dedicated stairs starting at X=0.60m (center 0.71m), 0 pillars
    apply_stage(model, stage=1)
    assert get_top_z("stair_step_1") == pytest.approx(0.006, abs=1e-4)
    assert get_top_z("stair_step_2") == pytest.approx(0.012, abs=1e-4)
    assert get_top_z("stair_step_3") == pytest.approx(0.018, abs=1e-4)
    assert get_top_z("stair_platform") == pytest.approx(0.018, abs=1e-4)
    gid_s1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "stair_step_1")
    assert float(model.geom_pos[gid_s1, 0]) == pytest.approx(0.71, abs=1e-4)
    for p_name in ALL_PILLAR_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p_name)
        assert float(model.geom_pos[gid, 2]) <= -0.5

    # Stage 2 [Map 2]: 16 tall (0.56m) slalom pillars at scale 1.05, stairs submerged
    apply_stage(model, stage=2)
    for s_name in STAIR_GEOMS:
        assert get_top_z(s_name) <= 0.0
    for p_name in ALL_PILLAR_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p_name)
        assert gid != -1
        assert get_top_z(p_name) >= 0.55
    gid_l2c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l2_center")
    assert float(model.geom_pos[gid_l2c, 0]) == pytest.approx(1.12 * 1.05, abs=1e-4)

    # Stage 3 [Map 3]: front 8 pillars cleanly before high +10mm/step stairs (no overlap!)
    apply_stage(model, stage=3)
    assert get_top_z("stair_step_1") == pytest.approx(0.010, abs=1e-4)
    assert get_top_z("stair_step_2") == pytest.approx(0.020, abs=1e-4)
    assert get_top_z("stair_step_3") == pytest.approx(0.030, abs=1e-4)
    assert get_top_z("stair_platform") == pytest.approx(0.030, abs=1e-4)
    stair_start_x = float(model.geom_pos[gid_s1, 0] - model.geom_size[gid_s1, 0])
    max_front_pillar_x = max(
        float(model.geom_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p), 0])
        for p in FRONT_SLALOM_PILLARS
    )
    assert max_front_pillar_x < stair_start_x - 0.15
    for p_name in ALL_PILLAR_NAMES:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p_name)
        if p_name in FRONT_SLALOM_PILLARS:
            assert get_top_z(p_name) >= 0.55
        else:
            assert float(model.geom_pos[gid, 2]) <= -0.5


def test_apply_stage_idempotent():
    model = mujoco.MjModel.from_xml_path("src/robot/cyberduck_v2.xml")
    gid_pillar = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l1_left")
    gid_stair = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "stair_step_1")

    apply_stage(model, stage=3)
    x1 = float(model.geom_pos[gid_pillar, 0])
    z1 = float(model.geom_pos[gid_stair, 2])
    apply_stage(model, stage=3)
    assert pytest.approx(x1) == float(model.geom_pos[gid_pillar, 0])
    assert pytest.approx(z1) == float(model.geom_pos[gid_stair, 2])


def test_enclosed_arena_walls_and_tall_pillar_head_tof_detection():
    """Verify 4 perimeter walls enclose studio arena cleanly without blocking spawn ToF, and Stage 2 pillars hit ToF."""
    from sim.env.run_parallel_sim import ParallelSimRunner

    model = mujoco.MjModel.from_xml_path("src/robot/cyberduck_v2.xml")
    for w_name in ARENA_WALLS:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, w_name) != -1

    runner = ParallelSimRunner(model_path="src/robot/cyberduck_v2.xml", num_envs=1, stage=0, terrain_mode="curriculum")
    try:
        runner.reset()
        assert runner.get_head_tof_range(0) == pytest.approx(2.0, abs=1e-5)

        runner.set_stage(2)
        runner.reset()
        # Sweep head yaw across [-0.52, +0.52] on Stage 2; tall 0.56m pillars must register < 2.0m
        hits = []
        for yaw_ang in np.linspace(-0.52, 0.52, 13):
            runner.datas[0].qpos[7] = float(yaw_ang)
            runner.datas[0].qpos[8] = 0.0
            mujoco.mj_forward(runner.model, runner.datas[0])
            hits.append(runner.get_head_tof_range(0))
        assert min(hits) < 1.5, f"Stage 2 tall pillars invisible to brow ToF sweep: min={min(hits)}"
    finally:
        runner.close()


def test_next_stage_requires_hold_and_foot_lift_clearance():
    """Promotion requires 6 consecutive passes AND swing clearance >= 0.014m."""
    assert inspect.signature(next_stage).parameters["hold_iters"].default == 6
    assert inspect.signature(next_stair_stage).parameters["hold_iters"].default == 6

    # Shuffling (< 14mm clearance) must reset hold_count even if ep_len and distance pass
    stage, hold = 0, 3
    stage, hold = next_stage(
        stage=stage,
        ep_len_mean=460.0,
        rew_lin_vel_ratio=0.90,
        hold_count=hold,
        mean_distance_x=1.4,
        success_rate=0.90,
        mean_swing_clearance=0.008,
    )
    assert stage == 0 and hold == 0

    # 6 consecutive passes with >= 14mm clearance advance Stage 0 -> 1
    for expected_hold in range(1, 6):
        stage, hold = next_stage(
            stage=stage,
            ep_len_mean=460.0,
            rew_lin_vel_ratio=0.90,
            hold_count=hold,
            mean_distance_x=1.4,
            success_rate=0.90,
            mean_swing_clearance=0.018,
        )
        assert stage == 0 and hold == expected_hold

    stage, hold = next_stage(
        stage=stage,
        ep_len_mean=460.0,
        rew_lin_vel_ratio=0.90,
        hold_count=hold,
        mean_distance_x=1.4,
        success_rate=0.90,
        mean_swing_clearance=0.018,
    )
    assert stage == 1 and hold == 0


def test_next_stage_never_regresses():
    stage, hold = next_stage(stage=2, ep_len_mean=150.0, rew_lin_vel_ratio=0.2, hold_count=5, hold_iters=6, mean_distance_x=1.8)
    assert stage == 2 and hold == 0


def test_stage0_unlock_threshold_and_stage3_distance():
    assert STAGE_MIN_DISTANCE_X[0] == pytest.approx(1.0)
    assert STAGE_MIN_DISTANCE_X[3] == pytest.approx(1.8)

    stage, hold = 0, 0
    for _ in range(6):
        stage, hold = next_stage(stage=stage, ep_len_mean=456.9, hold_count=hold, mean_distance_x=0.85, success_rate=0.80)
        assert stage == 0 and hold == 0

    for _ in range(5):
        stage, hold = next_stage(stage=stage, ep_len_mean=456.9, hold_count=hold, mean_distance_x=1.05, success_rate=0.80)
        assert stage == 0
    assert hold == 5
    stage, hold = next_stage(stage=stage, ep_len_mean=456.9, hold_count=hold, mean_distance_x=1.05, success_rate=0.80)
    assert stage == 1 and hold == 0


def test_set_stage_clears_completed_buffers_only_on_change():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(num_envs=2, stage=1, terrain_mode="curriculum", num_threads=1)
    try:
        runner.completed_ep_lens.extend([480, 490])
        runner.completed_distances_x.extend([1.3, 1.4])
        runner.completed_distances_y.extend([0.05, -0.02])
        runner.completed_swing_clearances.extend([0.020, 0.022])

        runner.set_stage(1)
        assert list(runner.completed_ep_lens) == [480, 490]
        assert list(runner.completed_swing_clearances) == pytest.approx([0.020, 0.022])

        runner.set_stage(2)
        assert len(runner.completed_ep_lens) == 0
        assert len(runner.completed_distances_x) == 0
        assert len(runner.completed_distances_y) == 0
        assert len(runner.completed_swing_clearances) == 0
    finally:
        runner.close()


def test_flat_and_stairs_submerge_pillars_and_stage1_enforces_yaw_fallen():
    from sim.env.run_parallel_sim import ParallelSimRunner

    for mode, stage in (("flat", 0), ("stairs", 1), ("stairs", 3), ("curriculum", 0), ("curriculum", 1)):
        runner = ParallelSimRunner(model_path="src/robot/cyberduck_v2.xml", num_envs=1, stage=stage, terrain_mode=mode)
        try:
            assert runner._has_active_obstacles() is False
        finally:
            runner.close()

    hurdles_runner = ParallelSimRunner(model_path="src/robot/cyberduck_v2.xml", num_envs=1, stage=2, terrain_mode="hurdles")
    try:
        assert hurdles_runner._has_active_obstacles() is True
        hurdles_runner.reset()
        hurdles_runner.commands[0] = [0.20, 0.0, 0.0]
        yaw_145 = 1.45
        hurdles_runner.datas[0].qpos[3:7] = [float(np.cos(yaw_145 / 2.0)), 0.0, 0.0, float(np.sin(yaw_145 / 2.0))]
        mujoco.mj_forward(hurdles_runner.model, hurdles_runner.datas[0])
        _, _, dones_h, infos_h = hurdles_runner.step(np.zeros((1, 8), dtype=np.float32))
        assert bool(infos_h[0]["yaw_fallen"]) is True and bool(dones_h[0]) is True
    finally:
        hurdles_runner.close()

    stairs_runner = ParallelSimRunner(model_path="src/robot/cyberduck_v2.xml", num_envs=1, stage=1, terrain_mode="stairs")
    try:
        stairs_runner.reset()
        stairs_runner.commands[0] = [0.20, 0.0, 0.0]
        yaw_110 = 1.10
        stairs_runner.datas[0].qpos[3:7] = [float(np.cos(yaw_110 / 2.0)), 0.0, 0.0, float(np.sin(yaw_110 / 2.0))]
        mujoco.mj_forward(stairs_runner.model, stairs_runner.datas[0])
        _, _, dones_s, infos_s = stairs_runner.step(np.zeros((1, 8), dtype=np.float32))
        assert bool(infos_s[0]["yaw_fallen"]) is True and bool(dones_s[0]) is True
    finally:
        stairs_runner.close()


def test_runner_swing_clearance_tracks_per_stride_peak_not_tick_average():
    """Swing clearance metric reports per-stride peak (>=0.06s swings) rather than tick-averaged noise."""
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(model_path="src/robot/cyberduck_v2.xml", num_envs=1, stage=0, terrain_mode="curriculum", decimation=10)
    try:
        runner.reset()
        runner.commands[0] = [0.22, 0.0, 0.0]
        runner._step_subrange = lambda idx, tgt: None  # keep pose/root untouched while injecting synthetic swing
        orig_extract = runner._extract_obs

        def step_with_contact_and_clr(left_contact: bool, clr_val: float):
            runner.datas[0].sensordata[10] = 5.0 if left_contact else 0.0
            runner.datas[0].sensordata[11] = 8.0

            def patched_extract(i):
                obs = orig_extract(i)
                obs[33] = 1.0 if left_contact else 0.0
                obs[34] = 1.0
                return obs

            runner._extract_obs = patched_extract
            runner._compute_sole_clearance = lambda: np.array([[clr_val, 0.0]], dtype=np.float32)
            runner.step(np.zeros((1, 8), dtype=np.float32))

        # 5-tick real swing (5 * 0.02s = 0.10s >= 0.06s) peaking at 19mm
        for clr in (0.002, 0.008, 0.019, 0.008, 0.002):
            step_with_contact_and_clr(False, clr)
        step_with_contact_and_clr(True, 0.0)
        assert runner.get_mean_swing_clearance() == pytest.approx(0.019, abs=1e-4)

        # 1-tick micro-chatter (< 0.06s) at 40mm must NOT corrupt the recorded stride peak
        step_with_contact_and_clr(False, 0.040)
        step_with_contact_and_clr(True, 0.0)
        assert runner.get_mean_swing_clearance() == pytest.approx(0.019, abs=1e-4)
    finally:
        runner.close()


def test_stair_treads_support_rigid_sole_with_wide_margin():
    """Stair treads >= 0.22m support 0.082m rigid sole cleanly on Stage 1 (+6mm/step) and Stage 3 (+10mm/step)."""
    model = mujoco.MjModel.from_xml_path("src/robot/cyberduck_v2.xml")
    for s_name in ("stair_step_1", "stair_step_2", "stair_step_3", "stair_dn_1", "stair_dn_2"):
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, s_name)
        assert gid != -1
        tread_depth = 2.0 * float(model.geom_size[gid, 0])
        assert tread_depth >= 0.22 - 1e-6, f"{s_name} tread {tread_depth:.3f}m < 0.22m"

    def top_z(name: str) -> float:
        g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        return float(model.geom_pos[g, 2] + model.geom_size[g, 2])

    apply_stage(model, stage=1)
    gid_s1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "stair_step_1")
    s1_start = float(model.geom_pos[gid_s1, 0] - model.geom_size[gid_s1, 0])
    assert s1_start == pytest.approx(0.60, abs=1e-4)
    assert top_z("stair_step_1") == pytest.approx(0.006, abs=1e-4)
    assert top_z("stair_step_2") == pytest.approx(0.012, abs=1e-4)
    assert top_z("stair_step_3") == pytest.approx(0.018, abs=1e-4)

    apply_stage(model, stage=3)
    s3_start = float(model.geom_pos[gid_s1, 0] - model.geom_size[gid_s1, 0])
    max_front_pillar_x = max(
        float(model.geom_pos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, p), 0])
        for p in FRONT_SLALOM_PILLARS
    )
    assert max_front_pillar_x < s3_start - 0.15
    assert top_z("stair_step_1") == pytest.approx(0.010, abs=1e-4)
    assert top_z("stair_step_2") == pytest.approx(0.020, abs=1e-4)
    assert top_z("stair_step_3") == pytest.approx(0.030, abs=1e-4)


@pytest.mark.parametrize("stage", [0, 1])
def test_curriculum_forward_bucket_is_straight_and_uniform(stage):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(num_envs=8, terrain_mode="curriculum", stage=stage, num_threads=1)
    try:
        assert not runner._nav_active()
        runner.rng = Mock(wraps=runner.rng)
        runner.reset()
        runner.rng.uniform.assert_any_call(0.18, 0.25)
        assert np.all((runner.commands[:, 0] >= 0.18) & (runner.commands[:, 0] <= 0.25))
        assert np.ptp(runner.commands[:, 0]) > 0.02
        np.testing.assert_array_equal(runner.commands[:, 1:], 0.0)
    finally:
        runner.close()


def test_straight_path_guidance_wraps_clamps_and_restores_signed_offsets():
    from sim.env.run_parallel_sim import compute_straight_path_wz

    wz = lambda yaw, y: compute_straight_path_wz(yaw, y, k_psi=1.5, k_y=2.5, max_wz=0.50)

    assert wz(0.20, 0.0) < 0.0
    assert wz(-0.20, 0.0) > 0.0
    assert wz(0.0, 0.15) < 0.0
    assert wz(0.0, -0.15) > 0.0
    assert wz(math.pi + 0.20, 0.0) == pytest.approx(wz(-math.pi + 0.20, 0.0))
    assert wz(10.0, 0.0) == pytest.approx(0.50)
    assert wz(-10.0, 0.0) == pytest.approx(-0.50)
    assert wz(0.0, 1.0) == pytest.approx(-0.50)
    assert wz(0.0, -1.0) == pytest.approx(0.50)


def test_straight_path_guidance_converges_without_edge_fall():
    from sim.env.run_parallel_sim import compute_straight_path_wz

    dt, v = 0.02, 0.15
    yaw, root_y = 0.25, 0.10
    edge_fallen = False
    for _ in range(400):
        wz = compute_straight_path_wz(yaw, root_y, k_psi=1.5, k_y=2.5, max_wz=0.50)
        root_y += v * math.sin(yaw) * dt
        yaw = math.atan2(math.sin(yaw + wz * dt), math.cos(yaw + wz * dt))
        edge_fallen = edge_fallen or abs(root_y) > 0.49

    assert not edge_fallen
    assert abs(yaw) < 0.05
    assert abs(root_y) < 0.05


def test_stage1_straight_guidance_activation_and_refresh_from_pose():
    from sim.env.run_parallel_sim import ParallelSimRunner, compute_straight_path_wz

    cases = (
        ({}, True),
        ({"zero_cmd_prob": 1.0}, False),
        ({"turn_in_place_prob": 1.0}, False),
        ({"stand_still": True}, False),
    )
    for kwargs, expected_guided in cases:
        runner = ParallelSimRunner(
            num_envs=1, stage=1, terrain_mode="curriculum", num_threads=1, **kwargs,
        )
        try:
            assert bool(runner.ep_guided_straight[0]) is expected_guided
        finally:
            runner.close()

    nav_runner = ParallelSimRunner(num_envs=1, stage=2, terrain_mode="curriculum", num_threads=1)
    try:
        assert nav_runner._nav_active()
        assert bool(nav_runner.ep_guided_straight[0]) is False
    finally:
        nav_runner.close()

    runner = ParallelSimRunner(num_envs=1, stage=1, terrain_mode="curriculum", num_threads=1)
    try:
        for yaw, root_y in ((0.0, 0.15), (0.20, 0.0), (-0.20, 0.0)):
            d = runner.datas[0]
            d.qpos[1] = root_y
            d.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
            mujoco.mj_forward(runner.model, d)
            runner.update_straight_guidance_commands([0])
            assert runner.commands[0, 2] == pytest.approx(
                compute_straight_path_wz(yaw, root_y), abs=1e-6,
            )
    finally:
        runner.close()


def test_guided_heading_penalty_and_yaw_fall_are_active_for_nonzero_guidance():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(num_envs=1, stage=1, terrain_mode="curriculum", num_threads=1)
    try:
        runner._step_subrange = lambda indices, targets: None
        runner.reset()
        for yaw in (0.20, 1.10):
            d = runner.datas[0]
            d.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
            mujoco.mj_forward(runner.model, d)
            runner.update_straight_guidance_commands([0])
            assert abs(runner.commands[0, 2]) >= 0.05
            _, _, dones, infos = runner.step(np.zeros((1, 8), dtype=np.float32))
            assert infos[0]["heading_penalty"] < 0.0
            if abs(yaw) > 1.0:
                assert bool(infos[0]["yaw_fallen"]) is True
                assert bool(dones[0]) is True
    finally:
        runner.close()


def test_step_reward_uses_command_active_before_guidance_refresh():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(num_envs=1, stage=1, terrain_mode="curriculum", num_threads=1)
    try:
        runner.reset()
        runner.commands[0] = [0.22, 0.0, 0.10]
        runner.ep_guided_straight[0] = True

        def drift_during_step(indices, targets):
            d = runner.datas[0]
            yaw = 0.20
            d.qpos[3:7] = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]
            mujoco.mj_forward(runner.model, d)

        runner._step_subrange = drift_during_step
        _, _, _, infos = runner.step(np.zeros((1, 8), dtype=np.float32))

        expected = math.exp(-(0.10 ** 2) / 0.25)
        assert infos[0]["tracking_ang_vel"] == pytest.approx(expected, abs=1e-5)
        assert runner.commands[0, 2] != pytest.approx(0.10)
    finally:
        runner.close()


@pytest.mark.parametrize("stage", [0, 1])
def test_curriculum_zero_bucket_stays_zero(stage):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        num_envs=2, terrain_mode="curriculum", stage=stage, zero_cmd_prob=1.0, num_threads=1,
    )
    try:
        np.testing.assert_array_equal(runner.commands, 0.0)
    finally:
        runner.close()


@pytest.mark.parametrize("mode,stage", [
    ("flat", 0), ("curriculum", 0), ("curriculum", 1),
    ("hurdles", 0), ("hurdles", 3), ("stairs", 0), ("stairs", 3),
])
def test_turn_bucket_preserves_terrain_specific_limits(mode, stage):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        num_envs=8, terrain_mode=mode, stage=stage, turn_in_place_prob=1.0, num_threads=1,
    )
    try:
        limit = 0.50 if mode in ("flat", "curriculum") else min(0.10, 0.04 + 0.02 * stage)
        np.testing.assert_array_equal(runner.commands[:, :2], 0.0)
        magnitudes = np.abs(runner.commands[:, 2])
        assert np.all((magnitudes >= 0.4 * limit) & (magnitudes <= limit))
        assert np.any(runner.commands[:, 2] > 0.0) and np.any(runner.commands[:, 2] < 0.0)
        runner.rng = Mock(wraps=runner.rng)
        runner.reset_env(0)
        runner.rng.uniform.assert_any_call(0.4 * limit, limit)
    finally:
        runner.close()


@pytest.mark.parametrize("mode,stage,explicit_nav,active", [
    ("curriculum", 0, False, False), ("curriculum", 1, False, False),
    ("curriculum", 2, False, True), ("curriculum", 3, False, True),
    ("flat", 0, True, True),
])
def test_navigation_initializes_commands_on_full_and_partial_resets(monkeypatch, mode, stage, explicit_nav, active):
    from sim.env.run_parallel_sim import ParallelSimRunner

    calls = []

    def update_commands(self, env_indices=None, lidar_obs=None):
        indices = list(range(self.num_envs) if env_indices is None else env_indices)
        calls.append(indices)
        self.commands[indices] = [0.0, 0.0, 0.35]

    monkeypatch.setattr(ParallelSimRunner, "update_nav_commands", update_commands)
    runner = ParallelSimRunner(
        num_envs=2, terrain_mode=mode, stage=stage, use_nav_planner=explicit_nav, num_threads=1,
    )
    try:
        assert runner._nav_active() is active
        expected_full_reset = (
            [[0], [1]]
            if mode == "curriculum" and stage == 3 and active
            else ([[0], [1], [0, 1]] if active else [])
        )
        assert calls == expected_full_reset
        calls.clear()
        runner.reset_env(1)
        assert calls == ([[1]] if active else [])
        calls.clear()
        runner.reset([1])
        expected_partial_reset = (
            [[1]]
            if mode == "curriculum" and stage == 3 and active
            else ([[1], [1]] if active else [])
        )
        assert calls == expected_partial_reset
        if active:
            np.testing.assert_allclose(runner.commands[1], [0.0, 0.0, 0.35])
    finally:
        runner.close()


@pytest.mark.parametrize("lidar_shape", [None, (37,), (2, 37), (5,), (2, 5)])
def test_navigation_scanner_receives_current_world_pose(monkeypatch, lidar_shape):
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(num_envs=2, terrain_mode="flat", use_nav_planner=True, num_threads=1)
    try:
        d = runner.datas[1]
        yaw = 0.73
        d.qpos[:2] = [1.125, -0.375]
        d.qpos[3:7] = [np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
        runner.episode_steps[1] = 7
        scanner = runner.head_scanners[1]
        update = Mock()
        rays = Mock(return_value=np.full(5, 1.25, dtype=np.float32))
        monkeypatch.setattr(scanner, "update", update)
        monkeypatch.setattr(scanner, "get_virtual_rays", rays)
        planner = Mock(return_value=np.array([0.1, 0.0, 0.2], dtype=np.float32))
        monkeypatch.setattr(runner.nav_planner, "compute_command_from_quat", planner)

        runner.get_head_tof_range(1)
        pose_kwargs = update.call_args.kwargs
        assert set(pose_kwargs) == {"pos_xy", "yaw"}
        np.testing.assert_array_equal(pose_kwargs["pos_xy"], d.qpos[:2].astype(np.float32))
        assert pose_kwargs["pos_xy"].dtype == np.float32
        assert type(pose_kwargs["yaw"]) is float
        assert pose_kwargs["yaw"] == pytest.approx(yaw)

        update.reset_mock()
        lidar = None if lidar_shape is None else np.ones(lidar_shape, dtype=np.float32)
        runner.update_nav_commands(env_indices=[1], lidar_obs=lidar)
        needs_scanner = lidar_shape in (None, (37,), (2, 37))
        assert update.call_count == int(needs_scanner)
        assert rays.call_count == int(needs_scanner)
        if needs_scanner:
            assert rays.call_args.args == (pytest.approx(7 * runner.control_dt),)
            for kwargs in (update.call_args.kwargs, rays.call_args.kwargs):
                np.testing.assert_array_equal(kwargs["pos_xy"], d.qpos[:2].astype(np.float32))
                assert kwargs["pos_xy"].dtype == np.float32
                assert type(kwargs["yaw"]) is float
                assert kwargs["yaw"] == pytest.approx(yaw)
        np.testing.assert_array_equal(planner.call_args.kwargs["pos_xy"], d.qpos[:2].astype(np.float32))
        np.testing.assert_allclose(runner.commands[1], [0.1, 0.0, 0.2])
    finally:
        runner.close()


@pytest.mark.parametrize("dt,ticks", [(0.01, 4), (0.02, 2), (0.05, 2)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pivot_swing_hysteresis_preserves_forward_and_inactive_timers(dt, ticks, dtype):
    from sim.env.run_parallel_sim import update_gait_hysteresis_state

    state = dict(
        standstill_time=np.full(4, 0.2), progress_streak=np.ones(4, dtype=np.int32),
        double_support_time=np.full(4, 0.22), swing_clear_time=np.zeros((4, 2)),
        swing_clear_steps=np.zeros((4, 2), dtype=np.int32),
    )
    for tick in range(ticks):
        valid = update_gait_hysteresis_state(
            active_walk=np.array([True, False, False, False]), body_vx=np.zeros(4), accepted_dx=np.zeros(4),
            curr_contact=np.array([[False, True], [False, True], [False, True], [True, False]]),
            sole_clearance=np.full((4, 2), 0.005, dtype=dtype), **state, dt=dt,
            pure_pivot=np.array([False, True, False, True]),
        )
        if tick < ticks - 1:
            assert not valid.any()
            assert state["double_support_time"][0] == pytest.approx(0.22)
    np.testing.assert_array_equal(valid, [[True, False], [True, False], [False, False], [False, True]])
    assert valid.dtype == np.bool_
    np.testing.assert_allclose(state["standstill_time"], [0.2 + ticks * dt, 0.0, 0.0, 0.0])
    np.testing.assert_array_equal(state["progress_streak"], 0)
    np.testing.assert_array_equal(state["double_support_time"], 0.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_pivot_swing_rejects_subthreshold_clearance_and_contact_chatter(dtype):
    from sim.env.run_parallel_sim import update_gait_hysteresis_state

    state = dict(
        standstill_time=np.zeros(1), progress_streak=np.zeros(1, dtype=np.int32),
        double_support_time=np.zeros(1), swing_clear_time=np.zeros((1, 2)),
        swing_clear_steps=np.zeros((1, 2), dtype=np.int32),
    )

    def tick(contact=(False, True), clearance=0.005):
        return update_gait_hysteresis_state(
            active_walk=np.array([False]), body_vx=np.zeros(1), accepted_dx=np.zeros(1),
            curr_contact=np.array([contact]), sole_clearance=np.array([[clearance, clearance]], dtype=dtype),
            **state, dt=0.02, pure_pivot=np.array([True]),
        )

    below = np.nextafter(dtype(0.005), dtype(0.0))
    assert not tick(clearance=below).any()
    assert not tick(clearance=below).any()
    assert not tick().any()
    assert not tick(contact=(True, False)).any()
    assert not tick(contact=(False, False)).any()
    assert not tick(contact=(True, True)).any()
    assert not tick().any()
    np.testing.assert_array_equal(tick(), [[True, False]])


@pytest.mark.parametrize("fast", [False, True])
def test_runner_pure_commanded_pivots_reach_reward_swing_gate(monkeypatch, fast):
    import sim.env.run_parallel_sim as module
    from sim.env.env_config import LocomotionMode

    runner = module.ParallelSimRunner(num_envs=8, terrain_mode="flat", num_threads=1)
    try:
        monkeypatch.setattr(runner, "_step_subrange", lambda indices, targets: None)
        runner.commands[:] = [0.0, 0.0, 0.2]
        runner.commands[1, 2] = -0.2
        runner.commands[2, 0] = 0.05
        runner.commands[3, 2] = 0.05
        runner.commands[4, 2] = np.nextafter(np.float32(0.05), np.float32(1.0))
        runner.commands[7, 0] = np.nextafter(np.float32(0.05), np.float32(1.0))
        runner.cmd_modes[5:7] = [int(LocomotionMode.SIT), int(LocomotionMode.LIE)]
        original_extract = runner._extract_obs

        def extract(i):
            obs = original_extract(i)
            obs[33:35] = [0.0, 1.0]
            return obs

        monkeypatch.setattr(runner, "_extract_obs", extract)
        monkeypatch.setattr(runner, "_compute_sole_clearance", lambda: np.full((8, 2), 0.005, dtype=np.float32))
        rewards = Mock(wraps=module.compute_rewards)
        monkeypatch.setattr(module, "compute_rewards", rewards)
        actions = np.zeros((8, runner.action_dim), dtype=np.float32)
        for _ in range(2):
            _, _, dones, infos = runner.step(actions, fast=fast)
            assert not dones.any()
        expected = np.zeros((8, 2), dtype=bool)
        expected[[0, 1, 2, 4, 7], 0] = True
        np.testing.assert_array_equal(rewards.call_args.kwargs["swing_valid"], expected)
        np.testing.assert_allclose(runner.standstill_time, [0.0] * 7 + [2 * runner.control_dt])
        if not fast:
            np.testing.assert_array_equal([info["swing_valid"] for info in infos], expected)
    finally:
        runner.close()


def test_stage3_mixed_spawns_are_balanced_flat_and_physically_clear():
    import mujoco
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        num_envs=96,
        num_threads=1,
        stage=3,
        terrain_mode="curriculum",
        stage3_mixed_spawn=True,
        randomize_pillars=False,
        nav_goal_xy=(4.5, 0.0),
    )
    try:
        positions = np.array([data.qpos[:3] for data in runner.datas])
        starts = runner.episode_start_x.copy()
        np.testing.assert_allclose(starts, positions[:, 0], atol=1e-7)
        full = np.isclose(positions[:, 0], 0.0) & np.isclose(positions[:, 1], 0.0)
        approach = (positions[:, 0] >= 1.38) & (positions[:, 0] <= 1.52)
        direct = (positions[:, 0] >= 1.56) & (positions[:, 0] <= 1.64)
        assert 36 <= int(full.sum()) <= 60
        assert 15 <= int(approach.sum()) <= 33
        assert 15 <= int(direct.sum()) <= 33
        assert int(full.sum() + approach.sum() + direct.sum()) == runner.num_envs
        assert np.all(positions[~full, 1] >= -0.15)
        assert np.all(positions[~full, 1] <= 0.15)
        np.testing.assert_allclose(positions[:, 2], 0.202, atol=1e-7)

        protected = {
            mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            for name in ("stair_step_1", "pillar_l3_left", "pillar_l3_right")
        }
        for data in runner.datas:
            assert all(
                data.contact[i].geom1 not in protected and data.contact[i].geom2 not in protected
                for i in range(data.ncon)
            )
        _, _, dones, _ = runner.step(np.zeros((runner.num_envs, 8), dtype=np.float32))
        assert not np.any(dones)
    finally:
        runner.close()


def test_stage3_success_metric_uses_full_course_survival_and_stair_traversal():
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum",
        stage3_mixed_spawn=True, randomize_pillars=False,
    )
    try:
        runner.completed_episode_outcomes.extend(
            [
                (1.4, 3.9, False),  # Mixed spawn: never contributes to Succ.
                (0.0, 2.19, False),  # Full course, short of stair traversal.
                (0.0, 2.21, True),  # Traversal distance reached after a fall.
                (0.0, 2.21, False),  # Full-course, survived beyond the first tread.
            ]
        )
        assert runner.get_success_rate(min_dist=1.8) == pytest.approx(1.0 / 3.0)

        runner.episode_start_x[0] = 1.6
        runner.datas[0].qpos[0] = 1.9
        assert runner.get_mean_distance_x() == pytest.approx(0.3, abs=1e-6)
    finally:
        runner.close()


def test_stage3_terminal_distx_is_relative_to_mixed_spawn():
    import mujoco
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner(
        num_envs=1, num_threads=1, stage=3, terrain_mode="curriculum",
        stage3_mixed_spawn=True, randomize_pillars=False,
    )
    try:
        runner.max_episode_steps = 1
        runner.episode_start_x[0] = 1.6
        runner.datas[0].qpos[0] = 1.6
        mujoco.mj_forward(runner.model, runner.datas[0])
        _, _, dones, infos = runner.step(np.zeros((1, 8), dtype=np.float32))
        assert bool(dones[0])
        assert infos[0]["timeout"]
        assert abs(infos[0]["distance_x"]) < 0.05
        assert runner.completed_distances_x[-1] == pytest.approx(infos[0]["distance_x"], abs=1e-6)
    finally:
        runner.close()

