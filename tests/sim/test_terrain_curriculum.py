"""Tests for 4-map terrain curriculum, 6-streak & swing-clearance promotion, tall pillars, and studio arena."""

from pathlib import Path
import sys
import inspect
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

