"""Tests for foot clearance reward and stumble penalty."""

from pathlib import Path
import sys
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from sim.env.env_config import compute_foot_clearance_and_stumble, compute_rewards
from sim.env.run_parallel_sim import DuckParallelSim


def test_stance_foot_zero_clearance_penalty():
    """Verify that stance foot (force >= 1.0 N) receives zero clearance penalty even if height is 0."""
    foot_z = np.array([0.0, 0.0], dtype=np.float32)
    foot_vel_xy = np.zeros((2, 2), dtype=np.float32)
    # Stance force: Fz = 3.0 N (> 1.0 N)
    forces = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, 3.0]], dtype=np.float32)

    rew_clearance, pen_stumble = compute_foot_clearance_and_stumble(
        foot_z=foot_z,
        foot_vel_xy=foot_vel_xy,
        foot_contact_forces=forces,
        target_height=0.06,
    )
    assert rew_clearance == 0.0
    assert pen_stumble == 0.0


def test_swing_dragging_penalized_more_than_lifted():
    """Verify that dragging foot during swing is penalized more than foot at target height."""
    # Foot 0 is in swing (force = 0), foot 1 is stance (force = 3.0)
    forces = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0]], dtype=np.float32)
    vel = np.array([[0.5, 0.0], [0.0, 0.0]], dtype=np.float32)

    # Case A: foot 0 at target height 0.06 m
    z_lifted = np.array([0.06, 0.0], dtype=np.float32)
    rew_lifted, _ = compute_foot_clearance_and_stumble(
        foot_z=z_lifted,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
        target_height=0.06,
    )

    # Case B: foot 0 dragging on ground (z = 0.0 m)
    z_drag = np.array([0.0, 0.0], dtype=np.float32)
    rew_drag, _ = compute_foot_clearance_and_stumble(
        foot_z=z_drag,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
        target_height=0.06,
    )

    assert pytest.approx(rew_lifted, abs=1e-6) == 0.0
    assert rew_drag < 0.0
    assert rew_drag < rew_lifted  # Dragging is strictly more negative


def test_stumble_triggers_on_lateral_force():
    """Verify stumble penalty triggers on high lateral impact force (f_xy > 2 * |fz| and f_xy > 2.0 N)."""
    foot_z = np.array([0.02, 0.0], dtype=np.float32)
    vel = np.zeros((2, 2), dtype=np.float32)
    # Foot 0 has lateral force Fx = 5.0, Fz = 1.0 (5.0 > 2.0 and 5.0 > 2.0 * 1.0)
    forces = np.array([[5.0, 0.0, 1.0], [0.0, 0.0, 3.0]], dtype=np.float32)

    _, pen_stumble = compute_foot_clearance_and_stumble(
        foot_z=foot_z,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
    )
    assert pytest.approx(pen_stumble) == -1.0


def test_no_stumble_on_small_noise():
    """Verify stumble penalty does NOT trigger on small noise (f_xy <= 2.0 N)."""
    foot_z = np.array([0.02, 0.0], dtype=np.float32)
    vel = np.zeros((2, 2), dtype=np.float32)
    # Foot 0: Fx = 1.5 N, Fz = 0.1 N (1.5 > 2 * 0.1, but 1.5 <= 2.0 N threshold)
    forces = np.array([[1.5, 0.0, 0.1], [0.0, 0.0, 3.0]], dtype=np.float32)

    _, pen_stumble = compute_foot_clearance_and_stumble(
        foot_z=foot_z,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
    )
    assert pen_stumble == 0.0


def test_vectorized_shapes():
    """Verify batched inputs of shape (N, 2, ...) produce output tensors of shape (N,)."""
    N = 4
    foot_z = np.zeros((N, 2), dtype=np.float32)
    vel = np.ones((N, 2, 2), dtype=np.float32) * 0.2
    forces = np.zeros((N, 2, 3), dtype=np.float32)
    # Env 0 has stumble on left foot
    forces[0, 0] = [4.0, 0.0, 0.5]

    rew_clearance, pen_stumble = compute_foot_clearance_and_stumble(
        foot_z=foot_z,
        foot_vel_xy=vel,
        foot_contact_forces=forces,
    )
    assert isinstance(rew_clearance, np.ndarray)
    assert isinstance(pen_stumble, np.ndarray)
    assert rew_clearance.shape == (N,)
    assert pen_stumble.shape == (N,)
    assert pen_stumble[0] == -1.0
    assert pen_stumble[1] == 0.0


def test_parallel_sim_extracts_foot_dynamics():
    """Verify DuckParallelSim extracts foot z, vel, and forces, providing rew_foot_clearance and pen_stumble in infos."""
    sim = DuckParallelSim(
        model_path="src/robot/cyberduck_v2.xml",
        num_envs=2,
        decimation=1,
    )
    sim.reset()
    actions = np.zeros((2, 8), dtype=np.float32)
    _, _, _, infos = sim.step(actions)

    for info in infos:
        assert "rew_foot_clearance" in info
        assert "pen_stumble" in info


def test_mg996r_sole_clearance_and_reference_gait_contract():
    """Verify MG996R foot clearance uses sole_clearance (not body-origin z) and gait targets lift flat."""
    import mujoco
    from robot.robot_spec import MODEL_PATH
    from sim.env.env_config import MicroDuck8DoFConfig, compute_reference_gait_targets
    from sim.env.run_parallel_sim import ParallelSimRunner
    from sim.env.symmetry import mirror_actions_8

    cfg = MicroDuck8DoFConfig()
    assert cfg.REWARD_WEIGHTS["target_foot_height"] == pytest.approx(0.022)
    assert cfg.REWARD_WEIGHTS["foot_clearance"] == pytest.approx(100.0)
    assert cfg.REWARD_WEIGHTS["foot_lift_reward"] == pytest.approx(2.5)
    assert cfg.REWARD_WEIGHTS["ang_vel_xy_penalty"] == pytest.approx(-0.05)
    assert cfg.REWARD_WEIGHTS["joint_vel_penalty"] == pytest.approx(-0.004)
    assert cfg.REWARD_WEIGHTS["fall_penalty"] == pytest.approx(-15.0)
    assert cfg.RESIDUAL_ACTION_SCALE["left_hip_roll"] == pytest.approx(0.38)
    assert cfg.RESIDUAL_ACTION_SCALE["left_hip_pitch"] == pytest.approx(0.72)
    assert cfg.RESIDUAL_ACTION_SCALE["left_knee_pitch"] == pytest.approx(0.72)

    # Reference gait uses C1 bell curve (smooth liftoff, zero impact shock) and apex >= 0.50 rad
    q_zero = compute_reference_gait_targets(0.0, 1.0)
    q_liftoff = compute_reference_gait_targets(0.05, 1.0)
    assert abs(float(q_liftoff[4] - q_zero[4])) < 0.002
    q_apex = compute_reference_gait_targets(1.0, 0.0)
    assert q_apex[4] >= 0.50  # 0.15 + >=0.35 knee lift
    assert q_apex[3] + q_apex[4] == pytest.approx(0.0, abs=1e-5)
    np.testing.assert_allclose(mirror_actions_8(q_apex), compute_reference_gait_targets(-1.0, 0.0), atol=1e-6)

    # Kinematics in planted stance-sole frame lift swing sole > 20mm (clears 8mm gate and 12mm stairs)
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)
    l_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_sole_geom")
    r_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_sole_geom")
    data.qpos[7:15] = q_apex
    mujoco.mj_forward(model, data)
    signs = np.array([[sx, sy, -1.0] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)], dtype=np.float64)
    r_mat = data.geom_xmat[r_gid].reshape(3, 3)
    l_corners = data.geom_xpos[l_gid] + (data.geom_xmat[l_gid].reshape(3, 3) @ (signs * model.geom_size[l_gid]).T).T
    r_corners = data.geom_xpos[r_gid] + (r_mat @ (signs * model.geom_size[r_gid]).T).T
    l_min_stance = float(np.min((r_mat.T @ (l_corners - data.geom_xpos[r_gid]).T)[2]))
    r_min_stance = float(np.min((r_mat.T @ (r_corners - data.geom_xpos[r_gid]).T)[2]))
    assert (l_min_stance - r_min_stance) > 0.020

    # ParallelSimRunner passes sole_clearance (not body xpos[2] = 0.010m) into foot_clearance
    runner = ParallelSimRunner(model_path=MODEL_PATH, num_envs=1, terrain_mode="flat", decimation=1)
    try:
        runner.reset()
        runner.datas[0].qvel[0] = 0.20
        mujoco.mj_forward(runner.model, runner.datas[0])
        # Synthetic swing with left foot lifted 0.022m sole clearance above floor
        runner._extract_foot_dynamics = lambda: (
            np.array([[0.032, 0.010]], dtype=np.float32),
            np.array([[[0.25, 0.0], [0.0, 0.0]]], dtype=np.float32),
            np.array([[[0.0, 0.0, 0.0], [0.0, 0.0, 6.0]]], dtype=np.float32),
        )
        runner._compute_sole_clearance = lambda: np.array([[0.022, 0.0]], dtype=np.float32)
        _, _, _, infos = runner.step(np.zeros((1, 8), dtype=np.float32))
        assert infos[0]["reward_components"]["foot_clearance"] == pytest.approx(0.0, abs=1e-6)
        assert infos[0]["reward_components"]["foot_lift_reward"] == pytest.approx(2.5, abs=0.05)
    finally:
        runner.close()


def test_positive_foot_lift_reward_beats_shuffling():
    """Crisp single-support foot lift must strictly outscore low double-support shuffling."""
    common = dict(
        base_lin_vel=np.array([0.20, 0.0, 0.0], dtype=np.float32),
        cmd_lin_vel=np.array([0.20, 0.0, 0.0], dtype=np.float32),
        base_ang_vel=np.zeros(3, dtype=np.float32),
        cmd_ang_vel=0.0,
        proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        joint_torques=np.zeros(8, dtype=np.float32),
        joint_vel=np.zeros(8, dtype=np.float32),
        cmd_mode=0,
        clock_sin=0.8,
        clock_cos=0.6,
        delta_root_x=0.004,
    )
    high_lift = compute_rewards(
        **common,
        foot_contact=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        foot_z=np.array([0.026, 0.0], dtype=np.float32),
        foot_vel_xy=np.array([[0.25, 0.0], [0.0, 0.0]], dtype=np.float32),
        foot_contact_forces=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]], dtype=np.float32),
        double_support_time=0.0,
        swing_valid=np.array([True, False]),
    )
    shuffle = compute_rewards(
        **common,
        foot_contact=np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32),
        foot_z=np.array([0.002, 0.002], dtype=np.float32),
        foot_vel_xy=np.array([[0.20, 0.0], [0.20, 0.0]], dtype=np.float32),
        foot_contact_forces=np.array([[0.0, 0.0, 6.0], [0.0, 0.0, 6.0]], dtype=np.float32),
        double_support_time=0.30,
        swing_valid=np.array([False, False]),
    )
    assert high_lift["foot_lift_reward"] > 0.8
    assert shuffle["foot_lift_reward"] == pytest.approx(0.0)
    assert high_lift["total_reward"] > shuffle["total_reward"] + 3.0


def test_ang_vel_xy_damping_and_tilted_lift_gating():
    """Roll/pitch wobble is penalized cleanly and foot_lift_reward drops when torso tilts."""
    base_kwargs = dict(
        base_lin_vel=np.array([0.20, 0.0, 0.0], dtype=np.float32),
        cmd_lin_vel=np.array([0.20, 0.0, 0.0], dtype=np.float32),
        cmd_ang_vel=0.0,
        joint_torques=np.zeros(8, dtype=np.float32),
        joint_vel=np.zeros(8, dtype=np.float32),
        foot_contact=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        foot_z=np.array([0.026, 0.0], dtype=np.float32),
        foot_vel_xy=np.array([[0.25, 0.0], [0.0, 0.0]], dtype=np.float32),
        foot_contact_forces=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]], dtype=np.float32),
        double_support_time=0.0,
    )
    upright_calm, terms_calm = compute_rewards(
        **base_kwargs,
        base_ang_vel=np.zeros(3, dtype=np.float32),
        proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        return_components=True,
    )
    tilted_wobbly, terms_wobbly = compute_rewards(
        **base_kwargs,
        base_ang_vel=np.array([1.0, 1.0, 0.0], dtype=np.float32),
        proj_gravity=np.array([0.45, 0.35, -0.82], dtype=np.float32),
        return_components=True,
    )
    assert terms_calm["ang_vel_xy_penalty"] == pytest.approx(0.0)
    assert terms_wobbly["ang_vel_xy_penalty"] == pytest.approx(-0.10, abs=1e-4)
    assert tilted_wobbly["foot_lift_reward"] < 0.70 * upright_calm["foot_lift_reward"]


def test_foot_lift_reward_monotonic_during_dwell_and_upright_kinematic_reach():
    """Smooth lift gradient works even during dwell and upright pose reaches >= 20mm sole clearance."""
    import mujoco
    from robot.robot_spec import MODEL_PATH
    from sim.env.env_config import MicroDuck8DoFConfig, compute_reference_gait_targets
    from sim.env.run_parallel_sim import ParallelSimRunner

    q_ref = compute_reference_gait_targets(0.8, 0.6)
    common = dict(
        base_lin_vel=np.array([0.15, 0.0, 0.0], dtype=np.float32),
        cmd_lin_vel=np.array([0.25, 0.0, 0.0], dtype=np.float32),
        base_ang_vel=np.zeros(3, dtype=np.float32),
        cmd_ang_vel=0.0,
        proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        joint_torques=np.zeros(8, dtype=np.float32),
        joint_vel=np.zeros(8, dtype=np.float32),
        foot_contact=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
        foot_vel_xy=np.array([[0.20, 0.0], [0.0, 0.0]], dtype=np.float32),
        foot_contact_forces=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]], dtype=np.float32),
        double_support_time=0.30,
        clock_sin=0.8,
        clock_cos=0.6,
        joint_pos=q_ref,
    )
    lifts = []
    weighted_lifts = []
    for h in (0.0005, 0.002, 0.004, 0.008, 0.022):
        fz = np.array([h, 0.0], dtype=np.float32)
        scalar, s_terms = compute_rewards(**common, foot_z=fz, return_components=True)
        batch_args = {
            k: np.stack([v, v]) if isinstance(v, np.ndarray) else np.array([v, v], dtype=np.float32)
            for k, v in common.items()
        }
        batch = compute_rewards(**batch_args, foot_z=np.stack([fz, fz]))
        np.testing.assert_allclose(batch["foot_lift_reward"], scalar["foot_lift_reward"], atol=1e-6)
        np.testing.assert_allclose(batch["gait_imitation"], scalar["gait_imitation"], atol=1e-6)
        assert scalar["gait_imitation"] == pytest.approx(0.40), "gait imitation must guide leg phase even during dwell"
        lifts.append(scalar["foot_lift_reward"])
        weighted_lifts.append(s_terms["foot_lift_reward"])

    still = compute_rewards(**{**common, "base_lin_vel": np.zeros(3, dtype=np.float32)}, foot_z=np.array([0.004, 0.0], dtype=np.float32))
    assert still["gait_imitation"] == pytest.approx(0.0, abs=1e-6)

    assert lifts[0] == pytest.approx(0.0, abs=1e-6)
    assert weighted_lifts[1] > 0.5, f"Weighted concave lift reward at 2mm should be > 0.5, got {weighted_lifts[1]}"
    assert lifts[0] < lifts[1] < lifts[2] < lifts[3] < lifts[4]

    cfg = MicroDuck8DoFConfig()
    hp = max(cfg.JOINT_LIMITS["left_hip_pitch"][0], cfg.NOMINAL_JOINT_POS["left_hip_pitch"] - cfg.RESIDUAL_ACTION_SCALE["left_hip_pitch"])
    kp = min(cfg.JOINT_LIMITS["left_knee_pitch"][1], cfg.NOMINAL_JOINT_POS["left_knee_pitch"] + cfg.RESIDUAL_ACTION_SCALE["left_knee_pitch"])
    # Match equal opposite angles (flat sole: hp + kp == 0)
    flex = min(-hp, kp)
    hp_flat, kp_flat = -flex, flex
    runner = ParallelSimRunner(model_path=MODEL_PATH, num_envs=1, terrain_mode="flat", decimation=1)
    try:
        d = runner.datas[0]
        mujoco.mj_resetData(runner.model, d)
        d.qpos[0:3] = [0.0, 0.0, 0.202]
        d.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        d.qpos[7:15] = cfg.nominal_qpos.copy()
        d.qpos[7 + 3] = hp_flat
        d.qpos[7 + 4] = kp_flat
        mujoco.mj_forward(runner.model, d)
        sole_clr = float(runner._compute_sole_clearance()[0, 0])
        assert sole_clr >= 0.020, f"Max upright flat-foot clearance too low: {sole_clr:.4f}m"
    finally:
        runner.close()


def _pivot_reward_inputs():
    from sim.env.env_config import compute_reference_gait_targets

    return dict(
        base_lin_vel=np.zeros(3, dtype=np.float32),
        cmd_lin_vel=np.zeros(3, dtype=np.float32),
        base_ang_vel=np.array([0.0, 0.0, 0.30], dtype=np.float32),
        cmd_ang_vel=0.30,
        proj_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        joint_torques=np.zeros(8, dtype=np.float32),
        joint_vel=np.zeros(8, dtype=np.float32),
        joint_pos=compute_reference_gait_targets(0.8, 0.6),
        foot_contact=np.array([0.0, 1.0], dtype=np.float32),
        foot_z=np.array([0.022, 0.0], dtype=np.float32),
        foot_vel_xy=np.zeros((2, 2), dtype=np.float32),
        foot_contact_forces=np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 12.0]], dtype=np.float32),
        swing_valid=np.array([True, False]),
        clock_sin=0.8,
        clock_cos=0.6,
    )


@pytest.mark.parametrize("cmd_x", [0.0, 0.05, np.nextafter(np.float32(0.05), np.float32(np.inf)), 0.20])
@pytest.mark.parametrize("vel_x", [-0.08, 0.0, 0.03, 0.20])
def test_stop_linear_reward_scalar_batch_parity(cmd_x, vel_x):
    args = _pivot_reward_inputs()
    args["cmd_lin_vel"][:2] = [cmd_x, 0.02]
    args["base_lin_vel"][:2] = [vel_x, 0.05]
    scalar = compute_rewards(**args)
    batch = compute_rewards(**{k: np.stack([v, v]) for k, v in args.items()})
    cmd_x, vel_x = args["cmd_lin_vel"][0], args["base_lin_vel"][0]
    expected = (-2.0 * abs(vel_x - cmd_x) if cmd_x <= np.float32(0.05) else
                2.0 * min(vel_x, cmd_x + 0.05) if vel_x >= 0.0 else 4.0 * vel_x)
    expected -= 0.5 * float((args["base_lin_vel"][1] - args["cmd_lin_vel"][1]) ** 2)
    assert scalar["tracking_lin_vel"] == pytest.approx(expected, abs=1e-7)
    np.testing.assert_allclose(batch["tracking_lin_vel"], scalar["tracking_lin_vel"], atol=1e-7)
    assert batch["tracking_lin_vel"].dtype == np.float32


@pytest.mark.parametrize("yaw_rate, mode, stepping", [
    (0.30, 0, True), (-0.30, 0, False), (0.0, 0, False),
    (0.05, 0, False), (np.nextafter(np.float32(0.05), np.float32(np.inf)), 0, True),
    (0.30, 1, False), (0.30, 2, False),
])
def test_pivot_progress_unlocks_stepping_scalar_batch(yaw_rate, mode, stepping):
    args = _pivot_reward_inputs()
    args["base_ang_vel"][2] = yaw_rate
    args["cmd_mode"] = mode
    scalar = compute_rewards(**args)
    batch = compute_rewards(**{k: np.stack([v, v]) for k, v in args.items()})
    for key in ("foot_contact", "gait_sync", "foot_lift_reward"):
        assert (scalar[key] > 0.0) == stepping, key
        np.testing.assert_allclose(batch[key], scalar[key], atol=1e-6)
    assert scalar["gait_imitation"] == 0.0


@pytest.mark.parametrize("contact, swing", [([0.0, 1.0], [False, False]), ([0.0, 0.0], [True, True]), ([1.0, 1.0], [True, True])])
def test_pivot_contact_and_sync_keep_valid_swing_gate(contact, swing):
    args = _pivot_reward_inputs()
    args["foot_contact"] = np.array(contact, dtype=np.float32)
    args["swing_valid"] = np.array(swing)
    scalar = compute_rewards(**args)
    batch = compute_rewards(**{k: np.stack([v, v]) for k, v in args.items()})
    for key in ("foot_contact", "gait_sync"):
        assert scalar[key] == 0.0
        np.testing.assert_array_equal(batch[key], 0.0)


def test_pivot_forward_drift_does_not_unlock_gait_imitation():
    args = _pivot_reward_inputs()
    args["base_lin_vel"][0] = 0.10
    assert compute_rewards(**args)["gait_imitation"] == 0.0


@pytest.mark.parametrize("cmd_yaw", [0.05, -0.05, np.nextafter(np.float32(0.05), np.float32(np.inf)), -0.30])
def test_pivot_command_deadband_scalar_batch_parity(cmd_yaw):
    args = _pivot_reward_inputs()
    args["cmd_ang_vel"] = np.float32(cmd_yaw)
    args["base_ang_vel"][2] = np.copysign(0.30, cmd_yaw)
    scalar = compute_rewards(**args)
    batch = compute_rewards(**{k: np.stack([v, v]) for k, v in args.items()})
    for key in ("foot_contact", "gait_sync", "foot_lift_reward"):
        assert (scalar[key] > 0.0) == (abs(np.float32(cmd_yaw)) > np.float32(0.05))
        np.testing.assert_allclose(batch[key], scalar[key], atol=1e-6)


@pytest.mark.parametrize("mode", [1, 2])
def test_stop_speed_penalty_is_disabled_for_sit_and_lie(mode):
    args = _pivot_reward_inputs()
    args["cmd_mode"] = mode
    args["base_lin_vel"][0] = 0.10
    assert compute_rewards(**args)["tracking_lin_vel"] == 0.0


@pytest.mark.parametrize("head_scan_active", [False, True])
def test_planner_yaw_tracking_keeps_full_reward_near_obstacle(head_scan_active):
    args = _pivot_reward_inputs()
    reward = compute_rewards(**args, d_min=0.10, head_scan_active=head_scan_active)
    assert reward["tracking_ang_vel"] == pytest.approx(1.0 if head_scan_active else 0.10)


def test_gait_imitation_weight_and_fallback_are_point_four():
    from sim.env.env_config import MicroDuck8DoFConfig

    args = _pivot_reward_inputs()
    args["cmd_lin_vel"][0] = 0.20
    args["base_lin_vel"][0] = 0.15
    assert MicroDuck8DoFConfig().REWARD_WEIGHTS["gait_imitation"] == 0.40
    for weights in (None, {}):
        assert compute_rewards(**args, weights=weights)["gait_imitation"] == pytest.approx(0.40)


def test_tracking_ang_vel_weight_is_one_point_five():
    from sim.env.env_config import MicroDuck8DoFConfig

    assert MicroDuck8DoFConfig().REWARD_WEIGHTS["tracking_ang_vel"] == pytest.approx(1.5)


def test_straight_heading_override_applies_for_turning_commands_with_scalar_batch_parity():
    args = _pivot_reward_inputs()
    args.update(current_yaw=np.float32(0.30), target_yaw=np.float32(0.0), cmd_ang_vel=np.float32(0.30))
    expected = -2.0 * 0.30 ** 2

    scalar, scalar_terms = compute_rewards(**args, enforce_straight_heading=True, return_components=True)
    batch_args = {
        key: np.stack([value, value]) if isinstance(value, np.ndarray)
        else np.asarray([value, value], dtype=np.float32)
        for key, value in args.items()
    }
    batch, batch_terms = compute_rewards(
        **batch_args, enforce_straight_heading=True, return_components=True,
    )
    assert scalar["heading_penalty"] == pytest.approx(expected)
    assert scalar_terms["heading_penalty"] == pytest.approx(expected)
    np.testing.assert_allclose(batch["heading_penalty"], [expected, expected], atol=1e-6)
    np.testing.assert_allclose(batch_terms["heading_penalty"], [expected, expected], atol=1e-6)

    disabled = compute_rewards(**args, enforce_straight_heading=False)
    assert disabled["heading_penalty"] == pytest.approx(0.0)

    legacy_turn = compute_rewards(**args, enforce_straight_heading=None)
    assert legacy_turn["heading_penalty"] == pytest.approx(0.0)
    legacy_args = {**args, "cmd_ang_vel": np.float32(0.0)}
    legacy = compute_rewards(**legacy_args, enforce_straight_heading=None)
    assert legacy["heading_penalty"] == pytest.approx(expected)


def test_foot_flatness_float32_deadband_and_scalar_batch_contract():
    from sim.env.env_config import compute_foot_flatness_penalty

    tol = np.float32(0.035)
    above = np.nextafter(tol, np.float32(np.inf))
    pitches = np.array([[tol, -tol], [above, -above], [0.20, -0.20]], dtype=np.float32)
    contacts = np.array([[True, True], [True, True], [False, True]])
    batch = compute_foot_flatness_penalty(pitches, contacts)
    assert batch.shape == (3,) and batch.dtype == np.float32
    assert batch[0] == 0.0 and batch[1] > 0.0
    for pitch, contact, expected in zip(pitches, contacts, batch):
        scalar = compute_foot_flatness_penalty(pitch, contact)
        assert type(scalar) is float
        assert scalar == float(expected)
    heel = compute_foot_flatness_penalty(np.array([-0.20, 0.0]), [True, True])
    toe = compute_foot_flatness_penalty(np.array([0.20, 0.0]), [True, True])
    excess = np.float32(0.20) - tol
    expected_toe = excess + np.float32(3.0) * np.square(excess)
    assert toe == float(expected_toe)
    assert heel == float(np.float32(1.5) * expected_toe)
    swing = compute_foot_flatness_penalty(np.array([-0.20, 0.0]), [False, True])
    assert swing == float(np.float32(heel) * np.float32(0.20))


def test_runner_extracts_signed_foot_pitches_and_handles_invalid_gids():
    from types import SimpleNamespace
    from sim.env.run_parallel_sim import ParallelSimRunner

    runner = ParallelSimRunner.__new__(ParallelSimRunner)
    runner.num_envs = 2
    runner.model = SimpleNamespace(ngeom=2)
    runner.left_foot_gid, runner.right_foot_gid = 0, 1
    matrices = np.tile(np.eye(3), (2, 2, 1, 1))
    matrices[0, :, 2, 0] = [-np.sin(0.20), np.sin(0.30)]
    matrices[1, :, 2, 0] = [-1.000001, 1.000001]
    runner.datas = [SimpleNamespace(geom_xmat=mat.reshape(2, 9)) for mat in matrices]
    pitches = runner._extract_foot_pitches()
    assert pitches.shape == (2, 2) and pitches.dtype == np.float32
    np.testing.assert_array_equal(pitches, np.array([[0.20, -0.30], [np.pi / 2, -np.pi / 2]], dtype=np.float32))
    runner.left_foot_gid, runner.right_foot_gid = -1, 2
    np.testing.assert_array_equal(runner._extract_foot_pitches(), np.zeros((2, 2), dtype=np.float32))


@pytest.mark.parametrize("mode", [0, 1, 2])
@pytest.mark.parametrize("force_contact", [False, True])
def test_foot_flatness_reward_contact_mode_and_weight_contract(mode, force_contact):
    from sim.env.env_config import MicroDuck8DoFConfig, compute_foot_flatness_penalty

    args = _pivot_reward_inputs()
    args.update(foot_pitch=np.array([-0.20, 0.12], dtype=np.float32), cmd_mode=mode)
    args["foot_contact"] = np.array([1.0, 0.0], dtype=np.float32)
    if force_contact:
        args["foot_contact_forces"][..., 2] = [1.0, -np.nextafter(np.float32(1.0), np.float32(np.inf))]
        contacts = [False, True]
    else:
        args.pop("foot_contact_forces")
        contacts = [True, False]
    expected = compute_foot_flatness_penalty(args["foot_pitch"], contacts) if mode == 0 else 0.0
    assert MicroDuck8DoFConfig().REWARD_WEIGHTS["foot_flatness_penalty"] == -4.0
    for weights in (None, {}):
        scalar, terms = compute_rewards(**args, weights=weights, return_components=True)
        batch, batch_terms = compute_rewards(
            **{k: np.stack([v, v]) for k, v in args.items()}, weights=weights, return_components=True,
        )
        assert scalar["foot_flatness_penalty"] == expected
        assert terms["foot_flatness_penalty"] == -4.0 * expected
        np.testing.assert_array_equal(batch["foot_flatness_penalty"], np.float32(expected))
        np.testing.assert_array_equal(batch_terms["foot_flatness_penalty"], np.float32(-4.0 * expected))
        assert batch["foot_flatness_penalty"].dtype == np.float32
    args.pop("foot_pitch")
    assert compute_rewards(**args)["foot_flatness_penalty"] == 0.0


@pytest.mark.parametrize("with_actions", [False, True])
@pytest.mark.parametrize("with_head", [False, True])
def test_head_scan_action_centering_and_per_env_mask_parity(with_actions, with_head):
    args = _pivot_reward_inputs()
    args.update(d_min=np.float32(0.10), current_emotion=0)
    if with_actions:
        args["actions"] = np.array([0.4, -0.3, 0, 0, 0, 0, 0, 0], dtype=np.float32)
    if not with_head:
        args.pop("joint_pos")
    scan_mask = np.array([False, True, True, False])
    modes = np.array([0, 0, 1, 2])
    batch = compute_rewards(
        **{k: np.stack([v] * 4) for k, v in args.items()},
        head_scan_active=scan_mask, cmd_mode=modes,
    )
    for i, (scan, mode) in enumerate(zip(scan_mask, modes)):
        scalar = compute_rewards(**args, head_scan_active=bool(scan), cmd_mode=int(mode))
        for key in ("tracking_ang_vel", "emotion_tracking", "head_pos_penalty"):
            assert batch[key].dtype == np.float32
            assert batch[key][i] == np.float32(scalar[key])
        if scan:
            expected = np.float32(0.25) * (args["actions"][0] ** 2 + np.float32(2.0) * args["actions"][1] ** 2) if with_actions and mode == 0 else 0.0
            assert scalar["head_pos_penalty"] == pytest.approx(expected)
            assert scalar["emotion_tracking"] == 0.0
        elif with_head:
            head = args["joint_pos"][:2]
            assert scalar["head_pos_penalty"] == pytest.approx(head[0] ** 2 + 2.0 * head[1] ** 2)


@pytest.mark.parametrize("pivot", [False, True])
def test_curriculum_stair_reward_masks_preserve_scalar_behavior(pivot):
    args = _pivot_reward_inputs()
    args.update(root_x=np.float32(2.0), root_y=np.float32(0.60), root_z=np.float32(0.22),
                delta_root_x=np.float32(0.004), stair_start_x=1.60, stair_corridor_half_w=0.45,
                terrain_mode="curriculum")
    if not pivot:
        args["cmd_lin_vel"][0] = args["base_lin_vel"][0] = 0.20
    mask = np.array([True, False, True])
    batch_args = {k: np.stack([v] * 3) if isinstance(v, (np.ndarray, np.floating)) else v for k, v in args.items()}
    batch, terms = compute_rewards(**batch_args, curriculum_stairs_active=mask, return_components=True)
    scalar, scalar_terms = compute_rewards(**args, curriculum_stairs_active=True, return_components=True)
    for key in ("w_centering", "stair_speed_match", "stage3_pivot_penalty", "stair_ascent"):
        np.testing.assert_array_equal(terms[key][[0, 2]], np.float32(scalar_terms[key]))
        assert terms[key][1] == 0.0
    assert scalar_terms["w_centering"] < 0.0 and scalar["stair_ascent"] > 0.0
    assert scalar_terms["stage3_pivot_penalty"] < 0.0 if pivot else scalar["stair_speed_match"] > 0.0


def test_foot_flatness_penalty_scales_with_upright_on_severe_tilt():
    from sim.env.env_config import compute_foot_flatness_penalty

    theta = np.deg2rad(np.float32(65.0))
    proj_grav = np.array([np.sin(theta), np.float32(0.0), -np.cos(theta)], dtype=np.float32)
    args = _pivot_reward_inputs()
    args.update(proj_gravity=proj_grav, foot_pitch=np.array([-0.25, -0.25], dtype=np.float32))
    raw_flatness = compute_foot_flatness_penalty(args["foot_pitch"], [False, True])
    scalar = compute_rewards(**args)
    batch = compute_rewards(**{k: np.stack([v, v]) for k, v in args.items()})
    expected = np.float32(raw_flatness) * np.float32(scalar["upright"])
    assert scalar["foot_flatness_penalty"] == pytest.approx(float(expected), abs=1e-6)
    assert scalar["foot_flatness_penalty"] < raw_flatness * 0.02
    np.testing.assert_allclose(batch["foot_flatness_penalty"], expected, atol=1e-6)


