import numpy as np
import pytest

from sim.behaviors.nav_planner import apply_stage3_lane_command


STAIR_MIN_X = 1.75
STAIR_HALF_W = 0.45
LANE_PARAMS = dict(stair_min_x=STAIR_MIN_X, stair_half_w=STAIR_HALF_W, max_wz=0.55)


@pytest.mark.parametrize("x", [0.90, 1.20, 1.50])
@pytest.mark.parametrize("side", [-1, 1])
def test_stage3_centers_lane_before_stair_entry(x, side):
    command = np.array([0.20, 0.0, 0.0], dtype=np.float32)
    result = apply_stage3_lane_command(
        command, np.array([x, side * 0.42]), yaw=0.0, **LANE_PARAMS
    )

    assert x < STAIR_MIN_X
    assert side * result[2] < 0.0
    assert 0.0 < result[0] <= command[0]


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(
    "yaw,vy",
    [(0.0, 0.0), (0.35, 0.0), (-0.15, 0.0), (-0.25, 0.06)],
    ids=["parallel", "outward", "inward-high-error", "inward-outward-drift"],
)
def test_stage3_forward_speed_decreases_toward_lane_edge(side, yaw, vy):
    command = np.array([0.20, side * vy, 0.0], dtype=np.float32)
    offsets = [0.37, STAIR_HALF_W - 0.06, 0.40, 0.42, 0.44, STAIR_HALF_W, 0.47]
    speeds = np.array([
        apply_stage3_lane_command(
            command, np.array([1.50, side * offset]), side * yaw, **LANE_PARAMS
        )[0]
        for offset in offsets
    ])

    assert speeds[0] == pytest.approx(command[0])
    assert np.all(np.diff(speeds) <= 0.0)
    assert np.all(np.diff(speeds[1:-1]) < 0.0)
    assert 0.0 < speeds[-1] < command[0]
    assert speeds[-1] == pytest.approx(speeds[-2])


@pytest.mark.parametrize("x", [0.90, 1.50, 2.0])
@pytest.mark.parametrize(
    "values,y,yaw",
    [
        ([0.20, 0.04, 0.10], 0.0, 0.0),
        ([0.0, 0.0, 0.0], 0.44, -0.25),
        ([0.0, 0.0, 0.0], -0.44, 0.25),
    ],
    ids=["centerline", "stopped-left", "stopped-right"],
)
def test_stage3_preserves_centerline_and_zero_commands(x, values, y, yaw):
    command = np.array(values, dtype=np.float32)
    original = command.copy()
    result = apply_stage3_lane_command(
        command, np.array([x, y]), yaw, **LANE_PARAMS
    )

    np.testing.assert_array_equal(result, original)
    np.testing.assert_array_equal(command, original)
