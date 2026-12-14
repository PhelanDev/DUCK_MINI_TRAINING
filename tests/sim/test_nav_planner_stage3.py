import numpy as np
import pytest

from sim.behaviors.nav_planner import apply_stage3_lane_command


STAIR_MIN_X = 1.75
STAIR_HALF_W = 0.45
LANE_PARAMS = dict(stair_min_x=STAIR_MIN_X, stair_half_w=STAIR_HALF_W, max_wz=0.55)


@pytest.mark.parametrize("x", [0.90, 0.95, 0.96, 1.20, 1.50])
@pytest.mark.parametrize("side", [-1, 1])
def test_stage3_centers_lane_before_stair_entry(x, side):
    command = np.array([0.20, 0.0, 0.0], dtype=np.float32)
    result = apply_stage3_lane_command(
        command, np.array([x, side * 0.42]), yaw=0.0, **LANE_PARAMS
    )

    # Centering starts 80 cm before the first riser. A parallel heading
    # needs a turn but does not need to shed forward speed.
    if x <= 0.95:
        np.testing.assert_array_equal(result, command)
    else:
        assert side * result[2] < 0.0
        assert result[0] == command[0]


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize(
    "yaw,vy",
    [(0.0, 0.0), (0.35, 0.0), (-0.15, 0.0), (-0.25, 0.06)],
    ids=["parallel", "outward", "inward-high-error", "inward-outward-drift"],
)
def test_stage3_only_outward_headings_slow_at_lane_edge(side, yaw, vy):
    command = np.array([0.20, side * vy, 0.0], dtype=np.float32)
    offsets = [0.37, STAIR_HALF_W - 0.06, 0.40, 0.42, 0.44, STAIR_HALF_W, 0.47]
    commands = np.array([
        apply_stage3_lane_command(
            command, np.array([1.50, side * offset]), side * yaw, **LANE_PARAMS
        )
        for offset in offsets
    ])
    np.testing.assert_array_equal(commands[:, 1], command[1])
    speeds = commands[:, 0]
    if yaw <= 0.0:
        np.testing.assert_array_equal(speeds, command[0])
        return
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
def test_stage3_can_align_in_place_without_injecting_translation(x, values, y, yaw):
    command = np.array(values, dtype=np.float32)
    original = command.copy()
    result = apply_stage3_lane_command(
        command, np.array([x, y]), yaw, **LANE_PARAMS
    )

    np.testing.assert_array_equal(result[:2], original[:2])
    if y == 0.0 or x <= 0.95:
        assert result[2] == original[2]
    else:
        assert y * result[2] < 0.0
    np.testing.assert_array_equal(command, original)
