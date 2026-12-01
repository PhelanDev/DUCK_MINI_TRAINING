"""Shared belly battery drawer, rigid IMU deck and power bracket."""

from build123d import Axis

from ..geometry import box, cylinder, ring, rounded_box
from ..params import M3_CLEAR, M3_INSERT
from .interfaces import insert_boss

BELLY_SCREW_X = -46.5


def torso_lower():
    """2.6+ mm PETG universal belly battery bay fused into trunk_front with flush X=-52.0 rear."""
    outer = rounded_box((90.5, 54.0, 31.8), 4.5, (1.15, 0.0, -36.9), Axis.Z)
    # Rear block strictly Z in [-49.8, -21.0] and X in [-52.0, -40.0] keeps rear face coplanar at X=-52.0.
    outer += box((12.0, 54.0, 28.8), (-46.0, 0.0, -35.4))
    for sy in (-1, 1):
        outer += rounded_box((8.5, 8.4, 30.0), 2.5, (-47.75, sy * 21.2, -10.0), Axis.Z)
    cavity = rounded_box((82.0, 48.9, 27.0), 1.6, (0.0, 0.0, -41.0), Axis.Z)
    part = outer - cavity
    part -= rounded_box((74.0, 42.0, 12.0), 5.0, (0.0, 0.0, -23.5), Axis.Z)
    for cx_win, lx_win in ((-24.0, 17.6), (0.0, 23.6), (24.0, 17.6)):
        part -= rounded_box((lx_win, 64.0, 12.4), 3.8, (cx_win, 0.0, -38.5), Axis.Y)
    part -= box((86.2, 60.0, 4.0), (-2.05, 0.0, -51.9))
    part -= rounded_box((3.2, 14.4, 4.0), 0.8, (40.3, 0.0, -48.3), Axis.X)
    part -= rounded_box((16.0, 13.8, 38.0), 2.5, (-47.5, 0.0, -37.0), Axis.X)
    for sign in (-1, 1):
        part -= cylinder(M3_INSERT, 6.2, (BELLY_SCREW_X, sign * 18.5, -50.0))
    return part.clean()


def battery_hatch():
    """2.55 mm PETG bottom belly hatch with rounded corners, front tongue, and twin rear M3 ears."""
    plate = rounded_box((82.2, 53.6, 2.55), 4.2, (-0.3, 0.0, -51.38), Axis.Z)
    plate += rounded_box((2.5, 13.0, 2.75), 0.8, (40.2, 0.0, -48.75), Axis.Z)
    for sign in (-1, 1):
        plate += rounded_box((11.2, 10.8, 2.55), 3.8, (-46.1, sign * 18.5, -51.38), Axis.Z)
    plate -= rounded_box((70.4, 39.8, 6.0), 5.5, (-0.3, 0.0, -51.38), Axis.Z)
    for sign in (-1, 1):
        plate -= cylinder(M3_CLEAR, 8.0, (BELLY_SCREW_X, sign * 18.5, -54.0))
    return plate.clean()


def torso_upper():
    part = box((100, 110, 2.8), (0, 0, -20.8))
    part -= box((64, 74, 8), (-3, 0, -20))
    for x in (-43, 43):
        for y in (-26, 26):
            part += insert_boss(x, y, -23, 40)
    part += box((25, 21, 2.8), (35, 0, -18))
    for y in (-5.5, 5.5):
        part += cylinder(1.8, 2, (35 - 7.5, y, -16.6))
    for y in (-42, 42):
        part += box((84, 2.8, 8), (0, y, -15.4))
    return part.clean()


def power_bracket():
    base = box((63, 26, 2.8), (0, 0, 1.4))
    base += ring(24.6, 19.0, 9, (19, 0, 2.8))
    for x in (-25, -5):
        base -= box((3.5, 20, 8), (x, 0, 2))
    return base.clean()


def wire_comb():
    comb = box((28, 8, 6), (0, 0, 3))
    for x in (-10, -5, 0, 5, 10):
        comb -= box((3, 10, 4), (x, 0, 5))
    return comb
