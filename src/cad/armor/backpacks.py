"""Variant housings with integrated twin turbine nozzles, vents and I/O windows."""

from build123d import Axis, Box, Plane, Pos, Rot
import numpy as np

from ..geometry import box, cylinder, ring, rounded_box
from ..params import ARMOR_WALL, M3_CLEAR, M3_INSERT, M3_INSERT_DEPTH
from ..skeleton.electronics import TRAY_MOUNTS
from .panels import cover, shell


DEPTH = {'rpi5': 38, 'pizero2w': 29, 'dual_esp32s3': 29}
WIDTH = {'rpi5': 120, 'pizero2w': 110, 'dual_esp32s3': 110}
POST_HEIGHT = 6.0
LID_GAP = 0.30
BACKPACK_BOLTS_TRUNK = ((-34.0, 21.0), (34.0, 21.0), (-18.5, -36.5), (18.5, -36.5))


def _chamfer_cutter(normal, origin):
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    return Plane(origin=tuple(origin), z_dir=tuple(n)) * Pos(0, 0, 120) * Box(260, 260, 240)


def lid_mounts(variant):
    return tuple((x, y) for x in (-47.5, 47.5)
                 for y in (-WIDTH[variant] / 2 + 7, WIDTH[variant] / 2 - 7))


def module_frames(variant):
    housing = Pos(-60 - DEPTH[variant] / 2, 0, -12) * Rot(0, -90, 0)
    floor = -DEPTH[variant] / 2 + ARMOR_WALL
    sled = housing * Pos(0, 0, floor + POST_HEIGHT)
    hatch = housing * Pos(0, 0, DEPTH[variant] / 2 + LID_GAP + 1.1)
    return housing, sled, hatch


def backpack(variant):
    depth = DEPTH[variant]
    width = WIDTH[variant]
    wall = 2.06
    collar = 8.0  # Extends forward to X_trunk=-52.00 mm flush against trunk_front with 0.00 mm seam.
    # Sealed octagonal dorsal pack with closed front bulkhead wall (zero exposed PCB on overhanging wings).
    outer = Box(104, width, depth)
    inner = Box(104 - 2 * wall, width - 2 * wall, depth - 2 * wall)
    cham = 7.5 if depth > 35 else 6.0
    bevels = (
        ((0.707, 0.0, 0.707), (52.0 - cham / 2, 0.0, depth / 2 - cham / 2)),
        ((-0.707, 0.0, 0.707), (-52.0 + cham / 2, 0.0, depth / 2 - cham / 2)),
        ((0.0, 0.707, 0.707), (0.0, width / 2 - (cham - 2.0) / 2, depth / 2 - (cham - 2.0) / 2)),
        ((0.0, -0.707, 0.707), (0.0, -width / 2 + (cham - 2.0) / 2, depth / 2 - (cham - 2.0) / 2)),
    )
    for n, orig in bevels:
        outer -= _chamfer_cutter(n, orig)
        ni = np.asarray(n) / np.linalg.norm(n)
        inner -= _chamfer_cutter(n, np.asarray(orig) - wall * ni)
    # Corner octagons keep sharp sleek dorsal profile while clearing internal sled corners cleanly.
    for sx in (-1, 1):
        for sy in (-1, 1):
            c_orig = (sx * (52.0 - 2.6), sy * (width / 2 - 2.6), 0.0)
            cn = (sx * 0.707, sy * 0.707, 0.0)
            outer -= _chamfer_cutter(cn, c_orig)
            inner -= _chamfer_cutter(cn, np.asarray(c_orig) - wall * np.asarray(cn))
    housing = (outer - inner).clean()

    # Contoured dual-tier flush torso-mating collar: cavity stops cleanly at z_loc=-depth/2, preserving solid front bulkhead.
    col_cz = -depth / 2 - (collar - 1.0) / 2
    col_len = collar + 1.0
    col_outer = rounded_box((60.5, 97.0, col_len), 4.5, (15.75, 0, col_cz), Axis.Z)
    # Match trunk_front rear shoulder bevels (0.907*(Z-4) + 0.42*|Y| <= 38.8) so collar sits flush with zero protruding ears.
    for sy in (-1, 1):
        col_outer -= _chamfer_cutter((0.907, sy * 0.42, 0.0), (36.3, sy * 48.5, col_cz))
    col_inner = rounded_box((60.5 - 2 * wall, 97.0 - 2 * wall, collar + 2.0), 2.44,
                            (15.75, 0, -depth / 2 - collar / 2 - 1.0), Axis.Z)
    for sy in (-1, 1):
        ni = np.array([0.907, sy * 0.42, 0.0])
        ni = ni / np.linalg.norm(ni)
        orig_in = np.array([36.3, sy * 48.5, col_cz]) - wall * ni
        col_inner -= _chamfer_cutter(ni, orig_in)

    # Lower spine collar wrapping fused belly bay rear (Z=-48..-22.5, Y=±27).
    low_outer = rounded_box((30.0, 54.6, col_len), 4.5, (-24.25, 0, col_cz), Axis.Z)
    low_inner = rounded_box((25.82, 50.32, collar + 2.0), 2.4, (-24.25, 0, -depth / 2 - collar / 2 - 1.0), Axis.Z)
    spine_bridge = rounded_box((14.0, 50.32, collar + 2.0), 2.4, (-11.5, 0, -depth / 2 - collar / 2 - 1.0), Axis.Z)
    ext_env = (outer + col_outer + low_outer).clean()
    housing = (housing + col_outer + low_outer - col_inner - low_inner - spine_bridge).clean()

    # 4 filleted internal compression lugs anchoring M3x12 torso bolts across collar and front bulkhead.
    lugs = None
    for y_b, z_b in BACKPACK_BOLTS_TRUNK:
        x_loc = z_b + 12.0
        sy = 1 if y_b > 0 else -1
        lug = rounded_box((11.6, 24.0 if z_b > 0 else 18.0, collar + 2.6), 4.2,
                          (x_loc, sy * (40.5 if z_b > 0 else 21.8), -depth / 2 - (collar - 2.6) / 2), Axis.Z)
        lugs = lug if lugs is None else (lugs + lug)
    housing = (housing + (lugs & ext_env)).clean()

    floor = -depth / 2 + ARMOR_WALL
    for x, y in TRAY_MOUNTS:
        housing += cylinder(8.8, POST_HEIGHT + (ARMOR_WALL - wall), (x, y, -depth / 2 + wall))
        housing += rounded_box((8, 4.0, POST_HEIGHT), 1.5,
                               (48 if x > 0 else -48, y, floor + POST_HEIGHT / 2), Axis.Z)
    # Focused rear heatsink cooling stadium louvres + secondary rpi5 +Y vent slots to reduce dorsal overhang mass.
    slit_w = 4.90 if variant == 'rpi5' else 4.2
    slit_r = slit_w / 2.0 - 0.15
    rear_xs = (-31, -24, -17, -10, -3, 4, 11, 18, 25) if variant == 'rpi5' else (-31, -24, -17, -10, -3, 4, 11, 18)
    for x_slit in rear_xs:
        housing -= rounded_box((slit_w, 48.0 if variant == 'rpi5' else 50.0, 10.0), slit_r,
                               (x_slit, -18 if variant == 'rpi5' else 0, depth / 2), Axis.Z)
    if variant == 'rpi5':
        for x_slit in (-38, -31, -24, -17, -10, -3, 4, 11, 18, 25):
            housing -= rounded_box((slit_w, 46.0, 10.0), slit_r, (x_slit, 25.0, depth / 2), Axis.Z)
        housing -= rounded_box((slit_w, 48.0, 10.0), slit_r, (-38, -18.0, depth / 2), Axis.Z)
        # Open shielded torso-facing cooling window clearing lower lug at x_max=-18.7 and meeting neck portal cleanly.
        housing -= rounded_box((38.0, 76.0, 10.0), 5.0, (7.0, 0.0, -depth / 2), Axis.Z)
        housing -= rounded_box((72.0, 10.0, 18.0), 4.0, (-4.0, 59.0, 0.0), Axis.Y)
        housing -= rounded_box((10.0, 84.0, 18.0), 4.0, (-52.0, 0.0, 0.0), Axis.X)
    # Minimal wire portals: narrow center-spine head_harness channel behind neck + flush collar-only leg exits backed by solid wall.
    housing -= rounded_box((33.0, 18.0, collar + 5.8), 4.0, (38.0, 0, -depth / 2 - collar / 2 + 1.9), Axis.Z)
    for sy in (-1, 1):
        housing -= rounded_box((14.0, 12.0, collar + 0.4), 3.0, (-2.0, sy * 48.0, -depth / 2 - (collar + 0.4) / 2), Axis.Y)
    # Compact, low-profile Pi 4B prioritized I/O bays (also fits Pi 5) plus pizero2w & esp32s3 slots.
    if variant == 'rpi5':
        housing -= rounded_box((10.0, 42.0, 12.0), 2.5, (50.0, -15.5, 4.5), Axis.X)
        housing -= rounded_box((60.0, 10.0, 16.0), 2.5, (-6.0, -58.0, 0.0), Axis.Y)
    elif variant == 'pizero2w':
        housing -= rounded_box((43, 12, 7.0), 2.2, (0, -51, 0), Axis.Y)
        housing -= rounded_box((12, 22, 6.0), 2.0, (-49, 0, 0), Axis.X)
    else:
        housing -= rounded_box((12, 28, 8.0), 2.5, (49, 0, 0), Axis.X)
    # 5.6 mm deep insert pocket preserves >=2.6 mm solid PETG floor under TRAY_MOUNTS while clearing m3x8 tips.
    for x, y in TRAY_MOUNTS:
        housing -= cylinder(M3_INSERT, 5.6, (x, y, floor + POST_HEIGHT - 5.6))
    for y_b, z_b in BACKPACK_BOLTS_TRUNK:
        x_loc = z_b + 12.0
        housing -= cylinder(M3_CLEAR, collar + 6.0, (x_loc, y_b, -depth / 2 - collar - 1.0))
        housing -= cylinder(6.2, 5.5, (x_loc, y_b, -depth / 2 - 0.5))
    return housing.clean()


def backpack_hatch(variant):
    part = cover((101.5, WIDTH[variant] - 0.5, 2.2), holes=False)
    for x, y in lid_mounts(variant):
        part -= cylinder(M3_CLEAR, 5, (x, y, -2.5))
    for x in (-32, -16, 0, 16, 32):
        # Clear thruster nozzle collars around x=10, y=±28, r=8.3 while lengthening unobstructed slots for rpi5.
        w_y = 74.0 if (variant == 'rpi5' and x in (-32, -16, 32)) else 38.0
        part -= rounded_box((11.8 if variant == 'rpi5' else 9.0, w_y, 5), 3.5, (x, 0, 0), Axis.Z)
    for y in (-28, 28):
        part -= cylinder(16.6, 5, (10, y, -2.5))
    return part
