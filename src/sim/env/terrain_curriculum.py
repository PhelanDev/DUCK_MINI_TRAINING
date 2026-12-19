"""Terrain and Obstacle Curriculum Manager for MicroDuck 8-DOF.

Controls progression across 4 completely separate dedicated stage maps:
- Stage 0 [Map 0]: Flat High-Step Arena (0 pillars, 0 stairs) -> learn brisk walking & crisp foot lift.
- Stage 1 [Map 1]: Dedicated Staircase (0 pillars, +8mm/step stairs starting at X=0.66m) -> master stair climbing.
- Stage 2 [Map 2]: 16-Pillar LiDAR Slalom Forest (0.56m tall pillars, 0 stairs) -> active ToF avoidance.
- Stage 3 [Map 3]: Full Gauntlet (8 front slalom pillars in X=0.58..1.34m -> high +12mm/step stairs at X=1.71m).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import mujoco
import numpy as np


# Baseline XML positions of all 16 slalom pillars (height 0.56m: top >= 0.56m > 0.3335m brow head_tof)
_BASE_PILLAR_POS: Dict[str, Tuple[float, float, float]] = {
    "pillar_l1_left": (0.68, 0.42, 0.28),
    "pillar_l1_right": (0.68, -0.42, 0.28),
    "pillar_l2_center": (1.12, 0.10, 0.28),
    "pillar_l2_left": (1.12, 0.85, 0.28),
    "pillar_l2_right": (1.12, -0.78, 0.28),
    "pillar_l3_left": (1.56, 0.36, 0.28),
    "pillar_l3_right": (1.56, -0.36, 0.28),
    "pillar_l4_center": (2.02, -0.10, 0.28),
    "pillar_l4_left": (2.02, 0.82, 0.28),
    "pillar_l4_right": (2.02, -0.82, 0.28),
    "pillar_l5_left": (2.50, 0.38, 0.28),
    "pillar_l5_right": (2.50, -0.38, 0.28),
    "pillar_l6_center": (3.00, 0.12, 0.28),
    "pillar_l6_left": (3.00, 0.82, 0.28),
    "pillar_l6_right": (3.00, -0.78, 0.28),
    "pillar_back": (-0.90, 0.0, 0.28),
}

ALL_PILLAR_NAMES: Tuple[str, ...] = tuple(_BASE_PILLAR_POS.keys())
FRONT_SLALOM_PILLARS: Tuple[str, ...] = (
    "pillar_l1_left",
    "pillar_l1_right",
    "pillar_l2_center",
    "pillar_l2_left",
    "pillar_l2_right",
    "pillar_l3_left",
    "pillar_l3_right",
    "pillar_back",
)

# Progressive Stage 3 riser heights in meters, ending at the default height.
STAGE3_SUBCURRICULUM_HEIGHTS: Tuple[float, ...] = (0.004, 0.006, 0.008, 0.010)

# A leading sole reaches the first riser about 14cm before the trunk does.
STAGE3_STAIR_APPROACH_LEAD_M = 0.15
STAGE3_CLIMB_SPAWN_GEOMS = ("stair_step_1", "stair_step_2")
# Both soles stay on the floor; the next swing must negotiate the first riser.
STAGE3_TRANSFER_SPAWN_LEAD_M = (0.12, 0.16)

_BASE_STAIR_X: Dict[str, float] = {
    "stair_step_1": 1.51,
    "stair_step_2": 1.73,
    "stair_step_3": 1.95,
    "stair_platform": 2.24,
    "stair_dn_1": 2.53,
    "stair_dn_2": 2.75,
    "floor_exit": 3.26,
}

_STAIR_MULTIPLIERS: Dict[str, int] = {
    "stair_step_1": 1,
    "stair_step_2": 2,
    "stair_step_3": 3,
    "stair_platform": 3,
    "stair_dn_1": 2,
    "stair_dn_2": 1,
}


@dataclass(frozen=True)
class Stage:
    stage_id: int
    pillar_scale: float
    stair_step_h: float
    description: str
    stair_x_offset: float = 0.0
    active_pillars: Tuple[str, ...] = ()
    map_name: str = ""
    goal_x: float = 2.00
    goal_y: float = 0.0
    goal_half_x: float = 0.25
    goal_half_y: float = 0.35
    track_min_x: float = -0.50
    track_max_x: float = 2.60
    corridor_half_y: float = 0.50
    max_episode_steps: int = 750


STAGES: List[Stage] = [
    Stage(
        stage_id=0,
        pillar_scale=0.0,
        stair_step_h=-0.020,
        description="Stage 0 [Map 0]: Flat high-step arena (0 pillars, 0 stairs)",
        stair_x_offset=0.0,
        active_pillars=(),
        map_name="map0_flat",
        goal_x=2.00, goal_y=0.0, goal_half_x=0.25, goal_half_y=0.35,
        track_min_x=-0.50, track_max_x=2.60, corridor_half_y=0.50,
        max_episode_steps=750,
    ),
    Stage(
        stage_id=1,
        pillar_scale=0.0,
        stair_step_h=0.006,
        description="Stage 1 [Map 1]: Dedicated staircase (+6mm/step, +18mm landing, 22cm treads, 0 pillars)",
        stair_x_offset=-0.80,
        active_pillars=(),
        map_name="map1_stairs",
        goal_x=2.60, goal_y=0.0, goal_half_x=0.25, goal_half_y=0.35,
        track_min_x=-0.50, track_max_x=3.10, corridor_half_y=0.50,
        max_episode_steps=900,
    ),
    Stage(
        stage_id=2,
        pillar_scale=1.05,
        stair_step_h=-0.020,
        description="Stage 2 [Map 2]: 16-pillar LiDAR slalom forest (0.56m tall, 0 stairs)",
        stair_x_offset=0.0,
        active_pillars=ALL_PILLAR_NAMES,
        map_name="map2_slalom_16",
        goal_x=3.60, goal_y=0.0, goal_half_x=0.25, goal_half_y=0.45,
        track_min_x=-1.10, track_max_x=4.20, corridor_half_y=1.05,
        max_episode_steps=1500,
    ),
    Stage(
        stage_id=3,
        pillar_scale=0.86,
        stair_step_h=0.010,
        description="Stage 3 [Map 3]: Full gauntlet (8 slalom pillars -> +10mm/step high stairs)",
        stair_x_offset=0.30,
        active_pillars=FRONT_SLALOM_PILLARS,
        map_name="map3_gauntlet",
        goal_x=3.70, goal_y=0.0, goal_half_x=0.25, goal_half_y=0.35,
        track_min_x=-1.00, track_max_x=4.25, corridor_half_y=0.95,
        max_episode_steps=1200,
    ),
]


def get_stage_config(stage: int) -> Stage:
    """Resolve a stage using the same clamping as the terrain layout."""
    return STAGES[max(0, min(int(stage), len(STAGES) - 1))]


def stage_goal_xy(stage: int) -> Tuple[float, float]:
    cfg = get_stage_config(stage)
    return cfg.goal_x, cfg.goal_y


def stage_max_episode_steps(stage: int, terrain_mode: str = "curriculum") -> int:
    return get_stage_config(stage).max_episode_steps if terrain_mode == "curriculum" else 500


def is_in_goal_zone(x, y, stage_cfg: Stage) -> Union[bool, np.ndarray]:
    """Check the inclusive goal rectangle for scalar or broadcastable coordinates."""
    inside = ((np.abs(np.asarray(x) - stage_cfg.goal_x) <= stage_cfg.goal_half_x)
              & (np.abs(np.asarray(y) - stage_cfg.goal_y) <= stage_cfg.goal_half_y))
    return bool(inside) if inside.ndim == 0 else inside


def check_stage_out_of_bounds(
    x, y, stage_cfg: Stage, *,
    stair_min_x: Optional[float] = None,
    stair_max_x: Optional[float] = None,
    stair_half_w: Optional[float] = None,
) -> Tuple[Union[bool, np.ndarray], Union[bool, np.ndarray]]:
    """Return disjoint stair-edge and track-corridor failures, scalar or batched."""
    x_arr, y_arr = np.broadcast_arrays(np.asarray(x), np.asarray(y))
    x_oob = (x_arr < stage_cfg.track_min_x) | (x_arr > stage_cfg.track_max_x)
    edge_oob = np.zeros(x_arr.shape, dtype=bool)
    if (stage_cfg.stair_step_h > 0.0 and stair_min_x is not None
            and stair_max_x is not None and stair_half_w is not None):
        in_stair_x = (x_arr >= stair_min_x) & (x_arr <= stair_max_x)
        edge_oob = in_stair_x & (np.abs(y_arr) > stair_half_w + 0.04)
    if stage_cfg.stage_id == 3 and stair_min_x is not None and stair_max_x is not None:
        corridor_oob = (x_oob
                        | ((x_arr < stair_min_x) & (np.abs(y_arr) > stage_cfg.corridor_half_y))
                        | ((x_arr > stair_max_x) & (np.abs(y_arr) > 0.55)))
    else:
        corridor_oob = (np.abs(y_arr) > stage_cfg.corridor_half_y) | x_oob
    corridor_oob = corridor_oob & ~edge_oob
    if x_arr.ndim == 0:
        return bool(edge_oob), bool(corridor_oob)
    return edge_oob, corridor_oob


def _apply_stairs_layout(model: mujoco.MjModel, step_h: float, x_offset: float) -> None:
    """Position staircase geoms horizontally and vertically in place."""
    for s_name, base_x in _BASE_STAIR_X.items():
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, s_name)
        if gid == -1:
            continue
        model.geom_pos[gid, 0] = float(base_x + x_offset)
        half_z = float(model.geom_size[gid, 2])
        if step_h <= 0.0:
            model.geom_pos[gid, 2] = -half_z - 0.01
        elif s_name in _STAIR_MULTIPLIERS:
            top_z = _STAIR_MULTIPLIERS[s_name] * float(step_h)
            model.geom_pos[gid, 2] = top_z - half_z
        else:
            # Flush landing pad right after step-down steps
            model.geom_pos[gid, 2] = 0.005 - half_z


def apply_stage(
    model: mujoco.MjModel, stage: int, *, stair_step_h: Optional[float] = None,
) -> None:
    """Apply an idempotent stage layout, optionally overriding Stage 3 riser height.

    The override must be finite and positive, in meters. Omitting it restores
    the stage's configured height (0.010 m for Stage 3) without mutating STAGES.
    """
    stage_idx = max(0, min(int(stage), len(STAGES) - 1))
    cfg = get_stage_config(stage)
    step_h = cfg.stair_step_h
    if stair_step_h is not None:
        if cfg.stage_id != 3:
            raise ValueError("stair_step_h override is only supported for Stage 3")
        step_h = float(stair_step_h)
        if not np.isfinite(step_h) or step_h <= 0.0:
            raise ValueError("stair_step_h must be finite and positive")
    active_set = set(cfg.active_pillars) if cfg.pillar_scale > 0.0 else set()

    for name, base_pos in _BASE_PILLAR_POS.items():
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid == -1:
            continue
        if name in active_set:
            model.geom_pos[gid, 0] = base_pos[0] * cfg.pillar_scale
            py_val = base_pos[1] * cfg.pillar_scale
            if stage_idx == 3 and name == "pillar_l3_left":
                py_val = max(py_val, 0.36)
            elif stage_idx == 3 and name == "pillar_l3_right":
                py_val = min(py_val, -0.36)
            model.geom_pos[gid, 1] = py_val
            model.geom_pos[gid, 2] = base_pos[2]
        else:
            model.geom_pos[gid, 2] = -0.60

    _apply_stairs_layout(model, step_h=step_h, x_offset=cfg.stair_x_offset)

    z_top = 0.005 if step_h > 0.0 else 0.0
    arch_y = min(1.12, max(cfg.goal_half_y + 0.08, cfg.corridor_half_y))
    lane_x = 0.5 * (cfg.track_min_x + cfg.track_max_x)
    lane_half_x = 0.5 * (cfg.track_max_x - cfg.track_min_x)
    visuals = {
        "arena_goal_pad": ((cfg.goal_x, cfg.goal_y, z_top + 0.001),
                           (cfg.goal_half_x, cfg.goal_half_y, 0.001)),
        "arena_goal_left": ((cfg.goal_x + cfg.goal_half_x, arch_y, 1.05), (0.04, 0.04, 1.05)),
        "arena_goal_right": ((cfg.goal_x + cfg.goal_half_x, -arch_y, 1.05), (0.04, 0.04, 1.05)),
        "arena_goal_top": ((cfg.goal_x + cfg.goal_half_x, 0.0, 2.08), (0.05, arch_y + 0.04, 0.07)),
        "arena_lane_left": ((lane_x, cfg.corridor_half_y, 0.001), (lane_half_x, 0.025, 0.001)),
        "arena_lane_right": ((lane_x, -cfg.corridor_half_y, 0.001), (lane_half_x, 0.025, 0.001)),
    }
    for name, (pos, size) in visuals.items():
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid != -1:
            model.geom_pos[gid] = pos
            model.geom_size[gid] = size


def submerge_pillars(model: mujoco.MjModel) -> None:
    """Submerge all slalom pillars below the floor so blind walking/stairs stay unobstructed."""
    for name in _BASE_PILLAR_POS:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid != -1:
            model.geom_pos[gid, 2] = -0.60


def randomize_pillars(
    model: mujoco.MjModel,
    stage: int,
    rng: np.random.Generator,
    density_rho: float = 1.0,
    jitter_xy: float = 0.06,
    min_spawn_dist: float = 0.30,
    min_gap_width: float = 0.22,
) -> List[str]:
    """Randomize active slalom pillars for the current stage map while keeping safe clearances."""
    apply_stage(model, stage)
    stage_idx = max(0, min(int(stage), len(STAGES) - 1))
    cfg = STAGES[stage_idx]
    available = [
        name for name in cfg.active_pillars
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) != -1
    ]
    if cfg.pillar_scale <= 0.0 or not available or density_rho <= 0.0:
        return available

    corridor_y_lim = 1.05
    n_keep = max(1, int(np.ceil(np.clip(density_rho, 0.0, 1.0) * len(available))))
    selected_indices = rng.choice(len(available), size=n_keep, replace=False)
    active_set = {available[i] for i in selected_indices}
    active_pillars = [name for name in available if name in active_set]

    for name in available:
        if name not in active_set:
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            model.geom_pos[gid, 2] = -0.60

    for name in active_pillars:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        r = float(model.geom_size[gid, 0])
        jitter = rng.uniform(-jitter_xy, jitter_xy, size=2)
        px = float(model.geom_pos[gid, 0] + jitter[0])
        py = float(np.clip(model.geom_pos[gid, 1] + jitter[1], -corridor_y_lim, corridor_y_lim))

        req_dist = min_spawn_dist + r
        dist = float(np.hypot(px, py))
        if dist < req_dist:
            if dist < 1e-6:
                px, py = req_dist, 0.0
            else:
                scale = req_dist / dist
                px *= scale
                py = float(np.clip(py * scale, -corridor_y_lim, corridor_y_lim))
                rem_sq = req_dist**2 - py**2
                if rem_sq > 0.0:
                    px = (1.0 if px >= 0 else -1.0) * float(np.sqrt(rem_sq))

        model.geom_pos[gid, 0] = px
        model.geom_pos[gid, 1] = py

    pairs = [
        ("pillar_l1_left", "pillar_l1_right"),
        ("pillar_l2_left", "pillar_l2_right"),
        ("pillar_l3_left", "pillar_l3_right"),
        ("pillar_l4_left", "pillar_l4_right"),
        ("pillar_l5_left", "pillar_l5_right"),
        ("pillar_l6_left", "pillar_l6_right"),
    ]
    for left_name, right_name in pairs:
        if left_name in active_set and right_name in active_set:
            gid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, left_name)
            gid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, right_name)
            r_l = float(model.geom_size[gid_l, 0])
            r_r = float(model.geom_size[gid_r, 0])
            target_dist = min(2.0 * corridor_y_lim, min_gap_width + r_l + r_r)
            py_l = float(model.geom_pos[gid_l, 1])
            py_r = float(model.geom_pos[gid_r, 1])
            if py_l - py_r < target_dist:
                half_t = target_dist / 2.0
                center_y = float(np.clip((py_l + py_r) / 2.0, -corridor_y_lim + half_t, corridor_y_lim - half_t))
                py_l, py_r = center_y + half_t, center_y - half_t
                model.geom_pos[gid_l, 1] = py_l
                model.geom_pos[gid_r, 1] = py_r
                for gid, py_val in ((gid_l, py_l), (gid_r, py_r)):
                    req = min_spawn_dist + float(model.geom_size[gid, 0])
                    px_val = float(model.geom_pos[gid, 0])
                    if np.hypot(px_val, py_val) < req:
                        rem_sq = req**2 - py_val**2
                        if rem_sq > 0.0:
                            model.geom_pos[gid, 0] = (1.0 if px_val >= 0 else -1.0) * float(np.sqrt(rem_sq))

    if stage_idx == 3:
        min_l3_abs_y = 0.36
        if "pillar_l3_left" in active_set:
            gid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l3_left")
            r_l = float(model.geom_size[gid_l, 0])
            py_l = float(model.geom_pos[gid_l, 1])
            py_l_new = min(corridor_y_lim, max(py_l, min_l3_abs_y))
            model.geom_pos[gid_l, 1] = py_l_new
            if py_l_new != py_l:
                req = min_spawn_dist + r_l
                px_val = float(model.geom_pos[gid_l, 0])
                if np.hypot(px_val, py_l_new) < req:
                    rem_sq = req**2 - py_l_new**2
                    if rem_sq > 0.0:
                        model.geom_pos[gid_l, 0] = (1.0 if px_val >= 0 else -1.0) * float(np.sqrt(rem_sq))

        if "pillar_l3_right" in active_set:
            gid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l3_right")
            r_r = float(model.geom_size[gid_r, 0])
            py_r = float(model.geom_pos[gid_r, 1])
            py_r_new = max(-corridor_y_lim, min(py_r, -min_l3_abs_y))
            model.geom_pos[gid_r, 1] = py_r_new
            if py_r_new != py_r:
                req = min_spawn_dist + r_r
                px_val = float(model.geom_pos[gid_r, 0])
                if np.hypot(px_val, py_r_new) < req:
                    rem_sq = req**2 - py_r_new**2
                    if rem_sq > 0.0:
                        model.geom_pos[gid_r, 0] = (1.0 if px_val >= 0 else -1.0) * float(np.sqrt(rem_sq))

    if "pillar_l2_center" in active_set:
        gid_c = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l2_center")
        py_c = float(model.geom_pos[gid_c, 1])
        r_c = float(model.geom_size[gid_c, 0])

        if "pillar_l3_left" in active_set:
            gid_l = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l3_left")
            r_l = float(model.geom_size[gid_l, 0])
            py_l = float(model.geom_pos[gid_l, 1])
            py_l_new = min(corridor_y_lim, max(py_l, py_c + 0.12 + r_c + r_l))
            model.geom_pos[gid_l, 1] = py_l_new
            if py_l_new != py_l:
                req = min_spawn_dist + r_l
                px_val = float(model.geom_pos[gid_l, 0])
                if np.hypot(px_val, py_l_new) < req:
                    rem_sq = req**2 - py_l_new**2
                    if rem_sq > 0.0:
                        model.geom_pos[gid_l, 0] = (1.0 if px_val >= 0 else -1.0) * float(np.sqrt(rem_sq))

        if "pillar_l3_right" in active_set:
            gid_r = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pillar_l3_right")
            r_r = float(model.geom_size[gid_r, 0])
            py_r = float(model.geom_pos[gid_r, 1])
            py_r_new = max(-corridor_y_lim, min(py_r, py_c - (0.12 + r_c + r_r)))
            model.geom_pos[gid_r, 1] = py_r_new
            if py_r_new != py_r:
                req = min_spawn_dist + r_r
                px_val = float(model.geom_pos[gid_r, 0])
                if np.hypot(px_val, py_r_new) < req:
                    rem_sq = req**2 - py_r_new**2
                    if rem_sq > 0.0:
                        model.geom_pos[gid_r, 0] = (1.0 if px_val >= 0 else -1.0) * float(np.sqrt(rem_sq))

    # Apply the radius margin after all gap and spawn-clearance adjustments.
    for name in active_pillars:
        gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        radius = float(model.geom_size[gid, 0])
        y_lim = min(corridor_y_lim, 1.20 - radius - 0.02)
        model.geom_pos[gid, 1] = np.clip(model.geom_pos[gid, 1], -y_lim, y_lim)
        model.geom_pos[gid, 0] = max(float(model.geom_pos[gid, 0]), -1.20 + radius + 0.02)
    return active_pillars


STAGE_MIN_DISTANCE_X: Dict[int, float] = {
    0: 1.75,
    1: 2.35,
    2: 3.35,
    3: 3.45,
}


def next_stage(
    stage: int,
    ep_len_mean: float,
    rew_lin_vel_ratio: float = 0.0,
    hold_count: int = 0,
    hold_iters: int = 6,
    rew_vx_ratio: Optional[float] = None,
    mean_distance_x: float = 0.0,
    min_distance_x: float = 0.8,
    success_rate: float = 1.0,
    min_success_rate: float = 0.70,
    mean_distance_y: float = 0.0,
    max_lateral_drift_y: float = 0.25,
    mean_swing_clearance: Optional[float] = None,
    min_swing_clearance: float = 0.014,
) -> Tuple[int, int]:
    """Evaluate whether curriculum should advance after `hold_iters` (default 6) consecutive passes."""
    if rew_vx_ratio is not None:
        rew_lin_vel_ratio = rew_vx_ratio
    if stage >= len(STAGES) - 1:
        return stage, hold_count

    if min_distance_x == 0.8:
        stage_target_dist = STAGE_MIN_DISTANCE_X.get(stage, STAGE_MIN_DISTANCE_X[max(STAGE_MIN_DISTANCE_X)])
    else:
        stage_target_dist = min_distance_x

    dist_met = (mean_distance_x >= stage_target_dist)
    success_met = (success_rate >= min_success_rate)
    lateral_met = (abs(float(mean_distance_y)) < float(max_lateral_drift_y))
    clearance_met = True if mean_swing_clearance is None else (float(mean_swing_clearance) >= float(min_swing_clearance))

    min_ep = 200.0
    condition_met = (ep_len_mean >= min_ep) and dist_met and success_met and lateral_met and clearance_met

    if condition_met:
        new_hold = hold_count + 1
        if new_hold >= hold_iters:
            return stage + 1, 0
        return stage, new_hold
    return stage, 0


_STAIR_ONLY_H: Dict[int, Tuple[float, float]] = {
    0: (-0.020, 0.0),
    1: (0.006, -0.80),
    2: (0.008, -0.80),
    3: (0.010, -0.80),
}


def apply_stair_stage(model: mujoco.MjModel, stage: int) -> None:
    """Apply stair-only curriculum elevation while submerging all 16 slalom pillars."""
    submerge_pillars(model)
    stage_idx = max(0, min(int(stage), len(_STAIR_ONLY_H) - 1))
    step_h, x_offset = _STAIR_ONLY_H[stage_idx]
    _apply_stairs_layout(model, step_h=step_h, x_offset=x_offset)


def next_stair_stage(
    stage: int,
    ep_len_mean: float,
    rew_vx_ratio: Optional[float] = None,
    hold_count: int = 0,
    hold_iters: int = 6,
    rew_lin_vel_ratio: Optional[float] = None,
    mean_distance_x: float = 0.0,
    min_distance_x: float = 0.8,
    success_rate: float = 1.0,
    min_success_rate: float = 0.70,
    mean_distance_y: float = 0.0,
    max_lateral_drift_y: float = 0.25,
    mean_swing_clearance: Optional[float] = None,
    min_swing_clearance: float = 0.014,
) -> Tuple[int, int]:
    """Progression evaluator for stair curriculum supporting rew_vx_ratio & foot clearance gating."""
    if stage < len(STAGES) - 1 and float(ep_len_mean) < (400.0 if stage == 0 else 420.0):
        return stage, 0
    vel_ratio = (
        rew_vx_ratio
        if rew_vx_ratio is not None
        else (rew_lin_vel_ratio if rew_lin_vel_ratio is not None else 0.0)
    )
    return next_stage(
        stage=stage,
        ep_len_mean=ep_len_mean,
        rew_lin_vel_ratio=vel_ratio,
        hold_count=hold_count,
        hold_iters=hold_iters,
        mean_distance_x=mean_distance_x,
        min_distance_x=min_distance_x,
        success_rate=success_rate,
        min_success_rate=min_success_rate,
        mean_distance_y=mean_distance_y,
        max_lateral_drift_y=max_lateral_drift_y,
        mean_swing_clearance=mean_swing_clearance,
        min_swing_clearance=min_swing_clearance,
    )


@dataclass(frozen=True)
class StairStage:
    stage_id: int
    step_height: float
    stair_width: float
    description: str


STAIR_STAGES: List[StairStage] = [
    StairStage(
        stage_id=i,
        step_height=max(0.0, _STAIR_ONLY_H[i][0]),
        stair_width=0.900,
        description=(
            "Stair Stage 0: Flat floor (submerged stairs)"
            if i == 0
            else f"Stair Stage {i}: Dedicated stairs (+{int(_STAIR_ONLY_H[i][0] * 1000)}mm/step, +{int(_STAIR_ONLY_H[i][0] * 3000)}mm landing)"
        ),
    )
    for i in range(4)
]
