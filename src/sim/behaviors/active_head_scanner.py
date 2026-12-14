"""Active single-ToF head scanner building a 5-ray virtual obstacle sweep."""

import math
from typing import Optional, Tuple

import numpy as np

RAY_ANGLES_RAD: np.ndarray = np.array(
    [-math.pi / 6.0, -math.pi / 12.0, 0.0, math.pi / 12.0, math.pi / 6.0],
    dtype=np.float32,
)
_MAX_BIN_DELTA_RAD = math.radians(37.5)


def rangefinder_world_hit_kwargs(
    range_m: float,
    max_range_m: float,
    site_position: np.ndarray,
    site_rotation: np.ndarray,
    fallback_world_angle: float,
) -> dict:
    """Return shared scanner metadata for a MuJoCo rangefinder site reading."""
    position = np.asarray(site_position, dtype=np.float64).reshape(-1)
    if position.size < 3:
        raise ValueError("rangefinder site position must have at least three coordinates")
    rotation = np.asarray(site_rotation, dtype=np.float64).reshape(3, 3)
    direction = rotation[:, 2]
    horizontal = math.hypot(float(direction[0]), float(direction[1]))
    world_angle = (
        math.atan2(float(direction[1]), float(direction[0]))
        if horizontal > 1e-6 else float(fallback_world_angle)
    )
    distance = float(range_m)
    hit_world_xy = (
        (position[:3] + distance * direction)[:2]
        if math.isfinite(distance) and 0.0 <= distance < float(max_range_m)
        else None
    )
    return {
        "hit_world_xy": hit_world_xy,
        "ray_origin_xy": position[:2],
        "ray_world_angle": world_angle,
    }


class ActiveHeadScanner:
    """Projects a 1D brow ToF reading into a 5-sector horizontal memory buffer."""

    def __init__(
        self,
        ttl_s: float = 1.0,
        max_range_m: float = 2.0,
        floor_pitch_cutoff_rad: float = 0.35,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self.max_range_m = float(max_range_m)
        self.floor_pitch_cutoff_rad = float(floor_pitch_cutoff_rad)
        self._ranges = np.full(5, self.max_range_m, dtype=np.float32)
        self._timestamps: list[Optional[float]] = [None] * 5
        self._world_hits: list[Optional[np.ndarray]] = [None] * 5

    def reset(self) -> None:
        self._ranges.fill(self.max_range_m)
        self._timestamps = [None] * 5
        self._world_hits = [None] * 5

    def update(
        self,
        head_yaw_rad: float,
        head_pitch_rad: float,
        tof_range_m: float,
        now_s: float,
        pos_xy: Optional[np.ndarray] = None,
        yaw: Optional[float] = None,
        *,
        hit_world_xy: Optional[np.ndarray] = None,
        ray_origin_xy: Optional[np.ndarray] = None,
        ray_world_angle: Optional[float] = None,
    ) -> None:
        head_yaw = float(head_yaw_rad)
        pitch = float(head_pitch_rad)
        if not (math.isfinite(head_yaw) and math.isfinite(pitch)) or pitch > self.floor_pitch_cutoff_rad:
            return
        diffs = np.abs(RAY_ANGLES_RAD - head_yaw)
        idx = int(np.argmin(diffs))
        if float(diffs[idx]) > _MAX_BIN_DELTA_RAD:
            return

        rng = float(tof_range_m)
        if not math.isfinite(rng) or rng < 0.0 or rng >= self.max_range_m:
            projected = self.max_range_m
        else:
            projected = min(self.max_range_m, max(0.0, rng * math.cos(pitch)))
        if hit_world_xy is not None and projected < self.max_range_m:
            self._ranges[idx] = projected
            self._timestamps[idx] = float(now_s)
            self._world_hits[idx] = np.asarray(hit_world_xy, dtype=np.float64)[:2].copy()
        elif projected < self.max_range_m and pos_xy is not None and yaw is not None:
            world_angle = float(yaw) + head_yaw
            self._ranges[idx] = projected
            self._timestamps[idx] = float(now_s)
            self._world_hits[idx] = np.asarray(pos_xy, dtype=np.float64)[:2] + projected * np.array(
                [math.cos(world_angle), math.sin(world_angle)]
            )
        elif projected >= self.max_range_m:
            origin = ray_origin_xy if ray_origin_xy is not None else pos_xy
            world_angle = (
                float(ray_world_angle)
                if ray_world_angle is not None
                else (float(yaw) + head_yaw if yaw is not None else None)
            )
            prev_pt = self._world_hits[idx]
            should_clear = prev_pt is None or origin is None or world_angle is None
            if prev_pt is not None and origin is not None and world_angle is not None:
                dxy = prev_pt - np.asarray(origin, dtype=np.float64)[:2]
                if math.hypot(float(dxy[0]), float(dxy[1])) <= 1e-6:
                    should_clear = True
                else:
                    pt_ang = math.atan2(float(dxy[1]), float(dxy[0]))
                    delta = math.atan2(math.sin(pt_ang - world_angle), math.cos(pt_ang - world_angle))
                    should_clear = abs(delta) <= math.radians(3.0)
            if should_clear:
                self._ranges[idx] = projected
                self._timestamps[idx] = float(now_s)
                self._world_hits[idx] = None
        else:
            self._ranges[idx] = projected
            self._timestamps[idx] = float(now_s)
            self._world_hits[idx] = None

    def get_virtual_rays(
        self,
        now_s: float,
        pos_xy: Optional[np.ndarray] = None,
        yaw: Optional[float] = None,
    ) -> np.ndarray:
        t = float(now_s)
        out = np.full(5, self.max_range_m, dtype=np.float32)
        if pos_xy is not None and yaw is not None:
            pos = np.asarray(pos_xy, dtype=np.float64)[:2]
            cos_yaw, sin_yaw = math.cos(float(yaw)), math.sin(float(yaw))
            for point, ts in zip(self._world_hits, self._timestamps):
                if point is None or ts is None or (t - ts) > self.ttl_s:
                    continue
                dx, dy = point - pos
                body_x = cos_yaw * dx + sin_yaw * dy
                body_y = -sin_yaw * dx + cos_yaw * dy
                if body_x < 0.0:
                    continue
                diffs = np.abs(RAY_ANGLES_RAD - math.atan2(body_y, body_x))
                idx = int(np.argmin(diffs))
                if float(diffs[idx]) <= _MAX_BIN_DELTA_RAD:
                    out[idx] = min(out[idx], math.hypot(body_x, body_y))
            return out

        for i, ts in enumerate(self._timestamps):
            if ts is not None and (t - ts) <= self.ttl_s:
                out[i] = self._ranges[i]
        return out

    def desired_head_angles(
        self,
        mode: str,
        now_s: float,
        target_norm_xy: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        if mode == "SCAN_NAV":
            return (float(0.52 * math.sin(2.0 * math.pi * 0.75 * float(now_s))), 0.0)
        if mode == "INTERACT":
            tx, ty = target_norm_xy if target_norm_xy is not None else (0.0, 0.0)
            return (float(np.clip(tx, -1.57, 1.57)), float(np.clip(ty, -0.52, 0.78)))
        return (0.0, 0.0)
