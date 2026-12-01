"""Export 17 link-local visual STL meshes (meters) from MG996R CAD to src/robot/meshes/."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Dict, List, Tuple

import numpy as np

SRC_ROOT = Path(__file__).resolve().parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

DEFAULT_OUTPUT_DIR = SRC_ROOT / "robot" / "meshes"

SLOT_LINKS: Dict[str, str] = {
    "cyber_chest.stl": "trunk_base",
    "cyber_reactor.stl": "trunk_base",
    "cyber_thruster_pack.stl": "trunk_base",
    "cyber_neck.stl": "neck",
    "cyber_helm.stl": "head",
    "cyber_visor.stl": "head",
    "cyber_beak.stl": "head",
    "cyber_hip_left.stl": "left_hip",
    "cyber_hip_right.stl": "right_hip",
    "cyber_thigh_left.stl": "left_thigh",
    "cyber_thigh_right.stl": "right_thigh",
    "cyber_shin_left.stl": "left_shin",
    "cyber_shin_right.stl": "right_shin",
    "cyber_foot_left.stl": "left_foot",
    "cyber_foot_right.stl": "right_foot",
    "cyber_sole_left.stl": "left_foot",
    "cyber_sole_right.stl": "right_foot",
}


def route_part_to_mesh(link: str, name: str) -> str:
    """Map a CAD assembly Component (link, name) to one of the 17 MJCF STL filenames."""
    if link == "trunk_base":
        if name == "trunk_front":
            return "cyber_chest.stl"
        if name.startswith("trunk_back_cover_"):
            return "cyber_thruster_pack.stl"
        return "cyber_reactor.stl"
    if link == "neck":
        return "cyber_neck.stl"
    if link == "head":
        if name == "visor_lens":
            return "cyber_visor.stl"
        if name in ("camera", "tof_sensor_0", "oled_display", "microphone"):
            return "cyber_beak.stl"
        return "cyber_helm.stl"
    if link in ("left_hip", "right_hip", "left_thigh", "right_thigh", "left_shin", "right_shin"):
        side = "left" if link.startswith("left_") else "right"
        kind = link.split("_", 1)[1]
        return f"cyber_{kind}_{side}.stl"
    if link == "left_foot":
        return "cyber_sole_left.stl" if name == "sole_tread_L" else "cyber_foot_left.stl"
    if link == "right_foot":
        return "cyber_sole_right.stl" if name == "sole_tread_R" else "cyber_foot_right.stl"
    raise ValueError(f"Unexpected assembly link {link!r} for part {name!r}")


def export_mujoco_meshes(
    variant: str = "rpi5",
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    tolerance: float = 0.12,
    angular_tolerance: float = 0.20,
    min_triangles: int = 1000,
) -> List[Tuple[str, int, Tuple[float, float, float], Tuple[float, float, float]]]:
    """Build CAD assembly, transform parts to link-local meters, and write 17 binary STLs."""
    from build123d import export_stl
    import trimesh

    from cad.assembly import build_assembly
    from cad.kinematics import frame_transforms

    parts = build_assembly(variant=variant, pose=None, armor=True, wiring=False)
    transforms = frame_transforms(None)

    buckets: Dict[str, list] = {slot: [] for slot in SLOT_LINKS}
    for part in parts:
        slot = route_part_to_mesh(part.link, part.name)
        buckets[slot].append(part)

    missing = [slot for slot, items in buckets.items() if not items]
    if missing:
        raise RuntimeError(f"Empty mesh slots: {missing}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: List[Tuple[str, int, Tuple[float, float, float], Tuple[float, float, float]]] = []

    with TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for slot, link_name in SLOT_LINKS.items():
            sub_meshes = []
            for idx, part in enumerate(buckets[slot]):
                tmp_stl = tmp_root / f"{slot}_{idx}.stl"
                export_stl(part.shape, tmp_stl, tolerance=tolerance, angular_tolerance=angular_tolerance)
                loaded = trimesh.load(tmp_stl, force="mesh")
                if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
                    raise ValueError(f"Empty STL mesh exported for {part.name} -> {slot}")
                sub_meshes.append(loaded)

            combined = sub_meshes[0] if len(sub_meshes) == 1 else trimesh.util.concatenate(sub_meshes)
            inv_transform = np.linalg.inv(transforms[link_name])
            combined.apply_transform(inv_transform)
            combined.apply_scale(0.001)

            while len(combined.faces) < min_triangles:
                combined = combined.subdivide()

            out_path = output_dir / slot
            combined.export(out_path, file_type="stl")

            extents = tuple(float(v) for v in combined.extents)
            centroid = tuple(float(v) for v in combined.bounds.mean(axis=0))
            summary.append((slot, int(len(combined.faces)), extents, centroid))

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", default="rpi5", choices=("rpi5", "pizero2w", "dual_esp32s3"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    rows = export_mujoco_meshes(variant=args.variant, output_dir=args.output_dir)
    print(f"Exported {len(rows)} MG996R visual meshes to {args.output_dir}:")
    for slot, tris, ext, ctr in rows:
        print(
            f"  {slot:26s} tris={tris:6d} "
            f"ext_m=({ext[0]:.4f},{ext[1]:.4f},{ext[2]:.4f}) "
            f"ctr_m=({ctr[0]:+.4f},{ctr[1]:+.4f},{ctr[2]:+.4f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
