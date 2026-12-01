"""Export SolidWorks-ready ISO 10303-214 (STEP AP214) assemblies and parts with color and hierarchy."""

import argparse
import copy
import json
import shutil
from pathlib import Path

from build123d import Color, Compound, Unit, export_step

from cad.artifacts import artifact_inventory
from cad.assembly import build_assembly
from cad.catalogue import printable_parts
from cad.params import VARIANTS
from cad.provenance import source_receipt
from cad.purchased.catalogue import purchased_parts

ASSEMBLY_FILENAMES = {
    'rpi5': 'CyberDuck_V2_Full_Assembly_Pi4B.step',
    'pizero2w': 'CyberDuck_V2_Full_Assembly_PiZero2W.step',
    'dual_esp32s3': 'CyberDuck_V2_Full_Assembly_DualESP32S3.step',
}
SUBASSEMBLY_NAMES = (
    '01_Trunk_Torso',
    '02_Backpack_Compute',
    '03_Neck_And_Head',
    '04_Left_Leg',
    '05_Right_Leg',
    '06_Wiring_Harnesses',
)
SOLIDWORKS_COLORS = {
    'PETG_ARMOR': (0.74, 0.78, 0.82, 1.0),
    'PETG': (0.24, 0.28, 0.33, 1.0),
    'CLEAR': (0.10, 0.62, 0.78, 1.0),
    'EVA': (0.20, 0.20, 0.22, 1.0),
    'SERVO': (0.16, 0.18, 0.20, 1.0),
    'ALUMINUM': (0.78, 0.82, 0.86, 1.0),
    'STEEL': (0.66, 0.70, 0.74, 1.0),
    'PCB': (0.12, 0.48, 0.30, 1.0),
    'ELECTRONICS': (0.20, 0.38, 0.62, 1.0),
    'BATTERY': (0.68, 0.18, 0.16, 1.0),
    'WIRE': (0.88, 0.42, 0.14, 1.0),
}
PRINT_FOLDERS = {
    'PETG': '1_ChiTiet_In_PETG/0_Khung_ChiuLuc_PETG',
    'PETG_ARMOR': '1_ChiTiet_In_PETG/1_VoGiap_PETG',
    'CLEAR': '1_ChiTiet_In_PETG/1_VoGiap_PETG',
}


def _part_color(name, material, sku=None):
    if name.startswith('sole_tread_'):
        return Color(0.14, 0.15, 0.17, 1.0)
    if sku == 'm3_insert':
        return Color(0.82, 0.65, 0.22, 1.0)
    return Color(*SOLIDWORKS_COLORS.get(material, SOLIDWORKS_COLORS['PETG']))


def _subassembly_group(part):
    if part.link == 'harness':
        return '06_Wiring_Harnesses'
    if part.link in ('left_hip', 'left_thigh', 'left_shin', 'left_foot'):
        return '04_Left_Leg'
    if part.link in ('right_hip', 'right_thigh', 'right_shin', 'right_foot'):
        return '05_Right_Leg'
    if part.link in ('neck', 'head'):
        return '03_Neck_And_Head'
    if part.link == 'trunk_base' and (
        part.name.startswith(('trunk_back_', 'backpack_', 'sled_', 'clamp_'))
        or part.name in ('raspberry_pi_4b', 'raspberry_pi_5', 'raspberry_pi_zero_2w',
                         'pca9685', 'esp32_s3_devkit', 'active_cooler')
    ):
        return '02_Backpack_Compute'
    return '01_Trunk_Torso'


def build_solidworks_assembly(variant='rpi5'):
    """Build hierarchical 6-subassembly Compound with per-part labels and AP214 sRGB colors."""
    buckets = {group: [] for group in SUBASSEMBLY_NAMES}
    for part in build_assembly(variant, pose=None, armor=True, wiring=True):
        shaped = copy.copy(part.shape)
        shaped.label = part.name
        shaped.color = _part_color(part.name, part.material, part.sku)
        buckets[_subassembly_group(part)].append(shaped)
    groups = [Compound(label=name, children=buckets[name]) for name in SUBASSEMBLY_NAMES]
    return Compound(label=Path(ASSEMBLY_FILENAMES[variant]).stem, children=groups)


def export_solidworks_package(output=Path('artifacts/cad/solidworks'), variants=VARIANTS):
    """Export full SolidWorks AP214 STEP assemblies plus all printable and purchased part STEPs."""
    output = Path(output)
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True, exist_ok=True)
    generated, receipt = [], source_receipt()

    assembly_files = []
    for variant in variants:
        asm_path = output / ASSEMBLY_FILENAMES[variant]
        export_step(build_solidworks_assembly(variant), asm_path, unit=Unit.MM, write_pcurves=True)
        generated.append(asm_path)
        assembly_files.append(asm_path.name)

    printable_count = 0
    for name, (shape, material, _, _) in printable_parts().items():
        if material == 'EVA':
            continue
        target = output / PRINT_FOLDERS[material] / f'{name}.step'
        target.parent.mkdir(parents=True, exist_ok=True)
        shaped = copy.copy(shape)
        shaped.label = name
        shaped.color = _part_color(name, material)
        export_step(shaped, target, unit=Unit.MM, write_pcurves=True)
        generated.append(target)
        printable_count += 1

    purchased_dir = output / '2_LinhKien_MuaSan'
    purchased_dir.mkdir(parents=True, exist_ok=True)
    purchased_count = 0
    for sku, (shape, _) in purchased_parts().items():
        target = purchased_dir / f'{sku}.step'
        shaped = copy.copy(shape)
        shaped.label = sku
        export_step(shaped, target, unit=Unit.MM, write_pcurves=True)
        generated.append(target)
        purchased_count += 1
    spacer_path = purchased_dir / 'battery_foam_spacer.step'
    spacer = copy.copy(printable_parts()['battery_foam_spacer'][0])
    spacer.label = 'battery_foam_spacer'
    spacer.color = _part_color('battery_foam_spacer', 'EVA')
    export_step(spacer, spacer_path, unit=Unit.MM, write_pcurves=True)
    generated.append(spacer_path)
    purchased_count += 1

    manifest = {
        'format': 'ISO-10303-21 STEP AP214',
        'units': 'millimeter',
        'source_receipt': receipt,
        'assemblies': assembly_files,
        'printable_parts_exported': printable_count,
        'purchased_parts_exported': purchased_count,
        'artifacts': artifact_inventory(output, generated),
    }
    (output / 'manifest_solidworks.json').write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8'
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=(*VARIANTS, 'all'), default='all')
    parser.add_argument('--output', type=Path, default=Path('artifacts/cad/solidworks'))
    args = parser.parse_args()
    variants = VARIANTS if args.variant == 'all' else (args.variant,)
    report = export_solidworks_package(args.output, variants=variants)
    print(json.dumps({
        'output': str(args.output),
        'assemblies': report['assemblies'],
        'printable_parts_exported': report['printable_parts_exported'],
        'purchased_parts_exported': report['purchased_parts_exported'],
        'artifacts': len(report['artifacts']),
    }))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
