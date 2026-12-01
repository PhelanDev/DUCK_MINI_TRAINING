"""Contracts for SolidWorks-ready AP214 STEP assembly and part package exports."""

import json

import pytest

pytest.importorskip('build123d')
from build123d import import_step

from cad.assembly import build_assembly
from cad.catalogue import printable_parts


def test_solidworks_assembly_builds_six_colored_subassemblies():
    from tools.cad.export_solidworks import SUBASSEMBLY_NAMES, build_solidworks_assembly

    raw = build_assembly('rpi5', pose=None, armor=True, wiring=True)
    root = build_solidworks_assembly('rpi5')
    assert root.label == 'CyberDuck_V2_Full_Assembly_Pi4B'
    assert tuple(child.label for child in root.children) == SUBASSEMBLY_NAMES
    leaf_labels = [part.label for group in root.children for part in group.children]
    assert len(leaf_labels) == len(raw)
    assert sorted(leaf_labels) == sorted(part.name for part in raw)
    assert all(part.color is not None for group in root.children for part in group.children)


def test_solidworks_package_exports_hierarchy_colors_and_all_parts(tmp_path):
    from tools.cad.export_solidworks import export_solidworks_package

    report = export_solidworks_package(tmp_path, variants=('rpi5',))
    asm_path = tmp_path / 'CyberDuck_V2_Full_Assembly_Pi4B.step'
    assert asm_path.is_file()
    txt = asm_path.read_text(encoding='utf-8', errors='ignore')
    assert txt.count('COLOUR_RGB') >= 5
    assert txt.count('NEXT_ASSEMBLY_USAGE_OCCURRENCE') >= 100
    for group_name in (
        '01_Trunk_Torso',
        '02_Backpack_Compute',
        '03_Neck_And_Head',
        '04_Left_Leg',
        '05_Right_Leg',
        '06_Wiring_Harnesses',
    ):
        assert group_name in txt

    petg_frame = list((tmp_path / '1_ChiTiet_In_PETG/0_Khung_ChiuLuc_PETG').glob('*.step'))
    petg_armor = list((tmp_path / '1_ChiTiet_In_PETG/1_VoGiap_PETG').glob('*.step'))
    purchased = list((tmp_path / '2_LinhKien_MuaSan').glob('*.step'))
    assert len(petg_frame) == 19
    assert len(petg_armor) == 9
    assert len(purchased) == 38
    assert report['printable_parts_exported'] == 28
    assert report['purchased_parts_exported'] == 38

    manifest = json.loads((tmp_path / 'manifest_solidworks.json').read_text(encoding='utf-8'))
    assert manifest['printable_parts_exported'] == 28
    assert manifest['purchased_parts_exported'] == 38

    thigh = import_step(tmp_path / '1_ChiTiet_In_PETG/0_Khung_ChiuLuc_PETG/thigh_L.step')
    assert thigh.is_valid
    assert thigh.volume == pytest.approx(printable_parts()['thigh_L'][0].volume, rel=1e-6)
