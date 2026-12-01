"""Build the standalone robot MJCF from the canonical V2 simulation scene."""

from pathlib import Path
import sys
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robot.robot_spec import MODEL_PATH, MJCF_MODEL_NAME, ROBOT_ONLY_MJCF_PATH


def build_robot_only_mjcf(source: Path = MODEL_PATH, output: Path = ROBOT_ONLY_MJCF_PATH) -> Path:
    tree = ET.parse(source)
    root = tree.getroot()
    root.set("model", MJCF_MODEL_NAME + "_robot")

    visual = root.find("visual")
    if visual is not None:
        root.remove(visual)

    worldbody = root.find("worldbody")
    if worldbody is not None:
        for element in list(worldbody):
            if element.tag in ("light", "geom"):
                worldbody.remove(element)

    asset = root.find("asset")
    if asset is not None:
        for element in list(asset):
            mat_name = element.get("name") or ""
            if element.tag == "texture":
                asset.remove(element)
            elif element.tag == "material" and (mat_name == "floor_mat" or mat_name.startswith("arena_")):
                asset.remove(element)

    output.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=True)
    return output


if __name__ == "__main__":
    print(build_robot_only_mjcf())
