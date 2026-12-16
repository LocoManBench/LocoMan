"""Prepare the benchmark's self-contained scene XML for visual replay."""
from pathlib import Path
import xml.etree.ElementTree as ET


GROUND = {"floor", "ground", "floor_plane", "ground_plane", "floorplane", "groundplane"}


def visual_mjcf(source, directory):
    """Remove the inline G1, task physics and hidden collision geometry in a private copy."""
    source = Path(source)
    tree = ET.parse(source)
    root = tree.getroot()
    for section in list(root):
        if section.tag in {"actuator", "sensor", "tendon", "equality", "contact", "keyframe"}:
            root.remove(section)
    # The evaluations contain separate robot and environment sections.
    for assets in root.findall("asset"):
        for item in list(assets):
            if item.tag == "texture" and item.get("type") == "skybox":
                assets.remove(item)
            elif item.get("file"):
                item.set("file", str((source.parent / item.get("file")).resolve(strict=True)))
    for world in root.findall("worldbody"):
        for robot in world.findall("body[@name='pelvis']"):
            world.remove(robot)
        for parent in world.iter():
            for child in list(parent):
                if child.tag in {"joint", "freejoint", "site"}:
                    parent.remove(child)
                elif child.tag == "geom":
                    rgba = child.get("rgba", "").split()
                    ground = child.get("name", "").lower() in GROUND and child.get("type", "mesh") in {
                        "plane", "box", "mesh"}
                    if ground or (len(rgba) == 4 and float(rgba[3]) == 0):
                        parent.remove(child)
    path = directory / "scene.xml"
    tree.write(path, encoding="utf-8", xml_declaration=True)
    return path
