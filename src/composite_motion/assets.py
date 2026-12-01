"""Pure MJCF preparation; can be checked without loading the simulator."""
from pathlib import Path
import xml.etree.ElementTree as ET


def make_model(cfg):
    tree = ET.parse(cfg.humanoid_xml)
    root = tree.getroot()
    world = root.find("worldbody")
    for child in list(world):
        if child.tag != "body":
            world.remove(child)
    for body in world.iter("body"):
        for light in list(body.findall("light")):
            body.remove(light)
        if cfg.catch_mode == "contact" and body.get("name") in {"left_hand", "right_hand"}:
            for name, pos, size in [
                ("base", "0 0 .025", ".075 .075 .01"),
                ("xp", ".07 0 .065", ".01 .075 .04"),
                ("xm", "-.07 0 .065", ".01 .075 .04"),
                ("yp", "0 .07 .065", ".06 .01 .04"),
                ("ym", "0 -.07 .065", ".06 .01 .04"),
            ]:
                ET.SubElement(body, "geom", name=f"{body.get('name')}_cup_{name}", type="box",
                              pos=pos, size=size, density="50", friction="1.5 .1 .1")
    for geom in root.iter("geom"):
        geom.attrib.pop("material", None)

    # Avoid the importer's D6 collapse of multiple hinges between the same links.
    # Serial axes implement the intrinsic XYZ coordinates prepared from mocap.
    def split_axes(parent):
        for body in list(parent.findall("body")):
            split_axes(body)
            joints = [j for j in body.findall("joint") if j.get("type") != "free"]
            if len(joints) <= 1:
                continue
            index = list(parent).index(body)
            parent.remove(body)
            outer = None
            previous = None
            for axis, joint in enumerate(joints[:-1]):
                attributes = {"name": f"{body.get('name')}_axis_{axis}"}
                if axis == 0:
                    for key in ("pos", "quat", "childclass"):
                        if key in body.attrib:
                            attributes[key] = body.attrib[key]
                else:
                    attributes["pos"] = "0 0 0"
                    if "childclass" in body.attrib:
                        attributes["childclass"] = body.attrib["childclass"]
                dummy = ET.Element("body", attributes)
                # Small finite-mass non-contact sphere provides a valid inertia.
                ET.SubElement(dummy, "geom", type="sphere", size=".001", mass=".001",
                              contype="0", conaffinity="0", rgba="0 0 0 0")
                body.remove(joint)
                dummy.append(joint)
                if previous is not None:
                    previous.append(dummy)
                else:
                    outer = dummy
                previous = dummy
            body.set("pos", "0 0 0")
            for key in ("quat", "axisangle", "euler"):
                body.attrib.pop(key, None)
            previous.append(body)
            parent.insert(index, outer)
    split_axes(world)
    cache = Path(cfg.cache_dir).resolve()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/f"humanoid_{cfg.catch_mode}.xml"
    tree.write(path)
    return path
