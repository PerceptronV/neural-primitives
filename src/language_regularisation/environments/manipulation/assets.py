"""Pinned official MJCF composition; physical adaptations are explicit here."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from language_regularisation.data.manipulation.categories import COLOURS, vertices

I2RT_COMMIT = "120c3c81400171174604e503943f8d1ebc891058"
ASSETS = Path(__file__).with_name("assets")


def camera(parent, name, position, target, fovy):
    position = np.asarray(position, dtype=float)
    forward = np.asarray(target) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return ET.SubElement(
        parent,
        "camera",
        name=name,
        pos=" ".join(map(str, position)),
        xyaxes=" ".join(map(str, np.r_[right, up])),
        fovy=str(fovy),
    )


def add_object(root, parent, name, category, position, quaternion, diameter, mass=0.025, free=True):
    obj = ET.SubElement(
        parent,
        "body",
        name=name,
        pos=" ".join(map(str, position)),
        quat=" ".join(map(str, quaternion)),
    )
    if free:
        ET.SubElement(obj, "freejoint", name=name + "_free")
    attributes = {
        "name": name + "_geom",
        "mass": str(mass),
        "rgba": " ".join(map(str, COLOURS[category.colour])),
        "friction": "1.5 .01 .001",
        "condim": "4",
        "solref": ".004 1",
        "solimp": ".95 .99 .001",
    }
    if category.shape == 0:
        attributes.update(type="sphere", size=str(diameter / 2))
    elif category.shape == 2:
        attributes.update(type="box", size=" ".join([str(diameter / (2 * np.sqrt(3)))] * 3))
    else:
        asset = root.find("asset")
        ET.SubElement(
            asset,
            "mesh",
            name=name + "_mesh",
            vertex=" ".join(map(str, vertices(category.shape, diameter).flatten())),
        )
        attributes.update(type="mesh", mesh=name + "_mesh")
    ET.SubElement(obj, "geom", **attributes)
    return obj


def robot_xml(scene, config):
    root = ET.parse(ASSETS / "yam_v1/yam.xml").getroot()
    gripper = ET.parse(ASSETS / "linear_4310/linear_4310.xml").getroot()
    for tree, folder in ((root, "yam_v1"), (gripper, "linear_4310")):
        for mesh in tree.find("asset"):
            mesh.set("file", str(ASSETS / folder / "assets" / mesh.get("file")))
    root.find("compiler").attrib.pop("meshdir", None)
    root.find("asset").extend(gripper.find("asset"))
    mount = root.find('.//body[@name="gripper"]')
    body = gripper.find('.//body[@name="gripper"]')
    body.set("name", "gripper_tool")
    mount.append(body)
    for section in ("equality", "contact"):
        root.append(gripper.find(section))
    for exclude in root.findall(".//exclude"):
        for key in ("body1", "body2"):
            if exclude.get(key) == "gripper":
                exclude.set(key, "gripper_tool")
    # Fixed parent/child overlap in official collision meshes is not a task contact.
    ET.SubElement(root.find("contact"), "exclude", body1="base", body2="link1")
    root.find("equality/joint").set("solref", ".004 1")
    # The convex hull of a bent finger incorrectly fills the open grasp cavity.
    # Distal boxes measured from the official STL facets, in their body frames.
    pads = (
        ("tip_left", "-.08133444 .0239924 -.04774232", ".00882507 .0136947 .00320022"),
        ("tip_right", "-.02399272 -.08133474 -.04774229", ".0136942 .00882506 .00320022"),
    )
    for name, centre, size in pads:
        tip = root.find(f'.//body[@name="{name}"]')
        for geom in tip.findall("geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
        ET.SubElement(
            tip,
            "geom",
            name=name + "_pad",
            type="box",
            pos=centre,
            size=size,
            friction="2 .01 .001",
            condim="4",
            solref=".004 1",
            solimp=".95 .99 .001",
            rgba=".1 .1 .1 1",
        )
    root.find('.//body[@name="base"]').set("pos", f"0 0 {config.pedestal_height}")
    ET.SubElement(
        root,
        "option",
        timestep=str(config.physics_dt),
        integrator="implicitfast",
        iterations="100",
        cone=config.friction_cone,
        impratio=str(config.friction_impratio),
        noslip_iterations=str(config.noslip_iterations),
    )
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="128", offheight="128")
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="2 2 .1", rgba=".62 .64 .66 1")
    ET.SubElement(
        world,
        "geom",
        name="pedestal",
        type="box",
        pos=f"0 0 {config.pedestal_height / 2}",
        size=f".065 .065 {config.pedestal_height / 2}",
        rgba=".3 .3 .3 1",
    )
    ET.SubElement(world, "light", pos="0 -.3 1.3", dir="0 0 -1", diffuse=".8 .8 .8")
    camera(world, "scene", config.camera_position, config.camera_target, config.camera_fovy)
    for i, obj in enumerate(scene.objects):
        add_object(
            root,
            world,
            f"object_{i}",
            obj.category,
            obj.position,
            obj.quaternion,
            config.diameters[obj.category.size],
        )
    actuator = ET.SubElement(root, "actuator")
    for i, (kp, kd, force) in enumerate(zip(config.kp, config.kd, config.force_limits)):
        root.find(f'.//joint[@name="joint{i + 1}"]').set("actuatorfrcrange", f"{-force} {force}")
        ET.SubElement(
            actuator,
            "position",
            name=f"arm{i}",
            joint=f"joint{i + 1}",
            kp=str(kp),
            kv=str(kd),
            forcerange=f"{-force} {force}",
        )
    ET.SubElement(
        actuator,
        "position",
        name="finger",
        joint="joint7",
        kp=str(config.gripper_kp),
        kv=str(config.gripper_kd),
        forcerange=f"{-config.gripper_force} {config.gripper_force}",
        ctrlrange="0 .0475",
    )
    return ET.tostring(root, encoding="unicode")
