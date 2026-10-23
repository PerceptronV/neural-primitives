"""Independent full-frame exemplars at fixed physical camera scale."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from language_regularisation.data.manipulation.categories import DIAMETERS, vertices
from language_regularisation.data.manipulation.scenes import stable_orientation

from .assets import add_object, camera


def render_exemplar(category, seed, diameters=DIAMETERS):
    rng = np.random.default_rng(seed)
    root = ET.Element("mujoco", model="independent_exemplar")
    ET.SubElement(root, "asset")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="128", offheight="128")
    world = ET.SubElement(root, "worldbody")
    diameter = diameters[category.size]
    quat = stable_orientation(category.shape, float(rng.uniform(-np.pi, np.pi)))
    if category.shape == 0:
        height = diameter / 2
    else:
        height = (
            -Rotation.from_quat([*quat[1:], quat[0]])
            .apply(vertices(category.shape, diameter))[:, 2]
            .min()
        )
    add_object(root, world, "exemplar", category, (0, 0, float(height)), quat, diameter, free=False)
    shade = float(rng.uniform(0.45, 0.75))
    ET.SubElement(world, "geom", type="plane", size="1 1 .1", rgba=f"{shade} {shade} {shade} 1")
    ET.SubElement(world, "light", pos=f"{rng.uniform(-0.2, 0.2)} -.2 .5", diffuse=".8 .8 .8")
    # Fixed extrinsics/FOV across sizes. No object bounding-box crop or rescaling.
    camera(world, "exemplar", (0.11, -0.15, 0.13), (0, 0, 0.025), 35)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=128, width=128) as renderer:
        renderer.update_scene(data, camera="exemplar")
        return renderer.render().copy()
