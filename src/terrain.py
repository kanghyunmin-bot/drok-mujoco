"""MuJoCo mountain course. No model is compiled or assets generated on import."""

import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import mujoco as mj

MODELS = Path(__file__).resolve().parents[1] / "models"
FIELD = MODELS / "terrain"


def terrain_preview() -> tuple[np.ndarray, np.ndarray]:
    """Lightweight Viser surface in metres. Static boulders are included in the preview."""
    with np.load(FIELD / "preview.npz", allow_pickle=False) as f:
        return f["vertices"], f["faces"]


def terrain_starts() -> dict[str, tuple[float, float, float]]:
    """World-space ground points of level launch pads. All routes run along +X."""
    return {
        "road": (0.0, 0.0, 0.0),
        "stairs": (-2.50, 4.30, 1.40),
        "curve": (3.50, 4.30, 1.40),
        "gravel": (9.50, 4.30, 1.40),
    }


@lru_cache(maxsize=1)
def _field(directory):
    course = ET.parse(directory / "course.xml").getroot()
    h = course.find("./asset/hfield")
    floor = course.find("./worldbody/geom[@name='floor']")
    x, y, z = map(float, floor.get("pos").split())
    a, b, height, _ = map(float, h.get("size").split())
    data = (directory / h.get("file")).read_bytes()
    rows, cols = np.frombuffer(data, "<i4", count=2)
    values = np.frombuffer(data, "<f4", offset=8).reshape(rows, cols).astype(float)
    return x - a, y - b, (cols - 1) / (2 * a), (rows - 1) / (2 * b), z + values * height


def terrain_heights(x, y):
    """Sample the bare triangular hfield, excluding the rigid steps, rocks and trees."""
    x0, y0, inv_x, inv_y, z = _field(FIELD)
    u, v = np.broadcast_arrays((np.asarray(x) - x0) * inv_x, (np.asarray(y) - y0) * inv_y)
    nx, ny = z.shape[1] - 1, z.shape[0] - 1
    if not ((0 <= u) & (u <= nx) & (0 <= v) & (v <= ny)).all():
        raise ValueError("Position outside the course")
    i, j = np.minimum(u.astype(int), nx - 1), np.minimum(v.astype(int), ny - 1)
    a, b = u - i, v - j
    return (
        z[j, i] * (1 - np.maximum(a, b))
        + z[j + 1, i + 1] * np.minimum(a, b)
        + z[j, i + 1] * np.maximum(0.0, a - b)
        + z[j + 1, i] * np.maximum(0.0, b - a)
    )


def terrain_fixed_gravel() -> np.ndarray:
    """XY centres and conservative horizontal radii of the static gravel pieces."""
    return np.load(FIELD / "gravel.npy", allow_pickle=False)


def terrain_model(edit=None) -> "mj.MjModel":
    """Compile DROK with the original actuators and bodies and a different static world."""
    import mujoco as mj

    root = ET.parse(MODELS / "scene.xml").getroot()
    root.set("model", "DROK | Mountain pass")
    asset = root.find("asset")
    world = root.find("worldbody")
    field = ET.parse(FIELD / "course.xml").getroot()
    for tag in ("texture", "material"):
        for item in asset.findall(tag):
            asset.remove(item)
    world.remove(world.find("./geom[@name='floor']"))
    for light in world.findall("light"):
        world.remove(light)
    for item in asset.findall("mesh"):
        item.set("file", str(MODELS / item.get("file")))
    for item in field.find("asset"):
        if "file" in item.attrib:
            item.set("file", str(FIELD / item.get("file")))
        asset.append(item)
    world.extend(field.find("worldbody"))
    visual = root.find("visual")
    for item in field.find("visual"):
        old = visual.find(item.tag)
        if old is not None:
            visual.remove(old)
        visual.append(item)
    if edit is not None:
        edit(root)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
