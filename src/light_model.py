"""Read joint frames and collision geometry without loading any CAD mesh."""

import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from motors import inventory
from simulation import SCENE


class LightModel:
    def __init__(self):
        root = ET.parse(SCENE).getroot()
        root.remove(root.find("asset"))
        for parent in root.iter():
            for geom in list(parent.findall("geom")):
                if "mesh" in geom.attrib:
                    # Stripping is allowed only for the non-contact visual group.
                    if geom.get("contype") != "0" or geom.get("conaffinity") != "0":
                        raise ValueError("A mesh is now required for contacts")
                    parent.remove(geom)
                else:
                    geom.attrib.pop("material", None)
        self.m = m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.d = d = mj.MjData(m)
        mj.mj_resetDataKeyframe(m, d, 0)
        mj.mj_fwdPosition(m, d)
        self.jids = m.actuator_trnid[:, 0]
        self.ranges = m.actuator_ctrlrange.copy()
        self.target = d.ctrl.copy()
        parts = []
        for j in self.jids[:10]:
            axis = m.jnt_axis[j]
            parts.append(
                {
                    "name": m.joint(j).name,
                    "axis": ("+" if axis.sum() > 0 else "−") + "XYZ"[np.argmax(abs(axis))],
                    "limits": np.degrees(m.jnt_range[j]).round(2).tolist(),
                    "pivot": (m.body_pos[m.jnt_bodyid[j]] * 1000).round(2).tolist(),
                }
            )
        self.settings = dict(
            version=mj.__version__,
            step=1000 * m.opt.timestep,
            solver=mj.mjtSolver(m.opt.solver).name.split("_")[-1].title(),
            mass=round(m.body_mass.sum(), 2),
            inputs=m.nu,
            nv=m.nv,
            neq=m.neq,
            integrator=mj.mjtIntegrator(m.opt.integrator).name.split("_")[-1].lower(),
            gravity=m.opt.gravity.tolist(),
            parts=parts,
            meshes=m.nmesh,
            **inventory(),
        )

    def update(self, state):
        q = np.asarray(state["q"])
        m, d = self.m, self.d
        if q.shape != (m.nq,) or not np.isfinite(q).all():
            raise ValueError("invalid pose")
        d.qpos[:] = q
        d.time = state["time"]
        mj.mj_fwdPosition(m, d)
        # Sensor data comes from Ubuntu. Recompute only geometric contacts and FK.
        pairs = [[m.geom(a).name, m.geom(b).name] for a, b in d.contact.geom]
        r = d.body("chassis").xmat.reshape(3, 3)
        return {
            "contacts": pairs,
            "gap": 6 + 1000 * (d.joint("slide_a").qpos[0] + d.joint("slide_b").qpos[0]),
            "rpy": np.degrees(
                [
                    math.atan2(r[2, 1], r[2, 2]),
                    math.asin(float(np.clip(-r[2, 0], -1, 1))),
                    math.atan2(r[1, 0], r[0, 0]),
                ]
            ).tolist(),
            "fk_mm": 1000 * float(np.linalg.norm(d.site("tcp").xpos - state["tcp"])),
        }
