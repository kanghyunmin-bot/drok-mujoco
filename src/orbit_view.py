"""Per-view MuJoCo renderer. The simulation remains the sole owner of physics."""

import io
import json
import time

import mujoco as mj
import numpy as np
from PIL import Image

from projection import clear_foreground, project
from simulation import Simulation

W, H = 1248, 804


class Camera:
    def __init__(self, sim):
        self.sim = sim
        self.cam = mj.MjvCamera()
        self.offset = np.zeros(3)
        self.course = None
        self.revision = 0
        self.axis = -1
        self.contacts = False
        self.marked = 0
        self.info = {
            "mass": round(float(sim.m.body_mass[: sim.robot_end].sum()), 3),
            "scene_mass": round(float(sim.m.body_mass.sum()), 3),
            "neq": sim.m.neq,
            "nv": sim.m.nv,
            "inputs": sim.m.nu,
            "ng": sim.m.ngeom,
        }

    def reset(self, course):
        from native import FIELD_CAMERAS

        self.course = course
        az, el, dist, x, z = FIELD_CAMERAS.get(course, (122, -20, 1.97, 0.12, 0.327))
        self.cam.azimuth, self.cam.elevation, self.cam.distance = az, el, dist
        self.offset[:] = [x, 0.0, z - 0.098]
        self.revision += 1

    def read(self, state):
        s = self.sim
        course = state.get("course", "flat")
        if course not in s.starts:
            raise ValueError("Invalid course")
        if self.course != course:
            self.reset(course)
        s.d.qpos[s.report_q] = state["q"]
        if s.terrain:
            q = s.d.qpos[s.robot_nq :].reshape(-1, 7)
            if state.get("pebble_pose"):
                q[:] = state["pebble_pose"]
            elif state.get("stones"):
                q[:, :3] = state["stones"]
        s.d.time = state["time"]
        mj.mj_fwdPosition(s.m, s.d)
        s.belts.paint(s.d)
        self.cam.lookat[:] = s.d.qpos[:3] + self.offset

    def update(self, cmd):
        if cmd.get("course") != self.course:
            return
        if cmd.get("reset") is True:
            self.reset(self.course)
            return
        a = np.asarray(cmd["eye"], dtype=float)
        if a.shape != (6,) or not np.isfinite(a).all():
            return
        axis = cmd.get("axis", -1)
        self.axis = axis if type(axis) is int and -1 <= axis < 10 else -1
        self.contacts = cmd.get("contacts") is True
        self.cam.azimuth = float((a[0] + 180.0) % 360.0 - 180.0)
        self.cam.elevation = float(np.clip(a[1], -89.9, 65.0))
        self.cam.distance = float(np.clip(a[2], 0.18, 21.0))
        self.offset[:] = np.clip(a[3:], -15.0, 15.0)
        self.revision += 1

    def overlay(self, scene, state):
        from native import draw_selected

        if self.axis >= 0:
            draw_selected(scene, self.sim, self.axis, clear=False)
        self.marked = 0
        if not self.contacts:
            return
        points = state.get("contact_pts", self.sim.d.contact.pos)
        for xyz in points:
            if scene.ngeom >= scene.maxgeom:
                break
            g = scene.geoms[scene.ngeom]
            mj.mjv_initGeom(
                g,
                mj.mjtGeom.mjGEOM_SPHERE,
                np.full(3, 0.012),
                np.asarray(xyz) + np.array([0, 0, 0.006]),
                np.eye(3).ravel(),
                np.array([0.01, 0.97, 0.77, 1.0], np.float32),
            )
            g.category = mj.mjtCatBit.mjCAT_DECOR
            scene.ngeom += 1
            self.marked += 1

    def metadata(self):
        c, s = self.cam, self.sim
        view = {
            "w": W,
            "h": H,
            "az": c.azimuth,
            "el": c.elevation,
            "dist": c.distance,
            "look": c.lookat.tolist(),
            "offset": self.offset.tolist(),
            "course": self.course,
            "base": s.d.qpos[:3].tolist(),
            "revision": self.revision,
            "orbit": True,
            "time": s.d.time,
            "axis": self.axis,
            "markers": self.marked,
            "model": self.info,
        }
        return project(view, s)


def stream(ws, station):
    """One camera per connected tab, with at most two unpainted frames."""
    sim = Simulation(station.args.terrain)
    cam = Camera(sim)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    sim.m.vis.global_.offwidth = W
    sim.m.vis.global_.offheight = H
    previous = None
    pending = 0
    last = 0.0
    with mj.Renderer(sim.m, H, W, max_geom=2400) as renderer:
        while not station.quitting.is_set():
            now = time.monotonic()
            if pending >= 2 and now - last > 8:
                return
            delay = 0.08 if pending >= 2 else max(0, last + 1 / 30 - now)
            try:
                raw = ws.recv(timeout=delay)
                if raw == "+":
                    pending = max(0, pending - 1)
                elif isinstance(raw, str) and len(raw) <= 512:
                    try:
                        msg = json.loads(raw)
                        if isinstance(msg, dict):
                            cam.update(msg)
                    except (ValueError, TypeError, KeyError, OverflowError):
                        continue
            except TimeoutError:
                pass
            now = time.monotonic()
            if pending >= 2 or now - last < 1 / 30:
                continue
            state = station.state
            if not state or now - station.last_rx > 2:
                return
            key = (
                cam.revision,
                state["course"],
                tuple(round(x, 5) for x in state["q"]),
                state["stones"],
                state["contact_pts"] if cam.contacts else None,
            )
            if key == previous and now - last < 0.5:
                # Wake early for orbit, zoom, or a changing robot state.
                time.sleep(0.012)
                continue
            cam.read(state)
            renderer.update_scene(sim.d, camera=cam.cam, scene_option=opt)
            if sim.terrain:
                renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
                clear_foreground(renderer.scene, cam.cam, sim.d.qpos[:3])
            cam.overlay(renderer.scene, state)
            buf = io.BytesIO()
            Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=87)
            ws.send(json.dumps(cam.metadata(), allow_nan=False, separators=(",", ":")))
            ws.send(buf.getvalue())
            pending += 1
            previous, last = key, now
