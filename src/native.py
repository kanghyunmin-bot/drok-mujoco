"""Official MuJoCo Simulate window. The Python loop owns the demonstration controller."""

import argparse
import json
import os
import queue
import tempfile
import time
from pathlib import Path

import mujoco as mj
import mujoco.viewer
import numpy as np

from simulation import STATE, Simulation


def draw_selected(scene, sim, selected, *, clear=True):
    """Draw the physical positive axis through the pivot and label the measured pose."""
    if clear:
        scene.ngeom = 0
    if selected < 0:
        return ""
    m, d = sim.m, sim.d
    j = sim.jids[selected]
    anchor, axis = d.xanchor[j], d.xaxis[j]
    unit = m.jnt_axis[j]
    dim = int(np.argmax(abs(unit)))
    tag = ("+" if unit[dim] > 0 else "-") + "XYZ"[dim]

    def arrow(a, b):
        g = scene.geoms[scene.ngeom]
        kind = mj.mjtGeom.mjGEOM_ARROW
        mj.mjv_initGeom(
            g,
            kind,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array([1, 0.42, 0.01, 1], dtype=np.float32),
        )
        mj.mjv_connector(g, kind, 0.008, a, b)
        g.category = mj.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1

    if selected == 10:
        center = d.site("tcp").xpos
        for sign in (-1, 1):
            arrow(center, center + sign * axis * 0.115)
        return f"Gripper   +/-X    gap {6 + 1000 * (d.joint('slide_a').qpos[0] + d.joint('slide_b').qpos[0]):.1f} mm"
    arrow(anchor - 0.115 * axis, anchor + 0.16 * axis)
    label = m.actuator(selected).name.replace("_", " ")
    angle = np.degrees(d.qpos[sim.positions[selected]])
    return f"{label}    local {tag}    {angle:+.1f} deg"


FIELD_CAMERAS = {
    "road": (12, -10, 2.59, 0.55, 0.347),
    "stairs": (-13, -13, 2.66, 0.60, 0.34),
    "curve": (28, -16, 3.58, 0.99, 0.27),
    "gravel": (14, -15, 2.66, 0.66, 0.30),
}


def place_camera(cam, sim):
    if sim.terrain:
        az, el, dist, x, z = FIELD_CAMERAS[sim.course]
        cam.azimuth, cam.elevation, cam.distance = az, el, dist
        cam.lookat[:] = sim.d.qpos[:3] + [x, 0, z - 0.098]
    else:
        cam.azimuth, cam.elevation, cam.distance = 122, -20, 2.52
        cam.lookat[:] = [0.12, 0, 0.327]


def run_native(folder, sim, bridge=None):
    m, d = sim.m, sim.d
    keys = queue.SimpleQueue()
    size = None
    selected = -1
    frames = 0
    with mujoco.viewer.launch_passive(
        m, d, key_callback=keys.put, show_left_ui=False, show_right_ui=not sim.terrain
    ) as viewer:
        with viewer.lock():
            place_camera(viewer.cam, sim)
            if sim.terrain:
                viewer.user_scn.flags[mj.mjtRndFlag.mjRND_FOG] = 1
            viewer.opt.flags[mj.mjtVisFlag.mjVIS_JOINT] = False
            viewer.opt.geomgroup[3] = 0
        viewer.sync()
        previous = d.ctrl.copy()
        base_last = d.xpos[m.body("chassis").id].copy()
        last = last_report = time.monotonic()
        last_frame = 0
        last_cam = 0
        prev_course = sim.course
        prev_time = d.time
        while viewer.is_running():
            now = time.monotonic()
            dt = min(0.25, now - last)
            last = now
            rect = viewer.viewport
            with viewer.lock():
                if (
                    rect is not None
                    and rect.width > 32
                    and rect.height > 32
                    and size != (rect.width, rect.height)
                ):
                    size = (rect.width, rect.height)
                    if not sim.terrain:
                        viewer.cam.distance = max(1.79, 2.38 * rect.height / rect.width)
                changed = np.abs(d.ctrl - previous) > 2e-6
                if changed.any():
                    # The GUI writes ctrl on sync. Slew from the last command, and stop
                    # both tracks on exit from the demo unless the user moved a drive.
                    if bridge:
                        bridge.controller.clear()
                    request = d.ctrl.copy()
                    d.ctrl[:] = previous
                    sim.manual()
                    sim.target[changed] = request[changed]
                if bridge:
                    bridge.process()
                while not keys.empty():
                    code = keys.get_nowait()
                    if bridge and code in (294, 295):
                        bridge.controller.clear()
                    if code == 32:
                        if bridge:
                            bridge.controller.drive_stop()
                        sim.paused = not sim.paused
                    elif code == 294:  # F5
                        if sim.auto:
                            sim.manual()
                        else:
                            sim.resume_demo()
                    elif code == 295:  # F6
                        sim.reset(not sim.terrain)
                        selected = -1
                        viewer.opt.flags[mj.mjtVisFlag.mjVIS_JOINT] = False
                        place_camera(viewer.cam, sim)
                        size = None
                        base_last = d.xpos[m.body("chassis").id].copy()
                    elif code == 296:  # F7
                        selected = -1
                        viewer.opt.flags[mj.mjtVisFlag.mjVIS_JOINT] ^= 1
                    elif code == 257:  # Enter
                        viewer.opt.flags[mj.mjtVisFlag.mjVIS_JOINT] = False
                        selected = (selected + 2) % 12 - 1
                sim.advance(dt)
                sim.prepare()
                base = d.xpos[m.body("chassis").id].copy()
                if prev_course != sim.course or prev_time > d.time:
                    place_camera(viewer.cam, sim)
                    size = None
                else:
                    viewer.cam.lookat[:2] += base[:2] - base_last[:2]
                    if sim.terrain:
                        viewer.cam.lookat[2] += base[2] - base_last[2]
                prev_course = sim.course
                prev_time = d.time
                if bridge and now - last_cam > 0.04:
                    from bridge import write_status

                    write_status(
                        folder / "camera.json",
                        {
                            "az": viewer.cam.azimuth,
                            "el": viewer.cam.elevation,
                            "dist": viewer.cam.distance,
                            "look": viewer.cam.lookat.tolist(),
                            "course": sim.course,
                        },
                    )
                    last_cam = now
                base_last = base
                extra = draw_selected(viewer.user_scn, sim, selected)
                previous = d.ctrl.copy()
                state = "PAUSED" if sim.paused else "DEMO" if sim.auto else "MANUAL"
            if bridge:
                bridge.broadcast(now)
                if bridge.controller.goal is not None and not sim.paused:
                    state = "IK"
            label = f"DROK   {state}      F5  Mode     F6  Reset\nSpace  Pause     F7  Axes     Enter  Next joint"
            if sim.terrain:
                label = ""
            if extra:
                label = extra + "\n" + label
            viewer.set_texts(
                (mj.mjtFont.mjFONT_NORMAL, mj.mjtGridPos.mjGRID_BOTTOMLEFT, label, None)
            )
            viewer.sync()
            frames += 1
            if now - last_report >= 2 or frames == 1:
                status = {
                    "pid": os.getpid(),
                    "engine": "mujoco.viewer.launch_passive",
                    "course": sim.course,
                    "version": mj.__version__,
                    "frames": frames,
                    "viewport": size,
                    "distance": round(viewer.cam.distance, 3),
                    "axes": bool(viewer.opt.flags[mj.mjtVisFlag.mjVIS_JOINT]),
                    "selected": selected,
                    "sim_time_s": round(d.time, 3),
                    "mode": state,
                    "sync_hz": round((frames - last_frame) / max(now - last_report, 0.001), 2)
                    if frames > 1
                    else None,
                    "joints": sim.current().round(5).tolist(),
                    "warnings": d.warning.number.tolist(),
                }
                tmp = folder / "status.tmp"
                tmp.write_text(json.dumps(status))
                tmp.replace(folder / "status.json")
                if frames == 1:
                    print("DROK native MuJoCo viewer ready", folder, flush=True)
                last_frame = frames
                last_report = now
            time.sleep(max(0, 1 / 45 - (time.monotonic() - now)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path)
    ap.add_argument("--terrain", action="store_true")
    ap.add_argument("--joystick", action="store_true", help="launch the joystick dashboard")
    ap.add_argument("--viser", action="store_true", help="launch a private Viser + Zenoh station")
    ap.add_argument(
        "--headless", action="store_true", help="run MuJoCo and Viser without the native window"
    )
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--open", action="store_true", help="open the control page")
    args = ap.parse_args()
    (STATE / "runs").mkdir(parents=True, exist_ok=True)
    folder = args.output or Path(tempfile.mkdtemp(prefix="native-", dir=STATE / "runs"))
    folder.mkdir(exist_ok=True, parents=True)
    sim = Simulation(args.terrain)
    bridge = None
    if args.joystick or args.viser or args.headless:
        from bridge import Bridge

        sim.reset(False)
        bridge = Bridge(sim, folder.resolve(), args.port, args.open, joystick=args.joystick)
    try:
        if args.headless:
            last = time.monotonic()
            while True:
                now = time.monotonic()
                bridge.process()
                sim.advance(min(now - last, 0.1))
                sim.prepare()
                bridge.broadcast(now)
                last = now
                time.sleep(max(0, 0.01 - (time.monotonic() - now)))
        else:
            run_native(folder, sim, bridge)
    except KeyboardInterrupt:
        pass
    finally:
        if bridge:
            bridge.close()
