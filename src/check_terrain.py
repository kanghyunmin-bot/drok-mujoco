"""Independent drive and geometry checks for the optional DROK mountain course."""

import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import mujoco as mj
import numpy as np

import terrain
from motors import MotorLimits

ROOT = Path(__file__).resolve().parents[1]


def orientation(d):
    r = d.body("chassis").xmat.reshape(3, 3)
    return np.degrees(
        [
            math.atan2(r[2, 1], r[2, 2]),
            math.asin(np.clip(-r[2, 0], -1, 1)),
            math.atan2(r[1, 0], r[0, 0]),
        ]
    )


def geometry(m):
    v, f = terrain.terrain_preview()
    assert v.dtype == np.float32 and f.dtype == np.uint32 and f.max() < len(v)
    assert v.shape[1] == f.shape[1] == 3 and np.isfinite(v).all()
    assert m.nhfield == 1 and (m.nq, m.nu, m.neq) == (38, 13, 18)
    assert (m.geom("floor").contype[0], m.geom("floor").conaffinity[0]) == (1, 30)
    assert m.hfield_nrow[0] > 100 and m.hfield_ncol[0] > 100
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    mj.mj_forward(m, d)
    # Check selected exact grid vertices with a vertical ray. A flipped map, a
    # shifted floor and a leftover plane all break this test.
    heights = []
    for x, y in [
        (0.0, 0.0),
        (2.8, 0.0),
        (5.0, 0.3),
        (8.2, 0.0),
        (8.2, -1.6),
        (9.0, 0.0),
        (2.0, 2.5),
    ]:
        g = np.array([-1], np.int32)
        group = np.array([1, 0, 0, 0, 0, 0], np.uint8)
        distance = mj.mj_ray(
            m, d, np.array([x, y, 14.0]), np.array([0.0, 0.0, -1.0]), group, True, -1, g
        )
        assert g[0] == m.geom("floor").id, (x, y, m.geom(g[0]).name)
        heights.append(round(14.0 - distance, 6))
    assert abs(heights[0]) < 0.00001 and heights[1] > 0.06
    assert heights[4] - heights[3] > 0.1 and heights[5] - heights[3] > 0.13
    assert heights[6] > 0.25
    starts = terrain.terrain_starts()
    np.testing.assert_allclose(
        terrain.terrain_heights(*np.array(list(starts.values()))[:, :2].T),
        [a[2] for a in starts.values()],
        atol=1e-6,
    )
    stairs = np.array(
        [m.geom(f"step_{i}").pos[2] + m.geom(f"step_{i}").size[2] for i in range(1, 8)]
    )
    np.testing.assert_allclose(
        stairs - 1.40, [0.055, 0.115, 0.185, 0.260, 0.185, 0.115, 0.055], atol=1.0e-6
    )
    assert terrain.terrain_fixed_gravel().shape[0] >= 60
    assert terrain.terrain_heights(5.5, 4.3) - terrain.terrain_heights(7.7, 4.3) > 0.10
    # Probe the diagonal split inside cells, not just the sampled vertices.
    sample = np.random.default_rng(413).uniform([-3.2, -5.0], [14.5, 5.0], (40, 2))
    surface = terrain.terrain_heights(*sample.T)
    ray = np.array(
        [
            14
            - mj.mj_ray(
                m, d, np.array([x, y, 14.0]), np.array([0.0, 0.0, -1.0]), group, True, -1, g
            )
            for x, y in sample
        ]
    )
    err = float(np.max(abs(surface - ray)))
    assert err < 2e-6
    assert len(f) < 4200, "Unexpected Viser terrain growth"
    return {
        "heights_m": heights,
        "ray_error_m": err,
        "field_size": m.hfield_size[0].tolist(),
        "grid": [int(m.hfield_ncol[0]), int(m.hfield_nrow[0])],
        "geoms": m.ngeom,
        "preview_triangles": len(f),
        "preview_bytes": v.nbytes + f.nbytes,
    }


def render(m, out, motors):
    from PIL import Image

    from simulation import Belts

    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, 0)
    motors.step(d, 250)
    mj.mj_forward(m, d)
    Belts(m).paint(d)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    views = [
        ("trail", 12, -10, 2.59, [0.55, 0, 0.347]),
        ("start", 131, -18, 2.08, [0.12, 0, 0.303]),
        ("road", 3, -10, 3.0, [2.65, 0, 0.2]),
        ("overview", 89, -54, 19, [5.44, -0.47, 0.26]),
        ("washout", 27, -19, 3.7, [8.16, -0.43, 0.12]),
        ("stairs", -13, -13, 2.66, [0.60, 0, 0.34]),
        ("curve", 28, -16, 3.58, [0.99, 0, 0.27]),
        ("gravel", 14, -15, 2.66, [0.66, 0, 0.30]),
    ]
    with mj.Renderer(m, 800, 1392, max_geom=2400) as renderer:
        for name, az, el, dist, lookat in views:
            if name in terrain.terrain_starts() and name != "road":
                xyz = terrain.terrain_starts()[name]
                mj.mj_resetDataKeyframe(m, d, 0)
                d.qpos[:3] += xyz
                motors.step(d, 250)
                mj.mj_forward(m, d)
                Belts(m).paint(d)
                lookat = np.array(lookat) + xyz
            cam.azimuth, cam.elevation, cam.distance = az, el, dist
            cam.lookat[:] = lookat
            renderer.update_scene(d, cam, scene_option=opt)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_FOG] = 1
            Image.fromarray(renderer.render()).save(out / (name + ".jpg"), quality=94)
            print(name, renderer.scene.ngeom, flush=True)


def lane(x):
    def blend(a, b):
        u = min(max((x - a) / (b - a), 0.0), 1.0)
        return u * u * (3.0 - 2.0 * u)

    return (
        0.44 * blend(8.6, 11.5)
        - 0.98 * blend(11.8, 15.0)
        + 0.14 * math.sin(1.2 * x) * blend(1.0, 5.0)
        - 1.65 * blend(4.25, 7.15) * (1 - blend(9.25, 12.55))
    )


def drive(m, out, name, speed=2.2, seconds=75, *, motors):
    d = mj.MjData(m)
    xyz = np.array(terrain.terrain_starts()[name])
    mj.mj_resetDataKeyframe(m, d, 0)
    d.qpos[:3] += xyz
    dt = m.opt.timestep
    tick = round(0.02 / dt)
    motors.step(d, round(0.8 / dt))
    assert np.linalg.norm(d.qpos[:2] - xyz[:2]) < 0.001 and abs(d.qpos[2] - xyz[2] - 0.0974) < 0.001
    assert abs(d.qvel[:6]).max() < 0.001 and d.ncon >= 4
    trace = []
    contact = set()
    if name == "stairs":
        seconds = min(seconds, 5.5)
    if name in ("curve", "gravel"):
        seconds = min(seconds, 35.0)
    started = time.perf_counter()
    for i in range(round(seconds / (tick * dt))):
        x, y, z = d.qpos[:3]
        roll, pitch, yaw = orientation(d)
        if x >= xyz[0] + (12.25 if name == "road" else 4.91):
            break
        desired_y = lane(x + 0.63) if name == "road" else xyz[1]
        turn = 2.6 * (math.atan2(desired_y - y, 0.63) - math.radians(yaw))
        turn = np.clip(turn, -1.8, 1.8)
        ctrl = np.array([speed - turn, speed + turn])
        d.ctrl[11:] += np.clip(ctrl - d.ctrl[11:], -5 * dt * tick, 5 * dt * tick)
        motors.step(d, tick)
        if i % 5 == 0:
            trace.append([d.time, x, y, z, roll, pitch, yaw, d.ncon, *d.ctrl[11:]])
        for a, b in d.contact.geom:
            if m.geom_bodyid[a] == 0:
                contact.add(m.geom(a).name)
            if m.geom_bodyid[b] == 0:
                contact.add(m.geom(b).name)
        assert not any(d.warning.number) and np.isfinite(d.qacc).all()
        assert max(abs(roll), abs(pitch)) < 51.0
    t = np.array(trace)
    np.savetxt(
        out / (name + ".csv"),
        t,
        delimiter=",",
        fmt="%.6f",
        header="time_s,x_m,y_m,z_m,roll_deg,pitch_deg,yaw_deg,contacts,left_cmd_rad_s,right_cmd_rad_s",
    )
    return {
        "seconds": d.time,
        "wall_s": time.perf_counter() - started,
        "speed": speed,
        "end_xyz_m": d.qpos[:3].tolist(),
        "travel_x_m": float(d.qpos[0] - xyz[0]),
        "peak_roll_pitch_deg": np.max(abs(t[:, 4:6]), axis=0).tolist(),
        "z_span_m": float(np.ptp(t[:, 3])),
        "contact_sample_fraction": float(np.mean(t[:, 7] > 0)),
        "contacts": sorted(contact),
        "warnings": d.warning.number.tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--assets", type=Path)
    p.add_argument("--render", action="store_true")
    p.add_argument("--only-render", action="store_true")
    p.add_argument("--speed", type=float, default=2.2)
    p.add_argument("--seconds", type=float, default=85)
    p.add_argument("--start", choices=list(terrain.terrain_starts()))
    args = p.parse_args()
    if args.assets:
        terrain.FIELD = args.assets.resolve()
    (ROOT / "checks").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="terrain-", dir=ROOT / "checks"))
    print("run", out, flush=True)
    m = terrain.terrain_model()
    motors = MotorLimits(m)
    report = geometry(m)
    print(report, flush=True)
    if args.render or args.only_render:
        render(m, out, motors)
    if not args.only_render:
        for name in [args.start] if args.start else terrain.terrain_starts():
            report[name] = drive(m, out, name, args.speed, args.seconds, motors=motors)
            print(name, report[name], flush=True)
    (out / "terrain.json").write_text(json.dumps(report, indent=2))
    if args.speed == 2.2 and args.seconds >= 85:
        # This reference controller keeps its flippers at the stock angles. It
        # must hit the front of the first step; it is not a stair-climbing gait.
        if "road" in report:
            assert report["road"]["travel_x_m"] > 11.9
            assert min(report["road"]["peak_roll_pitch_deg"]) > 3.0
        if "stairs" in report:
            assert "step_1" in report["stairs"]["contacts"]
            assert 0.54 < report["stairs"]["travel_x_m"] < 0.73
        if "curve" in report:
            assert report["curve"]["travel_x_m"] > 4.55
            assert report["curve"]["z_span_m"] > 0.09
        if "gravel" in report:
            assert report["gravel"]["travel_x_m"] > 4.2
            assert any(c.startswith("fixed_stone_") for c in report["gravel"]["contacts"])
    return out


if __name__ == "__main__":
    main()
