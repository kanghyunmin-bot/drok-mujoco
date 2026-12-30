"""Regression checks for the generated source chain and its independent control paths."""

import hashlib
import json
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from simulation import PERIOD, ROOT, Simulation


def validate():
    src = ET.parse(ROOT / "tests/reference/arm.xml")
    models = ROOT / "models"
    raw = mj.MjModel.from_xml_path(str(models / "drok.urdf"))
    arm = mj.MjModel.from_xml_path(str(models / "darm.urdf"))
    sim = Simulation()
    m, d = sim.m, sim.d
    assert (arm.njnt, raw.njnt, m.nu, m.neq) == (6, 31, 13, 18)
    out = {
        "mujoco": mj.__version__,
        "n_input": m.nu,
        "actuators": [m.actuator(i).name for i in range(m.nu)],
    }
    out["source_mesh_sha256"] = {}
    expected = json.loads((ROOT / "tests/reference/meshes.json").read_text())
    for filename, digest in expected.items():
        actual = hashlib.sha256((models / "meshes" / filename).read_bytes()).hexdigest()
        assert actual == digest, filename
        out["source_mesh_sha256"][filename] = actual
    assert len(out["source_mesh_sha256"]) == 7
    for name in ("darm.urdf", "drok.urdf"):
        new = ET.parse(models / name)
        for j in src.findall("joint"):
            updated = new.find(f"joint[@name='{j.get('name')}']")
            for prop in ("parent", "child", "axis", "origin"):
                assert updated.find(prop).attrib == j.find(prop).attrib
            lim = updated.find("limit")
            assert float(lim.get("upper")) > float(lim.get("lower"))
            assert min(float(lim.get(k)) for k in ["effort", "velocity"]) > 0
        for link in src.findall("link"):
            updated = new.find(f"link[@name='{link.get('name')}']")
            for part in ("mass", "origin", "inertia"):
                assert (
                    link.find("inertial/" + part).attrib == updated.find("inertial/" + part).attrib
                )
    # Independent FK, including the nonzero forearm offset. Probe common axes and signs.
    worst = 0.0
    for pose in np.r_[
        np.zeros((1, 6)), np.eye(6) * 0.27, np.deg2rad([[20, 54, -121, 15, -25, 61]])
    ]:
        sim.reset(False)
        d.qpos[sim.positions[:6]] = pose
        mj.mj_forward(m, d)
        xyz = d.body("chassis").xpos + [0.27, 0, 0.08]
        frame = np.eye(3)
        for q, source in zip(pose, src.findall("joint")):
            xyz += frame @ np.fromstring(source.find("origin").get("xyz"), sep=" ")
            axis = np.fromstring(source.find("axis").get("xyz"), sep=" ")
            observed = d.joint(source.get("name"))
            worst = max(
                worst,
                np.linalg.norm(observed.xanchor - xyz),
                np.linalg.norm(observed.xaxis - frame @ axis),
            )
            frame = frame @ R.from_rotvec(q * axis).as_matrix()
        np.testing.assert_allclose(frame, d.body("link_6").xmat.reshape(3, 3), atol=1e-8)
    assert worst < 1e-8
    out["max_fk_error"] = worst
    for tag in ("front_left", "front_right", "rear_left", "rear_right"):
        sim.reset(False)
        d.joint("lift_" + tag).qpos[0] = math.radians(30)
        mj.mj_forward(m, d)
        v = d.body("tip_" + tag).xpos - d.body(tag).xpos
        np.testing.assert_allclose([np.linalg.norm(v), v[2]], [0.230, 0.115], atol=1e-8)
    sim.reset()
    traces = []
    pairerrors = []
    drift = []
    unexpected = set()
    start = d.qpos[:3].copy()
    for i in range(int(2 * PERIOD / 0.01)):
        sim.advance(0.01)
        traces.append(sim.current())
        pairerrors.append(
            [
                d.joint("slide_a").qpos[0] - d.joint("slide_b").qpos[0],
                d.joint("slide_a").qpos[0] - 0.00765 * d.joint("pinion_turn").qpos[0],
            ]
        )
        drift.append(d.qpos[:3].copy() - start)
        for c in d.contact:
            if min(c.geom) > 0:
                unexpected.add(tuple(m.geom(i).name for i in c.geom))
        if i % 10 == 0:
            sim.prepare()
            assert np.isfinite(d.geom_xpos[sim.belts.ids]).all()
            assert np.isfinite(d.qacc).all()
    out["loop_s"] = float(d.time)
    out["excursion"] = np.ptp(traces, axis=0).tolist()
    out["gripper_error_mm"] = (1000 * np.max(np.abs(pairerrors), axis=0)).tolist()
    out["translation_range_m"] = np.ptp(drift, axis=0).tolist()
    out["return_xy_mm"] = (1000 * (d.qpos[:2] - start[:2])).tolist()
    out["non_ground_contacts"] = list(unexpected)
    out["warnings"] = d.warning.number.tolist()
    assert not unexpected and not any(out["warnings"])
    assert max(out["gripper_error_mm"]) < 0.11
    assert np.all(np.array(out["excursion"][:10]) > 0.24) and out["excursion"][10] > 0.03
    assert out["translation_range_m"][0] > 0.2 and max(abs(d.qpos[:2])) < 0.012
    for v, w, sign in ((2, 2, 1), (-2, -2, -1), (-2, 2, 0), (2, -2, 0)):
        sim.reset(False)
        sim.target[11:] = [v, w]
        sim.advance(1.8)
        yaw = 2 * math.atan2(d.qpos[6], d.qpos[3])
        if sign:
            assert sign * d.qpos[0] > 0.22 and abs(yaw) < 0.02
        else:
            assert w * yaw > 0.7
        assert not np.any(d.warning.number)
        out[f"drive_{v}_{w}"] = {"x_m": float(d.qpos[0]), "yaw_deg": math.degrees(yaw)}
    sim.reset(False)
    sim.set_control(2, -100)
    assert sim.target[2] == sim.ranges[2, 0]
    sim.paused = True
    before = d.qpos.copy()
    sim.advance(0.5)
    np.testing.assert_array_equal(d.qpos, before)
    sim.reset()
    np.testing.assert_allclose(sim.d.qpos, m.key_qpos[0], atol=1e-9)
    out["motors"] = validate_motors(sim)
    out["control"] = validate_ik(sim)
    return out


def validate_motors(sim):
    """Probe actual actuator forces, including gearing, drive/brake and reset."""
    from motors import inventory

    m, d = sim.m, sim.d
    model = inventory()["motors"]
    assert len({a["id"] for a in model}) == len(model) == 16
    assert [a["model"] for a in model] == (
        ["X6-40"] * 4 + ["X4-36"] * 2 + ["X4-3"] + ["X6-40"] * 4 + ["X4-3"] + ["X8-20"] * 4
    )
    np.testing.assert_allclose(m.body_mass.sum(), 31.76294329, atol=1e-7, rtol=0)
    peak = np.array([40, 80, 40, 34, 34, 3, 76, 76, 76, 76, 60, 38, 38])
    for filename in ("darm.urdf", "drok.urdf"):
        root = ET.parse(ROOT / "models" / filename)
        for index, j in enumerate(sim.jids[:6] if filename == "darm.urdf" else sim.jids):
            lim = root.find(f"joint[@name='{m.joint(j).name}']/limit")
            assert float(lim.get("effort")) == peak[index]
    for sign in (1, -1):
        sim.reset(False)
        d.ctrl[:] = sim.ranges[:, int(sign > 0)]
        # Counter-rotating shafts demand more than 38 N·m from each track servo.
        d.qvel[sim.velocities[-2:]] = -4 * sign
        sim.prepare()
        np.testing.assert_allclose(d.actuator_force, sign * peak, atol=1e-7)
        np.testing.assert_allclose(d.qfrc_actuator[sim.velocities], sign * peak, atol=1e-7)
        telemetry = sim.motors.sample(d)
        shafts = [40] * 4 + [34, 34, 3] + [40] * 4 + [60 * 0.00765 / 0.85] + [20] * 4
        np.testing.assert_allclose(telemetry["torque_nm"], sign * np.array(shafts), atol=1e-6)
        np.testing.assert_allclose(telemetry["speed_rpm"][-4:], -sign * 4 * 30 / np.pi, atol=5e-5)
        # Rated, power-limited, overspeed and braking regimes on the same plant.
        sim.reset(False)
        d.qvel[sim.velocities] = (
            sign
            * np.array([90, 90, 109, 83, 111, 200, 45, 54.5, 45, 54.5, 200 * 0.00765, 190, 220])
            * np.pi
            / 30
        )
        sim.prepare()
        upper = sign * m.actuator_forcerange[:, int(sign > 0)]
        np.testing.assert_allclose(
            upper,
            [18, 36, 0, 10.5, 0, 30 * 30 / (200 * np.pi), 34.2, 0, 34.2, 0, 60, 19, 0],
            atol=1e-7,
        )
        assert np.all(-sign * m.actuator_forcerange[:, int(sign < 0)] > 0)
        assert np.all(
            np.abs(d.actuator_force * d.qvel[sim.velocities])
            <= [170, 340, 170, 100, 100, 30, 161.5, 161.5, 161.5, 161.5, 25.5, 380, 380]
        )
        # One production integration step at half-way between rated and free speed.
        sim.reset(False)
        d.qvel[sim.velocities[0]] = sign * 99.5 * np.pi / 30
        d.ctrl[0] = sim.target[0] = sign * 2.4
        sim.advance(sim.dt)
        np.testing.assert_allclose(d.actuator_force[0], sign * 9.0, atol=1e-7)
        sim.reset(False)
        np.testing.assert_allclose(m.actuator_forcerange, np.column_stack((-peak, peak)))
    return {
        "motor_count": len(model),
        "axis_peak_Nm_or_N": peak.tolist(),
        "mass_kg": m.body_mass.sum(),
    }


def validate_ik(sim):
    from arm_control import Controller

    controller = Controller(sim)
    cases = {}
    for label, offset, locked in (
        ("forward_mm", [0.100, 0, 0], False),
        ("side_mm", [0, 0.100, 0], False),
        ("up_mm", [0, 0, 0.100], False),
        ("fixed_tool_mm", [0, 0.03, 0.04], True),
        ("outside_mm", [1.6, 0.2, 0], False),
    ):
        controller.apply({"op": "home"})
        sim.advance(0.50)
        sim.prepare()
        pos = sim.d.site("tcp").xpos.copy()
        rotation = sim.d.site("tcp").xmat.reshape(3, 3).copy()
        seed = sim.d.qpos.copy()
        assert controller.apply(
            {"op": "tcp", "phase": "start", "point": pos + offset, "locked": locked}
        )
        # An IK callback may change targets but must never teleport the robot.
        np.testing.assert_array_equal(sim.d.qpos, seed)
        assert np.all(sim.target >= sim.ranges[:, 0]) and np.all(sim.target <= sim.ranges[:, 1])
        sim.advance(3.0 if label == "outside_mm" else 1.8)
        sim.prepare()
        state = controller.state()
        assert np.isfinite(sim.d.qpos).all() and not any(state["warnings"])
        if label == "outside_mm":
            assert state["residual"] > 0.5 and state["distance"] > 0.5
        else:
            assert state["distance"] < 0.0006
        cases[label] = state["distance"] * 1000
        if locked:
            angle = R.from_matrix(rotation @ sim.d.site("tcp").xmat.reshape(3, 3).T).magnitude()
            cases["lock_error_deg"] = float(np.degrees(angle))
            assert angle < 0.005
    controller.apply({"op": "home"})
    baseline = sim.target.copy()
    for invalid in [
        {"op": "tcp", "point": [0, 0, float("nan")], "phase": "start"},
        {"op": "joint", "index": -1, "value": 100.0},
        {"op": "drive", "dir": "invalid"},
    ]:
        assert not controller.apply(invalid)
        np.testing.assert_array_equal(sim.target, baseline)
    assert controller.apply({"op": "drive", "dir": "forward"})
    controller.drive_end = 0.0
    controller.expire()
    assert not np.any(sim.target[11:])
    return cases


if __name__ == "__main__":
    checks = ROOT / "checks"
    checks.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="validation-", dir=checks))
    print(dest, flush=True)
    result = validate()
    (dest / "physics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "source_mesh_sha256"}, indent=2))
