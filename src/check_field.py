"""Drive tests for the actual integrated terrain model, with moving stones and telemetry."""

import json
import math
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from arm_control import Controller
from check_terrain import lane, orientation
from light_model import LightModel
from simulation import STATE, Simulation


def check(s, c, light, name, out, record=None):
    assert c.apply(dict(op="course", name=name))
    assert not s.auto and not s.paused and s.d.time == 0
    xyz = np.array(s.starts[name])
    s.advance(0.8)
    s.prepare()
    d = s.d
    baseline = d.xpos[s.robot_end :].copy()
    start = d.qpos[:3].copy()
    target = 12.25 if name == "road" else 4.40
    limit = 105 if name == "road" else 36
    assert np.linalg.norm(start[:2] - xyz[:2]) < 0.002
    np.testing.assert_allclose(start[2], xyz[2] + 0.0974, atol=0.002)
    trace = []
    touched = set()
    fk = 0.0
    for i in range(50 * limit):
        x, y, z = d.qpos[:3]
        if x > xyz[0] + target:
            break
        if not i % 2:
            roll, pitch, yaw = orientation(d)
            desired = lane(x + 0.85) if name == "road" else xyz[1]
            turn = math.atan2(desired - y, 0.85) - math.radians(yaw)
            throttle = 2.35 / 3.7 * (1.0 - 0.56 * min(abs(turn), 1.0)) if name == "road" else 0.90
            steer = float(np.clip(-5.8 * turn / 3.7, -0.932, 0.932))
            norm = max(1.0, math.hypot(throttle, steer))
            steer /= norm
            throttle /= norm
            assert c.apply(dict(op="stick", x=steer, y=throttle))
        s.advance(0.02)
        if record is not None:
            record(d)
        if not i % 5:
            s.prepare()
            state = c.state()
            fk = max(fk, light.update(state)["fk_mm"])
            names = {
                n
                for pair in state["contacts"]
                for n in pair
                if n.startswith(("step_", "fixed_stone_", "stone_"))
            }
            touched.update(names)
            trace.append(
                [
                    d.time,
                    *d.qpos[:3],
                    *orientation(d),
                    len(state["contacts"]),
                    state["load_n"],
                    *d.ctrl[11:],
                ]
            )
            assert not any(d.warning.number) and np.isfinite(d.qacc).all()
    c.apply(dict(op="drive", dir="stop"))
    s.advance(1.0)
    s.prepare()
    a = np.array(trace)
    np.savetxt(
        out / (name + ".csv"),
        a,
        delimiter=",",
        fmt="%.6f",
        header="time_s,x_m,y_m,z_m,roll_deg,pitch_deg,yaw_deg,robot_contacts,normal_sum_n,left_rad_s,right_rad_s",
    )
    moved = np.linalg.norm(d.xpos[s.robot_end :] - baseline, axis=1)
    record = dict(
        duration_s=d.time,
        delta_x_m=d.qpos[0] - xyz[0],
        goal_m=target,
        peak_z_m=a[:, 3].max() - xyz[2],
        roll_pitch_peak=np.max(abs(a[:, 4:6]), axis=0).tolist(),
        min_robot_contacts=int(a[:, 7].min()),
        max_fk_mm=fk,
        final_xyz=d.qpos[:3].tolist(),
        touched=sorted(touched),
        loose_moved_over_mm=int(sum(moved > 0.001)),
        max_rock_mm=1000 * moved.max(),
        warnings=d.warning.number.tolist(),
    )
    print(name, record, flush=True)
    return record


def main():
    (STATE / "checks").mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(dir=STATE / "checks", prefix="integrated-"))
    print(out, flush=True)
    s = Simulation(True)
    c = Controller(s)
    l = LightModel()
    trial = {}
    for name in ("stairs", "gravel", "curve", "road"):
        trial[name] = check(s, c, l, name, out)
        (out / "field.json").write_text(json.dumps(trial, indent=2))
    for name, t in trial.items():
        assert t["delta_x_m"] >= t["goal_m"] - 0.08 and t["max_fk_mm"] < 0.001, name
        assert not any(t["warnings"])
    assert all("step_" + str(i) in trial["stairs"]["touched"] for i in range(1, 8))
    assert any(n.startswith("stone_") for n in trial["gravel"]["touched"])
    assert trial["gravel"]["max_rock_mm"] > 1
    before = s.d.qpos.copy()
    for invalid in [
        dict(op="course", name="missing"),
        dict(op="stick", x=float("nan"), y=0),
        dict(op="stick", x=1.1, y=0),
    ]:
        assert not c.apply(invalid)
        np.testing.assert_equal(s.d.qpos, before)
    print("All field checks passed", flush=True)


if __name__ == "__main__":
    main()
