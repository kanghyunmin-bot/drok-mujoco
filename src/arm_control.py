"""Local task-space control of the simulated DROK. No hardware interfaces."""

import math
import time

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


class ArmIK:
    """Bounded, damped Jacobian IK on a private MuJoCo data object."""

    def __init__(self, sim):
        self.m = m = sim.m
        self.d = mj.MjData(m)
        self.site = m.site("tcp").id
        self.q = sim.positions[:6]
        self.v = sim.velocities[:6]
        self.kp = m.actuator_gainprm[:6, 0].copy()
        self.limits = sim.ranges[:6].copy()
        self.arm_bodies = {
            m.body(name).id
            for name in (
                "link_1",
                "link_2",
                "link_3",
                "link_4",
                "link_5",
                "link_6",
                "tool_base",
                "jaw_a",
                "jaw_b",
                "pinion",
            )
        }
        self.jp = np.empty((3, m.nv))
        self.jr = np.empty_like(self.jp)
        self.last = None
        self.rotation = None
        self.residual = 0.0
        self.angular = 0.0

    def clear(self):
        self.last = self.rotation = None
        self.residual = self.angular = 0.0

    def collision(self):
        for c in self.d.contact:
            if c.dist < -0.00005 and any(
                int(self.m.geom_bodyid[i]) in self.arm_bodies for i in c.geom
            ):
                return True
        return False

    def solve(self, actual, target, fixed=False):
        m, d = self.m, self.d
        d.qpos[:] = actual.qpos
        d.qvel[:] = 0.0
        if self.last is not None:
            d.qpos[self.q] = self.last
        mj.mj_fwdPosition(m, d)
        if fixed and self.rotation is None:
            self.rotation = actual.site_xmat[self.site].reshape(3, 3).copy()
        if not fixed:
            self.rotation = None

        def error():
            xyz = target - d.site_xpos[self.site]
            if not fixed:
                return xyz
            orient = self.rotation @ d.site_xmat[self.site].reshape(3, 3).T
            return np.r_[xyz, 0.20 * Rotation.from_matrix(orient).as_rotvec()]

        # The line search keeps the previous valid pose on a blocked step.
        delta = error()
        for _ in range(36):
            norm = np.linalg.norm(delta)
            if norm < 0.00020:
                break
            mj.mj_jacSite(m, d, self.jp, self.jr, self.site)
            J = self.jp[:, self.v]
            if fixed:
                J = np.vstack((J, 0.20 * self.jr[:, self.v]))
            prev = d.qpos[self.q].copy()
            # Freeze saturated coordinates only when this step would push outward.
            damping = 0.008 + min(norm, 0.16) * 0.12
            for _ in range(6):
                step = J.T @ np.linalg.solve(J @ J.T + (damping**2) * np.eye(len(delta)), delta)
                stop = ((prev <= self.limits[:, 0] + 1e-6) & (step < 0)) | (
                    (prev >= self.limits[:, 1] - 1e-6) & (step > 0)
                )
                if not stop.any():
                    break
                J[:, stop] = 0.0
            step *= min(1.0, 0.15 / max(np.max(np.abs(step)), 1e-9))
            for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
                d.qpos[self.q] = np.clip(prev + scale * step, *self.limits.T)
                mj.mj_fwdPosition(m, d)
                attempt = error()
                if np.linalg.norm(attempt) < norm - 1.0e-7 and not self.collision():
                    delta = attempt
                    break
            else:
                d.qpos[self.q] = prev
                break
        # Convert kinematic goal to a position servo reference including the static load.
        mj.mj_forward(m, d)
        delta = error()
        self.residual = float(np.linalg.norm(delta[:3]))
        self.angular = math.degrees(np.linalg.norm(delta[3:]) / 0.20) if fixed else 0.0
        self.last = d.qpos[self.q].copy()
        return np.clip(self.last + d.qfrc_bias[self.v] / self.kp, *self.limits.T)


class Controller:
    def __init__(self, sim):
        self.sim = sim
        self.ik = ArmIK(sim)
        self.received = 0
        self.rejected = 0
        self.last_action = "start"
        self.drag_count = 0
        self.clear()

    def clear(self):
        self.ik.clear()
        self.goal = None
        self.locked = False
        self.drive_end = None

    def drive_stop(self):
        if self.drive_end is not None:
            self.sim.target[11:] = 0.0
            self.drive_end = None

    def expire(self):
        if self.drive_end is not None and time.monotonic() >= self.drive_end:
            self.drive_stop()

    def apply(self, event):
        """Validate complete messages before changing any simulation state."""
        try:
            op = event["op"]
            if op == "tcp":
                goal = np.asarray(event["point"], dtype=float)
                if goal.shape != (3,) or not np.isfinite(goal).all() or np.max(abs(goal)) > 1e4:
                    raise ValueError()
                if event.get("phase") not in ("start", "update", "end", "set"):
                    raise ValueError()
            elif op in ("jaw", "joint", "pair"):
                value = float(event["value"])
                if not np.isfinite(value):
                    raise ValueError()
                if op == "joint" and (
                    type(event["index"]) is not int or not 0 <= event["index"] < 10
                ):
                    raise ValueError()
                if op == "pair" and event["end"] not in ("front", "rear"):
                    raise ValueError()
            elif op == "course":
                if event["name"] not in self.sim.starts:
                    raise ValueError()
            elif op == "stick":
                x, y = float(event["x"]), float(event["y"])
                if not (-1 <= x <= 1 and -1 <= y <= 1):
                    raise ValueError()
                drive = np.array([3.7 * y + 3.7 * x, 3.7 * y - 3.7 * x])
                drive *= min(1.0, 4.2 / max(abs(drive).max(), 1e-9))
            elif op == "drive":
                drive = {
                    "forward": (2.2, 2.2),
                    "reverse": (-2.2, -2.2),
                    "left": (-1.9, 1.9),
                    "right": (1.9, -1.9),
                    "stop": (0.0, 0.0),
                }[event["dir"]]
            elif op not in ("home", "hold", "demo", "pause", "resume"):
                raise ValueError()
        except (ValueError, TypeError, KeyError, OverflowError):
            self.rejected += 1
            return False
        sim = self.sim
        self.received += 1
        self.last_action = op
        if op == "pause":
            self.drive_stop()
            sim.paused = True
            return True
        if op == "resume":
            sim.paused = False
            return True
        if op in ("home", "course"):
            self.clear()
            sim.reset(False, course=event["name"] if op == "course" else None)
            return True
        if op == "demo":
            self.clear()
            sim.resume_demo()
            return True
        sim.manual()
        sim.paused = False
        if op == "hold":
            self.clear()
            sim.target[:] = sim.d.ctrl
            sim.target[11:] = 0.0
        elif op == "tcp":
            sim.target[11:] = 0.0
            self.drive_end = None
            if event["phase"] in ("start", "set") or self.goal is None:
                self.ik.clear()
                self.drag_count += int(event["phase"] == "start")
            self.locked = event.get("locked") is True
            self.goal = goal.copy()
            sim.target[:6] = self.ik.solve(sim.d, self.goal, self.locked)
        elif op == "jaw":
            sim.set_control(10, (value - 6) / 2000)
        elif op == "joint":
            if event["index"] < 6:
                self.ik.clear()
                self.goal = None
            sim.set_control(event["index"], math.radians(value))
        elif op == "pair":
            start = 6 if event["end"] == "front" else 8
            for k in (start, start + 1):
                sim.set_control(k, math.radians(value))
        elif op in ("drive", "stick"):
            self.ik.clear()
            self.goal = None
            sim.target[11:] = drive
            self.drive_end = time.monotonic() + 0.42 if any(drive) else None
        return True

    def state(self):
        sim = self.sim
        d = sim.d
        tcp = d.site("tcp").xpos
        mode = (
            "pause"
            if sim.paused
            else "demo"
            if sim.auto
            else "ik"
            if self.goal is not None
            else "manual"
        )
        from field import robot_contacts

        contacts = robot_contacts(sim.m, d, sim.robot_end)
        return {
            **contacts,
            "actuation": d.actuator_force.round(5).tolist(),
            "motors": sim.motors.sample(d),
            "ctrl": d.ctrl.round(8).tolist(),
            "joint_rates": d.qvel[sim.velocities].round(6).tolist(),
            "iterations": int(max(d.solver_niter)),
            "course": sim.course,
            "pebble_pose": d.qpos[sim.robot_nq :].reshape(-1, 7).round(7).tolist()
            if sim.terrain
            else [],
            "stones": d.xpos[sim.robot_end :].round(4).tolist() if sim.course == "gravel" else [],
            "time": round(d.time, 4),
            "mode": mode,
            "q": d.qpos[sim.report_q].tolist(),
            "target": sim.target.tolist(),
            "tcp": tcp.tolist(),
            "joints": sim.current().tolist(),
            "goal": self.goal.tolist() if self.goal is not None else None,
            "distance": float(np.linalg.norm(self.goal - tcp)) if self.goal is not None else None,
            "residual": self.ik.residual,
            "angle": self.ik.angular,
            "locked": self.locked,
            "rx": self.received,
            "bad": self.rejected,
            "last": self.last_action,
            "drags": self.drag_count,
            "warnings": d.warning.number.tolist(),
        }
