"""Continuous, real-time MuJoCo control for the CK chassis and the DARM arm."""

import math
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from motors import MotorLimits

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "models" / "scene.xml"
# Debian installs immutable assets under /usr/share. Source checkouts stay self-contained.
STATE = Path(os.environ.get("DROK_STATE_DIR", ROOT))
# Time (s), arm joint targets (degrees), FL FR RL RR pitch (degrees), per-jaw
# travel (mm), equal drive speed (rad/s). The demo only commands actuators.
CUES = [
    (0, [0, 67, -141, 31, -12, -18], [27.5143, 27.5143, 53.1714, 53.1714], 35, 0),
    (2.8, [-24, 51, -124, -2, -31, 8], [52, 52, 35, 35], 45, 0),
    (5.6, [8, 22, -125, 6, -16, 49], [17, 17, 43, 43], 50, 0),
    (7.7, [15, 17, -135, 0, 1, 68], [12, 12, 55, 55], 45, 0),
    (9.2, [15, 17, -135, 0, 1, 68], [12, 12, 55, 55], 9, 0),
    (12, [26, 42, -130, -40, 11, -28], [45, 28, 30, 48], 13, 0),
    (14.6, [0, 67, -141, 31, -12, -18], [37, 37, 25, 25], 35, 0),
    (15.4, [0, 67, -141, 31, -12, -18], [37, 37, 25, 25], 35, 1.45),
    (16.7, [0, 67, -141, 31, -12, -18], [45, 45, 20, 20], 35, 1.45),
    (17.5, [0, 67, -141, 31, -12, -18], [49, 49, 27, 27], 35, 0),
    (18.3, [0, 67, -141, 31, -12, -18], [49, 49, 27, 27], 35, -1.45),
    (19.6, [0, 67, -141, 31, -12, -18], [34, 34, 44, 44], 35, -1.45),
    (20.4, [0, 67, -141, 31, -12, -18], [27.5143, 27.5143, 53.1714, 53.1714], 35, 0),
    (21.6, [0, 67, -141, 31, -12, -18], [27.5143, 27.5143, 53.1714, 53.1714], 35, 0),
]
TIMES = np.array([p[0] for p in CUES])
TARGETS = np.array(
    [np.r_[np.deg2rad(arm + flips), jaw / 1000, speed, speed] for _, arm, flips, jaw, speed in CUES]
)
PERIOD = TIMES[-1]
TITLES = [
    "베이스 회전",
    "팔 전개",
    "손목 정렬",
    "그리퍼 닫기",
    "팔 회수",
    "플리퍼 정렬",
    "전진",
    "전진",
    "감속",
    "후진",
    "후진",
    "복귀",
    "준비 자세",
]


def demo(t):
    t = t % PERIOD
    k = min(len(TIMES) - 2, int(np.searchsorted(TIMES, t, side="right")) - 1)
    u = (t - TIMES[k]) / (TIMES[k + 1] - TIMES[k])
    blend = u * u * u * (10 + u * (-15 + 6 * u))
    return TARGETS[k] + blend * (TARGETS[k + 1] - TARGETS[k]), k


class Belts:
    """Advect non-contact mesh instances along each CAD track, without changing dynamics."""

    def __init__(self, model):
        groups = {}
        for k in range(model.ngeom):
            name = model.geom(k).name
            if name.startswith("belt_"):
                groups.setdefault(name.rsplit("_", 1)[0], []).append(k)
        self.rows = []
        for key, ids in groups.items():
            section = key[5:].split("__")[0]
            side = section.split("_")[-1]
            drive = model.joint("drive_" + side + "_spin").qposadr[0]
            lift = (
                model.joint("lift_" + section).qposadr[0] if not section.startswith("main") else -1
            )
            self.rows.append((ids, drive, lift, 1 if section.startswith("front") else -1))
        self.ids = np.concatenate([row[0] for row in self.rows])
        self.follow = np.concatenate([np.roll(row[0], -1) for row in self.rows])
        self.body = model.geom_bodyid[self.ids]
        self.p = model.geom_pos[self.ids].copy()
        self.dp = model.geom_pos[self.follow] - self.p
        self.q = model.geom_quat[self.ids].copy()
        q1 = model.geom_quat[self.follow].copy()
        q1[np.sum(q1 * self.q, axis=1) < 0] *= -1
        self.dq = q1 - self.q
        self.row_index = np.repeat(np.arange(len(self.rows)), [len(x[0]) for x in self.rows])

    def local_poses(self, data):
        angles = [
            data.qpos[drive] + (sgn * data.qpos[lift] if lift >= 0 else 0)
            for _, drive, lift, sgn in self.rows
        ]
        # 35 teeth and one pad per two links. Repeated CAD geometry cycles once per pitch.
        phase = np.mod(np.asarray(angles) * 35 / (4 * math.pi), 1)[self.row_index, None]
        pos = self.p + phase * self.dp
        quat = self.q + phase * self.dq
        quat /= np.linalg.norm(quat, axis=1, keepdims=True)
        return pos, quat

    def paint(self, data):
        pos, quat = self.local_poses(data)
        w, x, y, z = quat.T
        R = np.stack(
            [
                1 - 2 * (y * y + z * z),
                2 * (x * y - w * z),
                2 * (x * z + w * y),
                2 * (x * y + w * z),
                1 - 2 * (x * x + z * z),
                2 * (y * z - w * x),
                2 * (x * z - w * y),
                2 * (y * z + w * x),
                1 - 2 * (x * x + y * y),
            ],
            axis=1,
        ).reshape(-1, 3, 3)
        body_R = data.xmat[self.body].reshape(-1, 3, 3)
        data.geom_xpos[self.ids] = data.xpos[self.body] + np.einsum("nij,nj->ni", body_R, pos)
        data.geom_xmat[self.ids] = (body_R @ R).reshape(-1, 9)


class Simulation:
    def __init__(self, terrain=False):
        self.terrain = bool(terrain)
        if terrain:
            from field import field_model
            from terrain import terrain_starts

            self.m = field_model()
            self.starts = terrain_starts()
            self.robot_end = self.m.body("pebble_0").id
            self.robot_nq = int(self.m.joint("pebble_0_free").qposadr[0])
        else:
            self.m = mj.MjModel.from_xml_path(str(SCENE))
            self.starts = {"flat": (0.0, 0.0, 0.0)}
            self.robot_end = self.m.nbody
            self.robot_nq = self.m.nq
        self.course = next(iter(self.starts))
        self.report_q = np.r_[
            np.arange(7),
            [
                int(self.m.jnt_qposadr[i])
                for i in range(1, self.m.njnt)
                if self.m.jnt_qposadr[i] < self.robot_nq
                and not self.m.joint(i).name.startswith("support_")
            ],
        ].astype(int)
        if len(self.report_q) != 38:
            raise ValueError("DROK joint order has changed")
        self.motors = MotorLimits(self.m)
        self.d = mj.MjData(self.m)
        self.dt = self.m.opt.timestep
        self.jids = self.m.actuator_trnid[:, 0]
        self.positions = self.m.jnt_qposadr[self.jids]
        self.velocities = self.m.jnt_dofadr[self.jids]
        self.ranges = self.m.actuator_ctrlrange.copy()
        self.speed = np.array([1.3, 1.25, 1.6, 2.1, 1.8, 2.5] + [1.6] * 4 + [0.050, 5, 5])
        self.belts = Belts(self.m)
        self.reset()

    def reset(self, auto=True, course=None):
        if course is not None:
            if course not in self.starts:
                raise ValueError("Invalid course")
            self.course = course
        mj.mj_resetDataKeyframe(self.m, self.d, 0)
        self.d.qpos[:3] += self.starts[self.course]
        self.target = self.d.ctrl.copy()
        self.auto = auto
        self.paused = False
        self.elapsed = 0.0
        self.segment = 0
        self.fraction = 0.0
        self.prepare()

    def manual(self):
        if self.auto:
            self.target[:] = self.d.ctrl
            self.target[11:] = 0
        self.auto = False

    def set_control(self, i, value):
        self.manual()
        self.target[i] = np.clip(value, *self.ranges[i])

    def resume_demo(self):
        # Slew toward the first cue if the operator stopped mid-motion.
        self.elapsed = 0.0
        self.auto = True
        self.paused = False

    def current(self):
        return np.r_[self.d.qpos[self.positions[:11]], self.d.qvel[self.velocities[11:]]]

    def advance(self, seconds):
        if self.paused:
            return
        self.fraction += seconds
        steps = int((self.fraction + 1e-10) / self.dt)
        self.fraction -= steps * self.dt
        while steps > 0:
            # Five physics steps per 100 Hz servo update.
            n = min(steps, 5)
            delta = n * self.dt
            if self.auto:
                self.elapsed += delta
                self.target, self.segment = demo(self.elapsed)
            move = self.speed * delta
            self.d.ctrl[:] += np.clip(self.target - self.d.ctrl, -move, move)
            self.motors.step(self.d, n)
            steps -= n

    def prepare(self):
        # Synchronize displayed effort with the new velocity, including after reset.
        self.motors.apply(self.d)
        mj.mj_forward(self.m, self.d)
        self.belts.paint(self.d)


if __name__ == "__main__":
    s = Simulation()
    self_contacts = set()
    for i in range(round(PERIOD * 100)):
        s.advance(0.01)
        s.prepare()
        for c in s.d.contact:
            if min(c.geom) > 0:
                self_contacts.add(tuple(s.m.geom(j).name for j in c.geom))
        if i % 100 == 0:
            print(
                round(s.d.time, 3),
                s.d.qpos[:3].round(3),
                s.d.site("tcp").xpos.round(3),
                "contacts",
                s.d.ncon,
            )
    print("other contacts", self_contacts, "warnings", s.d.warning.number)
