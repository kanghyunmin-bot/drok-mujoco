"""Gearhead ratings, estimated transmission layout and per-step drive limits.

See docs/motors.md. All rotational ratings refer to the geared output shaft.
Positive rotation is defined by the driven joint, including in paired drives.
"""

from dataclasses import asdict, dataclass

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class Motor:
    version: str
    volts: int
    watts: int
    reduction: int
    grams: int
    rated: float
    peak: float
    rpm: int
    free_rpm: int
    page: str


# No-load endpoints other than X4-36 are model estimates, see docs/motors.md.
MODELS = {
    "X6-40": Motor("V2", 48, 170, 36, 590, 18, 40, 90, 109, "x6-40-details"),
    "X4-36": Motor("V4", 24, 100, 36, 360, 10.5, 34, 83, 111, "x4-36details"),
    "X4-3": Motor("V2", 24, 30, 6, 300, 1.5, 3, 200, 250, "x4-3-details"),
    "X8-20": Motor("V3", 48, 200, 6, 780, 10, 20, 190, 220, "x8-20-details"),
}
X4_SHEET = "https://files.seeedstudio.com/products/Myactuator/X4-P36-36-Datasheet.pdf#page=1"


@dataclass(frozen=True)
class Axis:
    actuator: str
    label: str
    model: str
    count: int = 1
    ratio: float = 1.0
    efficiency: float = 1.0


# External reduction only. For the rack the conversion is radians per metre.
PINION = 0.00765
RACK_LIMIT_N = 60.0
AXES = (
    Axis("J1_base", "J1 베이스", "X6-40"),
    Axis("J2_shoulder", "J2 어깨", "X6-40", 2),
    Axis("J3_elbow", "J3 팔꿈치", "X6-40"),
    Axis("J4_forearm", "J4 전완", "X4-36"),
    Axis("J5_wrist", "J5 손목", "X4-36"),
    Axis("J6_tool", "J6 공구", "X4-3"),
    Axis("front_left", "앞 왼쪽 플리퍼", "X6-40", 1, 36 / 18, 0.95),
    Axis("front_right", "앞 오른쪽 플리퍼", "X6-40", 1, 36 / 18, 0.95),
    Axis("rear_left", "뒤 왼쪽 플리퍼", "X6-40", 1, 36 / 18, 0.95),
    Axis("rear_right", "뒤 오른쪽 플리퍼", "X6-40", 1, 36 / 18, 0.95),
    Axis("jaw_open_m", "그리퍼", "X4-3", 1, 1 / PINION, 0.85),
    Axis("drive_left", "왼쪽 궤도", "X8-20", 2, 22 / 22, 0.95),
    Axis("drive_right", "오른쪽 궤도", "X8-20", 2, 22 / 22, 0.95),
)
INSTANCE = np.repeat(np.arange(len(AXES)), [a.count for a in AXES])
SHAFTS = [MODELS[a.model] for a in AXES]
RATIO = np.array([a.ratio for a in AXES])
TRANSFER = np.array([a.count * a.efficiency for a in AXES])
GAIN = RATIO * TRANSFER
RATED = np.array([s.rated for s in SHAFTS]) * GAIN
PEAK = np.array([s.peak for s in SHAFTS]) * GAIN
PEAK[10] = min(PEAK[10], RACK_LIMIT_N)
RATED_SPEED = np.array([s.rpm for s in SHAFTS]) * (np.pi / 30) / RATIO
FREE_SPEED = np.array([s.free_rpm for s in SHAFTS]) * (np.pi / 30) / RATIO
POWER = np.minimum(np.array([s.watts for s in SHAFTS]) * TRANSFER, RATED * RATED_SPEED)
SLOPE = RATED / (FREE_SPEED - RATED_SPEED)


def inventory():
    """Stable display IDs, not addresses on a hardware bus."""
    motors = []
    for i, axis in enumerate(AXES):
        for unit in range(axis.count):
            motors.append(
                dict(
                    id=f"M{len(motors) + 1:02d}",
                    axis=i,
                    name=axis.label + ((" A", " B")[unit] if axis.count > 1 else ""),
                    limit=round(PEAK[i].item(), 6),
                    **asdict(axis),
                )
            )
    return {
        "motors": motors,
        "ratings": {
            name: dict(
                **asdict(spec),
                url="https://www.myactuator.com/" + spec.page,
                sheet=X4_SHEET if name == "X4-36" else None,
            )
            for name, spec in MODELS.items()
        },
    }


class MotorLimits:
    """Constrain the MuJoCo servo itself, before it contributes to dynamics."""

    def __init__(self, model):
        ids = model.actuator_trnid[:, 0]
        if [model.actuator(i).name for i in range(model.nu)] != [a.actuator for a in AXES]:
            raise ValueError("Actuator order does not match the motor inventory")
        if not (model.actuator_forcelimited.all() and model.jnt_actfrclimited[ids].all()):
            raise ValueError("Both joint and actuator limits must be enabled")
        peak = np.column_stack((-PEAK, PEAK))
        if not (
            np.allclose(model.actuator_forcerange, peak)
            and np.allclose(model.jnt_actfrcrange[ids], peak)
            and np.allclose(model.actuator_gear[:, 0], 1)
        ):
            raise ValueError("MJCF limits or gearing do not match the motor inventory")
        self.model = model
        self.velocity = model.jnt_dofadr[ids]
        self.bounds = model.actuator_forcerange

    def apply(self, data):
        # Generalized effort is N·m for hinges and N for the rack. Motion can
        # back-drive a shaft above its free speed, so preserve braking authority.
        speed = data.qvel[self.velocity]
        magnitude = np.abs(speed)
        brake = np.minimum(PEAK, POWER / np.maximum(magnitude, 1e-9))
        drive = np.where(
            magnitude > RATED_SPEED,
            np.minimum(brake, np.maximum(0, (FREE_SPEED - magnitude) * SLOPE)),
            brake,
        )
        self.bounds[:, 0] = -np.where(speed < 0, drive, brake)
        self.bounds[:, 1] = np.where(speed > 0, drive, brake)

    def step(self, data, count):
        for _ in range(count):
            self.apply(data)
            mj.mj_step(self.model, data)

    def sample(self, data):
        """Split the actual, post-limit actuator effort over the assumed motors."""
        effort = data.actuator_force
        speed = data.qvel[self.velocity]
        # A blocked positive or negative effort is exactly zero. Retain the
        # motoring limit in that case instead of displaying the braking limit.
        negative = (effort < 0) | ((effort == 0) & (speed < 0))
        cap = np.where(negative, -self.bounds[:, 0], self.bounds[:, 1])
        return {
            "torque_nm": (effort / GAIN)[INSTANCE].round(6).tolist(),
            "speed_rpm": (speed * RATIO * (30 / np.pi))[INSTANCE].round(4).tolist(),
            "limit_nm": (cap / GAIN)[INSTANCE].round(6).tolist(),
        }
