"""Physical additions for the field session. Keep the flat reference model immutable."""

import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

COURSES = {"road": "비포장도로", "stairs": "계단", "curve": "곡면", "gravel": "자갈밭"}
ROCKS = 18


def loose_stones(root):
    """Seed a separate set of free solids where they do not overlap embedded stones."""
    import terrain

    world = root.find("worldbody")
    q0 = root.find("./keyframe/key")
    occupied = terrain.terrain_fixed_gravel().tolist()
    rng = np.random.default_rng(251229)
    start = terrain.terrain_starts()["gravel"]

    def fmt(x):
        return " ".join(f"{v:.10g}" for v in x)

    for i in range(ROCKS):
        for _ in range(200):
            x = start[0] + rng.uniform(1.07, 4.12)
            y = start[1] + (-1 if i % 2 else 1) * rng.uniform(0.13, 0.29)
            if all((x - a) ** 2 + (y - b) ** 2 > (r + 0.034) ** 2 for a, b, r in occupied):
                break
        else:
            raise ValueError("No room for moving gravel")
        occupied.append((x, y, 0.034))
        radius = 0.018 if i % 3 else 0.027
        z = float(terrain.terrain_heights(x, y)) + 1.25 * radius
        yaw = rng.uniform(0, 2 * np.pi)
        quat = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        body = ET.SubElement(world, "body", name=f"pebble_{i}", pos=fmt([x, y, z]), quat=fmt(quat))
        ET.SubElement(body, "freejoint", name=f"pebble_{i}_free")
        # Approximate a flattened solid rock with a rounded contact surface.
        radii = np.array([radius, radius * 0.83, radius * 0.64])
        mass = 4 * math.pi / 3 * np.prod(radii) * 2520
        inertia = mass / 5 * (np.sum(radii**2) - radii**2)
        ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass), diaginertia=fmt(inertia))
        ET.SubElement(
            body,
            "geom",
            name=f"stone_{i}",
            type="ellipsoid",
            size=fmt(radii),
            group="3",
            rgba="0 0 0 0",
            contype="32",
            conaffinity="63",
            friction=".72 .001 .0006",
            condim="6",
            solref=".008 1",
            solimp=".92 .98 .001",
        )
        ET.SubElement(
            body,
            "geom",
            name=f"pebble_visual_{i}",
            type="mesh",
            mesh="gravel0" if i % 3 else "gravel1",
            group="2",
            rgba=".39 .35 .31 1",
            contype="0",
            conaffinity="0",
        )
        q0.set("qpos", q0.get("qpos") + " " + fmt([x, y, z, *quat]))


def belt_supports(root):
    """Fill gaps between wheel contacts with light, drive-coupled virtual rollers."""
    # Extra support contacts resist differential steering. Scale the velocity
    # gain to a 38 N·m request at a full 3.7 rad/s error, before motor limits.
    for side in ("left", "right"):
        servo = root.find(f"./actuator/velocity[@name='drive_{side}']")
        servo.set("kv", str(float(servo.get("forcerange").split()[1]) / 3.7))
    chassis = root.find(".//body[@name='chassis']")
    key = root.find("./keyframe/key")
    ready = key.get("qpos").split()
    offsets = {j.get("name"): q for j, q in zip(chassis.iter("joint"), ready[7:], strict=True)}
    eq = root.find("equality")
    for geom in chassis.iter("geom"):
        if geom.get("contype") == "2":
            geom.set("friction", ".76 .001 .0001")

    def roller(parent, name, side, x, y, z, radius):
        b = ET.SubElement(parent, "body", name=name, pos=f"{x} {y} {z}")
        ET.SubElement(b, "inertial", pos="0 0 0", mass=".001", diaginertia="2e-6 3e-6 2e-6")
        ET.SubElement(b, "joint", name=name, axis="0 1 0", armature=".00008", damping=".0005")
        ET.SubElement(
            b,
            "geom",
            name="col_" + name,
            type="sphere",
            size=str(radius),
            group="3",
            contype="2",
            conaffinity="1",
            rgba="0 0 0 0",
            priority="1",
            friction=".76 .001 .0001",
            solref=".006 1",
            solimp=".95 .995 .001",
        )
        ET.SubElement(
            eq,
            "joint",
            joint1=name,
            joint2="drive_" + side + "_spin",
            polycoef=f"0 {0.0974 / radius} 0 0 0",
            solref=".004 1",
            solimp=".997 .999 .001",
        )

    for side, ysign in [("left", 1), ("right", -1)]:
        for i, x in enumerate([-0.198, -0.065, 0.065, 0.198]):
            roller(chassis, f"support_{side}_{i}", side, x, 0.1836 * ysign, -0.0224, 0.075)
        for end, sign in [("front", 1), ("rear", -1)]:
            name = end + "_" + side
            parent = chassis.find(f"./body[@name='{name}']")
            for i, x in enumerate([0.065, 0.13, 0.185]):
                roller(
                    parent,
                    f"support_{name}_{i}",
                    side,
                    sign * x,
                    0.0,
                    0.0,
                    0.0974 - x * (0.0974 - 0.073) / 0.23,
                )
    key.set(
        "qpos",
        " ".join(ready[:7] + [offsets.get(j.get("name"), "0") for j in chassis.iter("joint")]),
    )


def augment(root):
    belt_supports(root)
    loose_stones(root)


def field_model():
    from terrain import terrain_model

    return terrain_model(edit=augment)


def robot_contacts(m, d, robot_end):
    """Report robot contacts, excluding rock-on-rock and rock-on-ground contacts."""
    pts = []
    pairs = []
    normal = 0.0
    wrench = np.empty(6)
    for i, c in enumerate(d.contact):
        a, b = (int(g) for g in c.geom)
        if not any(0 < bid < robot_end for bid in m.geom_bodyid[[a, b]]):
            continue
        if c.efc_address < 0:
            continue
        mj.mj_contactForce(m, d, i, wrench)
        normal += max(0.0, wrench[0])
        pts.append(c.pos.round(5).tolist())
        pairs.append([m.geom(a).name, m.geom(b).name])
    return {"contacts": pairs, "contact_pts": pts, "load_n": round(float(normal), 3)}
