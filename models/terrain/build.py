"""Offline asset generator. Runtime uses course.xml and the generated files only."""

import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, zoom
from scipy.spatial import ConvexHull

X0, X1, Y0, Y1 = -4.0, 16.0, -7.0, 7.0
STEP = 0.05
LENGTH, WIDTH = X1 - X0, Y1 - Y0
NX, NY = round(LENGTH / STEP) + 1, round(WIDTH / STEP) + 1
SUB = ET.SubElement
DEFAULT = {
    "contype": "1",
    "conaffinity": "30",
    "friction": ".84 .003 .0001",
    "solref": ".006 1",
    "solimp": ".96 .99 .001",
}


def fmt(v):
    return " ".join(f"{f:.6g}" for f in v)


def smooth(a, b, v):
    t = np.clip((v - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def noise(shape, scale, seed, order=3):
    fine = np.array(shape)
    coarse = np.maximum(np.rint([WIDTH / scale, LENGTH / scale]).astype(int), 2)
    v = np.random.default_rng(seed).standard_normal(coarse, dtype=np.float32)
    return zoom(v, fine / coarse, order=order, mode="reflect")


def road(x, y):
    turn = 0.44 * smooth(8.6, 11.5, x) - 0.98 * smooth(11.8, 15.0, x)
    turn += 0.14 * np.sin(1.2 * x) * smooth(1.0, 5.0, x)
    # Right-hand branch round the washout. Avoid an artificial sharp corner at its entrance.
    branch = -1.65 * smooth(4.25, 7.15, x) * (1 - smooth(9.25, 12.55, x))
    return y - turn, y - turn - branch


def elevation():
    x, y = np.meshgrid(np.linspace(X0, X1, NX), np.linspace(Y0, Y1, NY))
    main, detour = road(x, y)
    distance = np.minimum(abs(main), abs(detour))
    bed = smooth(0.71, 1.65, distance)
    left = smooth(0.91, 5.8, main)
    right = smooth(0.8, 5.7, -detour)
    n = lambda scale, seed: noise(x.shape, scale, seed)
    # Gentle asymmetric washboard leading to a cross-drain, then a crest and a banked turn.
    z = 0.095 * smooth(0.78, 2.85, x) - 0.081 * smooth(2.8, 4.0, x)
    z += 0.10 * smooth(3.9, 6.45, x) + 0.08 * smooth(8.6, 13.0, x)
    wear = 1.0 - 0.57 * smooth(7.45, 8.7, x)
    z += wear * 0.031 * np.sin(2.39 * x) * np.tanh(2 * y) * smooth(1.3, 2.4, x)
    z += wear * (0.006 * np.sin(10 * x + 0.5 * y) + 0.004 * np.sin(17 * x - y))
    z += wear * (0.004 * n(0.36, 210) + 0.0016 * n(0.135, 220))
    z -= 0.026 * np.exp(-(((x - 3.32 + 0.29 * y) / 0.32) ** 2))
    z += 0.02 * np.exp(-(((x - 1.62 - 0.16 * y) / 0.41) ** 2))
    z -= wear * 0.018 * np.exp(-(((distance - 0.395) / 0.135) ** 2))
    z += wear * 0.014 * np.exp(-((distance / 0.27) ** 2))
    # Scour through the original track, side gully and talus under the cut.
    z -= (
        0.29
        * np.exp(-(((x - 8.16 + 0.22 * main + 0.13 * n(0.8, 1)) / 0.39) ** 2))
        * smooth(-1.0, -0.45, main)
    )
    z -= 0.115 * np.exp(-(((main - 1.16 - 0.08 * n(0.8, 2)) / 0.17) ** 2))
    z -= 0.15 * np.exp(-(((x - 5.6) / 0.28) ** 2)) * smooth(0.32, 1.3, main)
    z += left * (3.28 + 0.76 * np.sin(0.51 * x) + 0.58 * n(3.8, 3)) - right * (
        1.46 + 0.33 * n(3.0, 4)
    )
    z += bed * (0.12 * n(0.85, 5) + 0.05 * n(0.42, 6) + 0.021 * n(0.17, 7))
    z += (left + right * 0.65) * (0.20 * n(1.02, 8) + 0.073 * n(0.34, 9))
    # Berms physically bound each end, with room behind the robot for reversing.
    z += (1.00 + 0.25 * n(1.3, 77)) * (smooth(13.45, 15.9, x) + smooth(-1.86, -3.8, x))
    z += (2.16 + 0.17 * n(0.48, 9)) * smooth(5.64, 6.92, abs(y))
    z *= smooth(0.70, 1.30, np.hypot(x, 1.21 * y))
    # A cut-and-fill bench above the road shares the physical world. The three
    # reset points and the whole staircase subgrade stay level.
    dy = y - 4.30
    bench = smooth(2.00, 3.07, y) * (1.0 - smooth(5.42, 6.69, y))
    end_berm = (0.85 + 0.12 * n(0.4, 980)) * smooth(14.63, 16.0, x)
    amp = 0.064 + 0.155 * smooth(0.25, 0.88, abs(dy))
    hill = np.sin(np.pi * np.clip((x - 4.35) / 2.37, 0.0, 1.0)) ** 2
    bowl = np.sin(np.pi * np.clip((x - 6.72) / 1.92, 0.0, 1.0)) ** 2
    curve = amp * (hill - 0.78 * bowl)
    field = smooth(10.36, 10.95, x) * (1.0 - smooth(13.53, 14.16, x))
    gravel = field * (0.015 * n(0.27, 57) + 0.007 * n(0.145, 58) + 0.004 * n(0.086, 59))
    gravel *= 0.41 + 0.68 * smooth(0.26, 0.64, abs(dy))
    # Break the top of the cutting into irregular shelves; no vertical texture stretch.
    shoulder = smooth(4.72, 6.57, y)
    z += shoulder * (2.93 + 0.58 * n(1.87, 899) + 0.17 * n(0.57, 813) - z)
    return z + bench * (1.40 + curve + gravel + end_berm - z)


def save_mesh(course, name, pts, faces, uv=None):
    """Binary MuJoCo mesh. Visual batches have no pair tests; rocks get convex hulls."""
    path = course.out / (name + ".msh")
    with path.open("wb") as file:
        file.write(struct.pack("<iiii", len(pts), 0, 0 if uv is None else len(pts), len(faces)))
        file.write(np.asarray(pts, dtype="<f4").tobytes())
        if uv is not None:
            file.write(np.asarray(uv, dtype="<f4").tobytes())
        file.write(np.asarray(faces, dtype="<i4").tobytes())
    SUB(course.assets, "mesh", name=name, file=path.name, inertia="shell", maxhullvert="36")


class Batch:
    """One mesh per material, even when the leaves occupy many trees."""

    def __init__(self):
        self.pts = []
        self.faces = []

    def add(self, pts, faces):
        start = len(self.pts)
        self.pts.extend(pts)
        self.faces.extend((a + start, b + start, c + start) for a, b, c in faces)

    def finish(self, course, name, color):
        if not self.pts:
            return
        save_mesh(course, name, self.pts, self.faces)
        SUB(
            course.world,
            "geom",
            name=name,
            mesh=name,
            type="mesh",
            group="2",
            density="0",
            contype="0",
            conaffinity="0",
            rgba=fmt([*color, 1.0]),
        )


def stone_mesh(rng, radius):
    # Split granitic blocks. Unequal radii and a clipped top avoid round-ball silhouettes.
    pts = rng.normal(size=(34, 3))
    pts /= np.linalg.norm(pts, axis=1)[:, None]
    pts[:, 2] = np.clip(pts[:, 2] + pts[:, 0] * 0.14, -0.82, 0.7)
    pts *= rng.uniform(0.79, 1.13, (len(pts), 1))
    pts *= np.array([1.0, rng.uniform(0.62, 0.94), rng.uniform(0.82, 1.12)]) * radius
    hull = ConvexHull(pts)
    faces = hull.simplices.copy()
    a, b, c = pts[faces].transpose(1, 0, 2)
    flip = np.einsum("ij,ij->i", np.cross(b - a, c - a), a) < 0.0
    faces[flip] = faces[flip][:, [0, 2, 1]]
    return pts, faces


class Course:
    def __init__(self, directory):
        self.out = Path(directory)
        self.out.mkdir(exist_ok=True, parents=True)
        self.root = ET.Element("mujoco")
        self.assets = SUB(self.root, "asset")
        self.world = SUB(self.root, "worldbody")
        self.visual = SUB(self.root, "visual")
        self.z = elevation()
        self.obstacles = []
        self.gravel = []
        self.stairs = []
        self.seed = np.random.default_rng(82041)

    def at(self, x, y):
        shape = np.broadcast(x, y).shape
        pts = np.broadcast_arrays((np.asarray(y) - Y0) / STEP, (np.asarray(x) - X0) / STEP)
        return map_coordinates(
            self.z, np.array(pts).reshape((2, -1)), order=1, mode="nearest"
        ).reshape(shape)

    def base(self):
        z0, dz = self.z.min(), np.ptp(self.z)
        with (self.out / "ridge.bin").open("wb") as f:
            f.write(struct.pack("<ii", NY, NX))
            f.write(((self.z - z0) / dz).astype("<f4").tobytes())
        SUB(
            self.assets,
            "hfield",
            name="ridge",
            file="ridge.bin",
            size=f"{LENGTH * 0.5} {WIDTH * 0.5} {dz:.12f} .68",
        )
        SUB(
            self.world,
            "geom",
            name="floor",
            type="hfield",
            hfield="ridge",
            pos=f"{(X0 + X1) * 0.5} 0 {z0:.12f}",
            material="ground",
            **DEFAULT,
        )
        SUB(
            self.assets,
            "material",
            name="ground",
            rgba=".56 .46 .31 1",
            specular=".048",
            shininess=".17",
        )
        SUB(
            self.assets,
            "texture",
            type="skybox",
            builtin="gradient",
            rgb1=".29 .48 .69",
            rgb2=".87 .89 .84",
            width="512",
            height="2048",
        )
        SUB(
            self.world,
            "light",
            name="key",
            type="directional",
            pos="5.5 -.7 4.6",
            dir="-.43 .45 -.89",
            diffuse=".75 .68 .57",
            specular=".42 .37 .31",
            castshadow="true",
        )
        SUB(
            self.world,
            "light",
            name="sky",
            type="directional",
            pos="0 1 2",
            dir=".3 -.52 -.91",
            diffuse=".24 .29 .36",
            specular=".05 .07 .09",
            castshadow="false",
        )
        SUB(
            self.visual,
            "map",
            znear=".008",
            zfar="74",
            shadowscale="1.12",
            shadowclip="8.6",
            fogstart="2.90",
            fogend="29.",
            haze=".19",
        )
        SUB(self.visual, "rgba", fog=".72 .77 .8 1", haze=".8 .84 .83 1")
        SUB(self.visual, "quality", shadowsize="4096", offsamples="4")
        SUB(
            self.visual,
            "headlight",
            ambient=".41 .42 .45",
            diffuse=".17 .17 .18",
            specular=".11 .11 .13",
        )

    def texture(self):
        # One world-aligned albedo map. Keep tyre grooves, tyre prints and drainage
        # darkening aligned with their physical counterparts in the height field.
        w, h = 2560, 1792
        shape = (h, w)
        x, y = np.meshgrid(np.linspace(X0, X1, w, dtype="f"), np.linspace(Y1, Y0, h, dtype="f"))
        main, detour = road(x, y)
        n = lambda scale, seed: noise(shape, scale, seed)
        wide, mid, fine, grain = n(1.18, 20), n(0.21, 21), n(0.045, 22), n(0.014, 23)
        dist = np.minimum(abs(main), abs(detour))
        edge = 0.082 * mid + 0.036 * fine + 0.02 * grain + 0.1 * wide
        t = dist + edge
        turf = smooth(0.7, 1.16, t)
        slope = np.hypot(*np.gradient(self.z, STEP))
        steep = map_coordinates(slope, [(y - Y0) / STEP, (x - X0) / STEP], order=1, mode="nearest")
        outcrop = smooth(0.65, 1.75, steep + 0.18 * mid + 0.11 * fine)
        clay = smooth(0.12, 0.68, wide + 0.19 * mid + 0.07 * fine)
        disturbance = 0.018 * mid + 0.008 * fine + 0.006 * grain
        rut = np.minimum(abs(abs(main) - 0.395), abs(abs(detour) - 0.395))
        wear = 1.0 - smooth(0.055, 0.18, rut + disturbance)
        rail = np.where(abs(main) < abs(detour), main, detour)
        track = np.abs(np.mod(x * 12.1 - 2.3 * np.abs(rail) + 0.07 * mid + 0.05 * grain, 1) - 0.5)
        print_ = (1.0 - smooth(0.08, 0.26, track)) * wear
        shade = 1.0 - smooth(0.045, 0.165, abs(x - 3.32 + 0.29 * y) + disturbance)
        damp = (1.0 - smooth(0.07, 0.23, abs(main - 1.16) + disturbance)) * smooth(0.70, 1.04, main)
        damp = np.maximum(
            damp,
            (1.0 - smooth(0.09, 0.42, abs(x - 8.16 + 0.22 * main) + edge))
            * smooth(-1.0, -0.4, main),
        )
        rgb = np.broadcast_to(np.array([156, 131, 100], "f"), (h, w, 3)).copy()

        def glaze(color, amount):
            rgb[:] += (np.array(color, "f") - rgb) * amount[:, :, None]

        glaze([124, 97, 72], clay * 0.66)
        glaze([96, 81, 60], wear * 0.53)
        glaze([87, 69, 52], print_ * 0.49)
        glaze([131, 119, 69], turf)
        glaze([66, 85, 49], turf * (1.0 - clay) * 0.92)
        glaze([103, 97, 87], outcrop * 0.85)
        glaze([69, 62, 52], damp * 0.78)
        glaze([93, 78, 64], shade * 0.34)
        # Pebbles read at close range. Broad shifts reduce tiling when looking down the trail.
        shingle = n(0.025, 24)
        ridge = gaussian_filter(np.maximum(0.0, shingle - 0.64), 0.64)
        tone = (
            11 * wide
            + 10 * mid
            + 10 * fine
            + 11 * grain
            + 13 * ridge
            + 24 * (ridge - np.roll(ridge, 1, axis=0))
            + 0.9 * print_
        )
        rgb += tone[:, :, None]
        rgb += (np.maximum(0.0, shingle - 1.56) * 23)[:, :, None] * [0.72, 0.94, 1.07]
        # Loose, pale conifer litter along the shoulder, tarnished patches of clay on the road.
        fleck = (0.54 * turf + 0.21) * np.maximum(0.0, n(0.019, 551) - 1.35)
        rgb += fleck[:, :, None] * [106, 74, 47]
        rgb += (0.55 * (np.array([126.0, 106.0, 82.0]) - rgb)) * ((1.0 - turf) * 0.55)[:, :, None]
        damp0 = np.clip(wear * 0.159 + print_ * 0.196 + 0.025 * mid, 0.0, 0.42)
        rgb *= (1.0 - damp0 * (1.0 - turf))[:, :, None]
        rgb *= (0.95 - 0.12 * turf + 0.025 * mid)[:, :, None]
        # Distinct surfaces on the upper traverse, with two faded boundary bands.
        platform = smooth(1.14, 0.96, abs(y - 4.30) + 0.051 * mid + 0.022 * fine) * smooth(
            -3.72, -3.10, x
        )
        glaze([146, 133, 111], platform * 0.72)
        hard = platform * smooth(3.9, 4.29, x) * (1.0 - smooth(8.7, 9.02, x))
        glaze([159, 151, 135], hard * 0.71)
        line = smooth(0.045, 0.016, abs(abs(y - 4.3) - 0.825) + 0.007 * grain)
        glaze([215, 188, 101], line * hard * 0.93)
        corrugation = smooth(0.024, 0.008, abs(np.mod((x - 4.2), 0.47) - 0.23))
        glaze([123, 113, 97], corrugation * hard * 0.68)
        gravel = (
            platform
            * smooth(10.15, 10.65, x + 0.08 * mid)
            * (1.0 - smooth(13.67, 14.1, x + 0.074 * fine))
        )
        glaze([103, 103, 99], gravel * 0.81)
        rgb += ((7.0 + 16 * gravel) * grain * platform + 5 * fine * platform + 4 * mid * platform)[
            :, :, None
        ]
        image = Image.fromarray(np.clip(rgb, 18, 238).astype(np.uint8))
        image.quantize(180, dither=Image.Dither.NONE).save(self.out / "scree.png")
        SUB(self.assets, "texture", name="scree", type="2d", file="scree.png")
        m = self.assets.find("./material[@name='ground']")
        m.attrib.update(texture="scree", rgba="1 1 1 1", texrepeat="1 1", texuniform="false")

    def rocks(self):
        rng = self.seed
        radii = [0.07, 0.12, 0.17, 0.24, 0.34, 0.52, 0.68, 0.91]
        rough = (
            noise((384, 384), 0.48, 11) * 17
            + noise((384, 384), 0.16, 22) * 23
            + noise((384, 384), 0.052, 42) * 26
        )
        rough += np.abs(noise((384, 384), 1.27, 35)) * 19
        colour = rough[:, :, None] + np.array([178.0, 176.0, 171.0])
        Image.fromarray(np.clip(colour, 37, 252).astype("u1")).quantize(75).save(
            self.out / "granite.png"
        )
        SUB(self.assets, "texture", name="granite", type="2d", file="granite.png")
        SUB(
            self.assets,
            "material",
            name="granite",
            texture="granite",
            texrepeat="1 1",
            rgba=".72 .70 .69 1",
            specular=".08",
            shininess=".16",
        )
        templates = []
        for i, r in enumerate(radii):
            v, f = stone_mesh(rng, r)
            # Explicit UV, projected along the dominant axis for each irregular face.
            triangles = v[f]
            vv = triangles.reshape(-1, 3)
            a, b, c = triangles.transpose(1, 0, 2)
            axes = abs(np.cross(b - a, c - a)).argmax(1)
            uv = np.empty((len(f), 3, 2))
            for j, k in enumerate(axes):
                uv[j] = triangles[j][:, [(k + 1) % 3, (k + 2) % 3]] / (r * 2.75) + 0.5
            save_mesh(self, f"granite{i}", vv, np.arange(len(vv)).reshape(-1, 3), uv.reshape(-1, 2))
            templates.append((v, f))
        blocks = [
            (-0.70, 1.22, 3),
            (0.16, 1.63, 5),
            (0.82, 1.06, 1),
            (1.41, 0.85, 2),
            (1.95, 0.93, 1),
            (2.72, 1.33, 4),
            (3.18, 1.04, 1),
            (3.88, 1.4, 3),
            (0.25, -1.47, 2),
            (0.72, -1.2, 4),
            (1.6, -0.92, 1),
            (2.94, -0.76, 1),
            (3.31, -0.98, 3),
            (5.12, 0.57, 0),
            (5.41, 0.83, 2),
            (6.91, 0.46, 1),
            (7.62, -0.63, 1),
            (7.81, 0.51, 2),
            (8.60, 0.625, 2),
            (9.27, 0.29, 1),
            (10.05, 0.84, 3),
            (10.85, 0.91, 2),
            (12.64, 1.28, 4),
            (13.65, -1.34, 3),
        ]
        for _ in range(59):
            x = rng.uniform(-3.5, 15.3)
            side = rng.choice([-1, 1], p=[0.33, 0.67])
            a, b = road(x, 0.0)
            j = int(rng.choice([1, 2, 3, 4, 5, 6, 7], p=[0.06, 0.11, 0.19, 0.19, 0.17, 0.16, 0.12]))
            y = (-min(a, b) if side == 1 else -max(a, b)) + side * rng.uniform(
                1.54 + radii[j], 3.65
            )
            if abs(y) < 5.5 and y + radii[j] < 2.85:
                blocks.append((x, y, j))
        blocks.extend(
            (x, rng.uniform(5.58, 5.90), int(rng.choice([2, 3, 4, 4, 5])))
            for x in rng.uniform(-3.4, 14.7, 26)
        )
        blocks.extend(
            [
                (15.1, 3.01, 4),
                (15.49, 3.52, 5),
                (15.54, 4.05, 4),
                (15.78, 4.78, 5),
                (15.02, 5.39, 4),
                (15.83, 5.36, 5),
                (15.78, 3.16, 6),
            ]
        )
        for k, (x, y, j) in enumerate(blocks):
            r = radii[j]
            z = self.at(x, y) - (0.39 if y > 5.32 else 0.15) * r
            angle = rng.uniform(0.0, 6.283)
            name = f"granite{j}"
            SUB(
                self.world,
                "geom",
                name=f"rock{k}",
                type="mesh",
                mesh=name,
                group="2",
                material="granite",
                pos=fmt([x, y, z]),
                euler=fmt([0, 0, angle]),
                **DEFAULT,
            )
            if r >= 0.12 and abs(y) < 2.05:
                self.obstacles.append((x, y, z, r))
        chip = [Batch() for _ in range(3)]
        # Small shards sit on top of the rough surface. Contact is via the DEM at this scale.
        for k in range(1240):
            x = rng.uniform(-2.1, 13.9)
            side = rng.choice((-1, 1))
            a, b = road(x, 0.0)
            y = -(min(a, b) if side > 0 else max(a, b)) + side * rng.uniform(0.46, 1.95)
            p = rng.uniform(0.008, 0.032) * rng.uniform(0.78, 1.45)
            if k < 180:
                y = rng.uniform(-0.47, 0.47)
                p *= 0.38
            z = self.at(x, y)
            theta = rng.uniform(0, 2 * math.pi)
            dx = p * math.cos(theta)
            dy = p * math.sin(theta)
            chip[k % 3].add(
                [
                    (x + dx, y + dy, z - 0.22 * p),
                    (x - dy * 0.68, y + dx * 0.68, z - 0.08 * p),
                    (x - 0.9 * dx, y - 0.9 * dy, z - 0.35 * p),
                    (x + 0.68 * dy, y - 0.68 * dx, z - 0.31 * p),
                    (x + dx * 0.17, y + dy * 0.29, z + p * rng.uniform(0.22, 0.83)),
                ],
                [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
            )
        for i, rgb in enumerate([(0.29, 0.27, 0.22), (0.53, 0.49, 0.42), (0.42, 0.38, 0.32)]):
            chip[i].finish(self, f"scree{i}", rgb)

    def tests(self):
        # Separate full-height rigid solids so the leading edges are real risers.
        # Build a flat landing, then descend on the far side.
        x = -1.52
        for i, (w, h) in enumerate(
            zip(
                (0.29, 0.29, 0.29, 0.92, 0.29, 0.29, 0.29),
                (0.055, 0.115, 0.185, 0.260, 0.185, 0.115, 0.055),
            )
        ):
            self.stairs.append([x, w, h])
            SUB(
                self.world,
                "geom",
                name=f"step_{i + 1}",
                group="2",
                type="box",
                size=fmt([0.5 * w, 0.86, 0.5 * h + 0.01]),
                pos=fmt([x + 0.5 * w, 4.30, 1.40 + 0.5 * h - 0.01]),
                rgba=".58 .56 .51 1",
                **DEFAULT,
            )
            for side in (-1, 1):
                SUB(
                    self.world,
                    "geom",
                    name=f"edge_{i}_{side}",
                    group="2",
                    type="box",
                    size=fmt([0.5 * w - 0.009, 0.044, 0.001]),
                    pos=fmt([x + 0.5 * w, 4.30 + 0.788 * side, 1.40 + h + 0.0007]),
                    rgba=".87 .59 .13 1",
                    contype="0",
                    conaffinity="0",
                )
            x += w
        # Low fixed angular stones on top of the rough aggregate bed. The central
        # line has smaller stones than the edges of the gravel region.
        rng = np.random.default_rng(9192)
        sizes = [0.018, 0.027, 0.043, 0.062]
        chips = [Batch() for _ in range(3)]
        for j, r in enumerate(sizes):
            v, f = stone_mesh(rng, r)
            v[:, 2] *= 0.76
            save_mesh(self, f"gravel{j}", v, f)
        for k in range(112):
            x = rng.uniform(10.58, 13.79)
            y = rng.uniform(3.46, 5.14)
            idx = int(rng.choice([0, 1] if abs(y - 4.30) < 0.38 else [1, 2, 2, 3]))
            if any(
                (x - i) ** 2 + (y - j) ** 2 < (r + sizes[idx] + 0.01) ** 2
                for i, j, r in self.gravel
            ):
                continue
            self.gravel.append((x, y, sizes[idx]))
            z = self.at(x, y) - (0.34 if abs(y - 4.3) < 0.38 else 0.035) * sizes[idx]
            col = rng.choice([0.37, 0.45, 0.52])
            SUB(
                self.world,
                "geom",
                name=f"fixed_stone_{k}",
                group="2",
                type="mesh",
                mesh=f"gravel{idx}",
                pos=fmt([x, y, z]),
                euler=fmt([0.0, 0.0, rng.uniform(0.0, 6.28)]),
                rgba=fmt([col, col * 0.98, 0.96 * col, 1.0]),
                **DEFAULT,
            )
        gravel = np.array(self.gravel)
        gravel[:, 2] *= 1.21
        np.save(self.out / "gravel.npy", gravel, allow_pickle=False)
        for i in range(1300):
            x, y = rng.uniform(10.39, 13.98), rng.uniform(3.36, 5.24)
            r = rng.uniform(0.005, 0.021)
            z = self.at(x, y)
            chips[i % 3].add(
                [
                    (x + r, y, z - 0.4 * r),
                    (x - 0.44 * r, y + 0.86 * r, z - 0.36 * r),
                    (x - 0.53 * r, y - 0.9 * r, z - 0.28 * r),
                    (x - 0.15 * r, y + 0.12 * r, z + 0.50 * r),
                ],
                [(0, 1, 3), (1, 2, 3), (2, 0, 3)],
            )
        for i, c in enumerate([0.22, 0.35, 0.49]):
            chips[i].finish(self, f"aggregate{i}", (c * 1.04, c, c * 0.97))

    def markers(self):
        """White survey stakes with a dark cap and an amber reflector facing uphill."""
        checks = [
            (1.27, -0.93),
            (3.65, -1.11),
            (5.33, -1.42),
            (6.37, -2.39),
            (7.34, -2.48),
            (8.87, -2.46),
            (10.85, -1.49),
            (12.31, -0.56),
            (6.89, -0.45),
            (8.96, -0.61),
            (1.98, 1.13),
            (4.37, 1.02),
            (7.38, 0.97),
            (-0.95, -1.13),
        ]
        checks.extend((x, y) for x in (-1.74, 1.31, 4.16, 8.52, 10.41, 13.87) for y in (3.30, 5.3))
        for i, (x, y) in enumerate(checks):
            z = float(self.at(x, y))
            SUB(
                self.world,
                "geom",
                name=f"stake{i}",
                group="2",
                type="box",
                pos=fmt((x, y, z + 0.137)),
                size=".028 .028 .254",
                rgba=".78 .77 .68 1",
                **DEFAULT,
            )
            for j, (h, r, c) in enumerate(
                [(0.339, 0.056, ".13 .14 .13"), (0.349, 0.021, ".95 .54 .08")]
            ):
                SUB(
                    self.world,
                    "geom",
                    name=f"strip{i}_{j}",
                    type="box",
                    group="2",
                    pos=fmt((x, y, z + h)),
                    size=fmt((0.029 + 0.001 * j, 0.029 + 0.001 * j, r)),
                    rgba=c + " 1",
                    contype="0",
                    conaffinity="0",
                )
        # Retaining sleepers behind the washed-out shoulder, with two irregular courses.
        for i in range(2):
            for j in range(3):
                a = (3.93 + 1.06 * j + 0.084 * i, 2.85, 1.41 + 0.12 * i)
                b = (a[0] + 1.05, 2.85, 1.418 + 0.12 * i)
                SUB(
                    self.world,
                    "geom",
                    name=f"timber{i}_{j}",
                    type="cylinder",
                    group="2",
                    fromto=fmt([*a, *b]),
                    size=".061",
                    rgba=".30 .21 .13 1",
                    **DEFAULT,
                )
        # Low physical stop at the west shoulder outside the level staircase start.
        SUB(
            self.world,
            "geom",
            name="stop",
            type="box",
            group="2",
            size=".075 1.25 .17",
            pos="-3.85 4.30 1.51",
            rgba=".38 .35 .31 1",
            **DEFAULT,
        )

        # A larch wheel stop protects the outer edge of the gravel bed.
        for i, y in enumerate([3.48, 4.30, 5.12]):
            SUB(
                self.world,
                "geom",
                name=f"timber_stop_{i}",
                type="cylinder",
                group="2",
                pos=fmt([14.895, y, 1.66]),
                size=".077 .31",
                **DEFAULT,
            )
            SUB(
                self.world,
                "geom",
                name=f"reflector_{i}",
                type="cylinder",
                group="2",
                pos=fmt([14.895, y, 1.92]),
                size=".079 .03",
                rgba=".97 .49 .055 1",
                contype="0",
                conaffinity="0",
            )
        for i, z in enumerate([1.585, 1.79]):
            SUB(
                self.world,
                "geom",
                name=f"timber_stop_rail_{i}",
                type="cylinder",
                group="2",
                fromto=fmt([15.01, 3.19, z, 15.01, 5.41, z + 0.02]),
                size=".066",
                **DEFAULT,
            )

    def forest(self):
        rng = np.random.default_rng(9382)
        tree = [Batch() for _ in range(4)]
        shrubs = [Batch() for _ in range(4)]
        stands = [
            (-2.76, 2.34, 5.3),
            (-2.21, -2.11, 4.4),
            (-0.21, 2.44, 4.8),
            (0.67, -2.93, 5.15),
            (2.6, 1.94, 3.7),
            (2.31, -2.16, 4.2),
            (3.9, 2.36, 5.6),
            (4.3, -2.99, 6.1),
            (5.45, 1.78, 2.7),
            (6.8, 2.18, 4.5),
            (7.15, -3.41, 5.2),
            (8.88, 2.13, 5.9),
            (9.65, -3.77, 4.7),
            (10.2, 1.93, 3.4),
            (13.14, 2.45, 5.8),
            (13.6, -1.96, 5.3),
            (14.8, 1.66, 3.2),
            (14.5, -1.36, 3.6),
            (15.55, 0.23, 5.8),
            (15.43, -2.53, 4.8),
            (15.81, 3.46, 3.86),
            (15.67, 4.97, 4.05),
        ]
        for side in (-1, 1):
            for i in range(14):
                x = -3.0 + i * 1.36 + rng.uniform(-0.42, 0.42)
                y = rng.uniform(5.76, 6.44) if side > 0 else -rng.uniform(4.12, 6.44)
                stands.append((x, y, rng.uniform(2.3, 5.2)))
        # Bark and foliage share small, reusable texture maps created from value noise.
        for name, rgb in [
            ("bark", (0.34, 0.244, 0.168)),
            ("needle", (0.35, 0.52, 0.22)),
            ("slab", (0.75, 0.71, 0.63)),
        ]:
            if name == "bark":
                a = noise((384, 220), 0.44, 765) * 32 + noise((384, 220), 0.128, 470) * 13
                a = gaussian_filter(a, (3.0, 0.2))
            elif name == "needle":
                a = noise((256, 256), 0.37, 841) * 31 + noise((256, 256), 0.19, 419) * 30
            else:
                a = noise((256, 256), 0.86, 314) * 9 + noise((256, 256), 0.078, 444) * 12
            color = np.clip(a[:, :, None] + np.array(rgb)[None, None, :] * 255.0, 10.0, 245.0)
            Image.fromarray(color.astype("u1")).quantize(40).save(self.out / (name + ".png"))
            SUB(self.assets, "texture", name=name, type="2d", file=name + ".png")
            SUB(
                self.assets,
                "material",
                name=name,
                texture=name,
                texrepeat="1.4 .65" if name == "bark" else "1 1",
                texuniform="true",
                specular=".025",
                shininess=".09",
            )
        for geom in self.world.findall("geom"):
            name = geom.get("name")
            if name.startswith(("step_", "timber")):
                geom.attrib.pop("rgba", None)
                geom.set("material", "slab" if name.startswith("step_") else "bark")
        for i, (x, y, h) in enumerate(stands):
            z = self.at(x, y)
            radius = h * rng.uniform(0.013, 0.021)
            SUB(
                self.world,
                "geom",
                name=f"pine{i}",
                type="cylinder",
                group="2",
                size=fmt([radius]),
                fromto=fmt((x, y, z - 0.33, x, y, z + h * 0.79)),
                material="bark",
                **DEFAULT,
            )
            whorls = 9 if abs(y) < 4.0 else 6
            tilt = rng.uniform(-0.155, 0.155, 2)
            bottom_fraction = rng.uniform(0.26, 0.45)
            diam = h * rng.uniform(0.135, 0.202)
            for j in range(whorls):
                p = j / (whorls - 1)
                base = z + h * ((1 - p) * bottom_fraction + 0.92 * p + rng.uniform(-0.017, 0.017))
                spread = diam * (1.0 - 0.795 * p) * rng.uniform(0.82, 1.10)
                crown = h * (0.176 - 0.075 * p)
                segs = 24 if whorls == 9 else 15
                a0 = rng.uniform(0, 6.28)
                xx, yy = x + tilt[0] * p * p, y + tilt[1] * p * p
                hub = (xx, yy, base + crown)
                bottom = (xx, yy, base + 0.034 * h)
                pts = [hub, bottom]
                faces = []
                for k in range(segs):
                    a = a0 + 2 * math.pi * k / segs
                    branch = k % 3 != 0
                    q = spread * rng.uniform(0.50, 1.12) * (1.0 if branch else 0.24)
                    height = base + h * rng.uniform(-0.025, 0.026) + (0.0 if branch else h * 0.031)
                    pt = (xx + math.cos(a) * q, yy + math.sin(a) * q, height)
                    pts.append(pt)
                    u, v = 2 + k, 2 + (k + 1) % segs
                    faces.extend(((0, u, v), (1, v, u)))
                index = int(np.clip(2.5 * p + rng.uniform(-0.35, 1.4), 0, 3))
                tree[index].add(pts, faces)
        for i, c in enumerate(
            [(0.42, 0.49, 0.55), (0.55, 0.56, 0.58), (0.71, 0.71, 0.69), (0.86, 0.78, 0.82)]
        ):
            tree[i].finish(self, f"canopy{i}", c)
            self.world[-1].set("material", "needle")
        for k in range(1340):
            x = rng.uniform(-3.17, 14.82)
            a, b = road(x, 0.0)
            width = rng.uniform(0.83, 1.9)
            y = -min(a, b) + width if k % 2 else -max(a, b) - width
            if k % 4 == 0:
                y = 4.30 + rng.choice((-1, 1)) * rng.uniform(1.01, 1.42)
            z = self.at(x, y)
            n = rng.integers(5, 10)
            h = rng.uniform(0.046, 0.26) * (0.5 if width < 0.97 else 1.0)
            swatch = shrubs[k % 4]
            for j in range(n):
                a = rng.uniform(0, 6.28)
                d = h * rng.uniform(0.22, 0.73)
                w = h * rng.uniform(0.042, 0.114)
                p, q = math.cos(a), math.sin(a)
                dx, dy = w * q, -w * p
                tip = (x + d * p, y + d * q, z + h * rng.uniform(0.49, 1.06))
                swatch.add(
                    [(x + dx, y + dy, z - 0.048), (x - dx, y - dy, z - 0.048), tip],
                    [(0, 1, 2), (2, 1, 0)],
                )
        for i, c in enumerate(
            [(0.37, 0.37, 0.144), (0.24, 0.30, 0.116), (0.53, 0.45, 0.208), (0.35, 0.403, 0.19)]
        ):
            shrubs[i].finish(self, f"tufts{i}", c)

    def hills(self):
        # A lower-detail surround shares all four edges of the physical height field.
        # The staggered ridgelines fade into the same haze as the tree line.
        ring = np.vstack(
            (
                np.column_stack(
                    (np.linspace(X0, X1, NX)[:-1:3], np.full(len(range(0, NX - 1, 3)), Y0))
                ),
                np.column_stack(
                    (np.full(len(range(0, NY - 1, 3)), X1), np.linspace(Y0, Y1, NY)[:-1:3])
                ),
                np.column_stack(
                    (np.linspace(X1, X0, NX)[:-1:3], np.full(len(range(0, NX - 1, 3)), Y1))
                ),
                np.column_stack(
                    (np.full(len(range(0, NY - 1, 3)), X0), np.linspace(Y1, Y0, NY)[:-1:3])
                ),
            )
        )
        base = self.at(*ring.T)
        offset = ring - [6.0, 0.0]
        theta = np.arctan2(offset[:, 1], offset[:, 0])
        rng = np.random.default_rng(9903)
        band = [Batch() for _ in range(3)]
        prev = np.column_stack((ring, base))
        n = len(ring)
        i = np.arange(n)
        j = (i + 1) % n
        faces = np.vstack((np.column_stack((i, i + n, j + n)), np.column_stack((i, j + n, j))))
        for k, (dist, h, amplitude, swatch) in enumerate(
            [
                (1.0, 0.9, 1.0, 0),
                (3.7, 1.8, 2.0, 0),
                (6.0, 0.97, 1.8, 0),
                (9.9, 5.0, 2.2, 1),
                (13.0, 2.0, 1.6, 1),
                (20.0, 8.8, 3.1, 2),
                (23.0, 3.0, 1.0, 2),
                (31.0, 14.0, 4.6, 2),
                (41.0, 8.0, 1.4, 2),
                (52.0, 18.0, 4.0, 2),
            ]
        ):
            warp = dist * (1 + 0.05 * np.sin(8 * theta + 0.37 * k))
            xy = ring + offset * warp[:, None] / np.linalg.norm(offset, axis=1)[:, None]
            z = h + amplitude * (
                0.79 * np.cos(3 * theta - 0.83 * k)
                + 0.44 * np.sin(9 * theta + 1.1 * k)
                + 0.17 * np.sin(21 * theta - 0.73 * k)
                + 0.23 * gaussian_filter(rng.normal(size=n), 1.6, mode="wrap")
            )
            if k == 0:
                z = 0.67 * base + 0.33 * z
            cur = np.column_stack((xy, z))
            if k == 1:
                base0 = cur
            band[swatch].add(np.vstack((prev, cur)), faces)
            prev = cur
        for i, c in enumerate([(0.26, 0.324, 0.23), (0.292, 0.383, 0.334), (0.369, 0.439, 0.48)]):
            band[i].finish(self, f"ridge{i}", c)
        # Silhouettes on the surrounding ridge break the outline at the far end.
        line = [Batch(), Batch()]
        for k in range(310):
            i = rng.integers(0, n)
            x, y, z = base0[i]
            tall = rng.uniform(1.8, 4.75)
            size = tall * rng.uniform(0.097, 0.18)
            for layer in range(3):
                d = size * (1 - 0.25 * layer)
                b = z + tall * (0.05 + 0.30 * layer) - (0.63 if layer == 0 else 0.0)
                top = z + tall * (0.45 + 0.274 * layer)
                line[k % 2].add(
                    [(x + d, y, b), (x, y + d, b), (x - d, y, b), (x, y - d, b), (x, y, top)],
                    [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)],
                )
        for i, c in enumerate([(0.156, 0.249, 0.167), (0.223, 0.285, 0.197)]):
            line[i].finish(self, f"treeline{i}", c)

    def preview(self):
        xs = np.r_[
            np.array([-4, -3.4, -2.5, -1.84, -0.65, 0, 0.65]),
            np.arange(1.0, 7.65, 0.35),
            np.arange(7.76, 8.61, 0.15),
            np.arange(8.76, 14.11, 0.46),
            [14.45, 15.22, 16.0],
        ]
        ys = np.array(
            [
                -7.0,
                -5.4,
                -4.1,
                -3.25,
                -2.7,
                -2.32,
                -2.0,
                -1.74,
                -1.52,
                -1.23,
                -0.92,
                -0.69,
                -0.4,
                -0.19,
                0,
                0.19,
                0.4,
                0.69,
                0.96,
                1.16,
                1.49,
                1.86,
                2.23,
                2.63,
                3.1,
                3.4,
                3.87,
                4.3,
                4.73,
                5.16,
                5.45,
                6.17,
                7,
            ]
        )
        x, y = np.meshgrid(xs, ys)
        v = np.column_stack((x.ravel(), y.ravel(), self.at(x, y).ravel()))
        n = len(xs)
        i = np.arange(x.size).reshape(x.shape)[:-1, :-1].ravel()[:, None]
        f = np.vstack((i + [0, 1, n + 1], i + [0, n + 1, n]))
        for x, y, z, r in self.obstacles:
            n0 = len(v)
            v = np.vstack(
                (
                    v,
                    [
                        [x + r, y, z - 0.4 * r],
                        [x, y + r, z - 0.4 * r],
                        [x - r, y, z - 0.4 * r],
                        [x, y - r, z - 0.4 * r],
                        [x, y, z + 0.72 * r],
                    ],
                )
            )
            f = np.vstack((f, n0 + np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]])))
        for x, w, h in self.stairs:
            n0 = len(v)
            v = np.vstack(
                (
                    v,
                    [
                        [i, j, k]
                        for k in (1.394, 1.40 + h)
                        for j in (3.44, 5.16)
                        for i in (x, x + w)
                    ],
                )
            )
            f = np.vstack(
                (
                    f,
                    n0
                    + np.array(
                        [
                            [4, 5, 7],
                            [4, 7, 6],
                            [0, 1, 5],
                            [0, 5, 4],
                            [1, 3, 7],
                            [1, 7, 5],
                            [3, 2, 6],
                            [3, 6, 7],
                            [2, 0, 4],
                            [2, 4, 6],
                        ]
                    ),
                )
            )
        np.savez_compressed(
            self.out / "preview.npz", vertices=v.astype(np.float32), faces=f.astype(np.uint32)
        )

    def save(self):
        ET.indent(self.root, space="  ")
        ET.ElementTree(self.root).write(
            self.out / "course.xml", encoding="utf-8", xml_declaration=True
        )


if __name__ == "__main__":
    target = Path(sys.argv[1])
    if target.exists() and any(target.iterdir()):
        raise SystemExit("Choose a new empty output directory")
    c = Course(target)
    c.base()
    if "--quick" not in sys.argv:
        c.texture()
    c.rocks()
    c.tests()
    c.markers()
    c.forest()
    c.hills()
    c.preview()
    c.save()
