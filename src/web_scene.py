"""Lightweight operator proxy. No track animation, CAD mesh, or graphics context."""

import math

import numpy as np

from light_model import LightModel

AMBER = (255, 147, 22)
AQUA = (4, 168, 154)
ALERT = (217, 57, 53)


def camera(cam, name, base, tcp):
    center = np.array([0.106, 0, 0.328]) + np.r_[base[:2], 0.0]
    center[2] += base[2] - 0.098
    lift = max(0.0, tcp[2] - base[2] - 0.532)
    center[2] += lift * 0.43
    direction = np.array([0.865, -1.36, 0.57]) * (1.08 + lift * 0.82)
    if name == "측면":
        direction = np.array([0.0, -1.69, 0.124])
    if name == "상단":
        direction = np.array([0.0, -0.01, 1.96])
    if name == "손끝":
        center = tcp
        direction = np.array([0.417, -0.486, 0.228])
    cam.position = center + direction
    cam.look_at = center
    cam.up = (0, 1.0, 0) if name == "상단" else (0, 0, 1.0)
    cam.fov = math.radians(38.0)


class RobotScene:
    def __init__(self, server, drag, terrain=False):
        self.server = server
        self.rig = sim = LightModel()
        self.m = m = sim.m
        self.d = sim.d
        scene = server.scene
        scene.set_up_direction("+z")
        scene.world_axes.visible = False
        scene.configure_environment_map(None)
        gradient = np.linspace([202, 216, 229], [245, 248, 251], 192, dtype=np.uint8)
        scene.set_background_image(np.repeat(gradient[:, None, :], 16, axis=1), format="png")
        scene.add_light_ambient("/fill", intensity=1.24)

        if terrain:
            from terrain import terrain_preview

            verts, faces = terrain_preview()
            scene.add_mesh_simple(
                "/ground",
                verts,
                faces,
                color=(146, 139, 111),
                flat_shading=True,
                side="double",
                receive_shadow=True,
                cast_shadow=False,
            )
        else:
            scene.add_grid(
                "/floor",
                width=18,
                height=18,
                plane="xy",
                cell_size=0.1,
                section_size=0.5,
                cell_color=(191, 205, 218),
                section_color=(162, 181, 199),
                cell_thickness=0.65,
                section_thickness=0.93,
                fade_distance=3.5,
                shadow_opacity=0.18,
                plane_color=(229, 236, 242),
                plane_opacity=0.90,
            )
        camera(server.initial_camera, "전체", self.d.qpos[:3], self.d.site("tcp").xpos)
        self.bodies = {}
        self.grab_nodes = []
        self.last_q = None
        self.selected = -1
        self.show_contacts = False
        self.measured_contacts = None
        self.loose = None
        if terrain:
            self.loose = scene.add_point_cloud(
                "/stones",
                points=np.zeros((1, 3), np.float32),
                colors=(105, 96, 85),
                point_size=0.044,
                point_shape="circle",
                visible=False,
            )
        self.contacts = scene.add_point_cloud(
            "/contacts",
            points=np.zeros((1, 3), np.float32),
            colors=(255, 98, 5),
            point_size=0.024,
            point_shape="circle",
            visible=False,
        )
        self.axis = scene.add_arrows(
            "/joint_axis",
            points=np.zeros((1, 2, 3), np.float32),
            colors=(0, 166, 161),
            shaft_radius=0.005,
            head_radius=0.014,
            head_length=0.035,
            visible=False,
        )
        blue = (39, 55, 72)
        black = (36, 45, 58)
        metal = (116, 135, 154)
        silver = (212, 224, 233)
        red = (208, 50, 49)
        white = (232, 240, 245)
        y_rot = (0.70710678, 0.70710678, 0.0, 0.0)

        def parent(name):
            body = m.body(name).id
            path = "/drok/" + name
            if body not in self.bodies:
                self.bodies[body] = scene.add_frame(
                    path,
                    show_axes=False,
                    position=self.d.xpos[body].copy(),
                    wxyz=self.d.xquat[body].copy(),
                )
            return path

        def add(body, tag, pos, color, box=None, r=None, h=None, y=False, grip=False):
            kw = dict(
                name=parent(body) + "/" + tag,
                position=pos,
                color=color,
                cast_shadow=False,
                receive_shadow=False,
            )
            if box is not None:
                g = scene.add_box(dimensions=box, **kw)
            else:
                g = scene.add_cylinder(
                    radius=r,
                    height=h,
                    radial_segments=16,
                    wxyz=y_rot if y else (1.0, 0.0, 0.0, 0.0),
                    **kw,
                )
            if grip:
                g.on_drag("left")(drag)
                self.grab_nodes.append(g)

        add("chassis", "shell", (0, 0, 0.019), blue, (0.658, 0.299, 0.127))
        add("chassis", "deck", (0.041, 0, 0.096), metal, (0.31, 0.267, 0.024))
        add("chassis", "rear", (-0.219, 0, 0.111), black, (0.183, 0.242, 0.06))
        for s, side in [(1, "left"), (-1, "right")]:
            y = 0.1836 * s
            add("chassis", side, (0, y, 0), black, (0.55, 0.055, 0.194))
            add("chassis", side + "_rail", (0, y + 0.028 * s, 0.0), metal, (0.52, 0.003, 0.105))
            for sign, end in [(1, "front"), (-1, "rear")]:
                label = end + "_" + side
                add(
                    "chassis",
                    label + "_axle",
                    (sign * 0.275, y, 0),
                    black,
                    r=0.097,
                    h=0.055,
                    y=True,
                )
                add(label, "flipper", (sign * 0.115, 0, 0), black, (0.23, 0.042, 0.144))
                add(label, "root", (0, 0, 0), black, r=0.095, h=0.043, y=True)
                add(label, "tip", (sign * 0.23, 0, 0), black, r=0.072, h=0.043, y=True)
                add(label, "cover", (sign * 0.115, s * 0.022, 0), red, (0.23, 0.009, 0.102))
                add(label, "pivot", (0, s * 0.022, 0), red, r=0.073, h=0.010, y=True)
                add(label, "end", (sign * 0.23, s * 0.022, 0), red, r=0.051, h=0.010, y=True)
                add(label, "hub", (0, s * 0.028, 0), metal, r=0.028, h=0.006, y=True)
        add("base_link", "pedestal", (0, 0, -0.008), red, r=0.064, h=0.053)
        add("link_1", "base", (0, 0, 0.029), blue, r=0.045, h=0.066)
        add("link_2", "shoulder", (0, 0, 0), silver, r=0.044, h=0.111, y=True)
        add("link_2", "cap", (0, -0.056, 0), blue, r=0.028, h=0.006, y=True)
        add("link_2", "upper", (0, 0, 0.175), white, r=0.026, h=0.336)
        add("link_2", "elbow", (0, 0, 0.350), blue, r=0.039, h=0.084, y=True)
        add("link_3", "offset", (-0.038, 0, 0.024), metal, (0.103, 0.065, 0.059))
        add("link_3", "lower", (-0.083472, 0, 0.156), white, r=0.025, h=0.249)
        add("link_3", "collar", (-0.083472, 0, 0.247), blue, r=0.029, h=0.057)
        add("link_4", "forearm", (0, 0, 0.022), red, r=0.031, h=0.052)
        add("link_5", "wrist", (0, 0, 0.02), blue, r=0.031, h=0.062, y=True)
        add("link_5", "tool", (0, 0, 0.056), silver, r=0.025, h=0.048)
        add("link_6", "end", (0, 0, -0.005), red, r=0.028, h=0.018, grip=True)
        add("tool_base", "body", (0, 0, 0.0225), blue, r=0.033, h=0.061, grip=True)
        add("tool_base", "rack", (0, 0, 0.064), metal, (0.2, 0.05, 0.027), grip=True)
        for side, sign in [("a", 1), ("b", -1)]:
            add(
                "jaw_" + side,
                "finger_" + side,
                (-0.0035 * sign, 0, 0.075),
                blue,
                (0.017, 0.08, 0.11),
                grip=True,
            )
            add(
                "jaw_" + side,
                "tip",
                (-0.0035 * sign, 0, 0.130),
                AMBER,
                (0.017, 0.08, 0.008),
                grip=True,
            )
        tcp = self.d.site("tcp").xpos.copy()
        self.handle = scene.add_icosphere(
            "/tcp",
            subdivisions=1,
            radius=0.017,
            color=AMBER,
            position=tcp,
            cast_shadow=False,
            receive_shadow=False,
        )
        self.handle.on_drag("left")(drag)
        self.halo = scene.add_icosphere(
            "/grab",
            subdivisions=1,
            radius=0.031,
            color=AMBER,
            position=tcp,
            opacity=0.18,
            cast_shadow=False,
            receive_shadow=False,
        )
        self.halo.on_drag("left")(drag)
        self.goal = scene.add_icosphere(
            "/goal",
            subdivisions=1,
            radius=0.015,
            color=AQUA,
            visible=False,
            cast_shadow=False,
            receive_shadow=False,
        )
        self.line = scene.add_line_segments(
            "/error",
            np.zeros((1, 2, 3), dtype=np.float32),
            colors=AQUA,
            thickness=2.5,
            thickness_units="screen",
            visible=False,
        )
        self.axes = scene.add_frame(
            "/tool_axes", axes_length=0.104, axes_radius=0.0029, origin_radius=0.004, visible=False
        )
        self.anchor = scene.add_frame(
            "/base_axes", axes_length=0.15, axes_radius=0.0035, origin_radius=0.006, visible=False
        )

    def update(self, state):
        telemetry = self.rig.update(state)
        self.measured_contacts = state.get("contact_pts")
        if self.loose is not None:
            self.loose.visible = bool(state.get("stones"))
            if self.loose.visible:
                self.loose.points = np.asarray(state["stones"], np.float32)
        q = self.d.qpos
        if self.last_q is None or np.max(abs(q - self.last_q)) >= 2e-5:
            self.last_q = q.copy()
            self.draw()
        return telemetry

    def draw(self):
        for i, f in self.bodies.items():
            p = self.d.xpos[i]
            r = self.d.xquat[i]
            if np.max(np.abs(f.position - p)) > 1.0e-5:
                f.position = p.copy()
            if np.max(np.abs(f.wxyz - r)) > 2.0e-5:
                f.wxyz = r.copy()

        tcp = self.d.site("tcp").xpos.copy()
        self.handle.position = tcp
        self.halo.position = tcp
        self.axes.position = tcp
        self.axes.wxyz = self.d.body("grasp_center").xquat.copy()
        self.anchor.position = self.d.qpos[:3].copy()
        self.anchor.wxyz = self.d.qpos[3:7].copy()
        self.annotations()

    def annotations(self):
        if self.selected >= 0:
            j = self.rig.jids[self.selected]
            p, v = self.d.xanchor[j], self.d.xaxis[j]
            self.axis.points = np.asarray([[p - 0.12 * v, p + 0.16 * v]], np.float32)
        self.axis.visible = self.selected >= 0
        pts = self.measured_contacts if self.measured_contacts is not None else self.d.contact.pos
        self.contacts.visible = bool(self.show_contacts and len(pts))
        if self.contacts.visible:
            self.contacts.points = np.asarray(pts, np.float32).copy() + np.array(
                [0, 0, 0.006], np.float32
            )

    def indicate(self, state, dragging):
        tcp = state["tcp"]
        show = bool(state["goal"] is not None and state["distance"] > 0.003)
        if show:
            blocked = state["residual"] > 0.004 or state["angle"] > 1.0
            col = ALERT if blocked else AQUA
            self.goal.position = np.asarray(state["goal"])
            self.line.points = np.asarray([[tcp, state["goal"]]], dtype=np.float32)
            self.goal.color = col
            self.line.colors = np.array([[col, col]], dtype=np.uint8)
        self.goal.visible = show
        self.line.visible = show
        gap = 6 + 2000 * state["joints"][10]
        factor = float(np.clip(gap / 55.0, 0.36, 1.0))
        self.handle.scale = factor
        self.halo.scale = factor
        self.halo.opacity = 0.40 if dragging else 0.18
