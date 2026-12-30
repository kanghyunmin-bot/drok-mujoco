"""Project a real MuJoCo free camera into the remote viewport, in pixel coordinates."""

import numpy as np


def project(view, rig):
    w, h = view["w"], view["h"]
    d = rig.d
    az, el = np.radians([view["az"], view["el"]])
    right = np.array([np.sin(az), -np.cos(az), 0])
    forward = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
    up = np.cross(right, forward)
    base = d.body("chassis").xpos
    center = np.asarray(view.get("look", [0.12 + base[0], base[1], 0.327]))
    eye = center - forward * view["dist"]
    f = h * 0.5 / np.tan(np.radians(rig.m.vis.global_.fovy * 0.5))

    def px(point):
        v = point - eye
        z = max(0.001, v @ forward)
        return [
            round(float(w * 0.5 + f * (v @ right) / z), 2),
            round(float(h * 0.5 - f * (v @ up) / z), 2),
        ]

    tip = d.site("tcp").xpos
    fingers = []
    for side, sign in [("a", 1), ("b", -1)]:
        jaw = d.body("jaw_" + side)
        basis = jaw.xmat.reshape(3, 3)
        points = [
            px(jaw.xpos + basis @ [-0.0035 * sign, y, z])
            for z in (0.020, 0.130)
            for y in (-0.04, 0.04)
        ]
        fingers.append([points[i] for i in (0, 1, 3, 2)])
    depth = float((tip - eye) @ forward)
    visible = depth > 0.025
    return dict(
        **view,
        tcp=tip.tolist(),
        center=px(tip) if visible else [-1.0, -1.0],
        points=fingers if visible else [],
        visible=visible,
        right=right.tolist(),
        up=up.tolist(),
        scale=max(0.025, depth) / float(f),
    )


def clear_foreground(scene, camera, base):
    """Clip foreground foliage toward the robot without changing field of view or physics."""
    # Keep the swept chassis and arm in front of the near plane even while panning.
    for eye in scene.camera:
        depth = np.dot(np.asarray(base) - eye.pos, eye.forward)
        near = min(camera.distance * 0.49, depth - 1.17, 1.35)
        if near <= eye.frustum_near:
            continue
        ratio = near / eye.frustum_near
        eye.frustum_center *= ratio
        eye.frustum_top *= ratio
        eye.frustum_bottom *= ratio
        eye.frustum_near = near
