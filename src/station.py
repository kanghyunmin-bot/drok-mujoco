"""Viser desktop control station. Only the Zenoh session exchanges simulation data."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
import viser

from bridge import CMD, STATE, open_session, write_status
from web_scene import RobotScene, camera

MODES = {"demo": "자동 시연", "manual": "직접 조작", "ik": "그리퍼 제어", "pause": "일시정지"}


def open_browser(url, folder):
    exe = shutil.which("google-chrome") or shutil.which("chromium")
    if exe and sys.platform == "linux" and os.environ.get("DISPLAY"):
        profile = folder / "console-profile"
        args = [
            exe,
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-background-networking",
            "--enable-gpu",
            "--use-angle=vulkan",
            "--enable-features=Vulkan",
            "--disable-vulkan-surface",
            "--disable-features=Translate",
            "--start-maximized",
            "--user-data-dir=" + str(profile),
            "--app=" + url,
        ]
        with (folder / "browser.log").open("ab") as log:
            p = subprocess.Popen(
                args, stdout=log, stderr=log, stdin=subprocess.DEVNULL, start_new_session=True
            )
        print("Chrome", p.pid, flush=True)

        def fit():
            from desktop import focus

            for _ in range(20):
                time.sleep(0.2)
                if focus(folder):
                    return

        threading.Thread(target=fit, daemon=True).start()
        return
    webbrowser.open(url)


def project_drag(origin, cursor, eye, plane):
    """World-space drag, preserving the clicked point's offset from the TCP."""
    if plane == "화면":
        return cursor - origin
    if plane == "Z":
        return np.array([0.0, 0.0, cursor[2] - origin[2]])
    normal = 2 if plane == "XY" else 1
    ray = cursor - eye
    # A plane nearly edge-on has no useful ray intersection. Constrain the
    # screen delta in that case, avoiding jumps towards infinity.
    if abs(ray[normal]) < 0.12 * np.linalg.norm(ray) or abs(
        origin[normal] - eye[normal]
    ) < 0.12 * np.linalg.norm(origin - eye):
        delta = cursor - origin
    else:
        k = (origin[normal] - eye[normal]) / ray[normal]
        delta = eye + ray * k - origin if 0.25 < k < 4 else cursor - origin
    delta[normal] = 0.0
    return delta


class Station:
    def __init__(self, args):
        self.args = args
        self.folder = args.output
        self.state = None
        self.send_lock = threading.Lock()
        self.seq = 0
        self.received = 0
        self.last_rx = 0.0
        self.last_widget = 0.0
        self.drawing = None
        self.drag_events = 0
        self.last_grab = None
        self.active_sliders = {}
        self.quitting = threading.Event()
        self.session = open_session(args.endpoint)
        self.pub = self.session.declare_publisher(CMD)
        self.sub = self.session.declare_subscriber(STATE, self.receive)
        self.server = viser.ViserServer(
            host="127.0.0.1",
            port=0 if args.joystick else args.port,
            label="DROK  /  KUDOS",
            verbose=False,
        )
        self.server.gui.configure_theme(
            dark_mode=False,
            show_logo=False,
            show_share_button=False,
            brand_color=(17, 117, 126),
            control_width="large",
        )
        self.server.gui.main_panel.dock_right()
        self.server.gui.main_panel.set_width(368)
        self.scene = RobotScene(self.server, self.drag, args.terrain)
        self.course = None
        self.url = f"http://127.0.0.1:{self.server.get_port()}/"
        self.dashboard = None
        if args.joystick:
            from joystick import Joystick

            self.server.gui.main_panel.minimize()
            self.plane = None
            self.fixed = None
            self.dashboard = Joystick(self)
            self.url = self.dashboard.url
        else:
            self.widgets()

        @self.server.on_client_disconnect
        async def disconnect(client):
            if self.drawing and self.drawing[0] == client.client_id:
                self.drawing = None

        print("DROK simulation", self.url, "Zenoh", args.endpoint, flush=True)

    def receive(self, sample):
        info = json.loads(bytes(sample.payload))
        self.state = info
        self.received += 1
        self.last_rx = time.monotonic()

    def send(self, op, **fields):
        if time.monotonic() - self.last_rx > 1.5:
            return
        with self.send_lock:
            self.seq += 1
            self.pub.put(
                json.dumps(
                    dict(op=op, seq=self.seq, sent=time.monotonic(), **fields),
                    allow_nan=False,
                    separators=(",", ":"),
                ).encode()
            )

    async def drag(self, event):
        state = self.state
        if state is None:
            return
        if event.phase == "start":
            if self.drawing and self.drawing[0] != event.client_id:
                return
            self.drawing = (
                event.client_id,
                np.array(event.start_position),
                np.array(state["tcp"]),
                "화면" if self.dashboard else self.plane.value,
                False if self.dashboard else self.fixed.value,
            )
            self.last_grab = event.target.name
        if not self.drawing or self.drawing[0] != event.client_id:
            return
        _, origin, tcp, plane, lock = self.drawing
        cursor = np.array(event.end_position)
        delta = project_drag(origin, cursor, np.array(event.client.camera.position), plane)
        if event.phase == "end":
            self.drawing = None
        if not np.isfinite(delta).all():
            return
        self.drag_events += 1
        self.send("tcp", phase=event.phase, point=(tcp + delta).tolist(), locked=lock)

    def widgets(self):
        gui = self.server.gui
        self.status = gui.add_html("<div>MuJoCo 연결 중</div>")
        if self.args.terrain:
            from field import COURSES

            section = gui.add_button_group("시험 구간", list(COURSES.values()))

            @section.on_click
            async def choose(event):
                name = next(k for k, v in COURSES.items() if v == event.target.value)
                self.drawing = None
                self.send("course", name=name)

        stick = gui.add_vector2(
            "주행 스틱", (0.0, 0.0), min=(-1.0, -1.0), max=(1.0, 1.0), step=0.001, visible=False
        )

        @stick.on_update
        async def joystick(event):
            if event.client_id is not None:
                x, y = event.target.value
                self.send("stick", x=x, y=y)
                # Return to neutral locally so identical held values renew the deadman timer.
                stick.value = (0.0, 0.0)

        modes = gui.add_button_group("동작", ["직접", "시연", "초기화"])

        @modes.on_click
        async def select(event):
            self.drawing = None
            self.send({"직접": "hold", "시연": "demo", "초기화": "home"}[event.target.value])

        pause = gui.add_button("일시정지", color="gray")
        self.pause = pause

        @pause.on_click
        async def toggle(event):
            if self.state:
                self.send("resume" if self.state["mode"] == "pause" else "pause")

        gui.add_divider()
        gui.add_html("""<div style="font-size:14px;padding:6px 10px 7px;line-height:1.65;color:#263d4e">
        <strong><span style="color:#ef8d0e">●</span> 그리퍼를 잡고 끌어 보세요</strong><br>
        <span style="font-size:12px;color:#536779">손가락이나 주황색 점을 드래그하면 팔이 따라옵니다.</span></div>""")
        self.values = gui.add_html("")
        self.plane = gui.add_dropdown(
            "이동 방향",
            ["화면", "XY", "XZ", "Z"],
            initial_value="화면",
            hint="화면에 평행하게 이동하거나, 월드 XY·XZ 평면 또는 높이만 조절합니다.",
        )
        self.fixed = gui.add_checkbox(
            "공구 방향 고정",
            False,
            hint="드래그를 시작할 때의 자세를 유지합니다. 도달 범위가 줄어들 수 있습니다.",
        )
        self.axes = gui.add_checkbox("좌표축 표시", False)

        @self.axes.on_update
        async def axes(event):
            self.scene.axes.visible = self.axes.value
            self.scene.anchor.visible = self.axes.value

        jog = gui.add_button_group("10 mm", ["X−", "X+", "Y−", "Y+", "Z−", "Z+"])

        @jog.on_click
        async def nudge(event):
            if not self.state:
                return
            value = event.target.value
            point = np.array(self.state["tcp"])
            point["XYZ".index(value[0])] += 0.01 if value[1] == "+" else -0.01
            self.send("tcp", phase="set", point=point.tolist(), locked=self.fixed.value)

        self.sliders = {}

        def slider(k, label, lo, hi, v, step):
            h = gui.add_slider(
                label, min=float(lo), max=float(hi), step=step, initial_value=float(v)
            )
            self.sliders[k] = h

            @h.on_update
            async def changed(event):
                if event.client_id is None:
                    return
                self.active_sliders[k] = time.monotonic()
                if k == 10:
                    self.send("jaw", value=h.value)
                else:
                    self.send("joint", index=k, value=h.value)

            return h

        slider(10, "간격 mm", 6, 124, 76, 1.0)
        grip = gui.add_button_group("그리퍼", ["열기", "절반", "닫기"])

        @grip.on_click
        async def aperture(event):
            self.send("jaw", value={"열기": 124, "절반": 65, "닫기": 6}[event.target.value])

        cameras = gui.add_button_group("시점", ["전체", "측면", "상단", "손끝"])

        @cameras.on_click
        async def preset(event):
            if event.client and self.state:
                camera(
                    event.client.camera,
                    event.target.value,
                    np.array(self.state["q"][:3]),
                    np.array(self.state["tcp"]),
                )

        rig = self.scene.rig
        names = [
            "J1 베이스",
            "J2 어깨",
            "J3 팔꿈치",
            "J4 전완",
            "J5 손목",
            "J6 공구",
            "앞 왼쪽",
            "앞 오른쪽",
            "뒤 왼쪽",
            "뒤 오른쪽",
        ]

        def joint(i):
            lo, hi = np.round(np.degrees(rig.ranges[i]), 2)
            slider(i, names[i], lo, hi, round(np.degrees(rig.target[i]), 1), 0.5)

        with gui.add_folder("팔 관절  ·  °", expand_by_default=False):
            for i in range(6):
                joint(i)
        with gui.add_folder("플리퍼와 주행", expand_by_default=False):
            for i in range(6, 10):
                joint(i)
            drive = gui.add_button_group("주행", ["전진", "후진", "왼쪽", "오른쪽"])

            @drive.on_click
            async def move(event):
                self.send(
                    "drive",
                    dir={"전진": "forward", "후진": "reverse", "왼쪽": "left", "오른쪽": "right"}[
                        event.target.value
                    ],
                )

            stop = gui.add_button("주행 정지", color="red")

            @stop.on_click
            async def halt(event):
                self.send("drive", dir="stop")

            gui.add_html("<small>버튼을 누를 때마다 0.42초 동안 구동합니다.</small>")
        gui.add_html("""<div style="color:#62798b;font-size:12px;line-height:1.7;padding:10px">
            빈 곳 드래그 · 시점 회전 &nbsp; 휠 · 확대 / 축소<br>
            Viser &nbsp; ↔ &nbsp; Zenoh &nbsp; ↔ &nbsp; MuJoCo</div>""")

    def update_widgets(self, info, now):
        linked = (now - self.last_rx) < 1.5
        mode = MODES[info["mode"]] if linked else "연결 대기"
        paused = info["mode"] == "pause"
        bad = info["goal"] is not None and (info["residual"] > 0.004 or info["angle"] > 1.0)
        accent = "#b33a27" if bad or not linked else "#10756e"
        self.status.content = f"""<div style="display:flex;align-items:center;justify-content:space-between;font-size:13px;padding:8px 10px">
        <b style="color:#243f50">MuJoCo 시뮬레이션</b>
        <span style="color:{accent};font-weight:700">● &nbsp;{mode}</span></div>"""
        self.pause.label = "재생" if paused else "일시정지"
        x, y, z = np.array(info["tcp"]) * 1000
        error = (
            "현재 위치"
            if info["distance"] is None
            else (
                ("도달 한계" if bad else "목표 오차") + f" &nbsp; {info['distance'] * 1000:.2f} mm"
            )
        )
        self.values.content = f"""<div style="background:#edf3f7;margin:0 8px 8px;padding:10px 12px;border-radius:8px;line-height:1.7">
        <div style="display:flex;justify-content:space-between;font-size:12px;color:#415767">
        <b>손끝 좌표 · mm</b><span style="color:{accent}">{error}</span></div>
        <div style="font:600 14px monospace;color:#20384b;display:flex;justify-content:space-between;margin-top:4px">
        <span>X {x:.1f}</span><span>Y {y:.1f}</span><span>Z {z:.1f}</span></div></div>"""
        for k, h in self.sliders.items():
            if now - self.active_sliders.get(k, 0) < 0.38:
                continue
            raw = info["joints"][k]
            value = round(6 + 2000 * raw, 1) if k == 10 else round(float(np.degrees(raw)), 1)
            value = float(np.clip(value, h.min, h.max))
            if abs(h.value - value) >= 0.09:
                h.value = value

    def run(self):
        start = time.monotonic()
        next_report = 0.0
        last_seq = None
        opened = False
        while not self.quitting.is_set() and os.getppid() == self.args.parent:
            now = time.monotonic()
            state = self.state
            if state is not None:
                if state.get("course") != self.course:
                    self.course = state.get("course")
                    for client in self.server.get_clients().values():
                        camera(
                            client.camera, "전체", np.array(state["q"][:3]), np.array(state["tcp"])
                        )
                if state["sent"] != last_seq:
                    last_seq = state["sent"]
                    with self.server.atomic():
                        telemetry = self.scene.update(state)
                        dragging = self.drawing is not None
                        if self.dashboard:
                            self.dashboard.publish(state, telemetry)
                            dragging |= self.dashboard.grabber is not None
                        self.scene.indicate(state, dragging)
                if not self.dashboard and now - self.last_widget > 0.12:
                    self.update_widgets(state, now)
                    self.last_widget = now
                if now >= next_report:
                    write_status(
                        self.folder / "station.json",
                        {
                            "url": self.url,
                            "zenoh": self.args.endpoint,
                            "clients": len(self.dashboard.clients)
                            if self.dashboard
                            else len(self.server.get_clients()),
                            "joystick": self.dashboard is not None,
                            "terrain": self.args.terrain,
                            "course": state.get("course"),
                            "pid": os.getpid(),
                            "packets": self.received,
                            "sent": self.seq,
                            "ack": state["seq"],
                            "drags": self.drag_events,
                            "last_grab": self.last_grab,
                            "mode": state["mode"],
                            "time": state["time"],
                            "age": round(now - self.last_rx, 4),
                        },
                    )
                    next_report = now + 0.4
                    if self.args.open and not opened:
                        open_browser(self.url, self.folder)
                        opened = True
            elif now - start > 15:
                raise RuntimeError("No MuJoCo states received via Zenoh")
            self.quitting.wait(0.012)

    def close(self):
        if self.dashboard:
            self.dashboard.close()
        self.server.stop()
        self.session.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--parent", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--joystick", action="store_true")
    ap.add_argument("--open", action="store_true")
    ap.add_argument("--terrain", action="store_true")
    app = Station(ap.parse_args())
    signal.signal(signal.SIGTERM, lambda *_: app.quitting.set())
    try:
        app.run()
    finally:
        app.close()
