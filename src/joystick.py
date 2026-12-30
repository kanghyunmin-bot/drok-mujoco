"""Loopback joystick dashboard for a single local MuJoCo + Zenoh station."""

import json
import threading
import time
from pathlib import Path

import numpy as np
from websockets.exceptions import ConnectionClosed
from websockets.sync.server import serve

from field import COURSES
from web_scene import camera

HERE = Path(__file__).resolve().parent
FILES = {
    "/": ("joystick.html", "text/html"),
    "/ui.css": ("joystick.css", "text/css"),
    "/ui.js": ("joystick.js", "text/javascript"),
    "/drok.svg": ("drok.svg", "image/svg+xml"),
}
GRABS = {"/grab", "/tcp", "/drok/jaw_a/finger_a", "/drok/jaw_b/finger_b"}


class Joystick:
    def __init__(self, station):
        self.station = station
        self.viser_url = station.url
        self.host = f"127.0.0.1:{station.args.port}"
        self.url = f"http://{self.host}/"
        self.sample = None
        self.clients = set()
        self.driver = self.grabber = None
        self.last_drive = 0.0
        self.overlay = (-1, False)
        self.lock = threading.Lock()
        self.http = serve(
            self.handle,
            "127.0.0.1",
            station.args.port,
            process_request=self.request,
            origins=[self.url[:-1]],
            max_size=2048,
            max_queue=8,
            compression=None,
            close_timeout=1,
            ping_interval=8,
            ping_timeout=8,
        )
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()

    def request(self, conn, req):
        if req.headers.get_all("Host") != [self.host]:
            return conn.respond(403, "Local connections only")
        if req.path in ("/ws", "/video"):
            return None
        if req.path not in FILES:
            return conn.respond(404, "Not found")
        filename, mime = FILES[req.path]
        res = conn.respond(200, (HERE / filename).read_text(encoding="utf-8"))
        del res.headers["Content-Type"]
        res.headers["Content-Type"] = mime + "; charset=utf-8"
        res.headers["Cache-Control"] = "no-store"
        res.headers["X-Frame-Options"] = "DENY"
        res.headers["Referrer-Policy"] = "no-referrer"
        res.headers["Content-Security-Policy"] = (
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob:; "
            f"frame-src {self.viser_url}; connect-src 'self' ws://{self.host}; frame-ancestors 'none'"
        )
        return res

    def publish(self, state, telemetry):
        # The measured contact pairs are authoritative. LightModel supplies only
        # the gripper width, chassis attitude, and the independent FK check.
        self.sample = dict(
            telemetry,
            **state,
            online=True,
            analog=True,
            session=self.station.folder.name,
            commands=self.station.seq,
        )
        scene = self.station.scene
        overlay = self.overlay
        if overlay != (scene.selected, scene.show_contacts):
            scene.selected, scene.show_contacts = overlay
            scene.annotations()
        if state["mode"] == "pause":
            with self.lock:
                self.driver = self.grabber = None

    def handle(self, ws):
        try:
            if ws.request.path == "/video":
                from orbit_view import stream

                stream(ws, self.station)
            else:
                self.controls(ws)
        except ConnectionClosed:
            pass

    def controls(self, ws):
        st = self.station
        ws.send(
            json.dumps(
                {
                    "config": st.scene.rig.settings,
                    "viser": self.viser_url,
                    "orbit": True,
                    "terrain": st.args.terrain,
                }
            )
        )
        with self.lock:
            self.clients.add(ws)
        last, next_send = None, 0
        try:
            while not st.quitting.is_set():
                now = time.monotonic()
                if now >= next_send:
                    s = self.sample if now - st.last_rx < 1.5 else None
                    if last is not s:
                        ws.send(
                            json.dumps(
                                s or {"online": False}, allow_nan=False, separators=(",", ":")
                            )
                        )
                        last = s
                    next_send = now + 1 / 30
                try:
                    raw = ws.recv(timeout=max(0, next_send - time.monotonic()))
                    if not isinstance(raw, str):
                        continue
                    event = json.loads(raw)
                    if isinstance(event, dict):
                        with self.lock:
                            self.command(ws, event)
                except TimeoutError:
                    pass
                except (ValueError, KeyError, TypeError, OverflowError):
                    continue
        finally:
            with self.lock:
                self.clients.discard(ws)
                self.release(ws)
                if self.grabber is ws:
                    self.grabber = None

    def release(self, ws):
        if self.driver is ws:
            self.driver = None
            if self.station.state["mode"] != "pause":
                self.station.send("drive", dir="stop")

    def command(self, ws, event):
        st, op = self.station, event.get("op")
        if not isinstance(op, str):
            return
        state = st.state
        now = time.monotonic()
        if not state or now - st.last_rx > 1.5:
            return
        if op == "stop":
            self.release(ws)
        elif op == "stick":
            x, y = float(event["x"]), float(event["y"])
            if not (-1 <= x <= 1 and -1 <= y <= 1) or state["mode"] == "pause":
                return
            if self.driver not in (None, ws) and now - self.last_drive < 0.42:
                return
            if self.grabber is not None or st.drawing is not None:
                return
            if not (x or y):
                self.release(ws)
                return
            self.driver, self.last_drive = ws, now
            st.send("stick", x=x, y=y)
        elif op == "pause":
            self.driver = self.grabber = None
            st.send("resume" if state["mode"] == "pause" else "pause")
        elif op in ("hold", "demo", "reset"):
            self.driver = self.grabber = None
            st.send("home" if op == "reset" else op)
        elif op in COURSES and st.args.terrain:
            self.driver = self.grabber = None
            st.send("course", name=op)
        elif op in ("close", "open"):
            st.send("jaw", value=6 if op == "close" else 124)
        elif op == "flipper":
            end, value = event["side"], float(event["v"])
            if end in ("front", "rear") and -28 <= value <= 114:
                st.send("pair", end=end, value=value)
        elif op == "drag":
            phase, name = event["phase"], event["name"]
            if name not in GRABS or phase not in ("start", "update", "end"):
                return
            point = np.asarray(event["b"], dtype=float)
            if point.shape != (3,) or not np.isfinite(point).all() or np.max(abs(point)) > 1e4:
                return
            if phase == "start" and self.grabber in (None, ws) and st.drawing is None:
                self.grabber = ws
                self.driver = None
                st.last_grab = name
            if self.grabber is not ws:
                return
            st.drag_events += 1
            st.send("tcp", phase=phase, point=point.tolist(), locked=False)
            if phase == "end":
                self.grabber = None
        elif op == "camera" and event["name"] in ("전체", "손끝", "측면", "상단"):
            for client in st.server.get_clients().values():
                camera(
                    client.camera, event["name"], np.array(state["q"][:3]), np.array(state["tcp"])
                )
        elif op == "display":
            index = event.get("axis")
            if type(index) is int and -1 <= index < 10:
                # Apply on the station thread, also while the pose is static.
                self.overlay = (index, event.get("contacts") is True)

    def close(self):
        self.http.shutdown()
        self.thread.join(timeout=2)
