"""Two loopback-only Zenoh sessions, one in MuJoCo and one in the Viser process."""

import json
import os
import socket
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import zenoh

CMD = "kudos/drok/sim/command"
STATE = "kudos/drok/sim/state"


def open_session(endpoint, router=False):
    if not endpoint.startswith("tcp/127.0.0.1:") or not endpoint.split(":")[-1].isdigit():
        raise ValueError("Only a private loopback endpoint is supported")
    cfg = {
        "mode": "router" if router else "client",
        "scouting": {"multicast": {"enabled": False}, "gossip": {"enabled": False}},
    }
    if router:
        cfg["listen"] = {"endpoints": [endpoint]}
    else:
        cfg["connect"] = {"endpoints": [endpoint], "timeout_ms": 5000, "exit_on_failure": True}
    return zenoh.open(zenoh.Config.from_json5(json.dumps(cfg)))


def write_status(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, allow_nan=False, ensure_ascii=False))
    temp.replace(path)


class Bridge:
    """Only this side writes controls, on the simulation thread."""

    def __init__(self, sim, folder, port, launch_browser, *, joystick=False):
        from arm_control import Controller

        self.controller = Controller(sim)
        self.folder = folder
        self.pending = deque(maxlen=128)
        self.last_tx = self.last_file = 0.0
        self.last_seq = -1
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.endpoint = "tcp/127.0.0.1:" + str(sock.getsockname()[1])
        self.session = open_session(self.endpoint, True)
        self.sub = self.session.declare_subscriber(CMD, self.receive)
        self.pub = self.session.declare_publisher(STATE)
        args = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("station.py")),
            "--endpoint",
            self.endpoint,
            "--port",
            str(port),
            "--output",
            str(folder),
            "--parent",
            str(os.getpid()),
        ]
        if sim.terrain:
            args.append("--terrain")
        if joystick:
            args.append("--joystick")
        if launch_browser:
            args.append("--open")
        # The browser owns a WebGL context independent of the native GLFW window.
        env = {
            k: v for k, v in os.environ.items() if k != "LD_PRELOAD" and not k.startswith("VGL_")
        }
        log = (folder / "viser.log").open("w")
        try:
            self.worker = subprocess.Popen(
                args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
            )
        finally:
            log.close()
        print("Zenoh", self.endpoint, "Viser PID", self.worker.pid, flush=True)

    def receive(self, sample):
        raw = bytes(sample.payload)
        if len(raw) <= 2048:
            self.pending.append(raw)

    def process(self):
        if self.worker.poll() is not None:
            tail = (self.folder / "viser.log").read_text()[-1200:]
            raise RuntimeError("Viser stopped. " + tail)
        for _ in range(128):
            if not self.pending:
                break
            try:
                msg = json.loads(self.pending.popleft())
                seq = msg["seq"]
                if type(seq) is not int or seq <= self.last_seq:
                    continue
                self.last_seq = seq
                # Drop stale movement rather than replaying a backlog after a pause.
                if not 0 <= time.monotonic() - float(msg["sent"]) <= 2.0:
                    continue
                if self.pending and msg.get("phase") == "update":
                    nxt = json.loads(self.pending[0])
                    if nxt.get("op") == "tcp" and nxt.get("phase") in ("update", "end"):
                        continue
                self.controller.apply(msg)
            except (TypeError, KeyError, ValueError, UnicodeError, AttributeError, OverflowError):
                self.controller.rejected += 1
        self.controller.expire()

    def broadcast(self, now):
        if now - self.last_tx < 1 / 50:
            return
        self.last_tx = now
        info = self.controller.state()
        info.update(seq=self.last_seq, sent=now)
        self.pub.put(json.dumps(info, allow_nan=False, separators=(",", ":")).encode())
        if now - self.last_file > 0.20:
            self.last_file = now
            write_status(self.folder / "physics.json", info)

    def close(self):
        if self.worker.poll() is None:
            self.worker.terminate()
            try:
                self.worker.wait(timeout=4)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
        self.session.close()
