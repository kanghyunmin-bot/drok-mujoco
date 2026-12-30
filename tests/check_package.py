"""Exercise the installed CLI, immutable system files and the terrain/Viser session."""

import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from websockets.sync.client import connect


def check_stick(url):
    """Read a rendered frame and confirm actual motor telemetry after input."""
    base = url.replace("http://", "ws://")
    options = {"origin": url.rstrip("/"), "proxy": None, "open_timeout": 12, "close_timeout": 3}
    with connect(base + "ws", **options) as control:
        config = json.loads(control.recv(timeout=10))["config"]
        assert len(config["motors"]) == 16 and config["meshes"] == 0
        assert config["motors"][6]["model"] == "X4-3"
        with connect(base + "video", **options) as video:
            frame = json.loads(video.recv(timeout=40))
            pixels = video.recv(timeout=20)
            assert frame["course"] == "road" and frame["orbit"] and frame["visible"]
            assert pixels.startswith(b"\xff\xd8") and pixels.endswith(b"\xff\xd9")
            video.send("+")

        def until(ok):
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                msg = json.loads(control.recv(timeout=10))
                if msg.get("online") and ok(msg):
                    assert msg["bad"] == 0 and not any(msg["warnings"])
                    return msg
            raise AssertionError("No matching simulated state")

        until(lambda s: len(s["motors"]["torque_nm"]) == 16)
        control.send(json.dumps({"op": "stick", "x": 0.25, "y": 0.6}))
        moving = until(lambda s: s["last"] == "stick" and s["target"][11] > s["target"][12] > 0)
        assert moving["motors"]["limit_nm"][11] == 0.54
        control.send(json.dumps({"op": "stop"}))
        until(lambda s: s["last"] == "drive" and s["target"][-2:] == [0, 0])


def main():
    assert os.geteuid() != 0, "run as a desktop user"
    assert Path(os.environ.get("XAUTHORITY", "")).parent.name.startswith("xvfb-run."), (
        "use xvfb-run -a for this test"
    )
    assets = Path("/usr/share/drok-mujoco")
    assert not os.access(assets, os.W_OK)
    cli = "/usr/bin/drok-mujoco"
    version = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
    assert (
        subprocess.check_output([cli, "--version"], text=True).strip() == "DRoK MuJoCo " + version
    )
    no_display = subprocess.run(
        [cli, "field"],
        cwd="/",
        env={**os.environ, "DISPLAY": ""},
        text=True,
        capture_output=True,
        check=False,
    )
    assert no_display.returncode != 0 and "XWayland" in no_display.stderr
    with tempfile.TemporaryDirectory(prefix="DRoK 검사 ") as tmp:
        env = dict(os.environ, XDG_STATE_HOME=tmp)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = subprocess.Popen(
            [cli, "field", "--port", str(port), "--no-browser"],
            env=env,
            cwd="/",
            start_new_session=True,
        )
        try:
            runs = Path(tmp) / "drok-mujoco" / "runs"
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                assert proc.poll() is None, f"viewer stopped with code {proc.returncode}"
                time.sleep(0.15)
                status = next(runs.glob("*/status.json"), None)
                if status is None:
                    continue
                path = status.with_name("station.json")
                if not path.is_file():
                    continue
                viewer = json.loads(status.read_text())
                station = json.loads(path.read_text())
                if viewer["frames"] < 5 or station["packets"] < 5:
                    continue
                assert viewer["pid"] == proc.pid and viewer["sim_time_s"] > 0
                assert viewer["course"] == station["course"] == "road" and station["terrain"]
                assert not any(viewer["warnings"])
                assert station["joystick"]
                assert station["zenoh"].startswith("tcp/127.0.0.1:")
                assert station["url"] == f"http://127.0.0.1:{port}/"
                opener = build_opener(ProxyHandler({}))
                with opener.open(station["url"], timeout=5) as res:
                    html = res.read().lower()
                    assert res.status == 200 and b"<html" in html
                    for element in [b"picture", b"stick", b"front", b"rear", b"motors"]:
                        assert b'id="' + element + b'"' in html
                for asset in ("ui.js", "ui.css", "drok.svg"):
                    with opener.open(station["url"] + asset, timeout=5) as res:
                        assert res.status == 200 and res.read()
                check_stick(station["url"])
                print("Installed MuJoCo camera, joystick and 16 motors OK", viewer["frames"])
                break
            else:
                raise TimeoutError("Package did not open both the MuJoCo window and Viser")
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=5)
                    raise
        with socket.socket() as sock:
            assert sock.connect_ex(("127.0.0.1", port)) != 0, "station is still listening"
        assert not (assets / "runs").exists() and not (assets / "checks").exists()


if __name__ == "__main__":
    main()
