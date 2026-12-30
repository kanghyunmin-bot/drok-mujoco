"""Exercise the installed CLI, immutable system files and the terrain/Viser session."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time
from urllib.request import ProxyHandler, build_opener


def main():
    assert os.geteuid() != 0, "run as a desktop user"
    assert Path(os.environ.get("XAUTHORITY", "")).parent.name.startswith("xvfb-run."), (
        "use xvfb-run -a for this test"
    )
    assets = Path("/usr/share/drok-mujoco")
    assert not os.access(assets, os.W_OK)
    cli = "/usr/bin/drok-mujoco"
    version = (Path(__file__).resolve().parents[1] / "VERSION").read_text().strip()
    assert subprocess.check_output([cli, "--version"], text=True).strip() == "DRoK MuJoCo " + version
    no_display = subprocess.run(
        [cli, "field"], cwd="/", env={**os.environ, "DISPLAY": ""}, text=True, capture_output=True
    )
    assert no_display.returncode != 0 and "XWayland" in no_display.stderr
    with tempfile.TemporaryDirectory(prefix="DRoK 검사 ") as tmp:
        env = dict(os.environ, XDG_STATE_HOME=tmp)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        proc = subprocess.Popen(
            [cli, "field", "--port", str(port), "--no-browser"],
            env=env, cwd="/", start_new_session=True,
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
                assert station["zenoh"].startswith("tcp/127.0.0.1:")
                assert station["url"] == f"http://127.0.0.1:{port}/"
                opener = build_opener(ProxyHandler({}))
                with opener.open(station["url"], timeout=5) as res:
                    assert res.status == 200 and b"<html" in res.read().lower()
                print("Installed viewer and Viser OK", viewer["frames"], station["packets"])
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
