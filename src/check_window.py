"""Check native key handling and the Control panel inside a private Xvfb only."""

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from Xlib import XK, X, display, protocol
from Xlib.ext import xtest

ROOT = Path(__file__).resolve().parents[1]


def verify():
    number = os.environ["DISPLAY"].lstrip(":").split(".")[0]
    auth = Path(os.environ.get("XAUTHORITY", ""))
    assert number.isdigit() and int(number) >= 99 and auth.parent.name.startswith("xvfb-run."), (
        "use xvfb-run -a, never the desktop"
    )
    d = display.Display()
    root = d.screen().root
    checks = ROOT / "checks"
    checks.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="window-", dir=checks))
    print(out, flush=True)
    proc = subprocess.Popen([str(ROOT / "mujoco.sh"), "--output", str(out)])
    path = out / "status.json"
    samples = []

    def wait_for(test, timeout=9):
        deadline = time.monotonic() + timeout
        last = None
        while time.monotonic() < deadline:
            assert proc.poll() is None
            if path.exists():
                last = json.loads(path.read_text())
                if test(last):
                    samples.append(last)
                    print(
                        last["mode"],
                        last["frames"],
                        last["sim_time_s"],
                        last["joints"][0],
                        last["axes"],
                        flush=True,
                    )
                    return last
            time.sleep(0.05)
        raise AssertionError(last)

    def key(value):
        code = d.keysym_to_keycode(XK.string_to_keysym(value))
        for action in (X.KeyPress, X.KeyRelease):
            xtest.fake_input(d, action, code)
        d.sync()

    def click(x, y):
        w.warp_pointer(int(x), int(y))
        d.sync()
        time.sleep(0.08)
        xtest.fake_input(d, X.ButtonPress, 1)
        d.sync()
        time.sleep(0.1)
        xtest.fake_input(d, X.ButtonRelease, 1)
        d.sync()
        time.sleep(0.12)

    try:
        state = wait_for(lambda s: s["mode"] == "DEMO" and s["viewport"] is not None, 18)
        w = next(win for win in root.query_tree().children if "DROK" in str(win.get_wm_name()))
        w.set_input_focus(X.RevertToParent, X.CurrentTime)
        d.sync()
        g = w.get_geometry()
        print("screen", g.width, g.height, "viewport", state["viewport"], flush=True)
        scale = (g.width - state["viewport"][0]) / 270
        assert scale > 0
        click(g.width - 155 * scale, 55 * scale)
        click(g.width - 52 * scale, 115 * scale)
        state = wait_for(lambda s: s["mode"] == "MANUAL" and s["joints"][0] > 0.15)
        key("F7")
        key("space")
        paused = wait_for(lambda s: s["mode"] == "PAUSED" and s["axes"])
        later = wait_for(lambda s: s["frames"] > paused["frames"])
        assert later["sim_time_s"] == paused["sim_time_s"]
        key("space")
        key("F7")
        key("F5")
        state = wait_for(
            lambda s: (
                s["mode"] == "DEMO" and not s["axes"] and s["sim_time_s"] > later["sim_time_s"]
            )
        )
        key("Return")
        wait_for(lambda s: s["selected"] == 0)
        for _ in range(10):
            key("Return")
            time.sleep(0.10)
        wait_for(lambda s: s["selected"] == 10)
        key("F6")
        wait_for(
            lambda s: (
                s["mode"] == "DEMO"
                and s["selected"] == -1
                and s["sim_time_s"] < state["sim_time_s"]
            )
        )
        assert all(not any(s["warnings"]) for s in samples)
        (out / "actions.json").write_text(json.dumps(samples, indent=2))
        w.send_event(
            protocol.event.ClientMessage(
                window=w,
                client_type=d.intern_atom("WM_PROTOCOLS"),
                data=(32, [d.intern_atom("WM_DELETE_WINDOW"), X.CurrentTime, 0, 0, 0]),
            )
        )
        d.sync()
        assert proc.wait(timeout=8) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=8)
        d.close()


if __name__ == "__main__":
    verify()
