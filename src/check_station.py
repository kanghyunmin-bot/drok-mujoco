"""Exercise the entire browser → Zenoh → MuJoCo → browser path on a fresh station."""

import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def wait_data(path, ok, timeout=6):
    start = time.monotonic()
    value = None
    while time.monotonic() - start < timeout:
        if path.is_file():
            value = json.loads(path.read_text())
            if ok(value):
                return value
        time.sleep(0.045)
    raise AssertionError((path, value))


# Use the actual rendered geometry, so viewport scaling or GPU pixel ratio cannot
# turn a successful drag test into a camera orbit. Viser 1.1.1 test hook only.
PROJECT = """name=>{
  const v=window.__viserMutable, obj=v.nodeRefFromName[name];
  const p=obj.getWorldPosition(v.camera.position.clone()).project(v.camera);
  const rect=[...document.querySelectorAll('canvas')].find(c=>c.width>0).getBoundingClientRect();
  return [rect.left+(p.x+1)*rect.width/2,rect.top+(1-p.y)*rect.height/2];
}"""


def browser_run(browser, out, url):
    page = browser.new_page(viewport={"width": 1500, "height": 960}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_function(
        "window.__viserMutable?.nodeRefFromName['/drok/jaw_b/finger_b'] && document.body.innerText.includes('손끝 좌표')",
        timeout=30000,
    )
    page.wait_for_timeout(1100)

    def project(name):
        return np.array(page.evaluate(PROJECT, name))

    def shot(name):
        page.screenshot(path=str(out / (name + ".jpg")), type="jpeg", quality=91)

    def click(text):
        page.get_by_role("button", name=text, exact=True).first.click(timeout=3500)

    def read(ok=lambda a: True, timeout=6):
        return wait_data(out / "physics.json", ok, timeout)

    def home():
        rx = read()["rx"]
        click("초기화")
        read(lambda a: a["rx"] > rx and a["mode"] == "manual" and a["last"] == "home")
        page.wait_for_timeout(620)

    report = {"drag": []}

    def gesture(node, dx, dy, expected):
        a = read()
        p = project(node)
        page.mouse.move(*p)
        page.mouse.down()
        for i in range(1, 20):
            page.mouse.move(*(p + np.array([dx, dy]) * i / 19))
            page.wait_for_timeout(62)
        page.mouse.up()
        b = read(lambda b: b["drags"] > a["drags"] and b["mode"] == "ik" and b["distance"] < 0.002)
        page.wait_for_timeout(600)
        b = read()
        ws = wait_data(
            out / "station.json", lambda s: s["ack"] == s["sent"] and s["last_grab"] in expected
        )
        travelled = float(np.linalg.norm(np.subtract(b["tcp"], a["tcp"])))
        pixels = np.linalg.norm(project(node) - p)
        assert b["rx"] > a["rx"] + 2 and travelled > 0.035 and pixels > 28
        assert b["distance"] < 0.002 and not any(b["warnings"]) and b["bad"] == 0
        report["drag"].append(
            {
                "hit": ws["last_grab"],
                "commands": b["rx"] - a["rx"],
                "mm": 1000 * travelled,
                "error_mm": b["distance"] * 1000,
                "pixel_change": float(pixels),
                "start": a["tcp"],
                "end": b["tcp"],
                "goal": b["goal"],
            }
        )
        return b

    shot("start")
    gesture("/drok/jaw_b/finger_b", 44, 86, ["/drok/jaw_b/finger_b"])
    shot("drag_finger")
    home()
    gesture("/tcp", 65, -42, ["/tcp", "/grab"])
    shot("drag_center")
    home()
    # The constrained drag should have no lateral offset despite diagonal mouse motion.
    page.locator('input[value="화면"]').first.click(timeout=3500)
    page.get_by_text("Z", exact=True).last.click(timeout=3500)
    page.wait_for_timeout(250)
    state = gesture("/drok/jaw_a/finger_a", -48, 64, ["/drok/jaw_a/finger_a"])
    np.testing.assert_allclose(report["drag"][-1]["start"][:2], state["goal"][:2], atol=0.00015)
    for action, mm in [("닫기", 6), ("열기", 124), ("절반", 65)]:
        click(action)
        b = read(
            lambda s, mm=mm: abs(6 + s["joints"][10] * 2000 - mm) < 0.07 and s["last"] == "jaw"
        )
        report[action] = 6 + b["joints"][10] * 2000
        assert not any(b["warnings"])
    click("손끝")
    page.wait_for_timeout(770)
    shot("fingers")
    click("전체")
    home()
    click("X+")
    jog = read(lambda s: s["last"] == "tcp" and s["distance"] < 0.0006)
    np.testing.assert_allclose(jog["goal"][0] - report["drag"][0]["start"][0], 0.010, atol=0.0003)
    report["nudge_error_mm"] = jog["distance"] * 1000
    home()
    click("시연")
    read(lambda s: s["mode"] == "demo")
    click("일시정지")
    paused = read(lambda s: s["mode"] == "pause")
    page.wait_for_timeout(620)
    assert read()["time"] == paused["time"]
    click("재생")
    read(lambda s: s["mode"] == "demo" and s["time"] > paused["time"] + 0.18)
    home()
    page.get_by_text("플리퍼와 주행", exact=True).first.click()
    click("전진")
    drive = read(
        lambda s: s["q"][0] > 0.05 and s["last"] == "drive" and abs(s["joints"][11]) < 0.01
    )
    report["drive_m"] = drive["q"][0]
    assert drive["q"][0] < 0.16 and drive["bad"] == 0 and not any(drive["warnings"])
    home()
    assert not errors, errors
    report["zenoh"] = wait_data(
        out / "station.json", lambda s: s["sent"] == s["ack"] and s["mode"] == "manual"
    )
    report["warnings"] = read()["warnings"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    (out / "control.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    page.close()


def run(*, joystick=False, terrain=False, driver=browser_run, executable=None):
    (ROOT / "checks").mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(dir=ROOT / "checks", prefix="control-"))
    print(out, flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    if executable:
        args = [str(executable.resolve()), "field" if terrain else "control", "--no-browser"]
    else:
        args = [str(ROOT / "mujoco.sh"), "--joystick" if joystick else "--viser"]
        if terrain:
            args.append("--terrain")
    args.extend(["--output", str(out), "--port", str(port)])
    # Only launch a test window in an isolated Xvfb display.
    if not Path(os.environ.get("XAUTHORITY", "")).parent.name.startswith("xvfb-run."):
        assert not executable, "use xvfb-run for the installed launcher"
        args.append("--headless")
    with (out / "window.log").open("w") as log:
        proc = subprocess.Popen(args, cwd=ROOT, stdout=log, stderr=log)
    try:
        status = wait_data(out / "station.json", lambda s: s["packets"] >= 1, 45)
        assert status["url"] == f"http://127.0.0.1:{port}/"
        assert status["joystick"] == joystick and status["terrain"] == terrain
        with sync_playwright() as pw:
            exe = shutil.which("google-chrome")
            if sys.platform == "darwin":
                exe = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
            options = [
                "--enable-gpu",
                "--use-angle=vulkan",
                "--enable-features=Vulkan",
                "--disable-vulkan-surface",
            ]
            browser = pw.chromium.launch(
                executable_path=exe,
                headless=True,
                chromium_sandbox=True,
                args=options if sys.platform == "linux" else [],
            )
            try:
                driver(browser, out, status["url"])
            except Exception:
                if browser.contexts and browser.contexts[0].pages:
                    browser.contexts[0].pages[0].screenshot(path=str(out / "failure.png"))
                raise
            finally:
                browser.close()
        if "--headless" not in args:
            status = json.loads((out / "status.json").read_text())
            assert status["frames"] > 20 and not any(status["warnings"])
    finally:
        if proc.poll() is None:
            if "--headless" in args:
                proc.send_signal(signal.SIGINT)
            else:
                from Xlib import X, display, protocol

                d = display.Display()
                for win in d.screen().root.query_tree().children:
                    if "DROK" in str(win.get_wm_name()):
                        win.send_event(
                            protocol.event.ClientMessage(
                                window=win,
                                client_type=d.intern_atom("WM_PROTOCOLS"),
                                data=(
                                    32,
                                    [d.intern_atom("WM_DELETE_WINDOW"), X.CurrentTime, 0, 0, 0],
                                ),
                            )
                        )
                        d.sync()
                d.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=8)


if __name__ == "__main__":
    run()
