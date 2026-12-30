"""Find the local station window associated with this simulation session."""

import json
import os
from pathlib import Path


def focus(folder, native=False):
    if not os.environ.get("DISPLAY"):
        return False
    try:
        from Xlib import X, display, protocol

        d = display.Display()
        root = d.screen().root
        atom = d.intern_atom
        for ident in root.get_full_property(atom("_NET_CLIENT_LIST"), X.AnyPropertyType).value:
            win = d.create_resource_object("window", int(ident))
            pid = win.get_full_property(atom("_NET_WM_PID"), X.AnyPropertyType)
            if pid is None:
                continue
            if native:
                if win.get_wm_class() != ("MuJoCo", "MuJoCo"):
                    continue
                name = win.get_full_property(atom("_NET_WM_NAME"), X.AnyPropertyType)
                if not name or b"DROK" not in name.value:
                    continue
                status = json.loads((folder / "status.json").read_text())
                if pid.value[0] != status["pid"]:
                    continue
            else:
                if "Google-chrome" not in str(win.get_wm_class()):
                    continue
                try:
                    cmd = (
                        (Path("/proc") / str(pid.value[0]) / "cmdline").read_bytes().split(b"\x00")
                    )
                except OSError:
                    continue
                # Chrome may flatten argv to one process-title string.
                profile_arg = os.fsencode("--user-data-dir=" + str(folder / "console-profile"))
                if profile_arg + b" " not in b" ".join(cmd) + b" ":
                    continue
            for kind, data in [
                ("_NET_ACTIVE_WINDOW", [2, 0, 0, 0, 0]),
                (
                    "_NET_WM_STATE",
                    [
                        1,
                        atom("_NET_WM_STATE_MAXIMIZED_VERT"),
                        atom("_NET_WM_STATE_MAXIMIZED_HORZ"),
                        1,
                        0,
                    ],
                ),
            ]:
                root.send_event(
                    protocol.event.ClientMessage(
                        window=win, client_type=atom(kind), data=(32, data)
                    ),
                    event_mask=X.SubstructureRedirectMask | X.SubstructureNotifyMask,
                )
            d.sync()
            d.close()
            return True
        d.close()
    except (ImportError, AttributeError, OSError, KeyError, ValueError):
        pass
    return False
