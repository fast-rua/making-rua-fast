"""The terminal UI's slash commands and the few operations it sends (docs/TUI.md). The UI never sits on the episode's
control path: it appends to two files the launcher reads (RUN/steer/inbox.jsonl, the operator's messages, which
scripts/agent/pi_driver.py delivers; RUN/steer/control.jsonl, stop and end, agent_run_real.Controls) and, as one
more client of robotd and camerad, sends the operator's park, freeze and release (the dashboard's) and reads one
camera frame."""
from __future__ import annotations

import json
import os
import time

# name: (argument, what it does, the modes it works in)
COMMANDS = {
    "stop": ("", "stop the agent's turn and every motion (the arms hold); the agent waits for your next message",
             ("live", "play")),
    "view": ("CAMERA", "show that camera's frame now", ("live", "play")),
    "park": ("", "park the arms (the dashboard's PARK; latched until /release)", ("live", "play")),
    "freeze": ("", "freeze the arms where they are (the dashboard's FREEZE; latched until /release)",
               ("live", "play")),
    "release": ("", "release a park or a freeze (the dashboard's RELEASE)", ("live", "play")),
    "reset": ("", "end this episode (sealed as any end is) and start the next seed", ("play",)),
    "speed": ("N", "replay at N times the recorded pace (0: all at once)", ("replay",)),
    "pause": ("", "pause or resume the replay (Space when the prompt is empty)", ("replay",)),
    "seek": ("SECONDS", "go to that time of the episode (back starts the transcript again)", ("replay",)),
    "next": ("", "jump to the next event (Right arrow when the prompt is empty)", ("replay",)),
    "status": ("", "the episode's state, counts and files", ("live", "play", "replay")),
    "help": ("", "these commands and keys", ("live", "play", "replay")),
    "quit": ("", "leave the UI; a running episode goes on", ("live", "play", "replay")),
}
CAMERAS = ("top", "front", "left_wrist", "right_wrist")


class CommandError(ValueError):
    pass


def parse(text: str, mode: str) -> tuple | None:
    """A typed line: None for a message to the agent, else (command, argument). Raises CommandError for a command
    this mode does not have or a bad argument."""
    text = text.strip()
    if not text.startswith("/") or text.startswith("//"):
        return None
    name, _, arg = text[1:].partition(" ")
    name, arg = name.lower(), arg.strip()
    if name in ("exit", "detach", "q"):
        name = "quit"
    if name == "resume":
        name = "pause"
    spec = COMMANDS.get(name)
    if spec is None:
        raise CommandError(f"no command /{name} (/help lists them)")
    if mode not in spec[2]:
        raise CommandError(f"/{name} works in {' and '.join(spec[2])} mode, not here ({mode})")
    if name in ("speed", "seek"):
        try:
            value = float(arg)
        except ValueError:
            raise CommandError(f"/{name} {spec[0]}: a number") from None
        if value < 0:
            raise CommandError(f"/{name}: not negative")
        return name, value
    if name == "view":
        if not arg:
            raise CommandError(f"/view CAMERA: one of {', '.join(CAMERAS)}")
        return name, arg
    return name, arg or None


def help_rows(mode: str) -> list:
    rows = []
    for name, (arg, what, modes) in COMMANDS.items():
        if mode in modes:
            rows.append(f"/{(name + ' ' + arg).strip():<16}{what}")
    keys = (["Enter           send the line to the agent (it reads it at its next step)"]
            if mode != "replay" else ["Space, Right    pause or resume, next event (prompt empty)"])
    return rows + [""] + keys + ["Ctrl+O          expand or collapse reasoning, commands and outputs",
                                 "Ctrl+C, Ctrl+D  leave the UI (the episode goes on)"]


def _append(path: str, obj: dict):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")


def steer(run: str, text: str, running: bool) -> str:
    """The operator's message, appended to RUN/steer/inbox.jsonl (pi_driver.py's format, as the agent monitor writes
    it). Raises CommandError when the episode cannot take it."""
    inbox = os.path.join(run, "steer", "inbox.jsonl")
    if not running:
        raise CommandError("the episode is not running: the message was not sent")
    if not os.path.exists(inbox):
        raise CommandError("this episode takes no messages (its agent has no steering)")
    _append(inbox, {"wall": round(time.time(), 3), "text": text, "from": "tui"})
    return inbox


def control(run: str, op: str, running: bool) -> str:
    """A control for the launcher (agent_run_real.Controls): stop or end, appended to RUN/steer/control.jsonl."""
    path = os.path.join(run, "steer", "control.jsonl")
    if not running:
        raise CommandError("the episode is not running")
    if not os.path.exists(path):
        raise CommandError("this episode's launcher reads no controls (it predates them)")
    _append(path, {"op": op, "wall": round(time.time(), 3), "from": "tui"})
    return path


ROBOT_OPS = {"park": ("park", {}), "freeze": ("operator_stop", {"soft": False}), "release": ("release", {})}


def robot_op(addr: str | None, name: str, connect=None) -> str:
    """The dashboard's operator request `name` (park, freeze, release) to robotd at addr, from a connection of its
    own (robotd.dashboard.server ACTIONS)."""
    if not addr:
        raise CommandError("no robotd address in meta.json")
    import robot
    op, kw = ROBOT_OPS[name]
    r = (connect or robot.connect)(addr, name="tui")
    try:
        r._call(op, **kw)
    finally:
        r.close()
    return f"operator {name.upper()} sent to robotd"


def camera_view(addr: str | None, camera: str, out_dir: str, connect=None) -> str:
    """One frame of `camera` now (camerad, or robotd when it serves the cameras), as a PNG in out_dir."""
    if not addr:
        raise CommandError("no robotd address in meta.json")
    import robot
    from robot.images import write_png
    r = (connect or robot.connect)(addr, name="tui")
    try:
        cams = list(r.description.get("cameras") or CAMERAS)
        if camera not in cams:
            raise CommandError(f"no camera {camera!r}: {', '.join(cams)}")
        frame = r.cameras([camera], depth=False)[camera]
    finally:
        r.close()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"view-{camera}-{time.strftime('%H%M%S')}.png")
    write_png(path, frame.rgb)
    return path
