"""The terminal UI (scripts/tui, tui/, docs/TUI.md) on a small run written here in the harness's layout: what it reads
from a run's files (tui/adapter.py), the screens pi-tui draws from them (tui/app.mjs --snapshot against
tests/data/tui/replay-screens.txt; TUI_SNAPSHOT_UPDATE=1 rewrites it), the operator's message in pi_driver.py's
inbox, the controls (stop, end) as agent_run_real.Controls applies them, the slash commands, a replay's pacing, and
play's session loop with a scripted stand-in launcher (tests/tui_standin_launcher.py): /reset ends the episode and
starts the next seed. No simulator, no model."""
import json
import os
import queue
import shutil
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "agent"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robot.images import write_png                       # noqa: E402
from tui import commands as cmds                         # noqa: E402
from tui.adapter import Adapter, SandboxPaths, Tail, Views  # noqa: E402
from tui.backend import Backend                           # noqa: E402
from tui.pacing import Replay                             # noqa: E402
from tui.session import Session, split_flags             # noqa: E402

T0 = 1796393351.5
SNAPSHOT = os.path.join(ROOT, "tests", "data", "tui", "replay-screens.txt")
PI_MODULES = os.environ.get("PI_MODULES") or os.path.join(
    os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell")), "pi", "node_modules")
NODE = shutil.which("node") or "/usr/bin/node"
HAVE_TUI = os.path.exists(os.path.join(PI_MODULES, "@earendil-works", "pi-tui", "package.json")) and os.path.exists(NODE)


def _png(path, w=64, h=48, value=90):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_png(path, np.full((h, w, 3), value, np.uint8))


def make_run(tmp_path, state="done"):
    """A finished stack_bowls episode in the launcher's layout, its times T0 + seconds."""
    run = tmp_path / "tui-fixture-s0"
    ws = run / "workspace"
    for d in ("pi", "steer", "robotd-sim", "workspace/.robot/views/history", "workspace/.robot/events/sent"):
        (run / d).mkdir(parents=True, exist_ok=True)
    (run / "steer" / "inbox.jsonl").write_text("")
    (run / "steer" / "control.jsonl").write_text("")
    meta = {"tag": "tui-fixture-s0", "task": "stack_bowls", "real": False, "staggered": True, "agent": "pi",
            "sim": {"scene": "stack_bowls", "seed": 0}, "vision": {"on": True},
            "instruction": "Stack the three bowls into one pile. Then call r.finish() with a short summary.",
            "pi": {"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "request_shape": {"reasoning_effort": "low"},
                   "attach_views": {"on": True}},
            "robotd": {"addr": "tcp:127.0.0.1:1", "record": str(run / "robotd-sim"), "requests_offset": 0},
            "limits": {"wall_s": 900}, "state": state, "started_utc": "2026-12-04T14:09:11Z",
            "agent_started_wall": T0}
    if state == "done":
        meta.update(end_reason="agent_done", verdict={"success": True, "held": 6, "measured": 6},
                    finished={"wall": T0 + 19.9, "summary": "Stacked the three bowls."})
    (run / "meta.json").write_text(json.dumps(meta))
    _png(str(ws / ".robot" / "views" / "look.png"))
    _png(str(ws / ".robot" / "events" / "sent" / "1-0001-action-grasp_blue-0.png"), value=150)
    (ws / ".robot" / "views" / "index.jsonl").write_text(json.dumps(
        {"n": 0, "name": "look", "wall": T0 + 2.5, "file": "/workspace/.robot/views/look.png",
         "history": "/workspace/.robot/views/history/0000-look.jpg"}) + "\n")
    bash = lambda command: {"command": command}                       # noqa: E731
    usage = lambda i, c, o: {"input": i, "cacheRead": c, "output": o}  # noqa: E731

    def reply(t, content, u, stop="toolUse"):
        return (t, {"type": "message_end", "message": {"role": "assistant", "content": content, "usage": u,
                                                       "stopReason": stop}})

    def tool(t, cid, text, code, ms, error=False):
        return [(t - ms / 1000, {"type": "tool_execution_start", "toolCallId": cid, "toolName": "bash"}),
                (t, {"type": "tool_execution_end", "toolCallId": cid, "toolName": "bash", "isError": error,
                     "durationMs": ms, "result": {"content": [{"type": "text", "text": text}],
                                                  "structuredContent": {"exit_code": code}}})]

    def request(t, seq):
        return (t, {"type": "extension_ui_request", "method": "notify",
                    "message": "ora-async-pi:request " + json.dumps({"seq": seq, "bytes": 1000})})
    listing = "\n".join(f"line {k}" for k in range(1, 13))
    lines = [
        (0.4, {"type": "agent_start"}),
        (0.45, {"type": "message_end", "message": {"role": "user", "content": [
            {"type": "text", "text": "Do the task described in AGENTS.md."}]}}),
        request(0.5, 1),
        reply(2.0, [{"type": "thinking", "thinking": "Look at the bowls first.\nThen plan the grasps."},
                    {"type": "toolCall", "id": "c1", "name": "bash", "arguments": bash(
                        "cd /workspace && python - <<'EOF'\nimport robot\nfrom robot import viz\n"
                        "r = robot.connect()\nviz.show_cameras('look', r)\nEOF")}], usage(1000, 15000, 120)),
        *tool(2.8, "c1", "[view] look: /workspace/.robot/views/look.png\n"
                         "[views] [\"/workspace/.robot/views/look.png\"]\n[views attached: 1 image below]", 0, 800),
        request(2.9, 2),
        reply(5.0, [{"type": "text", "text": "Three bowls: orange, blue, white. I queue the first grasp."},
                    {"type": "toolCall", "id": "c2", "name": "bash", "arguments": bash("ls -1 /workspace/plan")}],
              usage(300, 16000, 200)),
        *tool(5.3, "c2", listing, 0, 300),
        (5.4, {"type": "agent_end"}),
        (5.5, {"type": "agent_settled"}),
        (15.0, {"type": "message_end", "message": {
            "role": "custom", "customType": "ora-async-pi.report", "content": [
                {"type": "text", "text": "[action grasp_blue] done in 9.8 s\n[queue] empty behind it\n"
                                         "[state] left xyz=[0.36, 0.25, 0.10] grip=40.0mm\n"
                                         "[view] after-grasp_blue: /workspace/.robot/views/after-grasp_blue.png\n"
                                         "[views] [\"/workspace/.robot/views/after-grasp_blue.png\"]"},
                {"type": "image", "mimeType": "image/png", "data_bytes": 1000}],
            "details": {"ora_async_pi": {"id": 1, "source": "action", "phase": "idle",
                                         "images": ["/workspace/.robot/events/sent/1-0001-action-grasp_blue-0.png"]}}}}),
        (15.0, {"type": "agent_start"}),
        (16.0, {"type": "entry_appended", "entry": {                  # given at a boundary of the running turn
            "type": "custom_message", "customType": "ora-async-pi.report",
            "content": [{"type": "text", "text": "put the white one on top"}],
            "details": {"ora_async_pi": {"id": 2, "source": "operator", "phase": "turn_end"}}}}),
        request(16.1, 3),
        reply(18.0, [{"type": "toolCall", "id": "c3", "name": "bash", "arguments": bash("python place.py white")}],
              usage(400, 17000, 90)),
        *tool(18.3, "c3", "Traceback (most recent call last):\n  File \"place.py\", line 1\nValueError: no bowl\n\n\n"
                          "Command exited with code 1", 1, 300, error=True),
        request(18.4, 4),
        reply(20.0, [{"type": "text", "text": "Done: the bowls are stacked."}], usage(100, 17500, 30), "stop"),
        (20.5, {"type": "agent_end"}),
        (20.6, {"type": "agent_settled"}),
    ]
    with open(run / "pi" / "rpc.jsonl", "w") as f:
        f.write(json.dumps({"wall": T0 + 0.3, "out": {"type": "get_state", "id": "d1"}}) + "\n")
        for t, msg in lines:
            f.write(json.dumps({"wall": round(T0 + t, 3), "in": msg}) + "\n")
    with open(run / "pi" / "driver.jsonl", "w") as f:
        f.write(json.dumps({"wall": T0 + 2.81, "type": "views", "tool_call": "c1", "attached": 1,
                            "images": [{"path": "/workspace/.robot/views/look.png", "bytes": 100}]}) + "\n")
    # the agent's tools (tui/tools.py): a vision call in c1, the kernel action grasp_blue's robot commands (its
    # connection, kernel-actions), a fence's refusal in c3
    (run / "vision").mkdir()
    with open(run / "vision" / "calls.jsonl", "w") as f:
        f.write(json.dumps({"t": T0 + 2.3, "op": "hello", "ok": True, "dur_ms": 0.1, "returned": 0}) + "\n")
        f.write(json.dumps({"t": T0 + 2.31, "op": "ground", "params": {"text": "blue bowl", "k": 2}, "ok": True,
                            "dur_ms": 116.2, "returned": 2}) + "\n")
    with open(ws / ".robot" / "events" / "queue.jsonl", "w") as f:
        f.write(json.dumps({"wall": T0 + 5.2, "event": "started", "id": 1, "name": "grasp_blue", "running": 1,
                            "waiting": []}) + "\n")
        f.write(json.dumps({"wall": T0 + 14.9, "event": "ended", "id": 1, "name": "grasp_blue", "status": "done in 9.7 s",
                            "ok": True, "t0": T0 + 5.2, "t1": T0 + 14.9, "commands": 2, "running": None,
                            "waiting": []}) + "\n")
    move = {"op": "move_to", "ee": "left", "line": True, "target": np.eye(4).tolist()}
    moved = {"status": "done", "reason": "reached", "duration": 4.0, "at": {"travel": {"left": 0.126}}}
    grip = {"op": "gripper", "name": "left", "width": 0.04, "force": 15}
    with open(run / "robotd-sim" / "requests.jsonl", "w") as f:
        for t, dur, client, req, rep in (
                (5.3, 0.0, 7, {"op": "hello", "client": "kernel-actions"}, {"ok": True}),
                (10.0, 4.0, 7, {"op": "command", "spec": move}, {"ok": True, "result": moved}),
                (7.0, 0.0, 2, {"op": "state"}, {"ok": True}),
                (11.0, 0.9, 7, {"op": "command", "spec": grip},
                 {"ok": True, "result": {"status": "done", "reason": "stalled", "duration": 0.9}}),
                (18.2, 0.0, 9, {"op": "command", "spec": {**move, "line": False}},
                 {"ok": False, "error": {"type": "InvalidCommand", "message": "fence: left TCP z 0.010 m is below the "
                                                                              "fence (0.030 m)"}}),
                (19.9, 0.0, 9, {"op": "finish", "summary": "Stacked the three bowls."}, {"ok": True})):
            f.write(json.dumps({"wall": T0 + t, "dur_s": dur, "client": client, "req": req, "rep": rep}) + "\n")
    return str(run)


# ---- what the UI reads

def test_adapter_turns_a_runs_files_into_the_transcript(tmp_path):
    run = make_run(tmp_path)
    a = Adapter(run)
    ops = a.ops()
    kinds = [o["op"] for o in ops]
    assert kinds[:4] == ["agent", "user", "request", "reasoning"]
    assert [o["text"] for o in ops if o["op"] == "user"] == ["Do the task described in AGENTS.md.",
                                                             "put the white one on top"]
    assert [o["operator"] for o in ops if o["op"] == "user"] == [False, True]
    calls = {o["id"]: o for o in ops if o["op"] == "tool_call"}
    assert calls["c1"]["args"]["command"].startswith("cd /workspace && python - <<'EOF'")
    results = {o["id"]: o for o in ops if o["op"] == "tool_result"}
    assert (results["c1"]["exit_code"], results["c3"]["exit_code"], results["c3"]["error"]) == (0, 1, True)
    imgs = [o for o in ops if o["op"] == "tool_images"][0]
    assert imgs["id"] == "c1" and imgs["images"] == [{"path": os.path.join(run, "workspace/.robot/views/look.png"),
                                                      "label": "workspace/.robot/views/look.png", "caption": "look"}]
    report = [o for o in ops if o["op"] == "report"][0]
    assert report["source"] == "action" and report["text"].startswith("[action grasp_blue] done")
    assert report["images"][0]["path"].endswith("events/sent/1-0001-action-grasp_blue-0.png")
    assert [o["summary"] for o in ops if o["op"] == "finish"] == ["Stacked the three bowls."]
    assert kinds.count("robot") == 3 and kinds.count("reply") == 4
    typed = [(o["op"], o.get("id") or o.get("action"), o.get("level"), o["text"]) for o in ops
             if o["op"] in ("tool_event", "action", "action_event", "event")]
    assert typed == [
        ("tool_event", "c1", None, '👁 vision.ground "blue bowl" → 2 regions · 116 ms'),
        ("action", 1, None, "action #1 grasp_blue"),
        ("action_event", 1, None, "🦾 left move_to · 12.6 cm line · 4.0 s · reached"),
        ("action_event", 1, None, "✋ left gripper → 40 mm · stalled · 0.9 s"),
        ("action", 1, None, "done in 9.7 s · 2 robot commands"),
        ("tool_event", "c3", "warning",
         "🦾 left move_to ✗ InvalidCommand: fence: left TCP z 0.010 m is below the fence (0.030 m)")]
    assert [o["wall"] for o in ops] == sorted(o["wall"] for o in ops)
    assert a.ops() == []                                          # nothing new
    ep = a.episode()
    assert (ep["state"], ep["end_reason"], ep["success"], ep["steerable"]) == ("done", "agent_done", True, True)
    h = a.header("replay")
    assert (h["task"], h["seed"], h["effort"], h["flags"]) == ("stack_bowls", 0, "low",
                                                               ["pipelined", "attach-views", "vision"])


def test_a_live_run_is_read_as_it_grows(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n{"b": ')
    t = Tail(str(path))
    assert t.lines() == [{"a": 1}]
    with open(path, "a") as f:
        f.write('2}\nnot json\n{"c": 3}\n')
    assert t.lines() == [{"b": 2}, {"c": 3}]
    assert Tail(str(tmp_path / "missing.jsonl")).lines() == []


def test_a_shown_image_overwritten_later_is_its_history_copy(tmp_path):
    run = make_run(tmp_path)
    views = os.path.join(run, "workspace", ".robot", "views")
    _png(os.path.join(views, "history", "0000-look.jpg"))
    with open(os.path.join(views, "index.jsonl"), "a") as f:            # shown again under its name, later
        f.write(json.dumps({"n": 1, "name": "look", "wall": T0 + 30.0, "file": "/workspace/.robot/views/look.png",
                            "history": "/workspace/.robot/views/history/0001-look.jpg"}) + "\n")
    _png(os.path.join(views, "history", "0001-look.jpg"))
    v = Views(run, SandboxPaths(run))
    look = os.path.join(views, "look.png")
    assert v.at(look, T0 + 2.8).endswith("history/0000-look.jpg")      # what the call at 2.8 s showed
    assert v.at(look, T0 + 31.0) == look                               # the newest: the file itself


# ---- what the UI draws

@pytest.mark.skipif(not HAVE_TUI, reason="node or pi-tui (Pi's node_modules) is not installed")
def test_a_replay_draws_the_screens_it_drew_before(tmp_path):
    """The first screens of a replay at 100 x 34, colours stripped, images as their file lines (no terminal)."""
    run = make_run(tmp_path)
    env = {**os.environ, "PYTHONPATH": ROOT, "PI_MODULES": PI_MODULES, "TZ": "UTC"}
    p = subprocess.run([NODE, os.path.join(ROOT, "tui", "app.mjs"), "--python", sys.executable,
                        "--snapshot", "100x34:4", "--", "replay", run, "--speed", "0"],
                       capture_output=True, text=True, env=env, timeout=60, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    if os.environ.get("TUI_SNAPSHOT_UPDATE"):
        os.makedirs(os.path.dirname(SNAPSHOT), exist_ok=True)
        open(SNAPSHOT, "w").write(p.stdout)
    want = open(SNAPSHOT).read()
    assert p.stdout == want
    assert "● episode ended (agent_done) · task check: success (6/6)" in p.stdout
    assert "[Image: workspace/.robot/views/look.png [image/png] 64x48]" in p.stdout


RECORDED = os.path.join(os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell")), "agent-runs",
                        "vxt-stack_bowls-s0-01")
RECORDED_SNAPSHOT = os.path.join(ROOT, "tests", "data", "tui", "vxt-stack_bowls-s0-01-screens.txt")


@pytest.mark.skipif(not os.path.isfile(os.path.join(RECORDED, "meta.json")),
                    reason="the recorded run vxt-stack_bowls-s0-01 is not on this host")
def test_a_recorded_run_puts_each_vision_call_and_robot_command_in_its_bash_call():
    """A recorded simulated episode (read only): every vision call and every robot command becomes one typed line in
    the bash call that was running when it started."""
    a = Adapter(RECORDED)
    ops = a.ops()
    calls = a.tools.places.calls
    typed = [o for o in ops if o["op"] == "tool_event"]
    assert sum(o["kind"] == "vision" for o in typed) == 12
    assert sum(o["kind"] in ("robot", "grip") for o in typed) == sum(o["op"] == "robot" for o in ops) == 27
    for o in typed:
        t0, t1 = calls[o["id"]]
        assert t0 - 0.05 <= o["t"] <= t1 + 0.05, o
    texts = [o["text"] for o in typed]
    assert '👁 vision.ground "blue bowl" → 1 region · 107 ms' in texts
    assert "🦾 left move_to · 8.0 cm line · 3.0 s · reached" in texts
    assert "✋ left gripper → 50 mm · stalled · 2.7 s" in texts


@pytest.mark.skipif(not HAVE_TUI or not os.path.isfile(os.path.join(RECORDED, "meta.json")),
                    reason="node or pi-tui, or the recorded run vxt-stack_bowls-s0-01, is not on this host")
def test_a_recorded_run_draws_the_agents_tools_inside_its_bash_calls():
    """The recorded episode's replay at 110 x 40, a screen every 20 operations, against
    tests/data/tui/vxt-stack_bowls-s0-01-screens.txt (TUI_SNAPSHOT_UPDATE=1 rewrites it)."""
    env = {**os.environ, "PYTHONPATH": ROOT, "PI_MODULES": PI_MODULES, "TZ": "UTC"}
    p = subprocess.run([NODE, os.path.join(ROOT, "tui", "app.mjs"), "--python", sys.executable,
                        "--snapshot", "110x40:20", "--", "replay", RECORDED, "--speed", "0"],
                       capture_output=True, text=True, env=env, timeout=120, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    if os.environ.get("TUI_SNAPSHOT_UPDATE"):
        open(RECORDED_SNAPSHOT, "w").write(p.stdout)
    assert p.stdout == open(RECORDED_SNAPSHOT).read()
    assert '  ┊ 👁 vision.ground "blue bowl" → 1 region · 107 ms' in p.stdout
    assert "  ┊ 🦾 left move_to · 35.0 cm joints · 3.0 s · reached" in p.stdout


@pytest.mark.skipif(not HAVE_TUI, reason="node or pi-tui (Pi's node_modules) is not installed")
def test_long_runs_of_tool_lines_are_condensed_and_highlights_kept(tmp_path):
    """Equal lines in a row become one (×N); collapsed, a long run keeps its first two and last three lines and
    every highlighted one (a refusal, a fault); Ctrl+O shows them all."""
    script = tmp_path / "condense.mjs"
    script.write_text(
        f'import {{ eventLines }} from {json.dumps(os.path.join(ROOT, "tui", "presentation.mjs"))};\n'
        'const ev = (text, level = null) => ({ text, level });\n'
        'const servo = Array.from({ length: 12 }, () => ev("🦾 left move_at · 4 mm · 0.1 s · replaced"));\n'
        'const moves = Array.from({ length: 8 }, (_, i) => ev(`🦾 left move_to · ${i + 1}.0 cm · 1.0 s · reached`));\n'
        'const all = [...servo, ...moves.slice(0, 4), ev("🦾 left move_to ✗ Fault: fence", "error"), ...moves.slice(4)];\n'
        'console.log(JSON.stringify({ collapsed: eventLines(all).map((r) => r.text),\n'
        '  expanded: eventLines(all, true).length }));\n')
    env = {**os.environ, "PI_MODULES": PI_MODULES, "NODE_PATH": PI_MODULES}
    p = subprocess.run([NODE, str(script)], capture_output=True, text=True, env=env, timeout=60, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    out = json.loads(p.stdout)
    assert out["expanded"] == 10                              # 12 equal lines as one, 8 moves, the fault
    assert out["collapsed"] == ["🦾 left move_at · 4 mm · 0.1 s · replaced ×12", "🦾 left move_to · 1.0 cm · 1.0 s · reached",
                                "… +3 lines (ctrl+o)", "🦾 left move_to ✗ Fault: fence", "… +1 line (ctrl+o)",
                                "🦾 left move_to · 6.0 cm · 1.0 s · reached", "🦾 left move_to · 7.0 cm · 1.0 s · reached",
                                "🦾 left move_to · 8.0 cm · 1.0 s · reached"]


# ---- what the UI sends

class _Lines:
    def __init__(self):
        self.ops = []

    def write(self, s):
        self.ops += [json.loads(x) for x in s.splitlines() if x.strip()]

    def flush(self):
        pass

    def of(self, kind):
        return [o for o in self.ops if o.get("op") == kind]


def test_a_typed_line_reaches_the_agent_through_pi_drivers_inbox(tmp_path):
    from fake_pi import FakePi
    from pi_driver import PiDriver
    run = make_run(tmp_path, state="running")
    out = _Lines()
    b = Backend("live", out, run=run, poll=0)
    b.tick()
    b.request({"type": "input", "text": "  put the white one on top "})
    assert out.of("messages")[-1]["rows"][0]["text"] == "put the white one on top"
    inbox = os.path.join(run, "steer", "inbox.jsonl")
    line = json.loads(open(inbox).read().splitlines()[0])
    assert line["text"] == "put the white one on top" and line["from"] == "tui"
    pi = FakePi(auto=False)
    drv = PiDriver(pi, str(tmp_path / "d.jsonl"), str(tmp_path / "r.jsonl"), inbox, "x", "/workspace")
    try:
        drv.poll_inbox()
        assert [r["text"].split("] ", 1)[1] for r in drv.reports.values()] == ["put the white one on top"]
        assert drv.stats["operator_messages"][0]["source"] == "operator"
    finally:
        drv.close()


def test_stop_and_end_are_applied_by_the_launchers_controls(tmp_path):
    import agent_run_real as arr
    run = make_run(tmp_path, state="running")
    path = cmds.control(run, "stop", True)
    with open(path, "a") as f:
        f.write("not json\n" + json.dumps({"op": "park"}) + "\n")

    class Driver:
        held = None

        def abort(self, hold=False):
            self.held = hold

    class Robot:
        calls = []

        def _call(self, op, **kw):
            self.calls.append(op)

    c, drv, r, notes = arr.Controls(path), Driver(), Robot(), []
    assert c.apply(drv, r, notes) is False
    assert drv.held is True and r.calls == ["stop"] and notes == []
    assert [x["op"] for x in c.log] == ["stop"] and c.log[0]["agent"] == "aborted, held"
    assert c.apply(None, r, notes) is False                              # nothing new
    cmds.control(run, "end", True)
    assert c.apply(None, r, notes) is True and c.log[-1]["op"] == "end"
    with pytest.raises(cmds.CommandError):
        cmds.control(run, "stop", False)                                 # the episode is over: nothing sent


def test_the_dashboards_operations_and_a_camera_frame(tmp_path):
    sent = []

    class R:
        description = {"cameras": ["top", "front"]}

        def _call(self, op, **kw):
            sent.append((op, kw))

        def cameras(self, names, depth=True):
            class F:
                rgb = np.zeros((6, 8, 3), np.uint8)
            return {names[0]: F()}

        def close(self):
            sent.append(("close", {}))

    connect = lambda addr, name=None: R()                               # noqa: E731
    cmds.robot_op("tcp:x:1", "park", connect)
    cmds.robot_op("tcp:x:1", "freeze", connect)
    cmds.robot_op("tcp:x:1", "release", connect)
    assert [s for s in sent if s[0] != "close"] == [("park", {}), ("operator_stop", {"soft": False}), ("release", {})]
    path = cmds.camera_view("tcp:x:1", "top", str(tmp_path), connect)
    assert open(path, "rb").read(8) == b"\x89PNG\r\n\x1a\n"
    with pytest.raises(cmds.CommandError):
        cmds.camera_view("tcp:x:1", "side", str(tmp_path), connect)


def test_slash_commands_are_parsed_for_their_mode():
    assert cmds.parse("hello robot", "live") is None
    assert cmds.parse("//not a command", "live") is None
    assert cmds.parse("/stop", "live") == ("stop", None)
    assert cmds.parse("/view top", "play") == ("view", "top")
    assert cmds.parse("/speed 8", "replay") == ("speed", 8.0)
    assert cmds.parse("/seek 12.5", "replay") == ("seek", 12.5)
    assert cmds.parse("/resume", "replay") == ("pause", None)
    assert cmds.parse("/exit", "live") == ("quit", None)
    for line, mode in (("/reset", "live"), ("/stop", "replay"), ("/speed x", "replay"), ("/view", "live"),
                       ("/nope", "live"), ("/speed -1", "replay")):
        with pytest.raises(cmds.CommandError):
            cmds.parse(line, mode)
    assert any(r.startswith("/reset") for r in cmds.help_rows("play"))
    assert not any(r.startswith("/reset") for r in cmds.help_rows("live"))


# ---- a replay's pacing

class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def test_a_replay_is_paced_by_the_recorded_times():
    ops = [{"op": "x", "wall": 1000.0 + t, "k": k} for k, t in enumerate([0.0, 1.0, 2.0, 30.0, 31.0])]
    clock = Clock()
    r = Replay(ops, t0=1000.0, speed=2.0, max_gap=5.0, now=clock)
    assert [o["k"] for o in r.tick()] == [0]
    clock.t += 0.5                                                       # 1 s recorded at x2
    assert [o["k"] for o in r.tick()] == [1]
    clock.t += 0.5
    assert [o["k"] for o in r.tick()] == [2]
    clock.t += 1.0                                                       # 28 s of nothing: cut to 5
    assert r.tick() == [] and r.clock == pytest.approx(25.0)
    clock.t += 2.5
    assert [o["k"] for o in r.tick()] == [3]
    assert r.toggle() is True                                            # paused: the clock stands
    clock.t += 10
    assert r.tick() == [] and r.clock == pytest.approx(30.0)
    assert [o["k"] for o in r.next()] == [4] and r.done
    rewound, again = r.seek(1.5)
    assert rewound and [o["k"] for o in again] == [0, 1]
    rewound, more = r.seek(2.0)
    assert not rewound and [o["k"] for o in more] == [2]
    r.set_speed(0)
    assert [o["k"] for o in r.tick()] == [3, 4]


def test_a_replay_in_the_backend_ends_with_the_verdict(tmp_path):
    run = make_run(tmp_path)
    out = _Lines()
    b = Backend("replay", out, run=run, speed=0, poll=0)
    b.tick()
    kinds = [o["op"] for o in out.ops if o["op"] not in ("status", "footer")]
    assert kinds[:3] == ["commands", "header", "user"] and kinds[-2:] == ["verdict", "end"]
    assert out.of("verdict")[0]["success"] is True
    assert out.of("footer")[-1]["calls"] == 4 and out.of("footer")[-1]["robot"] == 3
    b.request({"type": "input", "text": "/seek 3"})
    assert out.ops.index(out.of("clear")[0]) > out.ops.index(out.of("end")[0])
    b.request({"type": "input", "text": "a message"})
    assert "takes no messages" in out.of("notice")[-1]["text"]


# ---- play: the session loop

def test_reset_ends_the_episode_and_starts_the_next_seed(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setenv("TUI_STANDIN_RUNS", str(runs))
    launcher = [sys.executable, os.path.join(ROOT, "tests", "tui_standin_launcher.py")]
    s = Session(["--sim", "stack_bowls", "--seed", "3", "--agent", "pi"], home=str(tmp_path), runs=str(runs),
                launcher=launcher)
    out, q = _Lines(), queue.Queue()
    b = Backend("play", out, session=s, poll=0, inputs=q)
    b.start_next()

    def until(cond, timeout=20.0):
        t0 = time.time()
        while not cond():
            assert time.time() - t0 < timeout, [o for o in out.ops if o["op"] in ("notice", "rule", "status")]
            b.tick()
            time.sleep(0.05)

    until(lambda: any(o["op"] == "assistant" and "seed 3" in o["text"] for o in out.ops))
    first = s.current
    assert first["seed"] == 3 and first["argv"][-4:] == ["--seed", "3", "--tag", first["tag"]]
    q.put({"type": "input", "text": "go on"})
    until(lambda: any(o["op"] == "user" and o.get("operator") for o in out.ops))
    q.put({"type": "input", "text": "/reset"})
    until(lambda: s.current["seed"] == 4 and any(o["op"] == "assistant" and "seed 4" in o["text"] for o in out.ops))
    control = [json.loads(x) for x in open(os.path.join(first["run"], "steer", "control.jsonl"))]
    assert [c["op"] for c in control] == ["end"]
    meta = json.load(open(os.path.join(first["run"], "meta.json")))
    assert (meta["state"], meta["end_reason"]) == ("done", "operator_end")
    assert first["exit_code"] == 0 and first["reset"] is True
    verdicts = out.of("verdict")
    assert len(verdicts) == 1 and verdicts[0]["end_reason"] == "operator_end"
    assert [r["text"].split(" · ")[:2] for r in out.of("rule")] == [["episode 1", "seed 3"], ["episode 2", "seed 4"]]
    saved = json.load(open(os.path.join(s.dir, "session.json")))
    assert [e["seed"] for e in saved["episodes"]] == [3, 4]
    s.end()                                                              # the second one ends too
    until(lambda: s.poll() == "exited")


def test_play_takes_the_launchers_flags_and_sets_seed_and_tag():
    assert split_flags(["--sim", "stack_bowls", "--seed", "2", "--agent", "pi", "--tag", "demo"]) == \
        (["--sim", "stack_bowls", "--agent", "pi"], 2, "demo")
    assert split_flags(["--sim=pick_cube", "--seed=5"]) == (["--sim=pick_cube"], 5, None)
    with pytest.raises(ValueError):
        Session(["--task", "fold_towel"], home="/tmp/nowhere-tui-test")


def test_tail_reads_a_large_log_in_one_pass_and_skips_unwanted_lines(tmp_path):
    """A view opened late reads robotd's request log from the episode's start: tens of MB of polling on the real cell.
    Tail splits it once (not line by line over the rest) and parses only the lines `keep` names."""
    import json as _json
    import time as _time
    from tui.adapter import ROBOT_KEEP, Tail
    p = tmp_path / "requests.jsonl"
    poll = _json.dumps({"n": 0, "req": {"op": "state"}, "rep": {"ok": True, "result": {"x": "y" * 2000}}}) + "\n"
    cmd = _json.dumps({"n": 1, "wall": 1.0, "req": {"op": "command", "spec": {"op": "move_to"}}}) + "\n"
    with open(p, "w") as f:
        for i in range(20000):
            f.write(cmd if i % 1000 == 0 else poll)
        f.write('{"partial": ')
    t = Tail(str(p), keep=ROBOT_KEEP)
    t0 = _time.monotonic()
    recs = t.lines()
    assert _time.monotonic() - t0 < 5.0
    assert len(recs) == 20 and all(r["req"]["op"] == "command" for r in recs)
    assert t.lines() == []                                   # the partial line waits
    with open(p, "a") as f:
        f.write('"x"}\n')
    assert Tail(str(p)).lines()[-1] == {"partial": "x"}
