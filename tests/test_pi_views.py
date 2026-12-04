"""--attach-views: scripts/agent/pi_views.js on synthetic bash results (through node: no Pi session, no model; the
extension's one import from Pi, its image type detection, from Pi's node_modules), the names pi_context.js gives the
images it attached, and AGENTS.md's one changed bullet (scripts/agent_run_real.py). Pi itself with the extension, on
the mock model, is in test_pi_rpc.py."""
import base64
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from robot.images import write_png

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AGENT = os.path.join(REPO, "scripts", "agent")
NODE = shutil.which("node")
PI_MODULES = os.environ.get("PI_MODULES") or os.path.join(
    os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell")), "pi", "node_modules")
node = pytest.mark.skipif(NODE is None or not os.path.isdir(os.path.join(PI_MODULES, "@earendil-works")),
                          reason="node or Pi's node_modules is not installed")

# Calls the extension's tool_result handler (as Pi would) on one event, or pi_context.js's imageSlots on messages.
RUNNER = r"""
import { readFileSync } from "node:fs";
const [dir, inputPath] = process.argv.slice(2);
const input = JSON.parse(readFileSync(inputPath, "utf8"));
if (input.slots) {
  const ctx = await import(`${dir}/pi_context.js`);
  process.stdout.write(JSON.stringify(ctx.imageSlots(input.slots)));
} else {
  const mod = await import(`${dir}/pi_views.js`);
  let handler = null;
  mod.default({ on: (name, fn) => { if (name === "tool_result") handler = fn; } });
  const notes = [];
  const out = await handler(input.event, { cwd: input.cwd, ui: { notify: (m) => notes.push(m) } });
  process.stdout.write(JSON.stringify({ out: out ?? null, notes }));
}
"""


def run_node(tmp_path, payload, env=None):
    """The extensions copied to tmp_path/node/agent, next to a node_modules that has Pi's packages (Pi gives an
    extension its own as `@earendil-works/pi-coding-agent`; node finds them here)."""
    base = tmp_path / "node"
    agent = base / "agent"
    if not agent.exists():
        agent.mkdir(parents=True)
        for name in ("pi_views.js", "pi_context.js", "pi_guard.js"):
            shutil.copy(os.path.join(AGENT, name), agent / name)
        (base / "node_modules").mkdir()
        os.symlink(os.path.join(PI_MODULES, "@earendil-works"), base / "node_modules" / "@earendil-works")
    runner = base / "runner.mjs"
    runner.write_text(RUNNER)
    inp = base / "input.json"
    inp.write_text(json.dumps(payload))
    penv = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tmp_path), **(env or {})}
    p = subprocess.run([NODE, str(runner), str(agent), str(inp)], capture_output=True, text=True, env=penv, timeout=60)
    assert p.returncode == 0, p.stderr
    return json.loads(p.stdout)


@pytest.fixture
def ws(tmp_path):
    w = tmp_path / "ws"
    (w / "views").mkdir(parents=True)
    (tmp_path / "scratch").mkdir()
    return w


def attach(tmp_path, ws, text, tool="bash", details=None, max_=None, is_error=False):
    env = {"ORA_PI_WRITE_ROOTS": f"{ws}:{tmp_path / 'scratch'}"}
    if max_ is not None:
        env["ORA_PI_ATTACH_VIEWS_MAX"] = str(max_)
    event = {"type": "tool_result", "toolName": tool, "toolCallId": "call_7", "input": {"command": "x"},
             "content": [{"type": "text", "text": text}], "details": details, "isError": is_error}
    return run_node(tmp_path, {"event": event, "cwd": str(ws)}, env)


def png(path, value=0):
    write_png(str(path), np.full((6, 9, 3), value, np.uint8))
    return path


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


@node
def test_images_attached_after_the_text_in_the_order_listed(tmp_path, ws):
    a = png(ws / "views" / "a.png", 10)
    m = png(ws / "views" / "monitor-1.png", 20)
    j = ws / "views" / "b.jpg"
    j.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 60)           # a JPEG's first bytes are all that is checked
    text = f'[state] left ...\n[views] {json.dumps([str(a), "views/b.jpg", "./views/monitor-1.png"])}\n'
    got = attach(tmp_path, ws, text, details={"fullOutputPath": "/tmp/x.log"})
    content = got["out"]["content"]
    assert content[0] == {"type": "text", "text": text}                 # the text as it was, [views] line included
    assert content[1] == {"type": "text", "text": "[views attached: 3 images below, in the order listed]"}
    assert content[2:] == [{"type": "image", "data": b64(a), "mimeType": "image/png"},
                           {"type": "image", "data": b64(j), "mimeType": "image/jpeg"},
                           {"type": "image", "data": b64(m), "mimeType": "image/png"}]
    details = got["out"]["details"]
    assert details["fullOutputPath"] == "/tmp/x.log"                    # bash's own details kept
    assert details["ora_async_pi"]["images"] == [str(a), "views/b.jpg", "./views/monitor-1.png"]
    [note] = got["notes"]
    assert note.startswith("ora-async-pi:views ")
    rec = json.loads(note[len("ora-async-pi:views "):])
    assert rec["tool_call"] == "call_7" and rec["listed"] == 3 and rec["attached"] == 3
    assert rec["bytes"] == sum(os.path.getsize(p) for p in (a, j, m))
    assert [x["bytes"] for x in rec["images"]] == [os.path.getsize(p) for p in (a, j, m)]
    assert rec["skipped"] == [] and rec["over"] == []


@node
def test_a_file_over_20_mb_is_not_read_and_says_so(tmp_path, ws):
    """The same cap as the host's on a pushed report's images (ActionEvents.IMAGE_MAX_BYTES): a sparse PNG of 20 MB
    and one byte is skipped by its size, before any read; one of exactly 20 MB is attached."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import agent_run_real
    IMAGE_MAX_BYTES = agent_run_real.ActionEvents.IMAGE_MAX_BYTES
    assert IMAGE_MAX_BYTES == 20 * 2 ** 20
    small = png(ws / "views" / "a.png")
    big, edge = ws / "views" / "big.png", ws / "views" / "edge.png"
    for path, size in ((big, IMAGE_MAX_BYTES + 1), (edge, IMAGE_MAX_BYTES)):
        with open(path, "wb") as f:
            f.write(open(small, "rb").read())
            f.truncate(size)                                  # sparse: no 20 MB written
    got = attach(tmp_path, ws, f"[views] {json.dumps([str(big), str(edge)])}\n")
    rec = json.loads(got["notes"][0][len("ora-async-pi:views "):])
    assert rec["skipped"] == [{"path": str(big), "why": f"larger than 20 MB ({IMAGE_MAX_BYTES + 1} bytes)"}]
    assert rec["attached"] == 1 and rec["images"][0]["bytes"] == IMAGE_MAX_BYTES
    assert "big.png (larger than 20 MB" in got["out"]["content"][1]["text"]


@node
def test_missing_files_and_files_that_are_not_images_are_skipped_with_a_note(tmp_path, ws):
    a = png(ws / "views" / "a.png")
    (ws / "notes.txt").write_text("hello")
    (ws / "fake.png").write_text("not a png")
    (ws / "adir").mkdir()
    (ws / "v.gif").write_bytes(b"GIF89a" + b"\x00" * 20)                 # an image Pi's read takes, not attached
    listed = ["views/missing.png", "notes.txt", str(a), "fake.png", "adir", "v.gif"]
    got = attach(tmp_path, ws, f"[views] {json.dumps(listed)}", is_error=True)   # a failed command's views too
    content = got["out"]["content"]
    assert content[1]["text"] == ("[views attached: 1 image below, in the order listed; not attached: "
                                  "views/missing.png (not found), notes.txt (not a PNG or JPEG image), "
                                  "fake.png (not a PNG or JPEG image), adir (not a file), v.gif (not a PNG or JPEG "
                                  "image)]")
    assert content[2:] == [{"type": "image", "data": b64(a), "mimeType": "image/png"}]
    assert got["out"]["details"]["ora_async_pi"]["images"] == [str(a)]
    rec = json.loads(got["notes"][0].split(" ", 1)[1])
    assert rec["attached"] == 1 and rec["is_error"] is True
    assert [s["path"] for s in rec["skipped"]] == ["views/missing.png", "notes.txt", "fake.png", "adir", "v.gif"]


@node
def test_more_than_n_images_the_first_n_are_attached_the_rest_stay_as_paths(tmp_path, ws):
    paths = [str(png(ws / "views" / f"v{k}.png", k)) for k in range(6)]
    got = attach(tmp_path, ws, f"[views] {json.dumps(paths)}")              # the default: 4
    content = got["out"]["content"]
    assert [c["data"] for c in content[2:]] == [b64(p) for p in paths[:4]]
    assert content[1]["text"] == ("[views attached: 4 images below, in the order listed; more than 4 in one result, "
                                  f"not attached (open them with read): {paths[4]}, {paths[5]}]")
    rec = json.loads(got["notes"][0].split(" ", 1)[1])
    assert rec["attached"] == 4 and rec["over"] == paths[4:]
    got = attach(tmp_path, ws, f"[views] {json.dumps(['views/missing.png'] + paths)}", max_=2)
    assert [c["data"] for c in got["out"]["content"][2:]] == [b64(p) for p in paths[:2]]   # a skipped one is not counted
    assert got["out"]["details"]["ora_async_pi"]["images"] == paths[:2]


@node
def test_a_path_outside_the_workspace_and_tmp_is_not_attached(tmp_path, ws):
    out = tmp_path / "outside"
    out.mkdir()
    secret = png(out / "x.png", 99)
    os.symlink(secret, ws / "views" / "link.png")                         # in the workspace, pointing out of it
    ok = png(tmp_path / "scratch" / "s.png", 5)                           # the second root (the sandbox's /tmp)
    listed = [str(secret), "../outside/x.png", "views/link.png", str(ok)]
    got = attach(tmp_path, ws, f"[views] {json.dumps(listed)}")
    content = got["out"]["content"]
    assert [c["data"] for c in content[2:]] == [b64(ok)]
    roots = f"{ws} and {tmp_path / 'scratch'}"
    assert content[1]["text"] == ("[views attached: 1 image below, in the order listed; not attached: "
                                  f"{secret} (outside {roots}), ../outside/x.png (outside {roots}), "
                                  f"views/link.png (outside {roots})]")


@node
def test_results_without_views_and_other_tools_are_left_as_they_are(tmp_path, ws):
    a = png(ws / "views" / "a.png")
    assert attach(tmp_path, ws, "no views here\n")["out"] is None
    assert attach(tmp_path, ws, "[views] not json\n")["out"] is None
    assert attach(tmp_path, ws, f"[views] {json.dumps([str(a)])}", tool="read")["out"] is None
    got = attach(tmp_path, ws, f"[views] {json.dumps([str(a)])}\n[views] {json.dumps([str(a)])}\n")
    assert len(got["out"]["content"]) == 3                                  # a path named twice: once


@node
def test_pi_context_names_attached_images_and_their_monitor_kind(tmp_path):
    img = {"type": "image", "data": "AA==", "mimeType": "image/png"}
    msgs = [{"role": "assistant", "content": [{"type": "toolCall", "id": "c1", "name": "bash",
                                               "arguments": {"command": "x"}}]},
            {"role": "toolResult", "toolCallId": "c1", "toolName": "bash",
             "content": [{"type": "text", "text": "[views] [...]"}, {"type": "text", "text": "[views attached: 2]"},
                         img, img],
             "details": {"ora_async_pi": {"images": ["/ws/views/after-a.png", "views/monitor-3.png"]}}}]
    slots = run_node(tmp_path, {"slots": msgs})
    assert [(s["i"], s["j"], s["path"], s["monitor"]) for s in slots] == [
        (1, 2, "/ws/views/after-a.png", False), (1, 3, "views/monitor-3.png", True)]


def test_agents_md_changes_one_bullet_with_attach_views_and_none_without():
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    try:
        import agent_run_real as arr
    except Exception as e:                                                   # noqa: BLE001
        pytest.skip(f"the launcher does not import here: {e}")
    args = ("Stack the bowls.", 1.0, "2026-12-03 00:00 UTC", (4.0, 8.0))
    old, new = arr.PI_ATTACH_VIEWS_MD
    for kw in (dict(sim="realtime", push=True, staggered=True), dict(sim="lockstep", push=True),
               dict(sim=None, push=False), dict(sim=None, push=True, staggered=True)):
        off = arr.agents_md(*args, pi=True, **kw)
        assert arr.agents_md(*args, pi=True, attach_views=0, **kw) == off          # off: as without the flag
        assert off.count(old) == 1 and "come back with it" not in off           # the bullet that says to `read`
        on = arr.agents_md(*args, pi=True, attach_views=4, **kw)
        assert on == off.replace(old, new.replace("{n}", "4"))                 # on: that bullet only
        assert "at most 4 a call" in on and "open them with the `read` tool" not in on
        assert arr.agents_md(*args, **kw) == arr.agents_md(*args, attach_views=4, **kw)   # Codex's: no change
