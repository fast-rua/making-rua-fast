"""Pi itself (1.3.0, RPC mode, node) with the harness's extensions (scripts/agent/pi_*.js) and scripts/agent/pi_driver.py,
against a scripted model (tests/mock_llm.py): no real model, no sandbox, no robot. Skipped where node or Pi's
node_modules ($PI_MODULES, else $ROBOT_HOME/pi/node_modules) are missing. Checks what the fake Pi of
test_pi_driver.py assumes about Pi, and the extensions: every delivered message is written once to Pi's session file
and is in every model request after it; image retention; the write guard; the bash time limit; the note after a reply
cut off at max_tokens; the request shape (temperature); --attach-views (pi_views.js): a bash call's [views] images in
the next request, as `read` sends them, and retained as every other image."""
import base64
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "agent"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mock_llm import MODEL, MockLLM                                 # noqa: E402
from pi_driver import PiDriver                                      # noqa: E402
from robot.images import write_png                                  # noqa: E402

PI_MODULES = os.environ.get("PI_MODULES") or os.path.join(
    os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell")), "pi", "node_modules")
PI_CLI = os.path.join(PI_MODULES, "@earendil-works", "pi-coding-agent", "dist", "bundle", "cli.js")
NODE = shutil.which("node") or "/usr/bin/node"
EXTENSIONS = ["pi_reports.js", "pi_context.js", "pi_guard.js", "pi_timeout.js", "pi_length.js"]
pytestmark = pytest.mark.skipif(not (os.path.exists(PI_CLI) and os.path.exists(NODE)),
                                reason="Pi 1.3.0 or node is not installed")


class Episode:
    """Pi in RPC mode on the mock model, in tmp/ws, driven by PiDriver; the launcher's tick in a thread."""

    def __init__(self, tmp, script, env=None, extra=()):
        self.tmp, self.ws = tmp, str(tmp / "ws")
        os.makedirs(self.ws, exist_ok=True)
        agent = tmp / "agent"
        agent.mkdir()
        open(os.path.join(self.ws, "AGENTS.md"), "w").write("# Task\n\nA test.\n")
        self.llm = MockLLM(script)
        (agent / "models.json").write_text(json.dumps({"providers": {"mock": {
            "baseUrl": self.llm.url, "api": "openai-completions", "apiKey": "episode-token",
            "models": [{"id": MODEL, "name": MODEL, "reasoning": True, "input": ["text", "image"],
                        "contextWindow": 100000, "maxTokens": 1000,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "compat": {"supportsDeveloperRole": False, "supportsStore": False,
                                   "maxTokensField": "max_tokens", "supportsReasoningEffort": True}}]}}}))
        (agent / "settings.json").write_text(json.dumps({
            "defaultProvider": "mock", "defaultModel": MODEL, "quietStartup": True, "cacheWarming": "off",
            "defaultProjectTrust": "never", "compaction": {"enabled": False}, "retry": {"enabled": False}}))
        self.sessions = str(tmp / "sessions")
        argv = [NODE, PI_CLI, "--mode", "rpc", "--provider", "mock", "--model", MODEL, "--thinking", "low",
                "--tools", "read,bash,edit,write", "--session-dir", self.sessions, "--no-extensions",
                *[x for e in [*EXTENSIONS, *extra] for x in ("--extension", os.path.join(REPO, "scripts", "agent", e))],
                "--no-mcp", "--no-skills", "--no-prompt-templates", "--no-themes", "--no-approve"]
        penv = {"PATH": "/usr/bin:/bin", "HOME": str(tmp), "PI_CODING_AGENT_DIR": str(agent), "PI_OFFLINE": "1",
                "PI_SKIP_VERSION_CHECK": "1", "PI_TELEMETRY": "0", "ORA_PI_TEMPERATURE": "0.0",
                "ORA_PI_WRITE_ROOTS": f"{self.ws}:{tmp / 'scratch'}", **(env or {})}
        self.p = subprocess.Popen(argv, cwd=self.ws, env=penv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=open(tmp / "stderr.log", "w"))
        self.drv = PiDriver(self.p, str(tmp / "driver.jsonl"), str(tmp / "rpc.jsonl"), None, "Do the task.",
                            self.ws, linger_s=0.3)
        self.stop = threading.Event()
        threading.Thread(target=self._tick, daemon=True).start()
        self.drv.start()

    def _tick(self):
        while not self.stop.is_set():
            self.drv.poll_inbox()
            time.sleep(0.05)

    def wait_finished(self, timeout=60.0):
        t0 = time.time()
        while not self.drv.finished():
            assert time.time() - t0 < timeout, f"not finished: {self.drv.state}, {len(self.drv.pending)} pending"
            assert self.p.poll() is None, open(self.tmp / "stderr.log").read()[-3000:]
            time.sleep(0.05)

    def wait_for(self, cond, timeout=30.0):
        t0 = time.time()
        while not cond():
            assert time.time() - t0 < timeout, "timed out"
            time.sleep(0.02)

    def close(self):
        self.stop.set()
        self.drv.close()
        try:
            self.p.wait(15)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.llm.close()

    def session(self) -> list:
        files = glob.glob(os.path.join(self.sessions, "**", "*.jsonl"), recursive=True)
        assert len(files) == 1, files
        return [json.loads(line) for line in open(files[0])]

    def check(self, recs, errors=()):
        """Each message once in the session file, and in every request from the first that carries it (found by
        its first line)."""
        session = self.session()
        for r in recs:
            mine = [e for e in session if e.get("type") == "custom_message"
                    and ((e.get("details") or {}).get("ora_async_pi") or {}).get("id") == r["report"]]
            assert len(mine) == 1, f"report {r['report']} is {len(mine)} times in the session"
            assert r["delivered"] is not None and r["how"] in ("in_turn", "new_turn")
            mark = json.dumps(r["text"].splitlines()[0])[1:-1]
            carried = [i for i, req in enumerate(self.llm.requests) if mark in json.dumps(req["messages"])]
            assert carried and carried == list(range(carried[0], len(self.llm.requests))), \
                f"report {r['report']}: requests {carried} of {len(self.llm.requests)}"
        assert self.drv.undelivered() == [] and self.drv.stats["duplicates"] == 0
        assert [x for x in self.drv.stats["errors"] if x not in errors] == [], self.drv.stats["errors"]


@pytest.fixture
def episode(tmp_path):
    made = []

    def make(script, env=None, extra=()):
        made.append(Episode(tmp_path, script, env, extra))
        return made[-1]
    yield make
    for e in made:
        e.close()


def test_reports_in_the_running_turn_and_as_new_turns(episode):
    e = episode([{"tool": "bash", "args": {"command": "sleep 1.5; echo one"}},
                 {"text": "ending my turn"}, {"text": "read it"}])
    recs = []
    e.wait_for(lambda: e.drv.runs >= 1)
    time.sleep(0.5)                                         # the bash command runs
    recs.append(e.drv.deliver("[action a] done in 1.0 s", source="action"))
    e.wait_for(lambda: e.drv.state == "idle")
    recs.append(e.drv.deliver("[action b] done in 2.0 s", source="action"))
    e.wait_finished()
    assert [r["how"] for r in recs] == ["in_turn", "new_turn"]
    e.check(recs)
    for req in e.llm.requests:                              # the profile's request shape
        assert req["temperature"] == 0.0 and req["reasoning_effort"] == "low" and req["max_tokens"] == 1000
        assert req["stream"] is True and req["messages"][0]["role"] == "system"
    # the session: the report after the tool's result, before the next reply
    kinds = [x.get("customType") or (x.get("message") or {}).get("role") for x in e.session()
             if x.get("type") in ("message", "custom_message")]
    assert kinds == ["system", "user", "assistant", "toolResult", "ora-async-pi.report", "assistant",
                     "ora-async-pi.report", "assistant"]


def test_abort_with_reports_pending(episode):
    e = episode([{"tool": "bash", "args": {"command": "sleep 20"}}, {"text": "after the abort"}])
    e.wait_for(lambda: e.llm.calls >= 1)
    time.sleep(0.8)                                         # the bash command runs
    recs = [e.drv.deliver(f"[action {k}] stopped", source="action") for k in "xy"]
    e.drv.abort()
    e.wait_finished()
    assert {r["how"] for r in recs} == {"new_turn"}
    e.check(recs, errors=("This operation was aborted",))     # the aborted run's last reply


def test_images_newest_four_and_one_monitor_kept(episode, tmp_path):
    """Seven images handed over at once, past a cutoff of 5: the newest 4 and the newest monitor image stay."""
    e = episode([{"tool": "bash", "args": {"command": "sleep 0.3"}}] * 3 + [{"text": "seen"}],
                env={"ORA_PI_PRUNE_AFTER": "5", "ORA_PI_KEEP_IMAGES": "4"})
    views = tmp_path / "ws" / "views"
    views.mkdir(parents=True)
    paths = []
    for k in range(7):
        name = f"monitor-left-{k}.png" if k in (1, 4) else f"after-{k}.png"
        p = str(views / name)
        write_png(p, np.full((8, 8, 3), 40 * k, np.uint8))
        paths.append(p)
    e.wait_for(lambda: e.drv.runs >= 1)
    recs = [e.drv.deliver(f"[action {k}] done\n[views] {json.dumps([p])}", source="action", images=[p])
            for k, p in enumerate(paths)]
    e.wait_finished()
    e.check(recs)
    last = e.llm.requests[-1]["messages"]
    images = [c for m in last if isinstance(m.get("content"), list) for c in m["content"]
              if c.get("type") == "image_url"]
    notes = [c["text"] for m in last if isinstance(m.get("content"), list) for c in m["content"]
             if c.get("type") == "text" and c["text"].startswith("[image removed from the history")]
    assert len(images) == 5                                 # after-6, -5, -3, -2 and monitor-left-4
    assert sorted(notes) == sorted(f"[image removed from the history: {paths[k]}]" for k in (0, 1))
    recs_seen = [json.loads(l) for l in open(tmp_path / "driver.jsonl") if '"request"' in l]
    assert recs_seen[-1]["images_kept"] == 5 and recs_seen[-1]["images_removed"] == 2


def test_images_are_pruned_in_batches_and_requests_keep_their_prefix(episode, tmp_path):
    """One image per model call (read), a cutoff every 5 new images, keeping 4 (and 1 monitor): images are replaced
    only when the cutoff moves, so every other request repeats the previous request's messages and adds to them."""
    views = tmp_path / "ws" / "views"
    views.mkdir(parents=True)
    names = [f"monitor-{k}.png" if k in (2, 7) else f"v{k}.png" for k in range(12)]
    for k, n in enumerate(names):
        write_png(str(views / n), np.full((8, 8, 3), 20 * k, np.uint8))
    e = episode([{"tool": "read", "args": {"path": f"views/{n}"}} for n in names] + [{"text": "ok"}],
                env={"ORA_PI_PRUNE_AFTER": "5", "ORA_PI_KEEP_IMAGES": "4"})
    e.wait_finished()
    reqs = [r["messages"] for r in e.llm.requests]
    assert len(reqs) == 13

    def images(msgs):
        return sum(1 for m in msgs if isinstance(m.get("content"), list) for c in m["content"]
                   if c.get("type") == "image_url")
    # request k carries k images read; the cutoff moves at 5 and at 10 images
    assert [images(r) for r in reqs] == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 5, 6, 7]
    breaks = [k for k in range(1, len(reqs)) if reqs[k][:len(reqs[k - 1])] != reqs[k - 1]]
    assert breaks == [10], breaks                 # 5 images: newest 4 + monitor-2 kept, nothing replaced yet
    last = json.dumps(reqs[-1])
    for n in ("v0", "v1", "monitor-2", "v3", "v4"):
        assert f"[image removed from the history: views/{n}.png]" in last, n
    assert last.count("[image removed from the history") == 5
    prunes = [json.loads(l) for l in open(tmp_path / "driver.jsonl") if '"type": "prune"' in l]
    assert [(p["images"], p["removed"]) for p in prunes] == [(5, 0), (10, 5)]
    assert len(e.drv.stats["prunes"]) == 2


def test_write_outside_the_workspace_is_blocked(episode, tmp_path):
    outside = tmp_path / "outside.txt"
    e = episode([{"tool": "write", "args": {"path": str(outside), "content": "x"}},
                 {"tool": "write", "args": {"path": "../outside2.txt", "content": "x"}},
                 {"tool": "write", "args": {"path": "inside.txt", "content": "ok"}}, {"text": "done"}])
    e.wait_finished()
    assert not outside.exists() and not (tmp_path / "outside2.txt").exists()
    assert (tmp_path / "ws" / "inside.txt").read_text() == "ok"
    results = [x["message"] for x in e.session() if (x.get("message") or {}).get("role") == "toolResult"]
    assert [r.get("isError") for r in results] == [True, True, False]
    assert "only" in json.dumps(results[0]["content"]) and "writable" in json.dumps(results[0]["content"])


def test_bash_without_a_timeout_gets_the_default(episode):
    e = episode([{"tool": "bash", "args": {"command": "sleep 5; echo late"}},
                 {"tool": "bash", "args": {"command": "sleep 2; echo kept", "timeout": 4}}, {"text": "done"}],
                env={"ORA_PI_BASH_TIMEOUT_S": "1"})
    e.wait_finished()
    results = [json.dumps(x["message"]["content"]) for x in e.session()
               if (x.get("message") or {}).get("role") == "toolResult"]
    assert "timed out after 1 seconds" in results[0] and "late" not in results[0]
    assert "kept" in results[1]


def test_a_reply_cut_off_at_max_tokens_gets_one_more_request(episode):
    e = episode([{"text": "thinking...", "finish": "length"}, {"text": "acting now"}])
    e.wait_finished()
    assert e.llm.calls == 2
    notes = [x for x in e.session() if x.get("type") == "custom_message" and x.get("customType") == "ora-async-pi.length"]
    assert len(notes) == 1
    assert "output token limit" in json.dumps(e.llm.requests[1]["messages"][-1])


def _image_urls(msgs):
    return [c["image_url"]["url"] for m in msgs if isinstance(m.get("content"), list) for c in m["content"]
            if c.get("type") == "image_url"]


def test_attached_views_reach_the_next_request_as_read_sends_them(episode, tmp_path):
    """--attach-views: a bash call that prints [views] gets the images in its own result; the next request carries
    them after the tool's message, with the same bytes a `read` of the same file sends."""
    ws = tmp_path / "ws"
    (ws / "views").mkdir(parents=True)
    a, mon = str(ws / "views" / "a.png"), str(ws / "views" / "monitor-0.png")
    write_png(a, np.full((8, 8, 3), 60, np.uint8))
    write_png(mon, np.full((8, 8, 3), 120, np.uint8))
    views = json.dumps([a, "views/monitor-0.png", "views/missing.png"])
    e = episode([{"tool": "bash", "args": {"command": f"echo '[views] {views}'"}},
                 {"tool": "read", "args": {"path": "views/a.png"}}, {"text": "seen"}], extra=["pi_views.js"])
    e.wait_finished()
    reqs = [r["messages"] for r in e.llm.requests]
    assert len(reqs) == 3
    tool = next(m for m in reqs[1] if m.get("role") == "tool")
    assert f"[views] {views}" in tool["content"]                          # the [views] line stays
    assert ("[views attached: 2 images below, in the order listed; not attached: views/missing.png (not found)]"
            in tool["content"])
    after = reqs[1][reqs[1].index(tool) + 1]                              # Pi's message with a tool result's images
    assert after["role"] == "user" and after["content"][0]["text"] == "Attached image(s) from tool result:"

    def url(p):
        return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
    assert _image_urls(reqs[1]) == [url(a), url(mon)]
    assert _image_urls(reqs[2]) == [url(a), url(mon), url(a)]            # read's image: the same bytes
    result = next(x["message"] for x in e.session() if (x.get("message") or {}).get("role") == "toolResult")
    assert result["toolName"] == "bash"
    assert result["details"]["ora_async_pi"]["images"] == [a, "views/monitor-0.png"]
    assert [c["type"] for c in result["content"]] == ["text", "text", "image", "image"]
    sizes = os.path.getsize(a) + os.path.getsize(mon)
    assert e.drv.stats["views"] == {"calls": 1, "images": 2, "bytes": sizes, "skipped": 1, "over": 0}
    [rec] = [json.loads(l) for l in open(tmp_path / "driver.jsonl") if '"type": "views"' in l]
    assert rec["attached"] == 2 and rec["bytes"] == sizes and rec["tool_call"] == result["toolCallId"]
    reqrecs = [json.loads(l) for l in open(tmp_path / "driver.jsonl") if '"type": "request"' in l]
    assert [r["images_kept"] for r in reqrecs] == [0, 2, 3]
    assert e.drv.stats["errors"] == []


def test_attached_views_are_retained_and_replaced_in_batches(episode, tmp_path):
    """Images attached to bash results count in pi_context.js's batches as any other image, by the files they came
    from: a cutoff every 5 new images keeping the newest 2 and the newest monitor* image (here the oldest image)."""
    ws = tmp_path / "ws"
    (ws / "views").mkdir(parents=True)
    calls = [["monitor-0", "v0a"], ["v1a", "v1b"], ["v2a", "v2b"], ["v3a", "v3b"]]
    for k, names in enumerate(calls):
        for n, name in enumerate(names):
            write_png(str(ws / "views" / f"{name}.png"), np.full((8, 8, 3), 25 * k + 5 * n, np.uint8))
    e = episode([{"tool": "bash", "args": {"command": "echo '[views] "
                                           + json.dumps([f"views/{n}.png" for n in names]) + "'"}}
                 for names in calls] + [{"text": "ok"}],
                env={"ORA_PI_PRUNE_AFTER": "5", "ORA_PI_KEEP_IMAGES": "2"}, extra=["pi_views.js"])
    e.wait_finished()
    reqs = [r["messages"] for r in e.llm.requests]
    assert len(reqs) == 5
    # request k carries 2k images; at 6 (request 3) the cutoff moves: v2a, v2b and monitor-0 stay
    assert [len(_image_urls(r)) for r in reqs] == [0, 2, 4, 3, 5]
    breaks = [k for k in range(1, len(reqs)) if reqs[k][:len(reqs[k - 1])] != reqs[k - 1]]
    assert breaks == [3], breaks
    last = json.dumps(reqs[-1])
    assert sorted(n for n in ("monitor-0", "v0a", "v1a", "v1b", "v2a", "v2b", "v3a", "v3b")
                  if f"[image removed from the history: views/{n}.png]" in last) == ["v0a", "v1a", "v1b"]
    prunes = [json.loads(l) for l in open(tmp_path / "driver.jsonl") if '"type": "prune"' in l]
    assert [(p["images"], p["removed"], p["kept"]) for p in prunes] == [(6, 3, 3)]
    assert e.drv.stats["views"]["images"] == 8 and e.drv.stats["views"]["calls"] == 4
