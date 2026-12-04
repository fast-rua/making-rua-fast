"""Pi itself (1.3.0, RPC mode, node) with the harness's extensions (scripts/agent/pi_*.js) and scripts/agent/pi_driver.py,
against a scripted model (tests/mock_llm.py): no real model, no sandbox, no robot. Skipped where node or Pi's
node_modules ($PI_MODULES, else $ROBOT_HOME/pi/node_modules) are missing. Checks what the fake Pi of
test_pi_driver.py assumes about Pi, and the extensions: every delivered message is written once to Pi's session file
and is in every model request after it; the context handling (pi_context.js, our copy of ORA's Context vNext: a long
session ages as ORA's code did, and dr_requests.py rebuilds every request of it byte for byte); the write guard; the
bash time limit; the note after a reply cut off at max_tokens; the request shape (temperature); --attach-views
(pi_views.js): a bash call's [views] images in the next request, as `read` sends them, and aged as every other image."""
import base64
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts", "agent"))
sys.path.insert(0, os.path.join(REPO, "scripts", "decision"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dr_requests as R                                             # noqa: E402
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

    def __init__(self, tmp, script, env=None, extra=(), tokens=None, window=(100000, 1000)):
        self.tmp, self.ws = tmp, str(tmp / "ws")
        os.makedirs(self.ws, exist_ok=True)
        agent = tmp / "agent"
        agent.mkdir()
        open(os.path.join(self.ws, "AGENTS.md"), "w").write("# Task\n\nA test.\n")
        self.llm = MockLLM(script, prompt_tokens=tokens)
        (agent / "models.json").write_text(json.dumps({"providers": {"mock": {
            "baseUrl": self.llm.url, "api": "openai-completions", "apiKey": "episode-token",
            "models": [{"id": MODEL, "name": MODEL, "reasoning": True, "input": ["text", "image"],
                        "contextWindow": window[0], "maxTokens": window[1],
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

    def session_file(self) -> str:
        files = glob.glob(os.path.join(self.sessions, "**", "*.jsonl"), recursive=True)
        assert len(files) == 1, files
        return files[0]

    def session(self) -> list:
        return [json.loads(line) for line in open(self.session_file())]

    def log(self, kind: str) -> list:
        return [r for r in (json.loads(line) for line in open(self.tmp / "driver.jsonl")) if r.get("type") == kind]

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


def test_images_of_reports_stay_until_their_exchange_ages(episode, tmp_path):
    """Seven images handed over at once: under the aging threshold every one stays in every later request."""
    e = episode([{"tool": "bash", "args": {"command": "sleep 0.3"}}] * 3 + [{"text": "seen"}])
    views = tmp_path / "ws" / "views"
    views.mkdir(parents=True)
    paths = []
    for k in range(7):
        p = str(views / (f"monitor-left-{k}.png" if k in (1, 4) else f"after-{k}.png"))
        write_png(p, np.full((8, 8, 3), 40 * k, np.uint8))
        paths.append(p)
    e.wait_for(lambda: e.drv.runs >= 1)
    recs = [e.drv.deliver(f"[action {k}] done\n[views] {json.dumps([p])}", source="action", images=[p])
            for k, p in enumerate(paths)]
    e.wait_finished()
    e.check(recs)
    last = e.llm.requests[-1]["messages"]
    assert len(_image_urls(last)) == 7 and "[image removed from the history" not in json.dumps(last)
    recs_seen = e.log("request")
    assert recs_seen[-1]["images_kept"] == 7 and recs_seen[-1]["images_removed"] == 0
    assert recs_seen[-1]["context"]["setting"] == "vnext_keep" and recs_seen[-1]["context"]["event"] is None
    assert e.drv.stats["context"] == {"requests": len(recs_seen), "events": [], "errors": 0}


WINDOW = {"ORA_PI_CONTEXT_WINDOW": "1048576", "ORA_PI_MAX_TOKENS": "16384"}   # agent_run_real.py's B200 profile
# (in models.json too: Pi would otherwise cut max_tokens to what 100,000 tokens leave)
OFFSET = 95000                                       # what the mock counts beyond the request's text
BIG = 24000                                          # a result over the 8,192 bytes an aged result keeps in full


def _tokens(req) -> int:
    """The mock's prompt tokens: OFFSET, the request's text over 3 (its images' data left out) and 200 an image."""
    text = json.dumps(req.get("messages"))
    return OFFSET + len(re.sub(r'data:[^"]*', "", text)) // 3 + 200 * text.count('"image_url"')


def _bash(command):
    return {"tool": "bash", "args": {"command": command}}


def _long_script(views, ep):
    """One reply per exchange (exchange n: the n-th assistant message), with a report or operator message handed to
    the driver while exchange 1 or 6 runs (it joins that exchange, after its result). Exchanges 7-12 hold one image and
    small results only, 13 a large result again."""
    def with_message(reply, text, source, image):
        def call(req):
            ep["e"].drv.deliver(text, source=source, images=[str(views / image)])
            return reply
        return call
    big = lambda n: _bash(f"python3 -c \"print('big-{n} ' + 'x' * {BIG})\"")              # noqa: E731
    return [
        with_message(big(1), "[operator] look at this", "operator", "op.png"),                    # 1
        _bash("python3 -c 'import no_such_module_2'"),                                              # 2: a traceback
        {"tool": "read", "args": {"path": "views/a.png"}},                                          # 3
        _bash(f"python3 -c \"raise ValueError('y' * {BIG // 2})\""),                                # 4: a long one
        _bash("echo '[views] " + json.dumps(["views/b.png", "views/monitor-c.png"]) + "'"),         # 5: attached
        with_message(big(6), "[action 1] done", "action", "d.png"),                                 # 6
        _bash("echo small-7"),                                                                      # 7
        _bash("python3 -c 'import no_such_module_8'"),                                              # 8
        _bash("echo small-9"),                                                                      # 9
        {"tool": "read", "args": {"path": "views/e.png"}},                                          # 10
        _bash("echo small-11"),                                                                     # 11
        _bash("echo small-12"),                                                                     # 12
        big(13),                                                                                    # 13
        *[_bash(f"echo small-{n}") for n in range(14, 20)],                                         # 14-19
        {"text": "done"},                                                                           # 20
    ]


def _as_run(tmp_path, e, first) -> str:
    """The episode as a recorded run's pi/ directory: the session, the first request, the proxy's log (from the
    mock's requests: messages, images, bytes, the message prefix), meta.json's pi.context."""
    run = tmp_path / "run"
    (run / "pi").mkdir(parents=True)
    shutil.copy(e.session_file(), run / "pi" / "session.jsonl")
    (run / "pi" / "first-request.json").write_bytes(R.body_bytes(first))
    with open(run / "pi" / "requests.jsonl", "w") as f:
        previous = []
        for req in e.llm.requests:
            hashes = R.message_hashes(req)
            same = next((n for n, (x, y) in enumerate(zip(previous, hashes)) if x != y),
                        min(len(previous), len(hashes)))
            previous = hashes
            f.write(json.dumps({"path": "/v1/chat/completions", "req_bytes": len(R.body_bytes(req)),
                                "messages": len(req["messages"]), "images": R.image_count(req),
                                "same_messages": same}) + "\n")
    (run / "meta.json").write_text(json.dumps({"pi": {"context": {
        "setting": "vnext_keep", "context_window": int(WINDOW["ORA_PI_CONTEXT_WINDOW"]),
        "max_tokens": int(WINDOW["ORA_PI_MAX_TOKENS"])}}}))
    return str(run)


def test_a_long_session_ages_older_exchanges(tmp_path):
    """Pi on a mock that counts 95,000 tokens more than the request's text (as a long system prompt would), so that
    the aging threshold (100,000) is crossed within a short session: exchanges age as ORA's Context vNext aged them."""
    views = tmp_path / "ws" / "views"
    views.mkdir(parents=True)
    for k, name in enumerate(["op", "a", "b", "monitor-c", "d", "e"]):
        write_png(str(views / f"{name}.png"), np.full((8, 8, 3), 30 * k, np.uint8))
    ep = {}
    e = ep["e"] = Episode(tmp_path, _long_script(views, ep), env=WINDOW, extra=["pi_views.js"], tokens=_tokens,
                          window=(1048576, 16384))
    try:
        e.wait_finished(timeout=180)
    finally:
        e.close()
    reqs = [r["messages"] for r in e.llm.requests]
    records = e.log("request")                            # (the driver's log is complete once it is closed)
    events = e.log("context_event")
    first = e.llm.requests[0]
    assert len(reqs) == 20 and len(records) == 20
    assert all(r["context"]["setting"] == "vnext_keep" and "error" not in r["context"] for r in records)

    # At request 13 (12 exchanges: 6 leave the newest 6) exchanges 1-6 age; at 19 the next 6 (7-12) could age, but
    # that would save one 8x8 image (< a tenth of the request): not made; at 20, with exchange 13's large result
    # among them, 7-13 age.
    assert [(v["request"], v["event"], v["aged"]) for v in events] == [
        (13, "age", [1, 2, 3, 4, 5, 6]), (20, "age", [7, 8, 9, 10, 11, 12, 13])]
    by_k = {r["seq"] - 1: r["context"] for r in records}
    assert by_k[18]["aged_through"] == 6 and by_k[18]["event"] is None and by_k[18]["provider_tokens"] >= 100000
    assert by_k[19]["aged_through"] == 13
    for k in (12, 19):
        assert by_k[k]["event"]["estimated_after"] < by_k[k]["event"]["estimated_before"]
    stats = e.drv.stats["context"]
    assert stats["requests"] == 20 and stats["errors"] == 0 and [v["request"] for v in stats["events"]] == [13, 20]

    # The prefix: every request repeats the previous one's messages and adds to them, but at the two agings.
    breaks = [k for k in range(1, len(reqs)) if reqs[k][:len(reqs[k - 1])] != reqs[k - 1]]
    assert breaks == [12, 19]

    # The newest 6 exchanges of every request are the session's as Pi would send it with nothing aged.
    system = next(m["content"] for m in first["messages"] if m["role"] == "system")
    run = _as_run(tmp_path, e, first)
    messages = R.agent_messages(run)
    for k, i in enumerate(R.assistant_indices(messages)):
        plain = R.convert_messages(R.convert_to_llm(messages[:i]), system)
        sent = reqs[k]
        if k >= 6:
            a = [n for n, m in enumerate(plain) if m.get("role") == "assistant"][k - 6]
            b = [n for n, m in enumerate(sent) if m.get("role") == "assistant"][k - 6]
            assert sent[b:] == plain[a:], k
        if k < 12:
            assert sent == plain, k                       # nothing aged yet: the whole session

    # What an aged exchange keeps (the last request): a result over 8,192 bytes its size only; a short one, a
    # traceback included, as it was; images lines naming their files; the model's messages, the reports' text and
    # the operator's message (image included) as they were.
    last = reqs[-1]
    texts = [m["content"] for m in last if m.get("role") == "tool"]
    original = [m for m in messages if m.get("role") == "toolResult"]
    sizes = [len("\n".join(c["text"] for c in m["content"] if c.get("type") == "text").encode()) for m in original]
    for n in (1, 4, 6, 13):                               # exchanges with a large result
        assert texts[n - 1] == json.dumps({"externalized": True, "result_bytes": sizes[n - 1]},
                                          separators=(",", ":")), n
    assert "ModuleNotFoundError" in texts[1] and "ModuleNotFoundError" in texts[7]
    assert texts[2].endswith("[image removed from the history: views/a.png]")
    assert texts[4].endswith("[image removed from the history: views/b.png]\n"
                             "[image removed from the history: views/monitor-c.png]")
    assert "[views attached: 2 images below, in the order listed]" in texts[4]
    assert texts[9].endswith("[image removed from the history: views/e.png]")
    users = [m for m in last if m.get("role") == "user"]
    operator = next(m for m in users if any(str(c.get("text", "")).endswith("[operator] look at this") for c in m["content"]
                                            if isinstance(c, dict)))
    assert [c["type"] for c in operator["content"]] == ["text", "image_url"]
    report = next(m for m in users if any(str(c.get("text", "")).endswith("[action 1] done") for c in m["content"]
                                          if isinstance(c, dict)))
    assert report["content"][1] == {"type": "text", "text": f"[image removed from the history: {views / 'd.png'}]"}
    assert R.image_count({"messages": last}) == 1          # the operator's only
    before_last = R.convert_messages(R.convert_to_llm(messages[:R.assistant_indices(messages)[-1]]), system)
    assert [m for m in last if m.get("role") == "assistant"] == \
        [m for m in before_last if m.get("role") == "assistant"]

    # The decision replay rebuilds every request byte for byte from the session and the replies' usage
    # (scripts/decision/dr_context.js running pi_context.js offline).
    v = R.verify(run, rebuilt=True)
    assert v["exact"] == v["requests"] == 20, [r for r in v["rows"] if not r["exact"]][:3]
    for k, body, info in R.rebuild(run, dumped=False):
        assert R.body_bytes(body) == R.body_bytes(e.llm.requests[k]), k
        assert info["context"]["event"] == by_k[k]["event"]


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
