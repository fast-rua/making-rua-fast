"""--context vnext (docs/SPEC.md 6.1, Phase 3d): ORA's Context vNext in Pi's `context` hook
(scripts/agent/pi_context_vnext.js), ORA's files bound from the pin (scripts/context_vnext.py), the launcher's flag,
and the decision replay's rebuild of its requests (scripts/decision/dr_requests.py, dr_vnext.js).

The episode tests run Pi itself (1.3.0, RPC mode, node) with the harness's extensions and scripts/agent/pi_driver.py
against a scripted model (tests/mock_llm.py), with ORA's files from a directory that holds only the bound ones, and
the production configuration (vnext-keep: aging once the Provider counted 100,000 input tokens, 6 recent exchanges, a
tenth of the request saved at least; a 1,048,576-token window). The mock counts 95,000 tokens more than the request's
text (as a long system prompt would), so that the aging threshold is crossed within a short session. Skipped where
node, Pi's node_modules or the pinned ORA checkout ($ORA_PIN) are missing.
"""
import glob
import hashlib
import importlib.util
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "scripts", "decision"),
                os.path.join(ROOT, "scripts", "agent"), os.path.dirname(os.path.abspath(__file__))]
import context_vnext as CV                                          # noqa: E402
import dr_requests as R                                             # noqa: E402
from mock_llm import MODEL, MockLLM                                 # noqa: E402
from pi_driver import PiDriver                                      # noqa: E402
from robot.images import write_png                                  # noqa: E402

PI_MODULES = os.environ.get("PI_MODULES") or os.path.join(
    os.path.expanduser(os.environ.get("ROBOT_HOME", "~/robot-cell")), "pi", "node_modules")
PI_CLI = os.path.join(PI_MODULES, "@earendil-works", "pi-coding-agent", "dist", "bundle", "cli.js")
NODE = shutil.which("node") or "/usr/bin/node"
EXTENSIONS = ["pi_reports.js", "pi_context_vnext.js", "pi_guard.js", "pi_timeout.js", "pi_length.js", "pi_views.js"]
WINDOW, MAX_TOKENS = 1048576, 16384                  # agent_run_real.py PI_PROFILES b200_dsk1017_low_16k
OFFSET = 95000                                       # what the mock counts beyond the request's text
FIXTURE = os.path.join(ROOT, "tests", "data", "decision_replay", "a-pi-pick-04-prefix")


def _have_pin() -> bool:
    try:
        CV.ora_files()
        return True
    except RuntimeError:
        return False


HAVE_PIN = _have_pin()
needs_pin = pytest.mark.skipif(not HAVE_PIN, reason="the pinned ORA checkout ($ORA_PIN) is not available")
needs_pi = pytest.mark.skipif(not (HAVE_PIN and os.path.exists(PI_CLI) and os.path.exists(NODE)),
                              reason="Pi 1.3.0, node or the pinned ORA checkout is not available")


# ------------------------------------------------------------------------------------------------ ORA's files
def test_the_pin_is_the_evaluators():
    from tasks import ora_pin
    assert CV.PIN == ora_pin.PIN


@needs_pin
def test_each_file_is_checked_and_bound_read_only(tmp_path):
    binds = CV.sandbox_binds()
    assert len(binds) == 3 * len(CV.ORA_FILES)
    triples = [binds[i:i + 3] for i in range(0, len(binds), 3)]
    assert {t[2] for t in triples} == {f"{CV.SANDBOX_ROOT}/{rel}" for rel in CV.ORA_FILES}
    for flag, src, dst in triples:
        rel = dst[len(CV.SANDBOX_ROOT) + 1:]
        assert flag == "--ro-bind" and hashlib.sha256(open(src, "rb").read()).hexdigest() == CV.ORA_FILES[rel]
    copy = CV.assemble(str(tmp_path / "ora"))
    rel = f"{CV.VNEXT}/aging.ts"
    with open(os.path.join(copy, rel), "a") as f:
        f.write("\n")
    with pytest.raises(RuntimeError, match="aging.ts"):
        CV.ora_files(copy)
    os.remove(os.path.join(copy, rel))
    with pytest.raises(RuntimeError, match="not in"):
        CV.ora_files(copy)


@needs_pi
def test_the_bound_files_are_the_import_closure(tmp_path):
    """Loading the extension's three modules under a load hook reads exactly the bound TypeScript files; from a
    directory that holds only the bound files they load as they do from the checkout."""
    probe = tmp_path / "probe.mjs"
    probe.write_text(f"""
import {{ registerHooks }} from "node:module";
const seen = new Set();
registerHooks({{ load(url, context, next) {{ seen.add(url); return next(url, context); }} }});
const {{ loadOra }} = await import({json.dumps(os.path.join(ROOT, "scripts", "agent", "pi_context_vnext.js"))});
const ora = loadOra(process.argv[2]);
const root = new URL(`file://${{process.argv[2]}}/`).href;
const files = [...seen].filter((u) => u.startsWith(root)).map((u) => u.slice(root.length)).sort();
console.log(JSON.stringify({{ files, exports: Object.keys(ora).sort() }}));
""")
    ts = sorted(rel for rel in CV.ORA_FILES if rel.endswith(".ts"))
    for root in (CV.root(), CV.assemble(str(tmp_path / "only"))):
        out = subprocess.run([NODE, str(probe), root], capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr[-2000:]
        got = json.loads(out.stdout)
        assert got == {"files": ts, "exports": ["fold", "model", "play"]}
    assert sorted(set(CV.ORA_FILES) - set(ts)) == ["ora-pi/package.json", CV.SCHEME]


@needs_pin
def test_the_configuration_is_the_schemes():
    scheme = json.load(open(os.path.join(CV.root(), CV.SCHEME)))
    assert scheme["id"] == "context_vnext_keep"
    config = CV.config()
    assert config == scheme["policy"]["context_vnext"]
    assert config["age"] == {"above_tokens": 100000, "above_ratio": 0.5, "min_saving_ratio": 0.1}
    assert config["recent_exchanges"] == 6 and config["keep"]["images"] == "older_line"
    env = CV.extension_env(WINDOW, MAX_TOKENS)
    assert env == {"ORA_PI_VNEXT_ROOT": CV.SANDBOX_ROOT, "ORA_PI_VNEXT_SCHEME": f"{CV.SANDBOX_ROOT}/{CV.SCHEME}",
                   "ORA_PI_CONTEXT_WINDOW": str(WINDOW), "ORA_PI_MAX_TOKENS": str(MAX_TOKENS)}
    meta = CV.meta(WINDOW, MAX_TOKENS)
    assert meta["ora_pin"] == CV.PIN and meta["ora_files"] == CV.ORA_FILES and meta["config"] == config


# ------------------------------------------------------------------------------------------------ the launcher
def _launcher():
    spec = importlib.util.spec_from_file_location("agent_run_real_for_vnext_test",
                                                  os.path.join(ROOT, "scripts", "agent_run_real.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@needs_pin
def test_the_sandbox_with_and_without_vnext(tmp_path):
    """Without --context vnext the sandbox is as before (pi_context.js and its settings); with it, pi_context_vnext.js
    in its place, pi_context.js bound as its module, ORA's files bound, no batch settings and the extension's."""
    arr = _launcher()
    llm = arr.ar.llm_spec("gpt", None, "t")
    args = (str(tmp_path), str(tmp_path), ["/bin/true"], 3, 4, "pw", [], llm, False)
    base = arr.sandbox_argv(*args, pi=True)
    assert base == arr.sandbox_argv(*args, pi=True, context=None)
    assert "ORA_PI_PRUNE_AFTER" in base and "pi_context_vnext.js" not in " ".join(base)
    assert "--extension" not in base and arr.pi_argv().count(f"{arr.ar.HARNESS}/pi_context.js") == 1
    context = {"binds": CV.sandbox_binds(), "env": CV.extension_env(WINDOW, MAX_TOKENS)}
    arr.PI_EXTENSIONS = [arr.PI_CONTEXT_VNEXT if n == "pi_context.js" else n for n in arr.PI_EXTENSIONS]
    on = arr.sandbox_argv(*args, pi=True, context=context)
    assert arr.pi_argv().count(f"{arr.ar.HARNESS}/pi_context_vnext.js") == 1
    assert f"{arr.ar.HARNESS}/pi_context.js" not in arr.pi_argv()
    for k in ("ORA_PI_PRUNE_AFTER", "ORA_PI_KEEP_IMAGES", "ORA_PI_KEEP_MONITOR_IMAGES"):
        assert k not in on
    for k, v in context["env"].items():
        i = on.index(k)
        assert on[i - 1] == "--setenv" and on[i + 1] == v
    joined = [on[i:i + 3] for i in range(len(on) - 2) if on[i] == "--ro-bind"]
    assert ["--ro-bind", os.path.join(arr.ar.HERE, "pi_context.js"), f"{arr.ar.HARNESS}/pi_context.js"] in joined
    assert ["--ro-bind", os.path.join(arr.ar.HERE, "pi_context_vnext.js"),
            f"{arr.ar.HARNESS}/pi_context_vnext.js"] in joined
    for t in (context["binds"][i:i + 3] for i in range(0, len(context["binds"]), 3)):
        assert t in joined


@needs_pin
def test_agents_md_is_the_same_with_vnext():
    from tasks import ora_pin
    try:
        ora_pin.load()
    except RuntimeError as e:
        pytest.skip(f"the pinned ORA checkout is not available ({e})")
    golden = json.load(open(os.path.join(ROOT, "tests", "data", "agents_md.json")))["cases"]["pi-stack_bowls-s0"]
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "agent_run_real.py"), *golden["argv"],
                          "--context", "vnext"], capture_output=True, cwd=ROOT,
                         env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
    assert out.returncode == 0, out.stderr.decode()[-2000:]
    assert hashlib.sha256(out.stdout).hexdigest() == golden["sha256"]
    bad = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "agent_run_real.py"), "--sim", "stack_bowls",
                          "--agent", "codex", "--context", "vnext", "--print", "agents-md"], capture_output=True,
                         cwd=ROOT, env=dict(os.environ, PYTHONPATH=ROOT), timeout=120)
    assert bad.returncode != 0 and b"--context vnext is Pi's" in bad.stderr


# ------------------------------------------------------------------------------------------------ Pi, a long session
def _tokens(req) -> int:
    """The mock's prompt tokens: OFFSET, the request's text over 3 (its images' data left out) and 200 an image."""
    text = json.dumps(req.get("messages"))
    images = text.count('"image_url"')
    return OFFSET + len(re.sub(r'data:[^"]*', "", text)) // 3 + 200 * images


class Episode:
    """Pi in RPC mode on the mock model with the vnext extension, in tmp/ws, driven by PiDriver."""

    def __init__(self, tmp, script, ora_root):
        self.tmp, self.ws = tmp, str(tmp / "ws")
        os.makedirs(self.ws, exist_ok=True)
        agent = tmp / "agent"
        agent.mkdir()
        open(os.path.join(self.ws, "AGENTS.md"), "w").write("# Task\n\nA test.\n")
        self.llm = MockLLM(script, prompt_tokens=_tokens)
        (agent / "models.json").write_text(json.dumps({"providers": {"mock": {
            "baseUrl": self.llm.url, "api": "openai-completions", "apiKey": "episode-token",
            "models": [{"id": MODEL, "name": MODEL, "reasoning": True, "input": ["text", "image"],
                        "contextWindow": WINDOW, "maxTokens": MAX_TOKENS,
                        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        "compat": {"supportsDeveloperRole": False, "supportsStore": False,
                                   "maxTokensField": "max_tokens", "supportsReasoningEffort": True}}]}}}))
        (agent / "settings.json").write_text(json.dumps({
            "defaultProvider": "mock", "defaultModel": MODEL, "quietStartup": True, "cacheWarming": "off",
            "defaultProjectTrust": "never", "compaction": {"enabled": False}, "retry": {"enabled": False}}))
        self.sessions = str(tmp / "sessions")
        argv = [NODE, PI_CLI, "--mode", "rpc", "--provider", "mock", "--model", MODEL, "--thinking", "low",
                "--tools", "read,bash,edit,write", "--session-dir", self.sessions, "--no-extensions",
                *[x for e in EXTENSIONS for x in ("--extension", os.path.join(ROOT, "scripts", "agent", e))],
                "--no-mcp", "--no-skills", "--no-prompt-templates", "--no-themes", "--no-approve"]
        env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp), "PI_CODING_AGENT_DIR": str(agent), "PI_OFFLINE": "1",
               "PI_SKIP_VERSION_CHECK": "1", "PI_TELEMETRY": "0", "ORA_PI_TEMPERATURE": "0.0",
               "ORA_PI_WRITE_ROOTS": f"{self.ws}:{tmp / 'scratch'}", "ORA_PI_ATTACH_VIEWS_MAX": "4",
               **CV.extension_env(WINDOW, MAX_TOKENS, ora_root)}
        self.p = subprocess.Popen(argv, cwd=self.ws, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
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

    def wait_finished(self, timeout=180.0):
        t0 = time.time()
        while not self.drv.finished():
            assert time.time() - t0 < timeout, f"not finished: {self.drv.state}, {len(self.drv.pending)} pending"
            assert self.p.poll() is None, open(self.tmp / "stderr.log").read()[-3000:]
            time.sleep(0.05)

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

    def log(self, kind: str) -> list:
        return [r for r in (json.loads(line) for line in open(self.tmp / "driver.jsonl")) if r.get("type") == kind]


def _bash(command):
    return {"tool": "bash", "args": {"command": command}}


BIG = 24000                                          # a result over keep.outputs.older_status_above (8,192 bytes)


def _script(views, ep):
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


def _exchange_starts(messages):
    """Index of each assistant message in a request body's messages (exchange n starts at [n - 1])."""
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


@needs_pi
def test_a_long_session_ages_as_vnext_says(tmp_path):
    views = tmp_path / "ws" / "views"
    views.mkdir(parents=True)
    for k, name in enumerate(["op", "a", "b", "monitor-c", "d", "e"]):
        write_png(str(views / f"{name}.png"), np.full((8, 8, 3), 30 * k, np.uint8))
    ep = {}
    e = ep["e"] = Episode(tmp_path, _script(views, ep), CV.assemble(str(tmp_path / "ora")))
    try:
        e.wait_finished()
    finally:
        e.close()
    reqs = [r["messages"] for r in e.llm.requests]
    records = e.log("request")                            # (the driver's log is complete once it is closed)
    events = e.log("context_event")
    first = e.llm.requests[0]
    stats = e.drv.stats["context"]
    assert len(reqs) == 20 and len(records) == 20
    assert all(r["context"]["setting"] == "vnext" and "error" not in r["context"] for r in records)

    # Aging (vnext-keep's `age`): at request 12 (12 exchanges: 6 leave the newest 6), exchanges 1-6 age; at 18 the
    # next 6 (7-12) could age, but that would save one 8x8 image (< a tenth of the request): not made; at 19, with
    # exchange 13's large result among them, 7-13 age.
    assert [(v["request"], v["event"], v["aged"]) for v in events] == [
        (13, "age", [1, 2, 3, 4, 5, 6]), (20, "age", [7, 8, 9, 10, 11, 12, 13])]
    by_k = {r["seq"] - 1: r["context"] for r in records}
    assert by_k[18]["aged_through"] == 6 and by_k[18]["event"] is None and by_k[18]["provider_tokens"] >= 100000
    assert by_k[19]["aged_through"] == 13
    for k in (12, 19):
        c = by_k[k]
        assert c["event"]["measured_after"] < c["event"]["measured_before"] and c["bytes_after"] < c["bytes_before"]
        assert c["prefix"]["kept"] is False
    assert stats["requests"] == 20 and stats["prefix_kept"] == 17 and stats["errors"] == 0
    assert [b["request"] for b in stats["prefix_broken"]] == [13, 20] and len(stats["events"]) == 2

    # The prefix: every request repeats the previous one's messages and adds to them, but at the two agings.
    breaks = [k for k in range(1, len(reqs)) if reqs[k][:len(reqs[k - 1])] != reqs[k - 1]]
    assert breaks == [12, 19]

    # The newest 6 exchanges of every request are the session's as Pi would send it with no retention.
    system = next(m["content"] for m in first["messages"] if m["role"] == "system")
    run = _as_run(tmp_path, e, first)
    messages = R.agent_messages(run)
    for k, i in enumerate(R.assistant_indices(messages)):
        plain = R.convert_messages(R.convert_to_llm(messages[:i]), system)
        sent = reqs[k]
        if k >= 6:
            a, b = _exchange_starts(plain)[k - 6], _exchange_starts(sent)[k - 6]
            assert sent[b:] == plain[a:], k
        if k < 12:
            assert sent == plain, k                       # nothing aged yet: the whole session

    # What an aged exchange keeps (the last request): a result over 8,192 bytes its size only; a short one, a
    # traceback included, as it was; images lines naming their files; the model's messages, the reports' text and
    # the operator's message (image included) as they were.
    last = reqs[-1]
    tool = [m for m in last if m.get("role") == "tool"]
    texts = [m["content"] for m in tool]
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
    operator = next(m for m in users if any(c.get("text") == "[operator] look at this" for c in m["content"]
                                            if isinstance(c, dict)))
    assert [c["type"] for c in operator["content"]] == ["text", "image_url"]
    report = next(m for m in users if any(c.get("text") == "[action 1] done" for c in m["content"]
                                          if isinstance(c, dict)))
    assert report["content"][1] == {"type": "text",
                                    "text": f"[image removed from the history: {views / 'd.png'}]"}
    assert R.image_count({"messages": last}) == 1          # the operator's only
    before_last = R.convert_messages(R.convert_to_llm(messages[:R.assistant_indices(messages)[-1]]), system)
    assert [m for m in last if m.get("role") == "assistant"] == [m for m in before_last if m.get("role") == "assistant"]

    # The decision replay rebuilds every request byte for byte from the session and the replies' usage.
    v = R.verify(run, rebuilt=True)
    assert v["exact"] == v["requests"] == 20, [r for r in v["rows"] if not r["exact"]][:3]
    for k, body, info in R.rebuild(run, context="vnext", dumped=False):
        assert R.body_bytes(body) == R.body_bytes(e.llm.requests[k]), k
        assert info["context"]["event"] == by_k[k]["event"]


def _as_run(tmp_path, e, first) -> str:
    """The episode as a recorded run's pi/ directory: the session, the first request, the proxy's log (from the
    mock's requests: messages, images, bytes, the message prefix), meta.json's pi.context and request shape."""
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
    (run / "meta.json").write_text(json.dumps({"pi": {"context": {"setting": "vnext"},
                                                      "request_shape": {"context_window": WINDOW,
                                                                        "max_tokens": MAX_TOKENS}}}))
    return str(run)


# ------------------------------------------------------------------------------------------------ the replay
@needs_pi
def test_a_baseline_run_rebuilt_in_vnext_before_any_aging_is_the_same(tmp_path):
    """The first five requests of a real Pi run (no prune, under the aging threshold): rebuilt in vnext ("scaled"
    usage: a reply's count at the scale of its own request) they are the requests the run sent."""
    run = str(tmp_path / "run")
    shutil.copytree(FIXTURE, run)
    assert R.context_setting(run) == "baseline"
    base = [(k, R.body_bytes(b)) for k, b, _ in R.rebuild(run)]
    vnext = list(R.rebuild(run, context="vnext"))
    assert [(k, R.body_bytes(b)) for k, b, _ in vnext] == base and len(base) == 5
    for k, _, info in vnext:
        assert info["context"]["event"] is None and info["usage"]["used"] == info["usage"]["recorded"]
        assert "raw" not in info                          # never the run's own saved bodies
