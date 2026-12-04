"""scripts/decision_replay.py and scripts/decision/: request reconstruction, the response classifier, the state
labels, AGENTS.md substitution and the replay loop. No live model: the loop runs against tests/mock_llm.py.

tests/data/decision_replay/a-pi-pick-04-prefix is the first five requests of a real Pi run (its session, the model
proxy's log, the first request's body, robotd's launcher hello); classifier_cases.json holds first tool calls of
recorded responses from the runs (a baseline run: pi_context.js's image batches, as before 2026-12-04, which the
Python Retention rebuilds). The Node checks run Pi's own conversion and pi_context.js when Node and Pi 1.3.0 are
installed (PI_MODULES, or $ROBOT_HOME/pi/node_modules), and are skipped otherwise.
"""
import gzip
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "scripts"), os.path.join(ROOT, "scripts", "decision"),
                os.path.dirname(os.path.abspath(__file__))]
import decision_replay as DR                              # noqa: E402
import dr_points as D                                     # noqa: E402
import dr_requests as R                                   # noqa: E402
import dr_variants as V                                   # noqa: E402
from mock_llm import MockLLM                              # noqa: E402

DATA = os.path.join(ROOT, "tests", "data", "decision_replay")
FIXTURE = os.path.join(DATA, "a-pi-pick-04-prefix")
PI_MODULES = os.environ.get("PI_MODULES") or os.path.join(os.environ.get("ROBOT_HOME", "~/robot-cell"), "pi",
                                                          "node_modules")
NODE = shutil.which("node")
HAVE_PI = NODE is not None and os.path.isdir(os.path.join(os.path.expanduser(PI_MODULES), "@earendil-works", "pi-ai"))


@pytest.fixture
def run(tmp_path):
    dst = tmp_path / "a-pi-pick-04-prefix"
    shutil.copytree(FIXTURE, dst)
    return str(dst)


# ------------------------------------------------------------------------------------------------ reconstruction
def test_every_request_of_the_real_prefix_rebuilt_exactly(run):
    v = R.verify(run)
    assert (v["requests"], v["recorded"], v["exact"]) == (5, 5, 5)
    for row in v["rows"]:                                 # messages, images, bytes, prefix as the proxy logged them
        assert (row["messages"], row["images"], row["bytes"], row["same_messages"]) == \
            (row["rec_messages"], row["rec_images"], row["rec_bytes"], row["rec_same_messages"])
    k0 = next(R.rebuild(run, only={0}))[1]
    assert R.body_bytes(k0) == open(os.path.join(run, "pi", "first-request.json"), "rb").read()


def test_a_changed_byte_is_caught(run):
    path = os.path.join(run, "pi", "session.jsonl")
    lines = open(path).read().splitlines(True)
    i = next(n for n, line in enumerate(lines) if '"role": "toolResult"' in line or '"role":"toolResult"' in line)
    e = json.loads(lines[i])
    e["message"]["content"][0]["text"] += " "
    lines[i] = json.dumps(e) + "\n"
    open(path, "w").write("".join(lines))
    v = R.verify(run)
    assert v["exact"] < 5 and not v["rows"][-1]["exact"]


def test_a_run_made_with_context_vnext_is_refused(run):
    """--context vnext was removed on 2026-12-04: its runs' requests are rebuilt at the archive tag, not here."""
    path = os.path.join(run, "meta.json")
    meta = json.load(open(path))
    meta["pi"]["context"] = {"setting": "vnext"}
    json.dump(meta, open(path, "w"))
    with pytest.raises(ValueError, match="archive/pre-ora-removal-20261204"):
        R.verify(run)


def test_dumped_bodies_are_used_and_put_back(run, tmp_path):
    """A run with --dump-requests: the saved body is read instead of a rebuilt one (and is the same)."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import agent_run as ar
    rebuilt = {k: R.body_bytes(b) for k, b, _ in R.rebuild(run)}
    proxy_dir = os.path.join(run, "pi", "request-bodies")
    llm = MockLLM([{"text": "x"}] * 5)
    proxy = ar.ModelProxy(str(tmp_path / "m.sock"), llm.url, "k", "t", "tok", None, str(tmp_path / "log.jsonl"),
                          str(tmp_path / "first.json"), proxy_dir)
    for k in range(5):
        proxy._dump_one(k, 0.0, rebuilt[k])
    proxy.close()
    llm.close()
    for k, body, info in R.rebuild(run):
        assert info["raw"] == rebuilt[k] and R.body_bytes(body) == rebuilt[k]


def test_retention_moves_its_cutoff_in_batches():
    img = lambda p: {"role": "toolResult", "toolCallId": p, "content": [{"type": "text", "text": "Read image"},
                                                                         {"type": "image", "data": "QUJD",
                                                                          "mimeType": "image/png"}]}
    call = lambda p: {"role": "assistant", "content": [{"type": "toolCall", "id": p, "name": "read",
                                                        "arguments": {"path": p}}]}
    msgs = []
    for n in range(5):
        msgs += [call(f"/v/a{n}.png"), img(f"/v/a{n}.png")]
    ret = R.Retention(prune_after=3, keep=1, keep_monitor=1)
    r2 = ret.apply(msgs[:4])                              # 2 images: below the batch, nothing replaced
    assert (r2["kept"], r2["removed"], r2["prune"]) == (2, 0, None)
    r3 = ret.apply(msgs[:6])                              # 3 images: the cutoff moves, the newest one kept
    assert (r3["kept"], r3["removed"], r3["prune"]["n"]) == (1, 2, 1)
    assert r3["messages"][1]["content"][1] == {"type": "text", "text": "[image removed from the history: /v/a0.png]"}
    r5 = ret.apply(msgs[:10])                             # 5 images: 2 new, below the next batch: as before
    assert (r5["kept"], r5["removed"], r5["prune"]) == (3, 2, None)


@pytest.mark.skipif(not HAVE_PI, reason="Node and Pi 1.3.0 not installed")
def test_conversion_and_context_match_pi_itself(tmp_path):
    """Pi's convertToLlm, pi-ai's convertMessages (openai-completions, this provider's compat) and pi_context.js's
    context handling, run by Node on the same messages, and the decision replay's rebuild of a vnext_keep run
    (dr_context.js, then the Python conversion): the same request messages, byte for byte."""
    png = lambda c: {"type": "image", "data": c * 8, "mimeType": "image/png"}
    msgs = [
        {"role": "user", "content": [{"type": "text", "text": "Do the task 😀, a lone \ud83d."}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "plan", "thinkingSignature": "reasoning_content"},
                                          {"type": "text", "text": " "},
                                          {"type": "toolCall", "id": "c1", "name": "bash",
                                           "arguments": {"command": "ls", "timeout": 60, "x": 0.5, "y": 1e-7}},
                                          {"type": "toolCall", "id": "c2", "name": "read",
                                           "arguments": {"path": "/w/.robot/views/a.png"}}],
         "provider": "ora-router", "api": "openai-completions", "model": "m", "stopReason": "toolUse"},
        {"role": "toolResult", "toolCallId": "c1", "toolName": "bash", "content": [{"type": "text", "text": ""}]},
        {"role": "toolResult", "toolCallId": "c2", "toolName": "read",
         "content": [{"type": "text", "text": "Read image file [image/png]"}, png("QUFB")]},
        {"role": "custom", "customType": "ora-async-pi.report", "display": True,
         "content": [{"type": "text", "text": "[action grasp] done in 9.8 s"}, png("QkJC")],
         "details": {"ora_async_pi": {"id": 1, "images": ["/w/.robot/events/sent/x-monitor-0.png"]}}},
        {"role": "assistant", "content": [{"type": "text", "text": "partial"}], "stopReason": "aborted",
         "provider": "ora-router", "api": "openai-completions", "model": "m"},
        {"role": "custom", "customType": "ora-async-pi.length", "display": True,
         "content": [{"type": "text", "text": "[harness] go on"}], "details": {}},
        {"role": "user", "content": [{"type": "text", "text": "look\n[views] [\"/w/v/b.png\"]"}, png("Q0ND"), png("RERE")]},
        {"role": "assistant", "content": [{"type": "toolCall", "id": "c3", "name": "bash",
                                           "arguments": {"command": "echo"}}],
         "provider": "ora-router", "api": "openai-completions", "model": "m", "stopReason": "toolUse"},
        {"role": "user", "content": "plain"},
    ]
    cuts = [3, 5, 8, 10]                                  # four requests
    script = tmp_path / "conv.mjs"
    mods = os.path.expanduser(PI_MODULES)
    script.write_text(f"""
import {{ ContextKeep }} from {json.dumps(os.path.join(ROOT, "scripts", "agent", "pi_context.js"))};
import {{ convertToLlm }} from {json.dumps(os.path.join(mods, "@earendil-works/pi-coding-agent/dist/core/messages.js"))};
import {{ convertMessages }} from {json.dumps(os.path.join(mods, "@earendil-works/pi-ai/dist/api/openai-completions.js"))};
const input = JSON.parse(await new Promise((ok) => {{ let s = ""; process.stdin.on("data", (d) => s += d);
  process.stdin.on("end", () => ok(s)); }}));
const model = {{ id: "m", provider: "ora-router", api: "openai-completions", reasoning: true,
  input: ["text", "image"], baseUrl: "http://127.0.0.1:3128/v1" }};
// detectCompat for this provider and base URL, with models.json's compat over it (scripts/agent_run_real.py pi_models)
const compat = {{ supportsStore: false, supportsDeveloperRole: false, supportsReasoningEffort: true,
  maxTokensField: "max_tokens", requiresToolResultName: false, requiresAssistantAfterToolResult: false,
  requiresThinkingAsText: false, requiresReasoningContentOnAssistantMessages: false, thinkingFormat: "openai",
  supportsMidConvoSystemMessages: false, supportsMidConvoToolAdditions: false, supportsOpenAIGrammarTools: false }};
const context = new ContextKeep();
const out = [];
for (const n of input.cuts) {{
  const r = context.project(input.messages.slice(0, n));
  out.push(JSON.stringify(convertMessages(model, {{ messages: convertToLlm(r.messages) }}, compat, {{}})));
}}
process.stdout.write(JSON.stringify(out));
""")
    p = subprocess.run([NODE, str(script)], input=json.dumps({"messages": msgs, "cuts": cuts}), capture_output=True,
                       text=True, timeout=60)
    assert p.returncode == 0, p.stderr
    pi = json.loads(p.stdout)
    views = R.run_context(msgs, cuts, {"messages": []})
    ours = [R.js_dumps(R.convert_messages(R.convert_to_llm(R.context_messages(v, msgs[:n])), ""))
            for v, n in zip(views, cuts)]
    assert ours == pi and len(ours) == 4


# ------------------------------------------------------------------------------------------------ the classifier
def test_classifier_on_recorded_responses():
    cases = json.load(open(os.path.join(DATA, "classifier_cases.json")))["cases"]
    got = [(c["run"], c["k"], c["running"], D.classify(c["call"], c["running"], {})) for c in cases]
    assert got == [(c["run"], c["k"], c["running"], c["expected"]) for c in cases]
    assert {c["expected"] for c in cases} >= {"observe", "compute", "start_wait", "start_async", "queue",
                                                "blocking_motion", "wait", "finish", "end_turn"}


@pytest.mark.parametrize("command,running,files,want", [
    # an action function defined, nothing started: no motion
    ("python -m robot.kernel <<'PY'\ndef grasp(r):\n    r.move(A, ee='left')\nPY", False, {}, "compute"),
    # a file written by an earlier call, run here
    ("cd /workspace && python -m robot.kernel act.py", False,
     {"/workspace/act.py": "def f(r):\n    r.move(A)\nkernel.start(f)\n"}, "start_async"),
    ("python - <<'EOF'\nr=robot.connect()\nr.move(T, ee='left', dry_run=True)\nprint(r.state())\nEOF", False, {},
     "observe"),
    ("python -m robot.kernel <<'PY'\nkernel.action().stop()\nPY", True, {}, "stop"),
    ("python -m robot run task.py --wait 5", False, {}, "blocking_motion"),
    # a helper called at module level that moves
    ("python - <<'EOF'\ndef go():\n    r.gripper('left', .07)\ngo()\nEOF", False, {}, "blocking_motion"),
    ("python -m robot.kernel <<'PY'\nkernel.queue([a, b])\nPY", False, {}, "queue"),
    ("python -m robot.kernel <<'PY'\nkernel.queue(a)\nkernel.action().wait()\nPY", False, {}, "start_wait"),
])
def test_classifier_rules(command, running, files, want):
    assert D.classify({"name": "bash", "arguments": {"command": command}}, running, files) == want


def test_classifier_tools_other_than_bash():
    assert D.classify(None) == "end_turn"
    assert D.classify({"name": "read", "arguments": {"path": "/w/.robot/views/x.PNG"}}) == "observe"
    assert D.classify({"name": "read", "arguments": {"path": "/opt/robot-api/robot/kernel.py"}}) == "compute"
    assert D.classify({"name": "write", "arguments": {"path": "a.py", "content": "r.move(A)"}}) == "compute"
    assert D.classify({"name": "bash", "arguments": '{"command": "python -m robot.kernel <<\'PY\'\\nkernel.start(f)\\nPY"}'}) \
        == "start_async"                                   # arguments as the stream gives them (a JSON string)


# ------------------------------------------------------------------------------------------------ states
def test_states_of_the_prefix(run):
    pts = D.decision_points(run)
    assert [p["label"] for p in pts] == ["first", "idle", "idle", "idle", "idle"]
    assert all(p["history"] == "clean" and p["source_model"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017" for p in pts)
    assert [p["recorded"]["class"] for p in pts] == ["compute", "compute", "observe", "observe", "observe"]


def test_running_and_report_labels(run):
    """A journal that puts an action around request 2, and a call's report in request 4's new messages."""
    pts = D.decision_points(run)
    t2, t3 = pts[2]["wall"], pts[3]["wall"]
    ev = os.path.join(run, "workspace", ".robot", "events")
    os.makedirs(ev)
    with open(os.path.join(ev, "queue.jsonl"), "w") as f:
        f.write(json.dumps({"wall": t2 - 1, "event": "started", "id": 1, "name": "grasp"}) + "\n")
        f.write(json.dumps({"wall": t3 - 0.5, "event": "ended", "id": 1, "name": "grasp", "ok": True,
                            "t0": t2 - 1, "t1": t3 - 0.5, "status": "done in 2.0 s"}) + "\n")
    path = os.path.join(run, "pi", "session.jsonl")
    lines = open(path).read().splitlines(True)
    assistants = [n for n, line in enumerate(lines) if json.loads(line).get("message", {}).get("role") == "assistant"]
    tr = next(n for n in range(assistants[3], assistants[4]) if json.loads(lines[n]).get("message", {}).get("role")
              == "toolResult")
    e = json.loads(lines[tr])
    e["message"]["content"][0]["text"] = "[action grasp] done in 2.0 s\n" + e["message"]["content"][0]["text"]
    lines[tr] = json.dumps(e) + "\n"
    open(path, "w").write("".join(lines))
    pts = D.decision_points(run)
    assert pts[2]["label"] == "action_running" and pts[2]["running"]["name"] == "grasp"
    assert pts[2]["running"]["slack_s"] == pytest.approx(t3 - 0.5 - t2, abs=1e-3)
    assert pts[3]["label"] == "idle"                      # ended before request 3, its report not in it
    assert pts[4]["label"] == "after_report" and pts[4]["reports"] == [("call", "grasp")]
    # the pushed form, and a line that only says a report is coming
    assert D._new_reports([{"role": "custom", "customType": "ora-async-pi.report",
                            "content": [{"type": "text", "text": "[action lift] error RuntimeError: x after 1.0 s"}]},
                           {"role": "toolResult", "content": [{"type": "text", "text":
                            "[action a] done in 3.0 s (its report is sent to you as a message)"}]}]) == \
        [("pushed", "lift")]


def test_history_turns_contaminated_after_a_blocking_call(run):
    """Request 2's response rewritten to a blocking motion: requests 3 and 4 have it in their history."""
    path = os.path.join(run, "pi", "session.jsonl")
    lines = open(path).read().splitlines(True)
    n = [i for i, line in enumerate(lines) if json.loads(line).get("message", {}).get("role") == "assistant"][2]
    e = json.loads(lines[n])
    call = next(c for c in e["message"]["content"] if c.get("type") == "toolCall")
    call["arguments"]["command"] = "python - <<'EOF'\nr=robot.connect()\nr.move(T, ee='left')\nEOF"
    lines[n] = json.dumps(e) + "\n"
    open(path, "w").write("".join(lines))
    pts = D.decision_points(run)
    assert [p["history"] for p in pts] == ["clean", "clean", "clean", "contaminated", "contaminated"]
    assert pts[3]["contaminated_by"] == {"k": 2, "class": "blocking_motion"}


def test_select_takes_clean_states_first():
    mk = lambda run, k, label, hist, cls="observe": {"run": run, "k": k, "label": label, "history": hist,
                                                     "recorded": {"class": cls}}
    points = {"s0": [mk("s0", 1, "idle", "clean", "blocking_motion"), mk("s0", 2, "after_report", "contaminated"),
                     mk("s0", 3, "idle", "contaminated", "blocking_motion"), mk("s0", 4, "idle", "contaminated"),
                     mk("s0", 5, "idle", "contaminated", "start_wait"), mk("s0", 6, "idle", "contaminated", "start_wait")],
              "pick": [mk("pick", 1, "action_running", "clean"), mk("pick", 2, "idle", "clean", "compute")]}
    chosen = DR.select(points, ["s0"], 4)
    assert [(p["run"], p["k"]) for p in chosen] == [("s0", 1), ("pick", 1), ("s0", 2), ("s0", 5)]


# ------------------------------------------------------------------------------------------------ prompt variants
def test_agents_md_rebuilt_byte_for_byte_and_substituted(run, tmp_path, monkeypatch):
    monkeypatch.setattr(V, "TREES", str(tmp_path / "trees"))
    body = [b for k, b, _ in R.rebuild(run, only={4}) if k == 4][0]
    system = body["messages"][0]["content"]
    recorded, same, notes = V.agents_md_for(run, system)
    assert same == recorded and notes["params"]["staggered"] is True and notes["params"]["pi"] is True
    assert R.body_bytes(V.substitute(body, recorded, same)) == R.body_bytes(body)     # identity: every byte kept
    rec, book, notes = V.agents_md_for(run, system, playbook=True)
    assert rec == recorded and book != recorded and "guard_skipped" in notes          # Pi's guard refuses the playbook
    assert book.startswith(recorded[:recorded.index("# Robot manual")][:2000])
    new = V.substitute(body, recorded, book)
    assert new["messages"][1:] == body["messages"][1:] and {k: v for k, v in new.items() if k != "messages"} == \
        {k: v for k, v in body.items() if k != "messages"}
    old_sys, new_sys = body["messages"][0]["content"], new["messages"][0]["content"]
    i = old_sys.index(recorded)
    assert new_sys[:i] == old_sys[:i] and new_sys[i + len(book):] == old_sys[i + len(recorded):]
    with pytest.raises(ValueError):
        V.substitute(body, "not in the prompt", "x")


# ------------------------------------------------------------------------------------------------ the replay loop
QUEUE = {"tool": "bash", "args": {"command": "python -m robot.kernel <<'PY'\nkernel.queue(lift)\nPY"}}


def _states(run):
    pts = [p for p in D.decision_points(run) if p["k"] in (3, 4)]
    pts[0]["label"] = "action_running"                    # as if an action ran at request 3 (the classifier's input)
    pts[0]["running"] = {"slack_s": 9.0}
    return [{**DR.public(p), "run_dir": run} for p in pts]


def test_replay_loop_against_a_mock_server(run, tmp_path):
    inflight, peak, lock = [0], [0], threading.Lock()

    def reply(req):
        with lock:
            inflight[0] += 1
            peak[0] = max(peak[0], inflight[0])
        time.sleep(0.15)
        with lock:
            inflight[0] -= 1
        return dict(QUEUE)

    llm = MockLLM([reply] * 20)
    states = _states(run)
    own = {"name": "own", "profile": "dsk", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "toggles": {}}
    other = {"name": "other", "profile": "astra", "model": "mock-model", "toggles": {}}
    jobs = DR.prepare(states, [own, other], str(tmp_path / "bodies"))
    assert [j["recorded_request"] for j in jobs] == [True, False, True, False]
    out = str(tmp_path / "samples.jsonl")
    used = DR.replay(jobs, {"own": 2, "other": 2}, out, {"dsk": llm.url, "astra": llm.url}, {"dsk": "k", "astra": "k"},
                     DR.Budget({"astra": 3}), parallel=2, retry_s=(0.01,), log=lambda s: None)
    llm.close()
    rows = R._jsonl(out)
    assert len(rows) == 8 and peak[0] <= 2 * 2           # two pools (endpoints share a URL here), two each
    assert used == {"dsk": 4, "astra": 3}                  # the budget stopped the fourth astra sample
    errs = [r for r in rows if r["error"]]
    assert [(r["variant"], r["error"]) for r in errs] == [("other", "budget")]
    by_state = {(r["variant"], r["k"]): r["cls"] for r in rows if not r["error"]}
    assert by_state[("own", 3)] == "queue" and by_state[("own", 4)] == "start_async"   # running vs idle state
    sent = llm.requests
    own_body = json.loads(gzip.open(jobs[0]["path"]).read())
    assert any(req == own_body for req in sent)             # the recorded request, as rebuilt, reached the server
    assert {r["model"] for r in sent} == {"deepseek-ai/DeepSeek-V4.1-Flash-1017", "mock-model"}
    assert all(r["history"] == "clean" and r["source_model"].startswith("deepseek") for r in rows)
    # rerun: the samples already there are skipped, the budget-stopped one is tried again (and stopped again)
    llm2 = MockLLM([dict(QUEUE)] * 5)
    DR.replay(jobs, {"own": 2, "other": 2}, out, {"dsk": llm2.url, "astra": llm2.url}, {"dsk": "k", "astra": "k"},
              DR.Budget({"astra": 0}), log=lambda s: None)
    llm2.close()
    assert len(llm2.requests) == 0 and len(R._jsonl(out)) == 9


def test_replay_retries_server_errors(run, tmp_path):
    llm = MockLLM([{"status": 503}, {"status": 429}, dict(QUEUE), {"status": 400}])
    states = _states(run)[:1]
    v = {"name": "own", "profile": "dsk", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "toggles": {}}
    jobs = DR.prepare(states, [v], str(tmp_path / "bodies"))
    out = str(tmp_path / "s.jsonl")
    used = DR.replay(jobs, {"own": 2}, out, {"dsk": llm.url}, {"dsk": "k"}, DR.Budget({}), parallel=1,
                     retry_s=(0.01, 0.01, 0.01), log=lambda s: None)
    llm.close()
    rows = sorted(R._jsonl(out), key=lambda r: r["i"])
    assert rows[0]["attempts"] == 3 and rows[0]["cls"] == "queue" and rows[0]["error"] is None
    assert rows[1]["attempts"] == 1 and rows[1]["error"].startswith("HTTP 400")       # not retried
    assert used == {"dsk": 4}


def test_table_counts(tmp_path):
    rows = [{"variant": "a", "profile": "p", "run": "r", "k": 1, "i": i, "label": "idle", "history": "clean",
             "recorded_class": "start_wait", "cls": c, "error": None, "attempts": 1, "recorded_request": True,
             "total_s": 1.0, "slack_s": None} for i, c in enumerate(["start_wait", "queue", "start_wait"])]
    t = DR.table(rows)
    assert "| idle (1) | recorded (live run) | 1 | " in t and "| idle | a | 3 | 1 |" in t
    assert DR.reproduction(rows) == {"samples": 3, "agree": 2, "states": 1, "states_all_agree": 0,
                                     "states_none_agree": 0, "prompt_tokens_as_recorded": "0/0"}


def test_a_reply_cut_off_at_max_tokens_is_not_an_end_of_turn(run, tmp_path):
    llm = MockLLM([{"text": "thinking...", "finish": "length"}, {"text": "done"}])
    v = {"name": "own", "profile": "dsk", "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "toggles": {}}
    jobs = DR.prepare(_states(run)[1:], [v], str(tmp_path / "bodies"))
    out = str(tmp_path / "s.jsonl")
    DR.replay(jobs, {"own": 2}, out, {"dsk": llm.url}, {"dsk": "k"}, DR.Budget({}), parallel=1, log=lambda s: None)
    llm.close()
    assert sorted(r["cls"] for r in R._jsonl(out)) == ["cut_off", "end_turn"]
