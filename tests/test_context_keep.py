"""scripts/agent/pi_context.js's context handling, our copy of ORA's Context vNext (context_vnext_keep, ORA ad39f728e),
against what ORA's own code sent: the fixtures in tests/data/context_keep/ (written once by
tests/context_keep_fixtures.py from the archive tag archive/pre-ora-removal-20261204 and the pinned ORA; that script's
docstring says what they hold). Each fixture's session is run through the extension's ContextKeep request by request,
as Pi's `context` hook runs it (scripts/decision/dr_context.js), and every request's messages must be the ones ORA's
code made, byte for byte, with its estimate, the Provider's count it read and the aging it made.

Then the rules one at a time on small sessions: the aging threshold (100,000 input tokens, or half the hard input
limit), the newest 6 exchanges and the 6 more before the next aging, the least saving (a tenth of the estimate), the
8,192-byte limit of an aged result and what it keeps (Python's json.loads and json.dumps, checked against Python's).
Skipped where node is missing.
"""
import glob
import gzip
import json
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "scripts", "decision", "dr_context.js")
EXTENSION = os.path.join(ROOT, "scripts", "agent", "pi_context.js")
FIXTURES = sorted(glob.glob(os.path.join(ROOT, "tests", "data", "context_keep", "*.json.gz")))
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")
PNG = "iVBORw0KGgoAAAANSUhEUgAAAoAAAAHg"                       # a 640 x 480 PNG's first 24 bytes: 392 tokens


def port(messages, requests=None, fixed=0, window=None, max_tokens=None) -> list:
    """dr_context.js on a session: one {k, n, record, out} per request (default: one per assistant message, and the
    request after the last message when it is not one)."""
    if requests is None:
        requests = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        if messages and messages[-1]["role"] != "assistant":
            requests.append(len(messages))
    req = {"messages": messages, "requests": requests, "fixed_bytes": fixed, "context_window": window,
           "max_tokens": max_tokens}
    p = subprocess.run([NODE, RUNNER], input=json.dumps(req).encode(), capture_output=True, timeout=120)
    assert p.returncode == 0, p.stderr.decode()[-3000:]
    return [json.loads(line) for line in p.stdout.decode().splitlines()]


def node(script: str) -> str:
    p = subprocess.run([NODE, "--input-type=module", "-e", f"import * as C from {json.dumps(EXTENSION)};\n{script}"],
                       capture_output=True, timeout=60)
    assert p.returncode == 0, p.stderr.decode()[-3000:]
    return p.stdout.decode()


def sent(messages: list, out: list, changed: dict | None = None) -> bytes:
    """A request's messages as the hook returns them (JSON), from its `out` entries."""
    def one(e):
        if isinstance(e, int):
            return messages[e]
        e = changed[e] if isinstance(e, str) else e
        m = e["m"]
        if isinstance(m.get("content"), list):
            src = messages[e["o"]]["content"]
            m = {**m, "content": [src[b["ref"]] if b.get("type") == "image" and "ref" in b else b
                                  for b in m["content"]]}
        return m
    return json.dumps([one(e) for e in out], ensure_ascii=False, separators=(",", ":")).encode("utf-8",
                                                                                              "surrogatepass")


# ------------------------------------------------------------------------------------------------ the fixtures
def test_the_fixtures_are_there():
    names = {os.path.basename(p).split(".")[0] for p in FIXTURES}
    assert {f"{p}-stack_bowls-s{s}-01" for p in ("vnx", "vxt") for s in range(5)} <= names
    assert {"def-stack_bowls-s2-01", "def-stack_bowls-s4-01", "tmp-stack_bowls-s4-01"} <= names
    assert {"syn-mixed", "syn-window-at", "syn-window-below", "syn-no-images"} <= names


@pytest.mark.parametrize("path", FIXTURES, ids=[os.path.basename(p).split(".")[0] for p in FIXTURES])
def test_the_port_sends_what_vnext_sent(path):
    case = json.load(gzip.open(path))
    assert case["schema"] == "context-keep-fixture/1"
    rows = port(case["messages"], [r["n"] for r in case["requests"]], case["fixed_bytes"], case["context_window"],
                case["max_tokens"])
    assert len(rows) == len(case["requests"])
    for k, (want, got) in enumerate(zip(case["requests"], rows)):
        expected = sent(case["messages"][:want["n"]], want["out"], case["changed"])
        assert sent(case["messages"][:want["n"]], got["out"]) == expected, k
        ctx = got["record"]["context"]
        assert ctx["estimated_tokens"] == want["estimated_tokens"], k
        assert ctx.get("provider_tokens") == want.get("provider_tokens"), k
        assert (None if ctx["event"] is None else {"kind": "age", "aged": ctx["event"]["aged"]}) == want.get("event"), k
        assert [got["record"]["images_kept"], got["record"]["images_removed"]] == want["images"], k
    if "sent" in case:                        # the runs made with ORA's code: one dumped body per request
        assert len(case["sent"]) == len(case["requests"])


def test_the_fixtures_age_and_stay_compact():
    events = {}
    for path in FIXTURES:
        case = json.load(gzip.open(path))
        events[case["name"]] = [k for k, r in enumerate(case["requests"]) if "event" in r]
    assert events["vnx-stack_bowls-s1-01"] == [36, 72] and events["tmp-stack_bowls-s4-01"] == [37, 100]
    assert events["syn-mixed"] == [12, 20, 28] and events["syn-window-at"] == [12] and events["syn-window-below"] == []
    assert sum(os.path.getsize(p) for p in FIXTURES) < 400_000


# ------------------------------------------------------------------------------------------------ the rules
def user(text="Do the task."):
    return {"role": "user", "content": [{"type": "text", "text": text}], "timestamp": 1}


def reply(n, tokens, path=None):
    call = {"type": "toolCall", "id": f"c{n}", "name": "read" if path else "bash",
            "arguments": {"path": path} if path else {"command": f"echo {n}"}}
    m = {"role": "assistant", "content": [{"type": "thinking", "thinking": "Plan: go.",
                                           "thinkingSignature": "reasoning_content"}, call],
         "stopReason": "toolUse", "timestamp": 100 + n}
    if tokens is not None:
        m["usage"] = {"input": tokens, "output": 5, "cacheRead": 0, "cacheWrite": 0}
    return m


def result(n, text, image=False):
    content = [{"type": "text", "text": text}]
    if image:
        content.append({"type": "image", "data": PNG + f"{n:04d}", "mimeType": "image/png"})
    return {"role": "toolResult", "toolCallId": f"c{n}", "toolName": "read" if image else "bash", "content": content,
            "isError": False, "timestamp": 200 + n}


def session(counts, big=(), images=(), text=None):
    """A user message and one exchange per count (the count its reply reports); exchanges in `big` return
    9,000 bytes, those in `images` one 640 x 480 image (read views/N.png)."""
    out = [user()]
    for n, tokens in enumerate(counts, start=1):
        out.append(reply(n, tokens, f"views/{n}.png" if n in images else None))
        body = text(n) if text else ("y" * 9000 if n in big else f"small {n}")
        out.append(result(n, body, n in images))
    return out


def events(rows):
    return [(r["k"], r["record"]["context"]["event"]["aged"]) for r in rows if r["record"]["context"]["event"]]


def test_the_age_threshold_and_the_hard_limit():
    out = json.loads(node("console.log(JSON.stringify([new C.ContextKeep().ageAbove, "
                          "new C.ContextKeep({contextWindow: 1048576, maxTokens: 16384}).ageAbove, "
                          "new C.ContextKeep({contextWindow: 400000, maxTokens: 16384}).ageAbove, "
                          "new C.ContextKeep({contextWindow: 131072, maxTokens: 16384}).ageAbove]))"))
    assert out == [100000, 100000, 100000, (131072 - 16384 - 2048) // 2]
    big = set(range(1, 14))
    assert events(port(session([99999] * 13, big))) == []
    assert events(port(session([99999] * 11 + [100000] * 2, big))) == [(12, [1, 2, 3, 4, 5, 6])]
    assert events(port(session([56319] * 13, big), window=131072, max_tokens=16384)) == []
    assert events(port(session([56320] * 13, big), window=131072, max_tokens=16384)) == [(12, [1, 2, 3, 4, 5, 6])]


def test_six_recent_exchanges_and_six_more_before_the_next_aging():
    rows = port(session([120000] * 25, set(range(1, 26))))
    assert events(rows) == [(12, [1, 2, 3, 4, 5, 6]), (18, [7, 8, 9, 10, 11, 12]), (24, list(range(13, 19)))]
    last = rows[-1]["record"]["context"]
    assert (last["aged_through"], last["older"], last["boundary"], last["exchanges"]) == (18, 18, 26, 25)
    marker = json.dumps({"externalized": True, "result_bytes": 9000}, separators=(",", ":"))
    texts = [m["m"]["content"][0]["text"] for m in rows[-1]["out"] if isinstance(m, dict)]
    assert texts == [marker] * 18                         # the aged results, nothing else changed


def test_a_reply_without_a_count_or_under_the_threshold_ages_nothing():
    counts = [120000] * 11 + [None, 90000, 120000]
    assert events(port(session(counts, set(range(1, 15))))) == [(14, [1, 2, 3, 4, 5, 6, 7, 8])]


def test_an_aging_that_saves_too_little_or_nothing_is_not_made():
    # 1-6 hold one image each (392 tokens): about 2,352 of the estimate; with 30,000 fixed bytes (10,000 tokens)
    # that is over a tenth, with 90,000 (30,000 tokens) under it
    s = session([120000] * 13, images=set(range(1, 7)))
    assert events(port(s, fixed=30000)) == [(12, [1, 2, 3, 4, 5, 6])]
    assert events(port(s, fixed=90000)) == []
    rows = port(session([120000] * 13))                    # small results only: aging changes nothing
    assert events(rows) == [] and all(isinstance(e, int) for e in rows[-1]["out"])


@pytest.mark.parametrize("size,aged", [(8192, False), (8193, True)])
def test_an_aged_result_over_8192_bytes_keeps_its_size(size, aged):
    rows = port(session([120000] * 13, text=lambda n: ("é" * (size // 2)) + ("x" if size % 2 else "")
                        if n == 1 else "y" * 9000))
    first = rows[-1]["out"][2]
    if not aged:
        assert first == 2
    else:
        assert first["m"]["content"] == [{"type": "text", "text": json.dumps(
            {"externalized": True, "result_bytes": size}, separators=(",", ":"))}]


AGED = [
    {"ok": False, "status": 1.0, "exit_code": 2, "actions_executed": 3, "success": 1e-07,
     "observation_id": 12345678901234567890, "views": ["a", "ü"], "view_dimensions": {"w": 640.0, "h": 4.5e16},
     "error": {"code": "E", "message": "m" * 400}, "output": "x"},
    {"ok": False, "output": "Traceback\nValueError: " + "é" * 500 + "\n  \n", "status": float("nan")},
    {"ok": True, "error": "🤖" * 400, "success": float("inf"), "views": {"b": 1e300, "a": -0.0, "é": 1e-5}},
    {"ok": False, "output": "no error line here", "exit_code": -0.0},
    {"error": {"type": "T", "code": "C"}, "status": 0.1 + 0.2},
    [1, 2, 3],
]


def _aged_in_python(value, text):
    """aging.ts agedResult, in Python: what ORA's TypeScript reproduces of Python's json."""
    fields = {}
    if isinstance(value, dict):
        fields = {k: value[k] for k in ("ok", "status", "exit_code", "actions_executed", "success", "observation_id",
                                        "views", "view_dimensions") if k in value}
        e = value.get("error")
        if isinstance(e, dict):
            t = e["type"] if "type" in e else e.get("code")
            fields["error"] = {**({"type": t} if isinstance(t, str) else {}),
                               **({"message": e["message"][:300]} if isinstance(e.get("message"), str) else {})}
        elif isinstance(e, str):
            fields["error"] = {"message": e[:300]}
        elif value.get("ok") is False and isinstance(value.get("output"), str):
            import re
            for line in reversed([x.strip() for x in value["output"].split("\n") if x.strip()]):
                m = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*): (.*)$", line)
                if m:
                    fields["error"] = {"type": m.group(1), "message": m.group(2)[:300]}
                    break
    return json.dumps({**fields, "result_bytes": len(text.encode()), "externalized": True}, sort_keys=True,
                      separators=(",", ":"), ensure_ascii=False)


@pytest.mark.parametrize("n", range(len(AGED)))
def test_an_aged_result_keeps_its_fields_as_python_writes_them(n):
    text = json.dumps(AGED[n]) + " " * 10
    got = json.loads(node(f"console.log(JSON.stringify(C.agedResult({json.dumps(text)})))"))
    assert got == _aged_in_python(AGED[n], text)
    assert json.loads(node("console.log(JSON.stringify(C.agedResult('not json ' + 'x'.repeat(9000))))")) == \
        '{"externalized":true,"result_bytes":9009}'


def test_images_age_with_their_exchange_and_name_their_files():
    rows = port(session([120000] * 13, images={2, 9}), fixed=3000)
    assert events(rows) == [(12, [1, 2, 3, 4, 5, 6])]
    last = rows[-1]
    assert [last["record"]["images_kept"], last["record"]["images_removed"]] == [1, 1]
    aged = next(e for e in last["out"] if isinstance(e, dict))
    assert aged["m"]["content"] == [{"type": "text", "text": "small 2"},
                                    {"type": "text", "text": "[image removed from the history: views/2.png]"}]
    assert [r["record"]["images_kept"] for r in rows[:12]] == [0] * 2 + [1] * 7 + [2] * 3


def test_the_record_and_the_fixed_bytes():
    out = json.loads(node(
        "console.log(JSON.stringify([C.fixedBytes({messages: [{role: 'system', content: 'é'}], tools: [{a: 1}]}), "
        "C.fixedBytes({system: [{type: 'text', text: 'ab'}], messages: []}), C.fixedBytes(null), C.SETTING]))"))
    assert out == [2 + len('[{"a":1}]'), 2 + 2, None, "vnext_keep"]
    rows = port(session([1000] * 3))
    ctx = rows[-1]["record"]["context"]
    assert ctx == {"setting": "vnext_keep", "boundary": 4, "exchanges": 3, "event": None, "aged_through": 0,
                   "older": 0, "changed": 0, "estimated_tokens": ctx["estimated_tokens"], "provider_tokens": 1000}
