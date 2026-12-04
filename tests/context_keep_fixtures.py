"""Writes tests/data/context_keep/: what ORA's Context vNext (context_vnext_keep, ORA ad39f728e) sent, or would have
sent, at every request of a few sessions, for tests/test_context_keep.py to hold scripts/agent/pi_context.js's copy of
it to. Run once, from this checkout, with ORA's code at hand:

    ARCHIVE=<a checkout of archive/pre-ora-removal-20261204> ORA_PIN=<ORA at ad39f728e> \\
        python tests/context_keep_fixtures.py [--runs DIR]

ORA's code is the archive's scripts/decision/dr_vnext.js (pi_context_vnext.js's VNextContext: ORA's fold.ts, model.ts
and play.ts loaded from $ORA_PIN), run over each session request by request as Pi's `context` hook ran it. Nothing here
is imported by the harness or by the tests.

The cases (RUNS under --runs, default $ROBOT_HOME/agent-runs):

- the ten runs made with --context vnext (vnx-*, vxt-*): their own usage ("recorded"). First, the archive's
  dr_requests.verify(rebuilt=True) must rebuild every request of the run from its session byte for byte equal to the
  body the model proxy dumped (pi/request-bodies/); each request's dumped sha256 is kept as `sent`;
- three long runs made with pi_context.js only (def-s2, def-s4, tmp-s4): what vNext would have sent, each reply's
  input tokens scaled to the request vNext would have made ("scaled", dr_vnext.js); the scaled count is written into
  the reply's usage, so the case reads as a recorded one;
- synthetic sessions (SYNTHETIC) that cross the aging threshold with large results (plain, JSON with status fields and
  errors, non-ASCII, several text blocks), images of every source (read, attached views, reports, the user's and a
  custom message's [views] lines), an operator report, a reply cut off by the output limit, a reply without usage, an
  aging refused for saving too little and one that changes nothing, and a smaller context window.

A run's session is kept trimmed: every text the engine reads only the UTF-8 length of becomes that many "x" (texts,
reasoning, the strings of tool-call arguments but `path`), and every image a stub of 32 bytes that keeps its format's
size header (the engine reads only width and height) and 8 bytes of the image's sha256. Kept as they are: user and
custom messages, a tool result whose text is over 8,192 bytes and a JSON object (an aged one keeps its fields), and a
text block "[image not resent]". The trimmed session must make ORA decide exactly as the original did: the same
events, estimates and images at every request, and the same messages, the trimmed ones in place of the originals.

One file per case, gzip'd JSON: {schema, name, source, context_window, max_tokens, fixed_bytes (the extension's
fixedBytes of the run's first request: the bytes every request sends beside its messages, counted from request 1 on),
messages (the agent's messages without Pi's system message), requests: [{n (the messages it is made from), out,
estimated_tokens, provider_tokens?, event?}], changed: {key: {o, m}}, sent?}. `out` lists the request's messages: an
integer is that session message as it is; a string is a key of `changed`, a message the engine made from message o (null
for none) whose image blocks it kept are {"type": "image", "ref": j}, message o's content[j].
"""
from __future__ import annotations

import argparse
import base64
import copy
import gzip
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "context_keep")
SCHEMA = "context-keep-fixture/1"
VNEXT_RUNS = [f"{p}-stack_bowls-s{s}-01" for p in ("vnx", "vxt") for s in range(5)]
SCALED_RUNS = ["def-stack_bowls-s2-01", "def-stack_bowls-s4-01", "tmp-stack_bowls-s4-01"]
STATUS_ABOVE = 8192
OMITTED = "[image not resent]"
PNG_SIG = b"\x89PNG\r\n\x1a\n"


# ------------------------------------------------------------------------------------------------ images
def image_size(data: bytes):
    """ORA's imageSize (core.ts): PNG's IHDR, JPEG's first frame header; None otherwise."""
    if len(data) >= 24 and data[:8] == PNG_SIG:
        return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if len(data) >= 4 and data[0] == 0xFF and data[1] == 0xD8:
        at = 2
        while at + 1 < len(data):
            if data[at] != 0xFF:
                return None
            marker = data[at + 1]
            if marker == 0xFF:
                at += 1
                continue
            if marker in (0xD9, 0xDA):
                return None
            if marker == 0xD8 or 0xD0 <= marker <= 0xD7 or marker == 0x01:
                at += 2
                continue
            if at + 3 >= len(data):
                return None
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                if at + 8 < len(data):
                    return int.from_bytes(data[at + 7:at + 9], "big"), int.from_bytes(data[at + 5:at + 7], "big")
                return None
            at += 2 + int.from_bytes(data[at + 2:at + 4], "big")
    return None


B64 = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")


def b64(text: str) -> bytes:
    """Node's Buffer.from(text, "base64"): what is not of the alphabet skipped, padding optional."""
    t = "".join(c for c in text if c in B64)
    t = t[:-1] if len(t) % 4 == 1 else t
    return base64.b64decode(t + "=" * (-len(t) % 4))


def pi_image_size(data: str):
    """ORA's play.ts piImageSize of a Pi image block's base64 data."""
    return image_size(b64(data[:32])) or image_size(b64(data)) or (0, 0)


def stub(data: str) -> str:
    """32 bytes in base64: a header that keeps pi_image_size (PNG's or JPEG's, else none) and 8 bytes of the data's
    sha256."""
    w, h = pi_image_size(data)
    if b64(data[:32])[:8] == PNG_SIG:
        header = PNG_SIG + b"\x00\x00\x00\x0dIHDR" + w.to_bytes(4, "big") + h.to_bytes(4, "big")
    elif (w, h) != (0, 0):
        header = b"\xff\xd8\xff\xc0\x00\x11\x08" + h.to_bytes(2, "big") + w.to_bytes(2, "big") + b"\x00" * 13
    else:
        header = b"\x00" * 24
    out = base64.b64encode(header + hashlib.sha256(data.encode()).digest()[:8]).decode()
    assert pi_image_size(out) == (w, h), (w, h)
    return out


# ------------------------------------------------------------------------------------------------ trimming
def utf8(s: str) -> int:
    return len(s.encode("utf-8", "surrogatepass"))


def js_string(s: str) -> str:
    """JSON.stringify of a string."""
    return json.dumps(s, ensure_ascii=False)


def fill(s: str) -> str:
    return "x" * utf8(s)


def trim_args(value, top=True):
    """A tool call's arguments with every string the length JSON.stringify gives it in "x" (`path` at the top kept)."""
    if isinstance(value, str):
        return "x" * (utf8(js_string(value)) - 2)
    if isinstance(value, list):
        return [trim_args(v, False) for v in value]
    if isinstance(value, dict):
        return {k: (v if top and k == "path" else trim_args(v, False)) for k, v in value.items()}
    return value


def is_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def trim_block(block: dict, keep_text: bool) -> dict:
    t = block.get("type")
    if t == "image" and isinstance(block.get("data"), str):
        return {**block, "data": stub(block["data"])}
    if t == "text" and isinstance(block.get("text"), str) and not keep_text and block["text"] != OMITTED:
        return {**block, "text": fill(block["text"])}
    if t == "thinking" and isinstance(block.get("thinking"), str):
        return {**block, "thinking": fill(block["thinking"])}
    if t == "toolCall" and isinstance(block.get("arguments"), dict):
        return {**block, "arguments": trim_args(block["arguments"])}
    return block


def trim_message(m: dict) -> dict:
    content = m.get("content")
    if not isinstance(content, list):
        return m
    keep = m.get("role") in ("user", "custom")
    if m.get("role") == "toolResult":
        text = "".join(b["text"] for b in content if b.get("type") == "text" and isinstance(b.get("text"), str))
        keep = utf8(text) > STATUS_ABOVE and is_object(text)
    return {**m, "content": [trim_block(b, keep) for b in content]}


# ------------------------------------------------------------------------------------------------ ORA's code
def archive_modules():
    archive = os.environ.get("ARCHIVE")
    if not archive or not os.environ.get("ORA_PIN"):
        sys.exit("set ARCHIVE (archive/pre-ora-removal-20261204) and ORA_PIN (ORA at ad39f728e)")
    sys.path[:0] = [os.path.join(archive, "scripts"), os.path.join(archive, "scripts", "decision")]
    import context_vnext as CV                    # noqa: E402 (the archive's: ORA's files, checked)
    import dr_requests as R                       # noqa: E402
    return archive, CV, R


def ora_views(archive, CV, messages, requests, first, window, max_tokens):
    """dr_vnext.js on `messages` with their own usage: one {k, n_context, record, out} per request."""
    root = CV.root()
    CV.ora_files(root)
    request = {"ora_root": root, "scheme": os.path.join(root, CV.SCHEME), "context_window": window,
               "max_tokens": max_tokens, "messages": messages, "requests": requests, "first_request": first,
               "usage": "recorded", "retention": [20, 4, 1]}
    p = subprocess.run(["node", os.path.join(archive, "scripts", "decision", "dr_vnext.js")],
                       input=json.dumps(request).encode(), capture_output=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode(errors="replace")[-3000:])
    return [json.loads(line) for line in p.stdout.decode().splitlines() if line.strip()]


def fixed_bytes(archive, first: dict) -> int:
    """pi_context_vnext.js fixedBytes of the first request (as dr_vnext.js reads it): the system prompt's and the tool
    definitions' bytes."""
    module = json.dumps(os.path.join(archive, "scripts", "agent", "pi_context_vnext.js"))
    js = (f"import {{ fixedBytes }} from {module}; let s = \"\"; process.stdin.on(\"data\", (d) => {{ s += d; }}); "
          "process.stdin.on(\"end\", () => console.log(fixedBytes(JSON.parse(s))));")
    p = subprocess.run(["node", "--input-type=module", "-e", js], input=json.dumps(first).encode(),
                       capture_output=True, check=True)
    return int(p.stdout)


# ------------------------------------------------------------------------------------------------ a case
def mapped(m: dict, original: dict | None, trimmed: dict | None) -> dict:
    """A message the engine made from the original session, with each block it took from `original` as it is in
    `trimmed` (by position), and every other block as it is."""
    if original is None or not isinstance(m.get("content"), list) or not isinstance(original.get("content"), list):
        return m
    out = []
    for b in m["content"]:
        j = next((j for j, x in enumerate(original["content"]) if x == b), None)
        out.append(trimmed["content"][j] if j is not None else b)
    return {**{k: v for k, v in m.items() if k != "content"}, "content": out,
            **{k: trimmed[k] for k in ("usage",) if k in trimmed and k in m}}


def same_decisions(name, orig, trim, orig_msgs, trim_msgs):
    assert len(orig) == len(trim), name
    for vo, vt in zip(orig, trim):
        k = vo["k"]
        assert vo["n_context"] == vt["n_context"], (name, k)
        ro, rt = vo["record"], vt["record"]
        for f in ("images_kept", "images_removed", "messages"):
            assert ro[f] == rt[f], (name, k, f)
        co, ct = ro["context"], rt["context"]
        for f in ("boundary", "exchanges", "event", "older", "aged_through", "receipts", "changed", "measured_bytes",
                  "estimated_tokens", "provider_tokens", "tokens"):
            assert co.get(f) == ct.get(f), (name, k, f, co.get(f), ct.get(f))
        assert len(vo["out"]) == len(vt["out"]), (name, k)
        for eo, et in zip(vo["out"], vt["out"]):
            if isinstance(eo, int):
                assert eo == et, (name, k)
                continue
            assert isinstance(et, dict) and eo["o"] == et["o"], (name, k)
            o = eo["o"]
            want = mapped(eo["m"], None if o is None else orig_msgs[o], None if o is None else trim_msgs[o])
            assert want == et["m"], (name, k, o)


def fixture(name, source, messages, views, window, max_tokens, fixed, sent=None) -> dict:
    changed, requests = {}, []
    for v in views:
        out = []
        for e in v["out"]:
            if isinstance(e, int):
                out.append(e)
                continue
            key = hashlib.sha256(json.dumps(e, sort_keys=True).encode()).hexdigest()[:12]
            changed[key] = e
            out.append(key)
        ctx = v["record"]["context"]
        assert "error" not in ctx, (name, v["k"], ctx)
        ev = ctx.get("event")
        assert ev is None or ev["kind"] == "age" and not ev.get("folded") and ctx["receipts"] == 0, (name, v["k"], ev)
        requests.append({"n": v["n_context"], "out": out, "estimated_tokens": ctx["estimated_tokens"],
                         **({"provider_tokens": ctx["provider_tokens"]} if "provider_tokens" in ctx else {}),
                         **({"event": {"kind": ev["kind"], "aged": ev["aged"]}} if ev else {}),
                         "images": [v["record"]["images_kept"], v["record"]["images_removed"]]})
    return {"schema": SCHEMA, "name": name, "source": source, "context_window": window, "max_tokens": max_tokens,
            "fixed_bytes": fixed, "messages": messages, "requests": requests, "changed": changed,
            **({"sent": sent} if sent else {})}


def run_case(archive, CV, R, run: str, scaled: bool) -> dict:
    name = os.path.basename(run)
    first = R.first_request(run)
    messages = R.agent_messages(run)
    lead = 0
    while lead < len(messages) and messages[lead].get("role") == "system":
        lead += 1
    rest = messages[lead:]
    shape = R._meta_pi(run).get("request_shape") or {}
    window, max_tokens = int(shape["context_window"]), int(shape["max_tokens"])
    sent = None
    if not scaled:
        v = R.verify(run, rebuilt=True)
        assert v["exact"] == v["requests"] == v["recorded"] and all(r["dumped"] for r in v["rows"]), name
        with open(os.path.join(run, "pi", "request-bodies", "index.jsonl")) as f:
            sent = [json.loads(line)["sha256"] for line in f]
        assert len(sent) == v["requests"], name
    views = R.vnext_views(run, messages, first, "scaled" if scaled else "recorded")
    used = copy.deepcopy(rest)
    for v in views:                                # the count vNext's request would have had, as dr_vnext.js reads it
        if "usage" in v and v["n_context"] < len(used) and used[v["n_context"]].get("role") == "assistant":
            reply = used[v["n_context"]]
            reply["usage"] = {"input": v["usage"]["used"], "output": (reply.get("usage") or {}).get("output") or 0,
                              "cacheRead": 0, "cacheWrite": 0}
    trimmed = [trim_message(m) for m in used]
    again = ora_views(archive, CV, trimmed, [v["n_context"] for v in views], first, window, max_tokens)
    same_decisions(name, views, again, used, trimmed)
    source = {"run": name, "usage": "scaled" if scaled else "recorded", "requests": len(views)}
    return fixture(name, source, trimmed, again, window, max_tokens, fixed_bytes(archive, first), sent)


# ------------------------------------------------------------------------------------------------ synthetic sessions
def png(name: str, w: int = 640, h: int = 480) -> dict:
    data = base64.b64encode(PNG_SIG + b"\x00\x00\x00\x0dIHDR" + w.to_bytes(4, "big") + h.to_bytes(4, "big")
                            + hashlib.sha256(name.encode()).digest()[:8]).decode()
    return {"type": "image", "data": data, "mimeType": "image/png"}


def jpeg(name: str, w: int, h: int) -> dict:
    head = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"   # APP0, then the frame header
    data = base64.b64encode(head + b"\xff\xc0\x00\x11\x08" + h.to_bytes(2, "big") + w.to_bytes(2, "big")
                            + b"\x03\x01\x22\x00" + hashlib.sha256(name.encode()).digest()[:16]).decode()
    return {"type": "image", "data": data, "mimeType": "image/jpeg"}


class Session:
    """A Pi session as the `context` hook sees it, built exchange by exchange."""

    def __init__(self, first_user: dict):
        self.messages, self.t, self.calls = [first_user], 1796000000000, 0

    def _time(self):
        self.t += 1000
        return self.t

    def reply(self, calls=(), tokens=None, thinking="Plan: go on.", text=None, stop=None):
        content = [{"type": "thinking", "thinking": thinking, "thinkingSignature": "reasoning_content"}] \
            if thinking else []
        if text is not None:
            content.append({"type": "text", "text": text})
        ids = []
        for name, args in calls:
            self.calls += 1
            ids.append((f"call_{self.calls:03d}", name))
            content.append({"type": "toolCall", "id": ids[-1][0], "name": name, "arguments": args})
        m = {"role": "assistant", "content": content, "api": "openai-completions", "provider": "mock",
             "model": "mock-model", "stopReason": stop or ("toolUse" if calls else "stop"), "timestamp": self._time()}
        if tokens is not None:
            m["usage"] = {"input": tokens - 1000, "output": 40, "cacheRead": 1000, "cacheWrite": 0, "totalTokens": 0}
        self.messages.append(m)
        return ids

    def result(self, call, content, details=None, error=False):
        m = {"role": "toolResult", "toolCallId": call[0], "toolName": call[1], "content": content,
             "isError": error, "timestamp": self._time()}
        if details is not None:
            m["details"] = details
        self.messages.append(m)

    def custom(self, custom_type, content, details=None):
        self.messages.append({"role": "custom", "customType": custom_type, "content": content, "display": True,
                              "details": details, "timestamp": self._time()})


def T(text: str) -> dict:
    return {"type": "text", "text": text}


REPORT = "ora-async-pi.report"
BIG = "line of a long command output: 0123456789 abcdefghij\n" * 400           # 22,000 bytes


def mixed_session() -> list:
    """31 exchanges. Exchange n is the n-th reply; its count is read at boundary n + 1 (the request after it)."""
    s = Session({"role": "user", "content": [T('Do the task.\n[views] ["views/u0.png"]'), png("u0")],
                 "timestamp": 1796000000000})
    low, high = 50000, 130000
    # 1: a large plain result; the operator's report with an image (never aged)
    c = s.reply([("bash", {"command": "python long.py", "timeout": 600})], low)
    s.result(c[0], [T(BIG)])
    s.custom(REPORT, [T("[operator] look at this"), png("op")],
             {"ora_async_pi": {"id": "r1", "source": "operator", "phase": "turn_end", "images": ["/tmp/op.png"]}})
    # 2: two calls: a large JSON result (status fields, an error object, Python's floats), a read image
    c = s.reply([("bash", {"command": "python check.py"}), ("read", {"path": "views/a.png"})], low)
    err = {"ok": False, "status": 1.0, "exit_code": 2, "actions_executed": 3, "success": 1e-07,
           "observation_id": 12345678901234567890, "views": ["a.png", "b.png"],
           "view_dimensions": {"w": 640.0, "h": 4.5e16, "z": -0.0}, "error": {"code": "E_BAD", "message": "no " * 200},
           "output": BIG, "extra": "dropped"}
    s.result(c[0], [T(json.dumps(err))])
    s.result(c[1], [T("Read image file [image/png]"), png("a")])
    # 3: attached views (a PNG and a JPEG), the text over the limit in two blocks
    c = s.reply([("bash", {"command": "python show.py # 中文 ünïcode"})], low)
    s.result(c[0], [T(BIG[:9000] + '[views] ["views/b.png", "views/monitor-c.png"]\n'),
                    T("[views attached: 2 images below, in the order listed]"), png("b"), jpeg("monitor-c", 320, 240)],
             {"ora_async_pi": {"images": ["views/b.png", "views/monitor-c.png"]}})
    # 4: a reply cut off by the output limit (its reasoning is withheld), the harness's note after it
    s.reply([], low, thinking="a long thought " * 300, text="I was cut off", stop="length")
    s.custom("ora-async-pi.length", [T("[harness] Your reply hit the output token limit.")], {"x": 1})
    # 5: a large non-ASCII result; an action report with an image
    c = s.reply([("bash", {"command": "cat notes.txt"})], low)
    s.result(c[0], [T("中文的输出，带表情 🤖🦾 " * 400)])
    s.custom(REPORT, [T("[action 1] done"), png("d", 1280, 960)],
             {"ora_async_pi": {"id": "r2", "source": "action", "phase": "turn_end", "images": ["/tmp/d.png"]}})
    # 6: a large JSON error result (ok false, a traceback in its output, NaN)
    c = s.reply([("bash", {"command": "python fail.py"})], low)
    trace = BIG + "Traceback (most recent call last):\n  File \"x\", line 1\nValueError: " + "é" * 400 + "\n"
    s.result(c[0], [T(json.dumps({"ok": False, "output": trace, "status": "failed", "nan": float("nan")}))],
             error=True)
    # 7-12: small results and three images; aged at boundary 19 they would save too little
    c = s.reply([("bash", {"command": "echo"})], low)                                     # 7
    s.result(c[0], [T(OMITTED), png("e")])
    c = s.reply([("bash", {"command": "echo ok"})], low)                                  # 8
    s.result(c[0], [T("ok")])
    c = s.reply([("read", {"path": "views/f.png"})], low)                                 # 9
    s.result(c[0], [T("Read image file [image/png]"), png("f", 8, 8)])
    c = s.reply([("bash", {"command": "echo small"})], low)                               # 10
    s.result(c[0], [T("small")])
    s.custom("x.note", [T('a note\n[views] ["views/g.png"]'), png("g", 8, 8)], None)
    s.custom("x.plain", "a plain string note", None)
    c = s.reply([("bash", {"command": "echo 11"})], low)                                  # 11
    s.result(c[0], [T("small 11")])
    c = s.reply([("bash", {"command": "echo 12"})], high)                                 # 12: 1-6 age at 13
    s.result(c[0], [T("small 12")])
    # 13: a large result again; 14: two small blocks
    c = s.reply([("bash", {"command": "echo 13"})], high)
    s.result(c[0], [T(BIG + BIG[:8000])])
    c = s.reply([("bash", {"command": "echo 14"})], high)
    s.result(c[0], [T("small 14"), T("second block")])
    for n in range(15, 19):                                                               # 18: 7-12 too little
        c = s.reply([("bash", {"command": f"echo {n}"})], high)
        s.result(c[0], [T(f"small {n}")])
    c = s.reply([("bash", {"command": "echo 19"})], 95000)                                # 19: under the threshold
    s.result(c[0], [T("small 19")])
    c = s.reply([("bash", {"command": "echo 20"})], 140000)                               # 20: 7-14 age at 21
    s.result(c[0], [T("small 20")])
    # 21: a large JSON result with an error string; 15-20 alone change nothing (boundary 27)
    c = s.reply([("bash", {"command": "echo 21"})], high)
    s.result(c[0], [T(json.dumps({"error": "🤖" * 350, "ok": True, "summary": "x"}) + " " * 9000)])
    for n in range(22, 30):                                                               # 27: no usage
        c = s.reply([("bash", {"command": f"echo {n}"})], None if n == 27 else high)
        s.result(c[0], [T(f"small {n}")])
    s.reply([], high, text="done")                                                        # 30
    return s.messages


def window_session(counts: list, window_images=True) -> list:
    """One read of an image and a large result per exchange, then the counts given, one per reply."""
    s = Session({"role": "user", "content": [T("Do the task.")], "timestamp": 1796000000000})
    for n, tokens in enumerate(counts):
        c = s.reply([("read", {"path": f"views/{n}.png"})], tokens)
        s.result(c[0], [T(f"Read image file {n} " + "y" * (9000 if n % 3 == 0 else 10)),
                        *([png(f"w{n}")] if window_images else [])])
    s.reply([], counts[-1], text="done")
    return s.messages


def synthetic() -> list:
    """(name, messages, context_window, max_tokens, fixed_bytes, note)."""
    cases = [("syn-mixed", mixed_session(), 1048576, 16384, 30000,
              "every source of images and results, the operator's report, a reply cut off, a refused and a void aging")]
    # 131,072 - 16,384 - 2,048 = 112,640 input tokens: aging at half of them, 56,320 (under 100,000)
    edge = [20000] * 11
    cases.append(("syn-window-below", window_session(edge + [56319, 30000, 30000]), 131072, 16384, 12000,
                  "a 128k window: counts one under half the hard limit never age"))
    cases.append(("syn-window-at", window_session(edge + [56320, 30000, 30000]), 131072, 16384, 12000,
                  "a 128k window: a count at half the hard limit ages exchanges 1-6"))
    cases.append(("syn-no-images", window_session([1000] * 5 + [120000] * 11, False), 1048576, 16384, 2,
                  "no images, no system prompt or tools: only the large results age"))
    return cases


def first_request(fixed: int) -> dict:
    """A request body whose system prompt and tools are `fixed` bytes (2 at least: no tools are "[]")."""
    if fixed == 2:
        return {"messages": []}
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]
    return {"messages": [{"role": "system", "content": "s" * (fixed - utf8(json.dumps(tools, separators=(",", ":"))))}],
            "tools": tools}


# ------------------------------------------------------------------------------------------------ main
def write(case: dict) -> int:
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{case['name']}.json.gz")
    data = json.dumps(case, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "surrogatepass")
    with open(path, "wb") as f:
        with gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0) as g:
            g.write(data)
    return os.path.getsize(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(os.environ.get("ROBOT_HOME", os.path.expanduser("~/robot-cell")),
                                                   "agent-runs"))
    ap.add_argument("--only", nargs="*", help="these cases only")
    a = ap.parse_args()
    archive, CV, R = archive_modules()
    total = 0
    for name in VNEXT_RUNS + SCALED_RUNS:
        if a.only and name not in a.only:
            continue
        case = run_case(archive, CV, R, os.path.join(a.runs, name), scaled=name in SCALED_RUNS)
        size = write(case)
        total += size
        ages = [(k, r["event"]["aged"]) for k, r in enumerate(case["requests"]) if "event" in r]
        print(f"{name}: {len(case['requests'])} requests, {len(case['changed'])} changed messages, ages {ages}, "
              f"{size} bytes")
    for name, messages, window, max_tokens, fixed, note in synthetic():
        if a.only and name not in a.only:
            continue
        first = first_request(fixed)
        assert fixed_bytes(archive, first) == fixed, (name, fixed_bytes(archive, first))
        requests = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        views = ora_views(archive, CV, messages, requests, first, window, max_tokens)
        case = fixture(name, {"synthetic": note}, messages, views, window, max_tokens, fixed)
        size = write(case)
        total += size
        ages = [(k, r["event"]["aged"]) for k, r in enumerate(case["requests"]) if "event" in r]
        print(f"{name}: {len(case['requests'])} requests, {len(case['changed'])} changed messages, ages {ages}, "
              f"{size} bytes")
    print(f"total {total} bytes")


if __name__ == "__main__":
    main()
