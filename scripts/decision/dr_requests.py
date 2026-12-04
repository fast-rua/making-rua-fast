"""The model requests of a recorded Pi run, rebuilt byte for byte (scripts/decision_replay.py).

A Pi run (scripts/agent_run_real.py --agent pi) keeps the first request's body (pi/first-request.json), Pi's whole
session (pi/session.jsonl: every message as the agent held it, images inline as base64) and one line per request in
the model proxy's log (pi/requests.jsonl: messages, images, req_bytes; not the body). Request k is the k-th assistant
message's request: every session message before it, as Pi turned them into a request body:

  1. scripts/agent/pi_context.js's image retention (Retention, below: the same code in Python), applied on Pi's
     `context` event to the agent's messages before every request, with its state carried from request to request;
  2. Pi 1.3.0's convertToLlm (pi-coding-agent core/messages.js: a custom message becomes a user message);
  3. pi-ai's transformMessages and convertMessages for openai-completions (api/transform-messages.js,
     api/openai-completions.js), with the compat this provider resolves to (models.json: no developer role, no store,
     max_tokens, reasoning_effort; a loopback base URL: thinking format "openai", no reasoning_content on assistant
     messages that had none, tool results without names);
  4. the first request's other fields (model, stream, stream_options, max_tokens, tools, reasoning_effort,
     temperature), which do not change within a run, and JSON.stringify's serialisation (js_dumps).

Images are taken from the session, which holds each one as it was sent; an image the retention replaced is the line
naming its file, as in the request. A run recorded with --dump-requests has its bodies saved (pi/request-bodies/);
those are read instead (dumped_body).

A run made with --context vnext (meta.json pi.context.setting) had scripts/agent/pi_context_vnext.js in step 1's
place: ORA's Context vNext, which ages older exchanges. Its requests are rebuilt by that extension's own view, run by
Node over the session (scripts/decision/dr_vnext.js, ORA's files from the pinned checkout, checked as for the
sandbox: scripts/context_vnext.py), with the run's own usage. Either setting can rebuild either run (rebuild's
`context`): a run rebuilt in the other setting is what that setting would have sent at the same session, the replies
being the run's; vnext then reads each reply's input tokens scaled to its own request (dr_vnext.js "scaled").

verify() compares every rebuilt request with the proxy's log: message count, image count, bytes, and the proxy's
message-prefix count (same_messages: how many leading messages equal the previous request's, by hash). Standard
library only (and Node for vnext).
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from decimal import Decimal

REPORT = "ora-async-pi.report"                    # pi_reports.js CUSTOM_TYPE
HERE = os.path.dirname(os.path.abspath(__file__))
VNEXT_JS = os.path.join(HERE, "dr_vnext.js")
SETTINGS = ("baseline", "vnext")                  # pi_context.js, pi_context_vnext.js (agent_run_real.py --context)
REASONING_FIELDS = ("reasoning", "reasoning_content", "reasoning_text")
TOOL_IMAGES_NOTE = "Attached image(s) from tool result:"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp")
_SURROGATE = re.compile(r"[\ud800-\udbff](?![\udc00-\udfff])|(?<![\ud800-\udbff])[\udc00-\udfff]")
_VIEWS = re.compile(r"^\s*\[views\] (\[.*\])\s*$")


# ------------------------------------------------------------------------------------------------ JSON as JS writes it
def _js_number(x) -> str:
    """Number.prototype.toString for a finite double (JSON.stringify's numbers); NaN and infinities are null."""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if math.isnan(x) or math.isinf(x):
        return "null"
    if x == int(x) and abs(x) < 1e21:
        return str(int(x))
    r = repr(x)
    if "e" not in r:
        return r
    mant, exp = r.split("e")
    e = int(exp)
    if -7 < e < 21:
        return format(Decimal(r), "f")
    return f"{mant}e{'+' if e > 0 else '-'}{abs(e)}"


def js_dumps(o) -> str:
    """JSON.stringify(o) for JSON-shaped data (no spaces, non-ASCII as is, insertion order)."""
    if o is None:
        return "null"
    if isinstance(o, (bool, int, float)):
        return _js_number(o)
    if isinstance(o, str):
        return json.dumps(o, ensure_ascii=False)
    if isinstance(o, list):
        return "[" + ",".join(js_dumps(v) for v in o) + "]"
    if isinstance(o, dict):
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + js_dumps(v) for k, v in o.items()) + "}"
    raise TypeError(f"not JSON: {type(o).__name__}")


def body_bytes(body: dict) -> bytes:
    return js_dumps(body).encode("utf-8")


def sanitize(text: str) -> str:
    """pi-ai's sanitizeSurrogates: unpaired surrogates removed."""
    return _SURROGATE.sub("", text)


# ------------------------------------------------------------------------------------------------ the session
def _jsonl(path: str) -> list:
    out = []
    with open(path, errors="surrogatepass") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def agent_messages(run: str) -> list:
    """The agent's messages in session order, as Pi holds them: a message entry's message, a custom_message entry
    as a custom message (role "custom"). Pi's other entries (session, model and thinking-level changes) are none."""
    out = []
    for e in _jsonl(os.path.join(run, "pi", "session.jsonl")):
        if e.get("type") == "message" and isinstance(e.get("message"), dict):
            out.append(e["message"])
        elif e.get("type") == "custom_message":
            out.append({"role": "custom", "customType": e.get("customType"), "content": e.get("content"),
                        "display": e.get("display"), "details": e.get("details"), "timestamp": e.get("timestamp")})
    return out


def assistant_indices(messages: list) -> list:
    """The index of each assistant message: request k is built from messages[:assistant_indices[k]]."""
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


def chat_records(run: str) -> list:
    """The model proxy's chat-completion requests (pi/requests.jsonl), in order."""
    return [e for e in _jsonl(os.path.join(run, "pi", "requests.jsonl"))
            if e.get("path") == "/v1/chat/completions" and not e.get("empty")]


def first_request(run: str) -> dict:
    with open(os.path.join(run, "pi", "first-request.json"), "rb") as f:
        return json.loads(f.read())


def _meta_pi(run: str) -> dict:
    try:
        with open(os.path.join(run, "meta.json")) as f:
            return json.load(f).get("pi") or {}
    except (OSError, ValueError):
        return {}


def context_setting(run: str) -> str:
    """The run's context setting (meta.json pi.context.setting): "baseline" (pi_context.js) or "vnext"."""
    setting = (_meta_pi(run).get("context") or {}).get("setting") or "baseline"
    if setting not in SETTINGS:
        raise ValueError(f"{run}: context setting {setting!r} is not one of {SETTINGS}")
    return setting


def retention_settings(run: str) -> tuple:
    """(prune_after, keep, keep_monitor) the run's pi_context.js had (meta.json pi.images; else its defaults)."""
    try:
        with open(os.path.join(run, "meta.json")) as f:
            im = (json.load(f).get("pi") or {}).get("images") or {}
    except (OSError, ValueError):
        im = {}
    return int(im.get("prune_after", 20)), int(im.get("keep", 4)), int(im.get("keep_monitor", 1))


# ------------------------------------------------------------------------------------------------ pi_context.js
def _texts(content) -> str:
    return "\n".join(c["text"] for c in (content if isinstance(content, list) else [])
                     if isinstance(c, dict) and c.get("type") == "text" and isinstance(c.get("text"), str))


def views_paths(text) -> list:
    """The files a message's `[views] [...]` lines name, in order (pi_context.js viewsPaths)."""
    out = []
    for line in str(text or "").split("\n"):
        m = _VIEWS.match(line)
        if not m:
            continue
        try:
            items = json.loads(m.group(1))
        except ValueError:
            continue
        if isinstance(items, list):
            out += [x if isinstance(x, str) else js_dumps(x) for x in items]
    return out


def image_slots(messages: list) -> list:
    """Every image of the messages, in order: {i, j, path, monitor} (pi_context.js imageSlots)."""
    call_path = {}
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("content"), list):
            for c in m["content"]:
                if isinstance(c, dict) and c.get("type") == "toolCall":
                    p = (c.get("arguments") or {}).get("path") if isinstance(c.get("arguments"), dict) else None
                    call_path[c.get("id")] = p if isinstance(p, str) else None
    slots = []
    for i, m in enumerate(messages):
        if not isinstance(m.get("content"), list) or m.get("role") not in ("user", "custom", "toolResult"):
            continue
        js = [j for j, c in enumerate(m["content"]) if isinstance(c, dict) and c.get("type") == "image"]
        if not js:
            continue
        details = ((m.get("details") or {}).get("ora_async_pi") or {}) if isinstance(m.get("details"), dict) else {}
        attached = details.get("images") if m["role"] == "toolResult" and isinstance(details.get("images"), list) \
            else None
        if attached is not None:                  # pi_views.js: the result's last images are the attached files
            first = len(js) - len(attached)
            paths = [call_path.get(m.get("toolCallId")) if n < first else attached[n - first] for n in range(len(js))]
        elif m["role"] == "toolResult":
            paths = [call_path.get(m.get("toolCallId"))] * len(js)
        elif m["role"] == "custom" and m.get("customType") == REPORT and isinstance(details.get("images"), list):
            paths = details["images"]
        else:
            paths = views_paths(_texts(m["content"]))
        for n, j in enumerate(js):
            p = paths[n] if n < len(paths) and isinstance(paths[n], str) else None
            slots.append({"i": i, "j": j, "path": p, "monitor": bool(p and os.path.basename(p).startswith("monitor"))})
    return slots


class Retention:
    """pi_context.js's Retention: images replaced in batches, the state carried across requests."""

    def __init__(self, prune_after: int = 20, keep: int = 4, keep_monitor: int = 1):
        self.prune_after, self.keep, self.keep_monitor = prune_after, keep, keep_monitor
        self.cutoff, self.removed, self.prunes = 0, set(), 0

    def apply(self, messages: list) -> dict:
        slots = image_slots(messages)
        if len(slots) < self.cutoff:                  # not this session's continuation: start over
            self.cutoff, self.removed = 0, set()
        prune = None
        if self.prune_after > 0 and len(slots) - self.cutoff >= self.prune_after:
            budget, kept = {"other": self.keep, "monitor": self.keep_monitor}, set()
            for n in range(len(slots) - 1, -1, -1):
                kind = "monitor" if slots[n]["monitor"] else "other"
                if budget[kind] > 0:
                    budget[kind] -= 1
                    kept.add(n)
            before = len(self.removed)
            self.removed = {n for n in range(len(slots)) if n not in kept}
            self.cutoff = len(slots)
            self.prunes += 1
            prune = {"n": self.prunes, "images": len(slots), "removed": len(self.removed),
                     "newly_removed": len(self.removed) - before, "kept": len(kept)}
        out, copied = list(messages), set()
        for n in self.removed:
            if n >= len(slots):
                continue
            s = slots[n]
            if s["i"] not in copied:
                out[s["i"]] = {**out[s["i"]], "content": list(out[s["i"]]["content"])}
                copied.add(s["i"])
            out[s["i"]]["content"][s["j"]] = {"type": "text", "text": f"[image removed from the history: {s['path']}]"
                                              if s["path"] else "[image removed from the history]"}
        removed = sum(1 for n in self.removed if n < len(slots))
        return {"messages": out, "kept": len(slots) - removed, "removed": removed, "prune": prune}


# ------------------------------------------------------------------------------------------------ pi_context_vnext.js
def vnext_views(run: str, messages: list, first: dict, usage: str) -> list:
    """For every request of the run, pi_context_vnext.js's view of the session (dr_vnext.js; its module docstring):
    [{k, n_context, record, out, usage?}]. messages: agent_messages(run); usage: "recorded" or "scaled"."""
    sys.path.insert(0, os.path.dirname(HERE))
    import context_vnext                          # scripts/context_vnext.py: ORA's files, checked
    root = context_vnext.root()
    context_vnext.ora_files(root)
    shape = _meta_pi(run).get("request_shape") or {}
    lead = 0
    while lead < len(messages) and messages[lead].get("role") == "system":
        lead += 1
    if any(m.get("role") == "system" for m in messages[lead:]):
        raise ValueError(f"{run}: a system message after the first message")
    node = shutil.which("node") or "/usr/bin/node"
    request = {"ora_root": root, "scheme": os.path.join(root, context_vnext.SCHEME),
               "context_window": int(shape.get("context_window") or 1048576),
               "max_tokens": int(shape.get("max_tokens") or first.get("max_tokens") or 16384),
               "messages": messages[lead:], "requests": [i - lead for i in assistant_indices(messages)],
               "first_request": first, "usage": usage, "retention": list(retention_settings(run))}
    p = subprocess.run([node, VNEXT_JS], input=json.dumps(request).encode(), capture_output=True, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"dr_vnext.js failed: {p.stderr.decode(errors='replace')[-2000:]}")
    return [json.loads(line) for line in p.stdout.decode().splitlines() if line.strip()]


def vnext_messages(view: dict, messages: list) -> list:
    """The messages a request of vnext_views sends, Pi's system message first, images put back from the session."""
    lead = [m for m in messages if m.get("role") == "system"][:1]
    rest = [m for m in messages if m.get("role") != "system"]
    out = []
    for entry in view["out"]:
        if isinstance(entry, int):
            out.append(rest[entry])
            continue
        m, o = entry["m"], entry["o"]
        if isinstance(m.get("content"), list) and o is not None:
            src = rest[o]["content"]
            m = {**m, "content": [src[b["ref"]] if isinstance(b, dict) and b.get("type") == "image" and "ref" in b
                                  else b for b in m["content"]]}
        out.append(m)
    return lead + out


# ------------------------------------------------------------------------------------------------ Pi's conversion
def convert_to_llm(messages: list) -> list:
    """pi-coding-agent's convertToLlm, for the roles a run has: a custom message becomes a user message."""
    out = []
    for m in messages:
        if m.get("role") == "custom":
            c = m.get("content")
            out.append({"role": "user", "content": [{"type": "text", "text": c}] if isinstance(c, str) else c})
        elif m.get("role") in ("system", "user", "assistant", "toolResult"):
            out.append(m)
    return out


def transform_messages(messages: list) -> list:
    """pi-ai's transformMessages for messages of the model the request is for: errored and aborted assistant messages
    dropped, empty unsigned thinking dropped, a synthetic error result for each tool call left without one."""
    result, pending, have = [], [], set()

    def close():
        nonlocal pending, have
        for tc in pending:
            if tc.get("id") not in have:
                result.append({"role": "toolResult", "toolCallId": tc.get("id"), "toolName": tc.get("name"),
                               "content": [{"type": "text", "text": "No result provided"}], "isError": True})
        pending, have = [], set()

    for m in messages:
        m = m if m.get("content") is not None else {**m, "content": []}
        role = m.get("role")
        if role == "assistant":
            close()
            if m.get("stopReason") in ("error", "aborted"):
                continue
            content = [b for b in m["content"] if not (b.get("type") == "thinking" and not b.get("redacted")
                                                       and not b.get("thinkingSignature")
                                                       and not str(b.get("thinking") or "").strip())]
            m = {**m, "content": content}
            calls = [b for b in content if b.get("type") == "toolCall"]
            if calls:
                pending, have = calls, set()
            result.append(m)
        elif role == "toolResult":
            have.add(m.get("toolCallId"))
            result.append(m)
        elif role == "user":
            close()
            result.append(m)
        else:
            result.append(m)
    close()
    return result


def _image_url(block: dict) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:{block.get('mimeType')};base64,{block.get('data')}"}}


def _assistant(m: dict) -> dict | None:
    msg = {"role": "assistant", "content": None}
    text = "".join(sanitize(b["text"]) for b in m["content"]
                   if b.get("type") == "text" and isinstance(b.get("text"), str) and b["text"].strip())
    thinking = [b for b in m["content"] if b.get("type") == "thinking" and str(b.get("thinking") or "").strip()]
    calls = [b for b in m["content"] if b.get("type") == "toolCall"]
    if text:
        msg["content"] = text
    if thinking:
        sig = thinking[0].get("thinkingSignature")
        if sig in REASONING_FIELDS:
            msg[sig] = "\n".join(b["thinking"] for b in thinking)
    if calls:
        msg["tool_calls"] = [{"id": c.get("id"), "type": "function",
                              "function": {"name": c.get("name"), "arguments": js_dumps(c.get("arguments"))}}
                             for c in calls]
    if msg["content"] is None and not calls:
        return None
    return msg


def convert_messages(messages: list, system_text: str) -> list:
    """pi-ai's convertMessages (openai-completions) with this provider's compat; system_text: the system message's
    text as the first request carries it (Pi renders it from the session's system message's sections)."""
    msgs = transform_messages(messages)
    out, i = [], 0
    while i < len(msgs):
        m, role = msgs[i], msgs[i].get("role")
        if role == "system":
            if i == 0 and system_text:
                out.append({"role": "system", "content": sanitize(system_text)})
        elif role == "user":
            if isinstance(m["content"], str):
                out.append({"role": "user", "content": sanitize(m["content"])})
            else:
                parts = [{"type": "text", "text": sanitize(c["text"])} if c.get("type") == "text" else _image_url(c)
                         for c in m["content"] if c.get("type") != "text" or len(c.get("text") or "") > 0]
                if parts:
                    out.append({"role": "user", "content": parts})
        elif role == "assistant":
            a = _assistant(m)
            if a is not None:
                out.append(a)
        elif role == "toolResult":
            images = []
            while i < len(msgs) and msgs[i].get("role") == "toolResult":
                t = msgs[i]
                text = "\n".join(b["text"] for b in t["content"] if b.get("type") == "text")
                has = any(b.get("type") == "image" for b in t["content"])
                out.append({"role": "tool", "content": sanitize(text or ("(see attached image)" if has else
                                                                         "(no tool output)")),
                            "tool_call_id": t.get("toolCallId")})
                images += [_image_url(b) for b in t["content"] if b.get("type") == "image"]
                i += 1
            if images:
                out.append({"role": "user", "content": [{"type": "text", "text": TOOL_IMAGES_NOTE}, *images]})
            continue
        i += 1
    return out


# ------------------------------------------------------------------------------------------------ the requests
def image_count(body: dict) -> int:
    return sum(1 for m in body.get("messages") or [] if isinstance(m.get("content"), list)
               for c in m["content"] if isinstance(c, dict) and c.get("type") == "image_url")


def message_hashes(body: dict) -> list:
    """The model proxy's per-message hashes (scripts/agent_run.py ModelProxy._describe)."""
    return [hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest() for m in body.get("messages") or []]


def rebuild(run: str, only: set | None = None, context: str | None = None, dumped: bool = True):
    """Yield (k, body or None, info) for every request k of the run, in order; body only for k in `only` (all when
    None). context: the setting to rebuild in (SETTINGS; default the run's own). The retention runs over every request,
    as Pi's did. info: the agent messages it was built from (n_context), images kept and removed, the cutoff's move if
    this request made one (baseline), the extension's record (vnext: context, and usage when scaled), and (raw) the
    body's bytes as the model proxy saved them when the run has them (--dump-requests) and is rebuilt in its own
    setting with `dumped`, which are then used instead of a rebuilt body."""
    first = first_request(run)
    system = next((m.get("content") for m in first.get("messages") or [] if m.get("role") == "system"), "")
    messages = agent_messages(run)
    own = context_setting(run)
    context = context or own
    if context not in SETTINGS:
        raise ValueError(f"context {context!r} is not one of {SETTINGS}")
    retention = Retention(*retention_settings(run)) if context == "baseline" else None
    views = vnext_views(run, messages, first, "recorded" if own == "vnext" else "scaled") \
        if context == "vnext" else None
    for k, i in enumerate(assistant_indices(messages)):
        if retention is not None:
            r = retention.apply(messages[:i])
            msgs = r["messages"]
            info = {"n_context": i, "images_kept": r["kept"], "images_removed": r["removed"], "prune": r["prune"]}
        else:
            v = views[k]
            msgs = vnext_messages(v, messages[:i])
            info = {"n_context": i, "images_kept": v["record"]["images_kept"],
                    "images_removed": v["record"]["images_removed"], "prune": None,
                    "context": v["record"]["context"], **({"usage": v["usage"]} if "usage" in v else {})}
        body = None
        if only is None or k in only:
            raw = dumped_body(run, k) if dumped and context == own else None
            if raw is not None:                       # saved as sent (--dump-requests): no reconstruction
                body, info["raw"] = json.loads(raw), raw
            else:
                body = dict(first)
                body["messages"] = convert_messages(convert_to_llm(msgs), system)
        yield k, body, info


def dumped_body(run: str, k: int) -> bytes | None:
    """Request k's body as the model proxy saved it (--dump-requests: pi/request-bodies/), images put back; None when
    the run has none for k."""
    d = os.path.join(run, "pi", "request-bodies")
    path = os.path.join(d, f"{k:05d}.json.gz")
    if not os.path.exists(path):
        return None
    with gzip.open(path, "rb") as f:
        raw = f.read()

    def put_back(m):
        mime, digest = m.group(1).decode(), m.group(2).decode()
        img = os.path.join(d, "images", digest)
        if os.path.exists(img + ".b64"):
            with open(img + ".b64", "rb") as f:
                data = f.read()
        else:
            with open(img + ".bin", "rb") as f:
                data = base64.b64encode(f.read())
        return b"data:" + mime.encode() + b";base64," + data

    return re.sub(rb"data:([A-Za-z0-9.+/-]+);sha256,([0-9a-f]{64})", put_back, raw)


def verify(run: str, rebuilt: bool = False) -> dict:
    """Every rebuilt request against the proxy's log: {requests, recorded, exact, rows: [...]}. A row is exact when
    message count, image count, bytes and the message-prefix count all match; the first request is also compared byte
    for byte with pi/first-request.json. rebuilt: every body is rebuilt from the session even where the run saved it
    (--dump-requests), and a saved body must then equal the rebuilt one byte for byte (row "dumped": True, False, or
    None where none was saved)."""
    recs = chat_records(run)
    rows, exact, previous = [], 0, []
    with open(os.path.join(run, "pi", "first-request.json"), "rb") as f:
        first_raw = f.read()
    for k, body, info in rebuild(run, dumped=not rebuilt):
        raw = body_bytes(body)
        if info.get("raw") is not None and raw != info["raw"]:
            raise AssertionError(f"request {k}: the saved body does not serialise back to itself")
        saved = dumped_body(run, k) if rebuilt else None
        hashes = message_hashes(body)
        same = next((n for n, (x, y) in enumerate(zip(previous, hashes)) if x != y), min(len(previous), len(hashes)))
        previous = hashes or previous
        rec = recs[k] if k < len(recs) else {}
        row = {"k": k, "messages": len(body["messages"]), "images": image_count(body), "bytes": len(raw),
               "same_messages": same, "rec_messages": rec.get("messages"), "rec_images": rec.get("images"),
               "rec_bytes": rec.get("req_bytes"), "rec_same_messages": rec.get("same_messages"),
               "status": rec.get("status"), "prune": info["prune"],
               "dumped": None if saved is None else saved == raw}
        row["exact"] = bool(rec) and (row["messages"], row["images"], row["bytes"], row["same_messages"]) == \
            (rec.get("messages"), rec.get("images"), rec.get("req_bytes"), rec.get("same_messages")) \
            and row["dumped"] is not False
        if k == 0:
            row["exact"] = row["exact"] and raw == first_raw
        exact += row["exact"]
        rows.append(row)
    return {"run": os.path.basename(os.path.normpath(run)), "requests": len(rows), "recorded": len(recs),
            "exact": exact, "rows": rows}
