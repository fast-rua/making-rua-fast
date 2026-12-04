"""Where an episode's time went: profile.json and a short summary for a real-cell agent run (read-only).

    python scripts/profile_run.py ~/robot-cell/agent-runs/towel-fold-11 [...]
    python scripts/profile_run.py --table [--json rows.json] RUN [RUN ...]     # + the comparison's table

profile.json's "reported" holds the fields a comparison reports (docs/SPEC.md section 2), for Codex and Pi runs
alike: the task's wall time (the agent's start to its r.finish(); the episode's wall time and its linger apart), the
arms' moving share over it, the kernel's actions (queued ahead, the gaps between them), the model calls' latency
(first token and total, median and p90), the push's delivery, whether a budget or the time cut the episode, and
verdict.json as it is ("the comparison's fields" below says where each comes from). --table prints them as one line
per run and the medians per arm.

From the run's Codex rollouts (every thread, pruned ones too), the app-server's event stream and robotd's request
log: each model response (its request to its last item), what its tool calls were for, the robot motion during each,
images viewed, prunes. robotd's requests.jsonl stamps a request when its reply is written: it ran over
[wall - dur_s, wall]. The split of model time is an estimate: decode at DECODE_TOK_S, the rest is waiting for the
first token (upload, queue, prefill, the images in the context). DECODE_TOK_S was measured on 2026-11-07 for
GPT-6 Astra on the ultrafast tier; set it for your model.
"""
from __future__ import annotations

import collections
import glob
import json
import os
import re
import sys
from datetime import datetime

DECODE_TOK_S = 282.0


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _rollouts(run: str) -> list:
    return sorted(glob.glob(os.path.join(run, "codex", "home", "sessions", "**", "rollout-*.jsonl"), recursive=True),
                  key=os.path.getmtime)


def _motions(run: str, t0: float, t1: float) -> list:
    out = []
    p = os.path.join(run, "robotd", "requests.jsonl")
    if not os.path.exists(p):
        return out
    for line in open(p, errors="replace"):
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if (e.get("req") or {}).get("op") == "command" and t0 - 60 <= e.get("wall", 0) <= t1 + 60:
            out.append((e["wall"] - (e.get("dur_s") or 0.0), e["wall"]))
    out.sort()
    merged = []
    for a, b in out:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def _overlap(M, a, b) -> float:
    return sum(max(0.0, min(b, y) - max(a, x)) for x, y in M)


def _kind(calls: list) -> str:
    txt = " ".join(c["input"] for c in calls)
    used = set()
    for c in calls:
        used |= set(re.findall(r"tools\.(\w+)", c["input"])) if c["type"] == "custom_tool_call" else {c["name"]}
    if used and used <= {"view_image"}:
        return "view images only"
    if used and used <= {"write_stdin", "wait"}:
        return "wait on a running command"
    if re.search(r"\.move\(|\.gripper\(|move_at\(|robot run", txt):
        return "move the robot"
    if re.search(r"capture\(|review\(|\.cameras\(|Overlay|View3D|viz\.show|show_cameras|marks\(", txt):
        return "capture or render views"
    if re.search(r"point\(|frames\.pkl|\.ik\(|reachable\(|dry_run", txt):
        return "look up 3D points or IK"
    if re.search(r"\.state\(\)|status\.json", txt):
        return "read robot state"
    if re.search(r"\b(cat|sed|grep|rg|head|tail|ls|find|wc)\b", txt) and "python" not in txt:
        return "read files"
    return "other"


def profile(run: str) -> dict:
    meta = json.load(open(os.path.join(run, "meta.json")))
    responses, calls_by_id = [], {}
    for path in _rollouts(run):
        lines = [json.loads(l) for l in open(path, errors="replace") if l.strip()]
        started = False
        cur, pending_in, last_done = None, None, None
        for e in lines:
            p, t = e.get("payload") or {}, _ts(e["timestamp"]) if e.get("timestamp") else None
            typ = p.get("type")
            if e.get("type") == "event_msg" and typ == "task_started":
                started, last_done = True, t
                continue
            if not started:                       # the opening context, and a pruned thread's injected history
                continue
            if e.get("type") == "response_item" and typ in ("custom_tool_call_output", "function_call_output"):
                c = calls_by_id.get(p.get("call_id"))
                if c is not None:
                    c["t_out"] = t
                    o = p.get("output")
                    c["images"] = sum(1 for x in o if isinstance(x, dict) and x.get("type") == "input_image") \
                        if isinstance(o, list) else 0
                    c["error"] = bool(re.search(r"Traceback|Error\b|Exception|exit_code\":[1-9]",
                                                json.dumps(o)[:20000]))
                pending_in = max(pending_in or 0, t)
            elif e.get("type") == "response_item" and typ in ("custom_tool_call", "function_call", "reasoning") or \
                    (e.get("type") == "response_item" and typ == "message" and p.get("role") == "assistant"):
                if cur is None:
                    cur = {"t_req": max(x for x in (last_done, pending_in) if x is not None) if (last_done or pending_in)
                           else t, "items": [], "calls": []}
                cur["items"].append(t)
                if typ in ("custom_tool_call", "function_call"):
                    c = {"type": typ, "name": p.get("name"), "input": p.get("input") or p.get("arguments") or "",
                         "t_call": t, "resp": len(responses)}
                    calls_by_id[p.get("call_id")] = c
                    cur["calls"].append(c)
            elif e.get("type") == "event_msg" and typ == "token_count" and cur is not None:
                u = ((p.get("info") or {}).get("last_token_usage")) or {}
                cur.update(t_last=max(cur["items"]), out=u.get("output_tokens", 0),
                           reason=u.get("reasoning_output_tokens", 0), input=u.get("input_tokens", 0),
                           cached=u.get("cached_input_tokens", 0))
                responses.append(cur)
                cur, last_done, pending_in = None, t, None
    if not responses:                             # no Codex rollout: a Pi run's calls are in "reported"
        rep = reported(run, meta, responses)
        return {"run": os.path.basename(run), "reported": rep} if rep["model"]["calls"] else \
            {"run": os.path.basename(run), "error": "no model responses found", "reported": rep}
    t0 = min(r["t_req"] for r in responses)
    t1 = max(max(r["t_last"], *[c.get("t_out", 0) for c in r["calls"]] or [0]) for r in responses)
    M = _motions(run, t0, t1)
    kinds = collections.defaultdict(lambda: {"n": 0, "model_s": 0.0, "exposed_s": 0.0})
    model = first = decode = 0.0
    images = fixups = 0
    prev_err = False
    for r in responses:
        d = max(0.0, r["t_last"] - r["t_req"])
        dec = min(d, r["out"] / DECODE_TOK_S)
        model, decode, first = model + d, decode + dec, first + d - dec
        k = _kind(r["calls"]) if r["calls"] else "message only"
        exposed = d - _overlap(M, r["t_req"], r["t_last"])
        kinds[k]["n"] += 1
        kinds[k]["model_s"] += d
        kinds[k]["exposed_s"] += exposed
        if prev_err:
            fixups += 1
        prev_err = any(c.get("error") for c in r["calls"])
        images += sum(c.get("images", 0) for c in r["calls"])
    tools = [c for r in responses for c in r["calls"] if "t_out" in c]
    tool_s = sum(c["t_out"] - c["t_call"] for c in tools)
    wall = (meta.get("agent_wall_s") or (t1 - t0))
    moving = sum(b - a for a, b in M)
    moving_model = sum(_overlap(M, r["t_req"], r["t_last"]) for r in responses)
    out = {
        "run": os.path.basename(run), "wall_s": round(wall, 1), "responses": len(responses),
        "model_s": round(model, 1), "first_token_s_est": round(first, 1), "decode_s_est": round(decode, 1),
        "tool_s": round(tool_s, 1), "robot_moving_s": round(moving, 1),
        "robot_moving_while_model_s": round(moving_model, 1), "images_viewed": images,
        "round_trips_after_errors": fixups,
        "median_step_s": round(sorted(r["t_last"] - r["t_req"] for r in responses)[len(responses) // 2], 2),
        "by_kind": {k: {"n": v["n"], "model_s": round(v["model_s"], 1), "exposed_s": round(v["exposed_s"], 1)}
                    for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]["exposed_s"])},
        "output_tokens": sum(r["out"] for r in responses), "reasoning_tokens": sum(r["reason"] for r in responses),
        "context_tokens_median": sorted(r["input"] for r in responses)[len(responses) // 2],
        "threads": len(_rollouts(run)), "prunes": meta.get("codex_prunes") or [],
        "reasoning_summary": (meta.get("codex") or {}).get("reasoning_summary"),
    }
    out["reported"] = reported(run, meta, responses)
    return out


def summary(p: dict) -> str:
    if "error" in p or "responses" not in p:      # no Codex rollout (an error, or a Pi run): the reported fields
        head = f"{p['run']}: {p['error']}" if "error" in p else f"{p['run']}: {p['reported']['model']['source']}"
        return head + ("\n" + reported_line(p["reported"]) if p.get("reported") else "")
    lines = [f"{p['run']}: {p['wall_s']:.0f} s, {p['responses']} model round trips (median {p['median_step_s']} s), "
             f"model {p['model_s']:.0f} s (first token ~{p['first_token_s_est']:.0f}, decode ~{p['decode_s_est']:.0f}), "
             f"tools {p['tool_s']:.0f} s; robot moving {p['robot_moving_s']:.0f} s, "
             f"{p['robot_moving_while_model_s']:.0f} s of it while the model worked",
             f"  images viewed {p['images_viewed']}, threads {p['threads']}, prunes {len(p['prunes'])}, "
             f"context median {p['context_tokens_median'] / 1000:.0f}k tokens, summaries {p['reasoning_summary']}"]
    for k, v in p["by_kind"].items():
        lines.append(f"  {k:28s} {v['n']:4d} trips  {v['model_s']:6.0f} s model, {v['exposed_s']:6.0f} s with the "
                     "robot still")
    if p.get("reported"):
        lines.append(reported_line(p["reported"]))
    return "\n".join(lines)


# -------------------------------------------------------------------------------------------- the comparison's fields
# docs/SPEC.md section 2 ("Reported") and 3.5: profile.json's "reported", one run's fields; --table, a set of runs.
#
# Sources, all in the run directory, all optional (a field whose source is missing is null):
# - robotd's requests (robotd/requests.jsonl, the episode's slice; else robotd-sim/requests.jsonl from the episode's
#   offset): every `command` request ran over [wall - dur_s, wall] (wall clock; on the realtime sim robotd's clock
#   keeps pace with it). The actions' commands are those on the kernel's "kernel-actions" connections (their hello).
# - the kernel's journal (workspace/.robot/events/queue.jsonl, written when the push is on, robot/kernel.py _journal):
#   queued / started / ended / dropped / stop / flushed / look, with the wall clock; "ended" carries the action's own
#   t0, t1 and its command count.
# - the agent's model calls, from the first of these that is there (its name is the result's "source"):
#   "proxy": the model proxy's log, pi/requests.jsonl (scripts/agent_run.py ModelProxy): one line per HTTP request;
#     a chat completion's wall (its start), ttft_s (to the first content, reasoning or tool-call token of the
#     stream), dur_s and usage. A call is a chat completion with status 200; the others are counted as failed;
#   "pi-session": Pi's session (pi/**/*.jsonl whose first line is {"type": "session"}): every assistant message is
#     one call, `timestamp` (ms) its request's start and `durationMs` its total. The first token is not in it: it
#     comes from per-call timing records (started_unix_ms, first_token_unix_ms, ended_unix_ms: ORA's
#     ora.play-perf-call.v1 shape) or from Pi's RPC events stamped with the wall clock (a line {"wall", "in": event}
#     or the event with "wall"), when a message_update was kept; else it is null;
#   "codex-rollout": a Codex run's responses (profile() above), the first token estimated from DECODE_TOK_S.
# - the push's delivery log (meta.json "action_pushes"): per report, written (the kernel) and delivered (Codex: the
#   driver call; Pi: when it entered the session, pi_driver.py), and how (in_turn or new_turn).
# - meta.json (the arm, end_reason, the agent's start: agent_started_wall when it is there, else agent_started_utc,
#   whole seconds) and verdict.json (passed through as it is).
#
# The task's wall time (task_wall_s, docs/SPEC.md section 2) runs from the agent's start to its r.finish()
# (meta.json finished.wall, else verdict.json's): the episode goes on after it, waiting --linger-s for an operator
# message (episode_wall_s, linger_s). Without a finish it ends at the later of the last model reply's end and the
# last robot command's end ("end": "last_activity"), or, with neither, at the episode's end ("episode_end"). The arms'
# moving share is over the task's wall time.
JOURNAL = os.path.join("workspace", ".robot", "events", "queue.jsonl")
ACTIONS_CLIENT = "kernel-actions"                       # robot/kernel.py _action_robot's connection name
CONTENT_EVENTS = re.compile(r"^(text|thinking|toolcall)_(start|delta|end)$")   # a reply's first content (ORA's perf.ts)
CUT_TIME = {"wall_limit"}                               # meta.json end_reason: the episode's time ran out
SCHEMA = "ora-async-pi.profile-reported.v2"


def _jsonl(path: str) -> list:
    """A JSON-lines file's objects; unreadable lines and a missing file are skipped."""
    out = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if isinstance(d, dict):
                    out.append(d)
    except OSError:
        pass
    return out


def _pct(xs: list, q: float) -> float | None:
    """The q-th percentile (linear interpolation, as numpy's default), None for no values."""
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    i = int(k)
    return round(xs[i] + (xs[min(i + 1, len(xs) - 1)] - xs[i]) * (k - i), 3)


def _dist(xs: list) -> dict:
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "median": _pct(xs, 50), "p90": _pct(xs, 90)}


def _utc_s(s) -> float | None:
    try:
        return _ts(s) if s else None
    except (TypeError, ValueError):
        return None


def robot_requests(run: str, meta: dict | None = None) -> list:
    """robotd's requests for the episode: its slice (robotd/requests.jsonl, scripts/run_log.py), else robotd-sim's
    whole log from the episode's byte offset (meta.json robotd.requests_offset)."""
    p = os.path.join(run, "robotd", "requests.jsonl")
    if os.path.exists(p) and os.path.getsize(p):
        return _jsonl(p)
    p = os.path.join(run, "robotd-sim", "requests.jsonl")
    if not os.path.exists(p):
        return []
    off = int(((meta or {}).get("robotd") or {}).get("requests_offset") or 0)
    out = []
    with open(p, "rb") as f:
        f.seek(off)
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                out.append(d)
    return out


def robot_commands(requests: list) -> tuple:
    """([{start, end, client, ok, dry_run}] of every `command` request, the connections named kernel-actions)."""
    cmds, actions = [], set()
    for e in requests:
        req = e.get("req") or {}
        if req.get("op") == "hello" and req.get("client") == ACTIONS_CLIENT:
            actions.add(e.get("client"))
        if req.get("op") != "command" or not isinstance(e.get("wall"), (int, float)):
            continue
        spec = req.get("spec") or {}
        cmds.append({"start": e["wall"] - (e.get("dur_s") or 0.0), "end": e["wall"], "client": e.get("client"),
                     "ok": bool((e.get("rep") or {}).get("ok")), "dry_run": bool(spec.get("dry_run")),
                     "kind": spec.get("op")})
    cmds.sort(key=lambda c: c["start"])
    return cmds, actions


def _union(spans: list) -> list:
    merged = []
    for a, b in sorted(spans):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def kernel_actions(run: str) -> list:
    """The kernel's actions from its journal, in the order they started (then those that never did): id, name,
    queued (wall, when it joined the queue behind a running action), behind, started, t0/t1 (the action's own clock
    from its "ended" line), ok, status, commands, dropped (wall) and why, stopped (wall)."""
    acts = {}
    for e in _jsonl(os.path.join(run, JOURNAL)):
        if e.get("id") is None:
            continue
        a = acts.setdefault(e["id"], {"id": e["id"], "name": e.get("name"), "queued": None, "behind": None,
                                      "started": None, "ended": None, "t0": None, "t1": None, "ok": None,
                                      "status": None, "commands": None, "dropped": None, "why": None,
                                      "stopped": None})
        ev, w = e.get("event"), e.get("wall")
        if ev == "queued":
            a.update(queued=w, behind=e.get("behind"))
        elif ev == "started":
            a["started"] = w
        elif ev == "ended":
            a.update(ended=w, t0=e.get("t0"), t1=e.get("t1"), ok=e.get("ok"), status=e.get("status"),
                     commands=e.get("commands"))
        elif ev == "dropped":
            a.update(dropped=w, why=e.get("why"))
        elif ev == "stop":
            a["stopped"] = w
    return sorted(acts.values(), key=lambda a: (a["started"] is None, a["started"] or 0.0, a["id"]))


def action_stats(actions: list, cmds: list, action_clients: set) -> dict:
    """Actions, boundaries (consecutive started actions), queued ahead (started actions that had waited in the queue
    behind a running one), dropped, and the gap at each boundary: from the end of one action (its t1; without an
    "ended" line, its last command's end, else the next one's start) to the first robot command of the next (a
    command on the actions' connection that the driver accepted, not a dry run, from the next action's start to its
    end). A boundary whose next action sent no command has no gap; it is counted apart."""
    started = [a for a in actions if a["started"] is not None]
    moves = [c for c in cmds if c["ok"] and not c["dry_run"] and (not action_clients or c["client"] in action_clients)]
    gaps, no_command = [], 0
    for k, (prev, nxt) in enumerate(zip(started, started[1:])):
        upto = started[k + 2]["started"] if k + 2 < len(started) else float("inf")
        end = prev["t1"]
        if end is None:
            mine = [c["end"] for c in moves if prev["started"] - 0.005 <= c["start"] < nxt["started"]]
            end = max(mine) if mine else nxt["started"]
        last = nxt["t1"] if nxt["t1"] is not None else upto
        first = next((c["start"] for c in moves if nxt["started"] - 0.005 <= c["start"] <= last), None)
        if first is None:
            no_command += 1
            continue
        gaps.append({"from": prev["id"], "to": nxt["id"], "queued_ahead": nxt["queued"] is not None,
                     "end": round(end, 3), "first_command": round(first, 3), "gap_s": round(first - end, 3)})
    ahead = [a for a in started if a["queued"] is not None]
    bounds = max(0, len(started) - 1)
    return {"started": len(started), "boundaries": bounds, "queued_ahead": len(ahead),
            "queued_ahead_share": round(len(ahead) / bounds, 3) if bounds else None,
            "queued_total": sum(a["queued"] is not None for a in actions),
            "dropped": sum(a["dropped"] is not None for a in actions),
            "not_ok": sum(a["ok"] is False for a in started),
            "gap_s": dict(_dist([g["gap_s"] for g in gaps]),
                          queued_ahead=_dist([g["gap_s"] for g in gaps if g["queued_ahead"]]),
                          not_queued=_dist([g["gap_s"] for g in gaps if not g["queued_ahead"]]),
                          without_command=no_command),
            "gaps": gaps}


def pi_sessions(run: str) -> list:
    """Pi's session files under RUN/pi/ (a file whose first line is {"type": "session", ...}), oldest first."""
    found = []
    for p in glob.glob(os.path.join(run, "pi", "**", "*.jsonl"), recursive=True):
        try:
            with open(p, errors="replace") as f:
                head = json.loads(f.readline() or "null")
        except (OSError, ValueError):
            continue
        if isinstance(head, dict) and head.get("type") == "session":
            found.append((str(head.get("timestamp") or ""), p))
    return [p for _, p in sorted(found)]


def pi_calls(paths: list) -> list:
    """Every assistant message of Pi's sessions is one model call: start (s), total_s (durationMs), tokens, stop
    reason, model. A message seen twice (a session that copies another's history) counts once."""
    calls, seen = [], set()
    for p in paths:
        for e in _jsonl(p):
            m = e.get("message") if e.get("type") == "message" else None
            if not isinstance(m, dict) or m.get("role") != "assistant" \
                    or not isinstance(m.get("timestamp"), (int, float)):
                continue
            key = (m["timestamp"], m.get("responseId"))
            if key in seen:
                continue
            seen.add(key)
            u = m.get("usage") or {}
            dur = m.get("durationMs")
            calls.append({"start": m["timestamp"] / 1000.0,
                          "total_s": round(dur / 1000.0, 3) if isinstance(dur, (int, float)) else None,
                          "input": u.get("input"), "cached": u.get("cacheRead"), "output": u.get("output"),
                          "reasoning": u.get("reasoning"), "stop": m.get("stopReason"),
                          "model": m.get("responseModel") or m.get("model")})
    calls.sort(key=lambda c: c["start"])
    return calls


def _wall(e: dict) -> float | None:
    """A logged line's wall stamp in s ("wall", "ts", "t" or "received"; ms when it looks like ms)."""
    for k in ("wall", "ts", "t", "received"):
        v = e.get(k)
        if isinstance(v, (int, float)) and v > 1e9:
            return v / 1000.0 if v > 1e11 else float(v)
    return None


def first_token_times(run: str) -> tuple:
    """Per call (request start s -> first token s) and where they came from: per-call timing records, else Pi's RPC
    events stamped with the wall clock. ({}, None) when neither is there."""
    files = sorted(glob.glob(os.path.join(run, "pi", "**", "*.jsonl"), recursive=True))
    timed = {}
    for p in files:
        for e in _jsonl(p):
            s, f, end = e.get("started_unix_ms"), e.get("first_token_unix_ms"), e.get("ended_unix_ms")
            if isinstance(s, (int, float)) and isinstance(end, (int, float)):
                timed[s / 1000.0] = {"first": f / 1000.0 if isinstance(f, (int, float)) else None, "end": end / 1000.0}
    if timed:
        return timed, "call-timing"
    events = {}
    for p in files:
        for e in _jsonl(p):
            ev = next((e[k] for k in ("in", "event") if isinstance(e.get(k), dict)), e)
            if ev.get("type") != "message_update":
                continue
            m, w = ev.get("message") or {}, _wall(e)
            ame = (ev.get("assistantMessageEvent") or {}).get("type") or ""
            if m.get("role") != "assistant" or w is None or not isinstance(m.get("timestamp"), (int, float)) \
                    or not CONTENT_EVENTS.match(ame):
                continue
            s = m["timestamp"] / 1000.0
            if s not in events or w < events[s]["first"]:
                events[s] = {"first": w, "end": None}
    return (events, "rpc-events") if events else ({}, None)


def proxy_calls(run: str) -> list:
    """The model proxy's chat completions (pi/requests.jsonl): start, status, ttft_s, total_s, tokens, model."""
    out = []
    for e in _jsonl(os.path.join(run, "pi", "requests.jsonl")):
        if e.get("path") != "/v1/chat/completions" or e.get("empty"):
            continue
        u = e.get("usage") or {}
        out.append({"start": e.get("wall"), "status": e.get("status"), "ttft_s": e.get("ttft_s"),
                    "total_s": e.get("dur_s"), "input": u.get("prompt_tokens"),
                    "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                    "output": u.get("completion_tokens"),
                    "reasoning": (u.get("completion_tokens_details") or {}).get("reasoning_tokens",
                                                                                u.get("reasoning_tokens")),
                    "model": e.get("resp_model") or e.get("model"), "finish": e.get("finish_reason")})
    return out


def model_stats(run: str, responses: list) -> dict:
    """Model calls with per-call total latency and time to the first token (median, p90), and their tokens, from the
    first source there is (the module section above): the model proxy, Pi's session, a Codex rollout."""
    sessions = pi_sessions(run)
    proxied = proxy_calls(run)
    if proxied:
        ok = [c for c in proxied if c["status"] == 200]
        ends = [c["start"] + c["total_s"] for c in ok if isinstance(c["start"], (int, float))
                and isinstance(c["total_s"], (int, float))]
        return {"source": "proxy", "calls": len(ok), "failed": len(proxied) - len(ok),
                "last_reply_end": max(ends, default=None),
                "session_calls": len(pi_calls(sessions)) if sessions else None,
                "total_s": dict(_dist([c["total_s"] for c in ok]), source="proxy"),
                "ttft_s": dict(_dist([c["ttft_s"] for c in ok]), source="proxy"),
                "tokens": {k: sum(c[k] or 0 for c in ok) for k in ("input", "cached", "output", "reasoning")},
                "models": sorted({c["model"] for c in ok if c["model"]}),
                "finish": dict(collections.Counter(str(c["finish"]) for c in ok))}
    if sessions:
        calls = pi_calls(sessions)
        timed, src = first_token_times(run)
        ttft, total = [], [c["total_s"] for c in calls]
        if src:
            for c in calls:                             # a timing record of the same request (its start within 2 s)
                k = min(timed, key=lambda s: abs(s - c["start"]), default=None)
                if k is not None and abs(k - c["start"]) <= 2.0 and timed[k]["first"] is not None:
                    ttft.append(round(timed[k]["first"] - k, 3))
        ends = [c["start"] + c["total_s"] for c in calls if c["total_s"] is not None]
        return {"source": "pi-session", "sessions": len(sessions), "calls": len(calls),
                "last_reply_end": max(ends, default=None),
                "total_s": dict(_dist(total), source="pi-session"), "ttft_s": dict(_dist(ttft), source=src),
                "errors": sum(c["stop"] in ("error", "aborted") for c in calls),
                "tokens": {k: sum(c[k] or 0 for c in calls) for k in ("input", "cached", "output", "reasoning")},
                "models": sorted({c["model"] for c in calls if c["model"]})}
    if responses:
        total = [max(0.0, r["t_last"] - r["t_req"]) for r in responses]
        ttft = [round(d - min(d, r["out"] / DECODE_TOK_S), 3) for d, r in zip(total, responses)]
        return {"source": "codex-rollout", "calls": len(responses),
                "last_reply_end": max(r["t_last"] for r in responses),
                "total_s": dict(_dist(total), source="codex-rollout"),
                "ttft_s": dict(_dist(ttft), source=f"estimate: total - output tokens / {DECODE_TOK_S:g} tok/s"),
                "tokens": {"input": sum(r["input"] for r in responses), "cached": sum(r["cached"] for r in responses),
                           "output": sum(r["out"] for r in responses),
                           "reasoning": sum(r["reason"] for r in responses)}}
    return {"source": None, "calls": 0, "last_reply_end": None, "total_s": dict(_dist([]), source=None),
            "ttft_s": dict(_dist([]), source=None)}


def push_stats(run: str, meta: dict) -> dict:
    """The push's reports: how each was delivered, delivered - written (s), and those never delivered."""
    rows = [r for r in meta.get("action_pushes") or [] if isinstance(r, dict)]
    lag = [r["delivered"] - r["written"] for r in rows
           if isinstance(r.get("delivered"), (int, float)) and isinstance(r.get("written"), (int, float))]
    how = collections.Counter(str(r.get("how")) for r in rows)
    return {"n": len(rows), "how": dict(how), "undelivered": sum(r.get("delivered") is None for r in rows),
            "delivered_minus_written_s": _dist(lag)}


def context_stats(run: str, meta: dict) -> dict | None:
    """What the requests carried of the session (Pi runs; None otherwise): the setting (meta.json pi.context:
    "vnext_keep", pi_context.js's copy of ORA's Context vNext since 2026-12-04; "baseline", its image batches before;
    "vnext", ORA's own code, in runs made with --context vnext before its removal), how many requests repeated the
    previous request's messages as their prefix (the model proxy's extends_previous, of its chat completions after the
    first), the endpoint's cached share of the prompt tokens, and what changed a request's earlier messages
    (pi/driver.jsonl: the baseline's prunes, the context events of vnext and vnext_keep, by request number)."""
    pi = meta.get("pi")
    calls = [e for e in _jsonl(os.path.join(run, "pi", "requests.jsonl"))
             if e.get("path") == "/v1/chat/completions" and not e.get("empty")]
    if not isinstance(pi, dict) or not calls:
        return None
    usage = [e.get("usage") or {} for e in calls]
    prompt = sum(u.get("prompt_tokens") or 0 for u in usage)
    cached = sum((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0 for u in usage)
    changes = [{"request": e.get("request"), "kind": e.get("event") or "prune",
                **({"aged": e.get("aged"), "folded": e.get("folded")} if e.get("type") == "context_event" else
                   {"removed": e.get("removed")})}
               for e in _jsonl(os.path.join(run, "pi", "driver.jsonl")) if e.get("type") in ("prune", "context_event")]
    return {"setting": (pi.get("context") or {}).get("setting") or "baseline", "requests": len(calls),
            "prefix_kept": sum(1 for e in calls[1:] if e.get("extends_previous")), "prompt_tokens": prompt,
            "cached_tokens": cached, "cached_share": round(cached / prompt, 3) if prompt else None, "changes": changes}


def cut_by(meta: dict) -> str | None:
    """"time" when the episode's time ran out, "budget" when a budget ended it (an end_reason naming one), else None."""
    er = str(meta.get("end_reason") or "")
    if er in CUT_TIME or "time_limit" in er:
        return "time"
    if "budget" in er:
        return "budget"
    return None


def task_end(meta: dict, verdict: dict | None, model: dict, cmds: list, w0: float | None,
             w1: float | None) -> tuple:
    """(when the task ended, "finish" | "last_activity" | "episode_end"): the agent's r.finish(), else the later of
    its last model reply's end and the last robot command's end in the episode, else the episode's end."""
    fin = (meta.get("finished") or {}).get("wall") or ((verdict or {}).get("finished") or {}).get("wall")
    if isinstance(fin, (int, float)):
        return fin, "finish"
    ends = [c["end"] for c in cmds if (w0 is None or c["end"] >= w0) and (w1 is None or c["end"] <= w1)]
    ends += [model["last_reply_end"]] if isinstance(model.get("last_reply_end"), (int, float)) else []
    if ends:
        return max(ends), "last_activity"
    return w1, "episode_end"


def reported(run: str, meta: dict | None = None, responses: list | None = None) -> dict:
    """The comparison's fields for one run (module section above): docs/SPEC.md section 2, "Reported"."""
    if meta is None:
        meta = json.load(open(os.path.join(run, "meta.json")))
    w0 = meta.get("agent_started_wall")
    w0 = w0 if isinstance(w0, (int, float)) else _utc_s(meta.get("agent_started_utc"))
    wall = meta.get("agent_wall_s")
    w1 = (w0 + wall) if (w0 is not None and wall is not None) else _utc_s(meta.get("agent_ended_utc"))
    cmds, clients = robot_commands(robot_requests(run, meta))
    try:
        verdict = json.load(open(os.path.join(run, "verdict.json")))
    except (OSError, ValueError):
        verdict = None
    model = model_stats(run, responses or [])
    end, end_by = task_end(meta, verdict, model, cmds, w0, w1)
    task = (end - w0) if (w0 is not None and end is not None) else None
    moving = None
    if w0 is not None and end is not None:
        moving = sum(max(0.0, min(b, end) - max(a, w0)) for a, b in _union([(c["start"], c["end"]) for c in cmds]))
    cut = cut_by(meta)
    return {"schema": SCHEMA, "run": os.path.basename(os.path.normpath(run)),
            "arm": "pipelined" if meta.get("staggered") else "one at a time",
            "agent": meta.get("agent"), "task": meta.get("task"), "seed": (meta.get("sim") or {}).get("seed"),
            "clock": meta.get("clock"), "task_wall_s": round(task, 1) if task is not None else None, "end": end_by,
            "episode_wall_s": wall,
            "linger_s": round(wall - task, 1) if (wall is not None and task is not None) else None,
            "arm_moving_s": round(moving, 1) if moving is not None else None,
            "arm_moving_share": round(moving / task, 3) if (moving is not None and task) else None,
            "actions": action_stats(kernel_actions(run), cmds, clients),
            "model": model,
            "pushes": push_stats(run, meta),
            "context": context_stats(run, meta),
            "cut": {"cut": cut is not None, "by": cut, "end_reason": meta.get("end_reason")},
            # --vision: the launcher's count of the vision calls (RUN/vision/calls.jsonl), None without vision
            "vision": (meta.get("vision") or {}).get("calls"),
            "verdict": (verdict or {}).get("verdict") if verdict and "verdict" in verdict else
            (verdict or {}).get("check"),
            "verdict_json": verdict}


def _f(x, nd=1, pct=False) -> str:
    if x is None:
        return "-"
    return f"{100 * x:.0f}%" if pct else f"{x:.{nd}f}"


def reported_line(r: dict) -> str:
    a, m = r["actions"], r["model"]
    g = a["gap_s"]
    return (f"  reported: {r['arm']}, task {_f(r['task_wall_s'])} s (to {r['end']}; episode "
            f"{_f(r['episode_wall_s'])} s, linger {_f(r['linger_s'])} s), arms moving "
            f"{_f(r['arm_moving_share'], pct=True)} of the task; "
            f"{a['started']} actions, {a['boundaries']} boundaries, {a['queued_ahead']} queued ahead, "
            f"{a['dropped']} dropped; gap median {_f(g['median'], 3)} s p90 {_f(g['p90'], 3)} s; "
            f"{m['calls']} model calls ({m['source']}), TTFT median {_f(m['ttft_s']['median'], 2)} s p90 "
            f"{_f(m['ttft_s']['p90'], 2)} s ({m['ttft_s']['source']}), total median {_f(m['total_s']['median'], 2)} s "
            f"p90 {_f(m['total_s']['p90'], 2)} s"
            + ("; vision: " + ", ".join(f"{k} {b['calls']} ({b['failed']} failed, {b['from_actions']} in actions, "
                                         f"median {_f(b['dur_ms']['median'], 0)} ms)"
                                         for k, b in r["vision"]["by"].items()) if r.get("vision") else "")
            + (f"; context {c['setting']}: {c['prefix_kept']} of {c['requests'] - 1} requests kept the previous "
               f"prefix, cached {_f(c['cached_share'], pct=True)} of {c['prompt_tokens']} prompt tokens, "
               f"{len(c['changes'])} rewrites" if (c := r.get("context")) else "")
            + (f"; CUT by {r['cut']['by']}" if r["cut"]["cut"] else ""))


def _find(v, keys: tuple):
    """The first value under one of these keys, anywhere in a nested dict/list."""
    if isinstance(v, dict):
        for k in keys:
            if k in v:
                return v[k]
        for x in v.values():
            got = _find(x, keys)
            if got is not None:
                return got
    elif isinstance(v, list):
        for x in v:
            got = _find(x, keys)
            if got is not None:
                return got
    return None


def _parts(p) -> str | None:
    """ORA check parts as "passed/total" from what verdict.json holds (a {name: bool} or a list of {ok|passed})."""
    if isinstance(p, str):
        return p
    if isinstance(p, dict) and p and all(isinstance(x, bool) for x in p.values()):
        return f"{sum(p.values())}/{len(p)}"
    if isinstance(p, list) and p:
        ok = [x.get("ok", x.get("passed")) if isinstance(x, dict) else x for x in p]
        if all(isinstance(x, bool) for x in ok):
            return f"{sum(ok)}/{len(ok)}"
    return None


COLUMNS = [("run", "run"), ("arm", "arm"), ("success", "success"), ("parts", "parts"), ("rubric", "rubric"),
           ("task_wall_s", "task s"), ("moving", "moving"), ("actions", "actions"), ("boundaries", "bounds"),
           ("queued_ahead", "q-ahead"), ("gap_med", "gap med"), ("gap_p90", "gap p90"), ("calls", "calls"),
           ("ttft_med", "TTFT med"), ("ttft_p90", "TTFT p90"), ("total_med", "call med"), ("total_p90", "call p90"),
           ("ttft_source", "TTFT from"), ("end", "task end"), ("cut", "cut")]


def table_row(r: dict) -> dict:
    v = r.get("verdict")
    success = _find(v, ("success",)) if isinstance(v, (dict, list)) else None
    return {"run": r["run"], "arm": r["arm"], "success": success,
            "parts": _parts(_find(v, ("parts", "check_parts", "checks"))),
            "rubric": _find(v, ("rubric_level", "rubric", "level")),
            "task_wall_s": r["task_wall_s"], "moving": r["arm_moving_share"], "actions": r["actions"]["started"],
            "boundaries": r["actions"]["boundaries"], "queued_ahead": r["actions"]["queued_ahead"],
            "gap_med": r["actions"]["gap_s"]["median"], "gap_p90": r["actions"]["gap_s"]["p90"],
            "calls": r["model"]["calls"], "ttft_med": r["model"]["ttft_s"]["median"],
            "ttft_p90": r["model"]["ttft_s"]["p90"], "total_med": r["model"]["total_s"]["median"],
            "total_p90": r["model"]["total_s"]["p90"], "ttft_source": r["model"]["ttft_s"]["source"],
            "end": r["end"], "cut": r["cut"]["by"]}


def table(rows: list) -> str:
    """One line per run, then per arm the median of each number over its runs that were not cut (cut runs are
    reported apart: their row is in the table, not in the arm's medians)."""
    def cell(k, x):
        if x is None:
            return "-"
        if k == "moving":
            return f"{100 * x:.0f}%"
        if isinstance(x, bool):
            return "yes" if x else "no"
        if isinstance(x, float):
            return f"{x:.3f}" if abs(x) < 1 else f"{x:.2f}" if abs(x) < 100 else f"{x:.0f}"
        if isinstance(x, dict):
            return json.dumps(x)[:24]
        return str(x)
    out = ["| " + " | ".join(h for _, h in COLUMNS) + " |", "|" + "---|" * len(COLUMNS)]
    out += ["| " + " | ".join(cell(k, r.get(k)) for k, _ in COLUMNS) + " |" for r in rows]
    arms = collections.OrderedDict()
    for r in rows:
        arms.setdefault(r["arm"], []).append(r)
    for arm, rs in arms.items():
        kept = [r for r in rs if not r["cut"]]
        med = {"run": f"**median, {len(kept)} of {len(rs)} uncut**", "arm": arm}
        for k, _ in COLUMNS[5:-1]:
            med[k] = _pct([r[k] for r in kept if isinstance(r.get(k), (int, float)) and not isinstance(r[k], bool)], 50)
        succ = [r["success"] for r in kept if isinstance(r["success"], bool)]
        med["success"] = f"{sum(succ)}/{len(succ)}" if succ else None
        out.append("| " + " | ".join(cell(k, med.get(k)) for k, _ in COLUMNS) + " |")
    return "\n".join(out)


def main(argv=None) -> int:
    """RUN...: profile.json for each run and its summary. --table: also the comparison's table of the runs (one line
    each, then per arm the medians of its uncut runs); --json OUT: the table's rows as JSON."""
    args = list(argv if argv is not None else sys.argv[1:])
    want_table = "--table" in args
    args = [x for x in args if x != "--table"]
    out_json = None
    if "--json" in args:
        i = args.index("--json")
        if i + 1 >= len(args):
            print(__doc__)
            return 2
        out_json = args[i + 1]
        del args[i:i + 2]
    runs = args
    if not runs:
        print(__doc__)
        return 2
    rows = []
    for run in runs:
        p = profile(run)
        with open(os.path.join(run, "profile.json"), "w") as f:
            json.dump(p, f, indent=1)
        print(summary(p))
        if p.get("reported"):
            rows.append(table_row(p["reported"]))
    if want_table or out_json:
        print(table(rows))
    if out_json:
        with open(out_json, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
