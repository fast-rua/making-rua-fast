"""Drive Pi (@earendil-works/pi-coding-agent 1.3.0) in RPC mode (`pi --mode rpc`: JSON lines on stdin and stdout) in
CodexDriver's place, so that the messages the episode pushes (kernel actions' end reports, program and operator
messages) reach the agent in its running turn, or start a new turn, and none is lost or given twice. Used by
scripts/agent_run_real.py --agent pi: the sandbox runs Pi, and this side, outside it, speaks RPC over the sandbox's
stdin and stdout. The interface is CodexDriver's (start, deliver, poll_inbox, finished, maybe_prune, close, stats,
turn_id, pruning), plus abort().

The contract (docs/SPEC.md 3.1, as corrected for Pi 1.3.0):

- The agent's state comes from Pi's event stream: agent_start (running), agent_end (ending: Pi still settles, and may
  retry or continue), agent_settled after an agent_end (idle). An agent_settled that arrives after a newer
  agent_start belongs to the run before it and changes nothing.
- deliver() puts a message in this driver's pending list, whatever the state. It is handed to Pi only by the Pi
  extension scripts/agent/pi_reports.js, which asks for it (a "pull") at Pi's own boundaries:
    - turn_end of a model call (while the agent runs): the messages become boundary entries, custom messages Pi
      appends after that turn's tool results, and the run goes on to a model call that reads them (in_turn);
    - agent_before_settle of a run that completed: the same, with one more model call (in_turn);
    - the command /ora-async-pi-deliver, which this side sends (an RPC prompt that Pi runs at once) when something is
      pending and Pi has ended its run or settled: if Pi is idle, every message but the last is appended and the last
      starts a turn (new_turn); if Pi is still busy the command does nothing, and the next boundary or the next
      command after agent_settled hands it over. This closes the race of a message that arrives after a run's last
      turn_end: Pi's agent_before_settle takes it, or, after agent_end, the command once Pi is idle.
  Pi's steering and follow-up queues are never used (steer while idle only queues; one message per turn; the queue
  survives an abort).
- A message is delivered when Pi's event stream shows it entering the session: entry_appended (a boundary entry) or
  message_end of a custom message of type CUSTOM_TYPE carrying its id; then it is in every later request. Messages a
  pull handed over that never got there (a handler error, a pull that timed out) go back to the head of the pending
  list at the next pull, at agent_settled (boundary pulls), or after IDLE_PULL_STALE_S with Pi idle (a command's
  pull whose turn never started).
- abort(): Pi's `abort`, then `clear_queue`. Nothing is handed over at the turn_end of a run being aborted; pending
  messages go out by the command once Pi settles. abort(hold=True) (the operator's stop, agent_run_real.Controls)
  also holds the agent: no command is sent, so no turn starts, until the operator's next message, which then goes out
  with everything pending (an action's report of the stop among it); while held the episode is not finished(). Messages already in the session that no request carried before an
  aborted run settled (the abort cut off the request that was to read them) make the next command "resume", which
  starts a turn with a one-line harness note.
- Each request's record (pi_context.js) names the messages it is the first to carry (carries_new); its `context` says
  what the context handling did (our copy of ORA's Context vNext): an aging if this request made one (the exchanges
  aged, the estimate before and after; a "context_event" line too). stats["context"] counts the requests, the agings
  and the extension's errors.
- With --attach-views, each bash call whose output named images (pi_views.js) has a record: the images attached to its
  result, their file bytes, and the paths not attached (stats["views"] sums them).
- finished() (the episode may end): idle for linger_s, with nothing pending, handed over, in the session but carried
  by no request yet, or expected to start a turn (a command's hand-over whose turn has not started; after
  IDLE_PULL_STALE_S without one, messages in the session and unread make the next command "resume").
- Each message's record (the dict deliver() returns, updated in place, also in DRIVER_LOG): received (deliver()),
  delivered (persisted), how ("in_turn" or "new_turn"), phase (turn_end, before_settle, idle), pull, the report's id.

The channel between the extension and this side is Pi's own RPC stdio, which only this process holds: a pull is an
extension UI `input` request on Pi's stdout (title PULL, a random id), answered here on Pi's stdin. The agent's
commands run with their stdin closed and stdout/stderr pipes of their own; to forge a pull or a persistence event
they would have to reopen Pi's pipes through /proc/<pid>/fd, which the one-layer sandbox does not prevent (same user,
same PID namespace), but which gives nothing the sandbox does not already give (they could as well write Pi's RPC
commands, or the kernel's report files in the workspace). A forged pull only delays messages (they come back at the
next pull); there is no file or socket in the workspace or /tmp that a command could clobber by accident.

Logs: raw_path, every RPC line both ways with its wall time (message_update deltas left out, image data replaced by
its size); events_path (DRIVER_LOG), one line per message state change, per model request (pi_context.js's
record: images kept and removed, bytes, context; an aging also as a context_event line) and per bash call with
images attached (pi_views.js's record, "views").
Standard library only.
"""
from __future__ import annotations

import itertools
import json
import threading
import time

CUSTOM_TYPE = "ora-async-pi.report"
PULL = "ora-async-pi:pull"
COMMAND = "/ora-async-pi-deliver"
REQUEST_NOTE = "ora-async-pi:request"
VIEWS_NOTE = "ora-async-pi:views"
IDLE_PULL_STALE_S = 5.0
HOW = {"turn_end": "in_turn", "before_settle": "in_turn", "idle": "new_turn"}


def _strip(obj):
    """obj with image data replaced by its size (for the logs)."""
    if isinstance(obj, dict):
        if obj.get("type") == "image" and isinstance(obj.get("data"), str):
            return {**{k: v for k, v in obj.items() if k != "data"}, "data_bytes": len(obj["data"]) * 3 // 4}
        return {k: _strip(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    return obj


def _report_id(msg: dict | None):
    """The id a custom message of ours carries (details.ora_async_pi.id), else None."""
    if not isinstance(msg, dict) or msg.get("customType") != CUSTOM_TYPE:
        return None
    return ((msg.get("details") or {}).get("ora_async_pi") or {}).get("id")


class PiDriver:
    def __init__(self, proc, events_path: str, raw_path: str, inbox_path: str | None, prompt: str, cwd: str,
                 linger_s: float = 30.0, rpc_timeout_s: float = 120.0):
        self.p, self.prompt, self.cwd, self.linger_s, self.rpc_timeout_s = proc, prompt, cwd, linger_s, rpc_timeout_s
        self.events = open(events_path, "a")
        self.raw = open(raw_path, "a")
        self.inbox_path, self.inbox_pos = inbox_path, 0
        self.rec_start = None                   # the recordings' start_wall (the launcher sets it): rec_t in stamps
        self.lock = threading.RLock()              # the state below
        self.wlock = threading.Lock()              # Pi's stdin and the logs
        self.ids = itertools.count(1)
        self.replies = {}                          # request id -> {"event", "msg"}
        self.state = "starting"                    # starting | running | ending | idle
        self.runs = 0
        self.turn_id = None                        # "run-N" while Pi is not idle (agent_run_real's look_if_idle)
        self.pruning = False                       # never: images are retained per request (pi_context.js)
        self.idle_since = None
        self.closing = False
        self.closed = threading.Event()            # Pi's stdout ended
        self.pending = []                          # messages not handed over, oldest first
        self.handed = {}                           # pull id -> {"phase", "wall", "reports": [...]}
        self.persisted = {}                        # report id -> wall
        self.reports = {}                          # report id -> the report (with its record)
        self.next_report = itertools.count(1)
        self.nudge_out = None                      # the command in flight (its request id), or None
        self.unread = set()                        # messages in the session that no request has carried yet
        self.resume = False                        # an aborted run left unread messages: start a turn
        self.turn_expected = None                  # when a command's hand-over should have started a turn
        self.held = False                          # the operator's stop: no turn starts until their next message
        self.last_agent_start = 0.0
        self.stats = {"thread_id": None, "session_file": None, "turns": 0, "model_calls": 0, "usage": {},
                      "errors": [], "operator_messages": [], "program_events": [], "compactions": 0, "events": 0,
                      "threads": [], "pulls": 0, "nudges": 0, "returned": 0, "duplicates": 0,
                      "retries": 0, "requests": 0, "stop_reasons": {},
                      "views": {"calls": 0, "images": 0, "bytes": 0, "skipped": 0, "over": 0},
                      "context": {"requests": 0, "events": [], "errors": 0}}
        self.on_event = None
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    # ---- the wire
    def _log(self, f, obj: dict):
        with self.wlock:
            if f.closed:                           # after close(): what Pi still says goes unlogged
                return
            f.write(json.dumps(obj, default=str) + "\n")
            f.flush()

    def _send(self, msg: dict):
        line = json.dumps(msg) + "\n"
        with self.wlock:
            self.p.stdin.write(line.encode())
            self.p.stdin.flush()
            if not self.raw.closed:
                self.raw.write(json.dumps({"wall": round(time.time(), 3), "out": _strip(msg)}) + "\n")
                self.raw.flush()

    def request(self, msg: dict, timeout: float | None = None) -> dict:
        """An RPC command and its response's data (raises on an error response or none in time)."""
        rid = f"d{next(self.ids)}"
        slot = self.replies[rid] = {"event": threading.Event()}
        self._send({**msg, "id": rid})
        if not slot["event"].wait(timeout or self.rpc_timeout_s):
            self.replies.pop(rid, None)
            raise RuntimeError(f"{msg.get('type')}: no response in {timeout or self.rpc_timeout_s:.0f} s")
        reply = self.replies.pop(rid)["msg"]
        if not reply.get("success"):
            raise RuntimeError(f"{msg.get('type')}: {reply.get('error')}")
        return reply.get("data") or {}

    def _read(self):
        for line in self.p.stdout:
            wall = time.time()
            text = line.decode("utf-8", "replace")
            try:
                msg = json.loads(text)
            except ValueError:
                self._log(self.raw, {"wall": round(wall, 3), "in_text": text.rstrip("\n")[:20000]})
                continue
            if not isinstance(msg, dict):
                continue
            if msg.get("type") != "message_update":
                self._log(self.raw, {"wall": round(wall, 3), "in": _strip(msg)})
            self.stats["events"] += 1
            try:
                self._dispatch(msg, wall)
            except Exception as e:                                      # noqa: BLE001 -- keep reading
                self.stats["errors"].append(f"{msg.get('type')}: {e!r}")
        self.closed.set()

    def _note(self, kind: str, **kw):
        ev = {"wall": round(time.time(), 3), "type": kind, **kw}
        self._log(self.events, ev)
        if self.on_event is not None:
            try:
                self.on_event(ev)
            except Exception:                                           # noqa: BLE001
                pass

    def _context(self, rec: dict, wall: float):
        """A request record's `context` into stats["context"]; an aging also as a line of its own."""
        ctx, c = rec["context"], self.stats["context"]
        c["requests"] += 1
        if ctx.get("error"):
            c["errors"] += 1
        ev = ctx.get("event")
        if isinstance(ev, dict):
            row = {"request": rec.get("seq"), "boundary": ctx.get("boundary"), "event": ev.get("kind"),
                   "aged": ev.get("aged"), "estimated_before": ev.get("estimated_before"),
                   "estimated_after": ev.get("estimated_after"), "provider_tokens": ctx.get("provider_tokens")}
            c["events"].append({"wall": round(wall, 3), **row})
            self._note("context_event", **row)

    # ---- what Pi says
    def _dispatch(self, msg: dict, wall: float):
        t = msg.get("type")
        if t == "response":
            rid = msg.get("id")
            slot = self.replies.get(rid)
            if slot is not None:
                slot["msg"] = msg
                slot["event"].set()
            cleared = False
            with self.lock:
                if rid is not None and rid == self.nudge_out:
                    self.nudge_out, cleared = None, True
                    if not msg.get("success"):
                        self._note("nudge_failed", error=msg.get("error"))
            if cleared:
                self._maybe_nudge()                # what came while it was out need not wait for the next tick
            return
        if t == "extension_ui_request":
            method = msg.get("method")
            if method == "input" and msg.get("title") == PULL:
                return self._pull(msg, wall)
            if method == "notify" and str(msg.get("message") or "").startswith(REQUEST_NOTE):
                try:
                    rec = json.loads(str(msg["message"])[len(REQUEST_NOTE):].strip())
                except ValueError:
                    rec = {"raw": msg.get("message")}
                self.stats["requests"] += 1
                with self.lock:
                    rec["carries_new"] = sorted(self.unread)
                    self.unread.clear()
                    self.resume = False
                if isinstance(rec.get("context"), dict):           # pi_context.js: what the context handling did
                    self._context(rec, wall)
                return self._note("request", **rec, seen=round(wall, 3))
            if method == "notify" and str(msg.get("message") or "").startswith(VIEWS_NOTE):
                try:
                    rec = json.loads(str(msg["message"])[len(VIEWS_NOTE):].strip())
                except ValueError:
                    rec = {"raw": msg.get("message")}
                v = self.stats["views"]                    # pi_views.js attached a bash call's [views] images
                v["calls"] += 1
                v["images"] += int(rec.get("attached") or 0)
                v["bytes"] += int(rec.get("bytes") or 0)
                v["skipped"] += len(rec.get("skipped") or ())
                v["over"] += len(rec.get("over") or ())
                return self._note("views", **rec, seen=round(wall, 3))
            if method in ("select", "confirm", "input", "editor"):         # nobody answers questions here
                return self._send({"type": "extension_ui_response", "id": msg.get("id"), "cancelled": True})
            return
        if t == "agent_start":
            with self.lock:
                self.state, self.runs = "running", self.runs + 1
                self.turn_id, self.idle_since, self.last_agent_start = f"run-{self.runs}", None, wall
                self.turn_expected = None
            return self._note("agent_start", run=self.runs)
        if t == "agent_end":
            with self.lock:
                self.state = "ending"
                self.stats["turns"] += 1
            self._note("agent_end", run=self.runs)
            self._maybe_nudge()                    # a no-op while Pi still settles; agent_settled tries again
            return
        if t == "agent_settled":
            with self.lock:
                if self.state != "ending":         # an earlier run's, after a newer agent_start
                    return self._note("agent_settled", ignored=True, state=self.state)
                self.state, self.turn_id, self.idle_since = "idle", None, wall
                self._give_back(lambda h: h["phase"] != "idle", "agent_settled")
                if msg.get("aborted") and self.unread:   # in the session, but the request to read them was cut off
                    self.resume = True
            self._note("agent_settled", run=self.runs, aborted=msg.get("aborted"))
            self._maybe_nudge()
            return
        if t == "entry_appended":
            entry = msg.get("entry") or {}
            if entry.get("type") == "custom_message":
                self._persisted(_report_id(entry), wall, "entry_appended")
            return
        if t == "message_end":
            m = msg.get("message") or {}
            if m.get("role") == "custom":
                self._persisted(_report_id(m), wall, "message_end")
            elif m.get("role") == "assistant":
                self.stats["model_calls"] += 1
                reason = m.get("stopReason")
                self.stats["stop_reasons"][reason] = self.stats["stop_reasons"].get(reason, 0) + 1
                for k, v in (m.get("usage") or {}).items():
                    if isinstance(v, (int, float)):
                        self.stats["usage"][k] = self.stats["usage"].get(k, 0) + v
                if reason in ("error", "aborted"):
                    self.stats["errors"].append(m.get("errorMessage") or reason)
            return
        if t == "auto_retry_start":
            self.stats["retries"] += 1
        elif t in ("compaction_start", "auto_compaction_start"):
            self.stats["compactions"] += 1
        elif t == "extension_error":
            self.stats["errors"].append(f"extension {msg.get('extensionPath')} {msg.get('event')}: {msg.get('error')}")

    def _pull(self, msg: dict, wall: float):
        """The extension asks for what is pending: hand all of it over, as JSON in the dialog's answer."""
        try:
            phase = (json.loads(msg.get("placeholder") or "{}") or {}).get("phase") or "?"
        except ValueError:
            phase = "?"
        pid = msg.get("id")
        with self.lock:
            self.stats["pulls"] += 1
            self._give_back(lambda h: True, f"pull {phase}")    # an earlier pull's that never reached the session
            reports, self.pending = self.pending, []
            if reports:
                self.handed[pid] = {"phase": phase, "wall": wall, "reports": reports}
                if phase == "idle":                # its last message starts a turn: not idle any more
                    self.turn_expected, self.idle_since = wall, None
            for r in reports:
                r["rec"].update(handed=round(wall, 3), phase=phase, pull=pid)
            value = json.dumps({"reports": [{"id": r["id"], "source": r["source"], "text": r["text"],
                                             "images": r["images"]} for r in reports]})
            self._send({"type": "extension_ui_response", "id": pid, "value": value})
        if reports:
            self._note("handed", phase=phase, pull=pid, reports=[r["id"] for r in reports])

    def _give_back(self, which, why: str):
        """Messages handed over by the pulls `which` selects that never reached the session: back to the head of the
        pending list, in their order. (Called with the lock held.)"""
        back = []
        for pid in [p for p, h in self.handed.items() if which(h)]:
            h = self.handed.pop(pid)
            back += [r for r in h["reports"] if r["id"] not in self.persisted]
        if back:
            for r in back:
                r["rec"].update(phase=None, pull=None, handed=None, returned=r["rec"].get("returned", 0) + 1)
            self.pending[:0] = back
            self.stats["returned"] += len(back)
            self._note("returned", why=why, reports=[r["id"] for r in back])

    def _persisted(self, rid, wall: float, via: str):
        if rid is None:
            return
        with self.lock:
            if rid in self.persisted:
                self.stats["duplicates"] += 1
                return self._note("duplicate", report=rid, via=via)
            self.persisted[rid] = wall
            self.unread.add(rid)
            r = self.reports.get(rid)
            phase = None
            for pid, h in list(self.handed.items()):
                if any(x["id"] == rid for x in h["reports"]):
                    phase = h["phase"]
                    if all(x["id"] in self.persisted for x in h["reports"]):
                        del self.handed[pid]
                    break
            phase = phase or (r["rec"].get("phase") if r is not None else None)
            if r is not None:
                r["rec"].update(delivered=round(wall, 3), how=HOW.get(phase, "?"), phase=phase, via=via)
        self._note("delivered", report=rid, how=HOW.get(phase, "?"), phase=phase, via=via)

    def _maybe_nudge(self):
        """Something pending and Pi's run over (ending or idle): send the command that hands it over if Pi is idle."""
        with self.lock:
            if self.closing or self.held or self.nudge_out or not (self.pending or self.resume) \
                    or self.state not in ("ending", "idle"):
                return
            rid = self.nudge_out = f"n{next(self.ids)}"
            self.stats["nudges"] += 1
            resume = self.resume and not self.pending
        self._send({"type": "prompt", "message": COMMAND + (" resume" if resume else ""), "id": rid})

    # ---- what this side does
    def start(self):
        """Pi's session, and the first turn with the prompt."""
        st = self.request({"type": "get_state"})
        self.stats["thread_id"] = st.get("sessionId")
        self.stats["session_file"] = st.get("sessionFile")
        self.stats["threads"].append(st.get("sessionId"))
        self.stats["model"] = (st.get("model") or {}).get("id")
        self.stats["thinking_level"] = st.get("thinkingLevel")
        self.stats["auto_compaction"] = st.get("autoCompactionEnabled")
        self.stats["steering_mode"] = st.get("steeringMode")
        d = self.request({"type": "prompt", "message": self.prompt})
        self._note("prompt", disposition=d.get("disposition"))

    def stamp(self, source: str, wall: float) -> str:
        """The time a message was written, for the agent: wall clock and, with recordings, rec_t (s since they began)."""
        lt = time.localtime(wall)
        t = time.strftime("%H:%M:%S", lt) + f".{int((wall % 1) * 10)}"
        rec = f", rec_t {wall - self.rec_start:.1f} s" if self.rec_start else ""
        return f"[{'operator ' if source == 'operator' else ''}{t}{rec}] "

    def deliver(self, text: str, source: str = "operator", images: list | None = None, detail: str = "auto",
                wall: float | None = None) -> dict:
        """A message for the agent: into its pending list, handed over at Pi's next boundary or as a new turn (module
        docstring). images: files as the sandbox sees them (the extension reads them). detail is Codex's and has no
        effect here. Returns the message's record, which is updated in place as Pi takes it."""
        text = self.stamp(source, wall if wall is not None else time.time()) + text
        with self.lock:
            rid = next(self.next_report)
            rec = {"report": rid, "source": source, "received": round(time.time(), 3), "delivered": None,
                   "how": None, "phase": None, "text": text[:2000], "images": list(images or [])}
            r = {"id": rid, "source": source, "text": text, "images": list(images or []), "rec": rec}
            self.reports[rid] = r
            self.pending.append(r)
            (self.stats["operator_messages"] if source == "operator" else self.stats["program_events"]).append(rec)
            released, self.held = self.held and source == "operator", self.held and source != "operator"
        self._note("received", report=rid, source=source, images=len(images or ()), state=self.state,
                   **({"released": True} if released else {}))
        self._maybe_nudge()
        return rec

    def poll_inbox(self):
        """The operator's new inbox lines, as messages; and the periodic checks (a command, a stale pull)."""
        if self.inbox_path:
            try:
                with open(self.inbox_path, "rb") as f:
                    f.seek(self.inbox_pos)
                    data = f.read()
            except OSError:
                data = b""
            while b"\n" in data:
                line, data = data.split(b"\n", 1)
                self.inbox_pos += len(line) + 1
                wall = None
                try:
                    msg = json.loads(line) or {}
                    text, wall = msg.get("text", "").strip(), msg.get("wall")
                except ValueError:
                    text = line.decode("utf-8", "replace").strip()
                if text:
                    self.deliver(text, wall=wall if isinstance(wall, (int, float)) else None)
        with self.lock:
            now = time.time()
            if self.state == "idle":
                self._give_back(lambda h: h["phase"] == "idle" and now - h["wall"] > IDLE_PULL_STALE_S
                                and self.last_agent_start < h["wall"], "idle pull: no turn started")
                if self.turn_expected and now - self.turn_expected > IDLE_PULL_STALE_S:
                    self._note("no_turn", expected=round(self.turn_expected, 3), unread=sorted(self.unread))
                    self.turn_expected, self.idle_since = None, now
                    self.resume = self.resume or bool(self.unread)   # in the session, unread: start a turn
        self._maybe_nudge()

    def finished(self) -> bool:
        with self.lock:
            return (self.state == "idle" and self.idle_since is not None and not self.held and not self.pending
                    and not self.handed and not self.nudge_out and not self.resume and not self.unread
                    and not self.turn_expected and time.time() - self.idle_since > self.linger_s)

    def maybe_prune(self) -> bool:
        """Nothing to do: pi_context.js retains images in every request, with no restart."""
        return False

    def abort(self, hold: bool = False):
        """Interrupt the running turn: Pi's abort, then clear_queue (which should hold nothing: its queues are not
        used). Pending messages stay; they go out once Pi has settled, or, with hold (the operator's stop), with the
        operator's next message."""
        with self.lock:
            self.held = self.held or hold
        self._note("abort", state=self.state, pending=len(self.pending), **({"hold": True} if hold else {}))
        self.request({"type": "abort"})
        q = self.request({"type": "clear_queue"})
        self._note("clear_queue", **q)

    def undelivered(self) -> list:
        """The messages never delivered: pending, or handed over and not in the session."""
        with self.lock:
            return [r["rec"] for r in self.reports.values() if r["id"] not in self.persisted]

    def close(self, wait_s: float = 5.0):
        """Close Pi's stdin (Pi exits), wait up to wait_s for its stdout to end (the reader logs its last lines),
        then close the logs. A reader still running then (Pi slow to exit) logs nothing more."""
        with self.lock:
            self.closing = True
        lost = self.undelivered()
        self.stats["undelivered"] = [{"report": x["report"], "source": x["source"], "received": x["received"]}
                                     for x in lost]
        self._note("close", undelivered=[x["report"] for x in lost])
        with self.wlock:                           # not while a reply to a pull is being written
            try:
                self.p.stdin.close()
            except OSError:
                pass
        if self.reader is not threading.current_thread():
            self.reader.join(wait_s)
        with self.wlock:
            self.events.close()
            self.raw.close()
