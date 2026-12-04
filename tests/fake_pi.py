"""A fake Pi for scripts/agent/pi_driver.py's tests: Pi 1.3.0's RPC mode with scripts/agent/pi_reports.js loaded, as
JSON lines over real pipes, with no model and no node. The test drives the agent's runs step by step, so it can put
a message at any point of a run (during a model call, between a run's last request and its agent_end, while it
settles, after an abort). What it models of Pi (agent-session.js, pi-agent-core's loop, rpc-mode.js):

- prompt: a user message starts a run (agent_start, then the message); refused while a run is active (Pi throws
  "Agent is already processing" without a streamingBehavior). The command /ora-async-pi-deliver runs at once, also
  while a run is active: pi_reports.js's handler, which does nothing unless Pi is idle, else pulls and appends every
  report but the last (message_end each) and starts a run with the last (agent_start, then its message_end).
- A run's model call (`call`) records the request (the session's messages as the model sees them), appends the
  assistant message and, with a tool call, its result; then turn_end: unless the reply stopped with "aborted" or
  "error", pi_reports.js pulls, and the reports become boundary entries (entry_appended each) and the run goes on.
- The end of a run (`finish`): agent_end; a pause (Pi's post-run work, settle_s); for a completed run
  agent_before_settle pulls, and reports there become entries with one more model call (agent_start again, as
  Pi's agent.continue() emits it); then agent_settled, and the run is over.
- abort: a model call being generated ends with stopReason "aborted"; a tool being run ends "Command aborted"
  after a reply that stopped with toolUse, and pi_reports.js hands nothing over at that turn_end (the run's signal
  is aborted); the run ends. `abort_after_hand_over` aborts right after a turn_end hand-over, before the request that
  would read it. The command with "resume" and nothing pending starts a turn with a note. clear_queue answers empty
  queues (they are never used).
- A pull is an extension_ui_request (method input, title ora-async-pi:pull) answered by an extension_ui_response;
  `lose_next_pull` drops the next pull's reports as Pi does when a boundary handler throws, `pull_timeout_s` is the
  extension's timeout.

Runs a command started are driven by a worker (`auto`: one model call with no tool, then `finish`), as an idle
report's turn would be. `session` holds what Pi persisted; `requests` holds each request's messages.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid

CUSTOM_TYPE = "ora-async-pi.report"
PULL = "ora-async-pi:pull"
COMMAND = "/ora-async-pi-deliver"


class FakePi:
    def __init__(self, settle_s: float = 0.05, pull_timeout_s: float = 10.0, auto: bool = True):
        r_in, self._w_in = os.pipe()            # driver -> fake (Pi's stdin)
        self._r_out, w_out = os.pipe()          # fake -> driver (Pi's stdout)
        self.stdin = os.fdopen(self._w_in, "wb")
        self.stdout = os.fdopen(self._r_out, "rb")
        self._in = os.fdopen(r_in, "rb")
        self._out = os.fdopen(w_out, "wb")
        self.settle_s, self.pull_timeout_s, self.auto = settle_s, pull_timeout_s, auto
        self.wlock = threading.Lock()
        self.main = threading.RLock()           # Pi's one thread of work: a step, or a command's hand-over
        self.session = []                       # persisted messages: {"role", "text", "id" (ours), ...}
        self.requests = []                      # each request: the session's messages at that call (copies)
        self.busy = False                       # a run is active (prompt refused, the command does nothing)
        self.aborted = False
        self.pulls = {}                         # id -> {"event", "value"}
        self.lose_next_pull = False
        self.abort_after_hand_over = False      # an abort right after a turn_end hand-over, before the next request
        self.hold_agent_start = None            # an Event: a command's turn starts only once it is set (all its
                                                # messages persisted and the command answered before agent_start)
        self.resumes = 0
        self.log = []                           # (wall, what) of the fake's actions
        self.commands = []
        self.returncode = None
        self.workers = []
        self.exit_lines, self.exit_s = 0, 0.0      # on stdin's end: this many lines over exit_s, then stdout ends
        threading.Thread(target=self._read, daemon=True).start()

    # ---- the wire
    def _emit(self, obj: dict):
        with self.wlock:
            self._out.write((json.dumps(obj) + "\n").encode())
            self._out.flush()

    def _read(self):
        for line in self._in:
            msg = json.loads(line)
            t = msg.get("type")
            self.commands.append(msg)
            if t == "extension_ui_response":
                slot = self.pulls.get(msg.get("id"))
                if slot is not None:
                    slot["value"] = msg.get("value")
                    slot["event"].set()
            elif t == "get_state":
                self._emit({"id": msg.get("id"), "type": "response", "command": "get_state", "success": True,
                            "data": {"sessionId": "fake-session", "sessionFile": "/fake/session.jsonl",
                                     "model": {"id": "fake"}, "thinkingLevel": "low", "isStreaming": self.busy,
                                     "autoCompactionEnabled": False, "steeringMode": "one-at-a-time"}})
            elif t == "prompt":
                self._prompt(msg)
            elif t == "abort":
                self.aborted = True
                self._emit({"id": msg.get("id"), "type": "response", "command": "abort", "success": True})
            elif t == "clear_queue":
                self._emit({"id": msg.get("id"), "type": "response", "command": "clear_queue", "success": True,
                            "data": {"steering": [], "followUp": []}})
            elif t in ("steer", "follow_up"):
                raise AssertionError(f"the driver used Pi's {t} queue")
        for i in range(self.exit_lines):        # Pi's last words as it exits (late events, a shutdown notice)
            time.sleep(self.exit_s / max(1, self.exit_lines))
            self._emit({"type": "exit_note", "n": i})
        self.returncode = 0
        try:
            self._out.close()
        except OSError:
            pass

    def _prompt(self, msg: dict):
        rid, text = msg.get("id"), msg.get("message", "")
        if text.split(" ")[0] == COMMAND:
            if self.busy:                       # pi_reports.js: nothing unless idle
                self.log.append((time.time(), "command while busy"))
                return self._emit({"id": rid, "type": "response", "command": "prompt", "success": True,
                                   "data": {"disposition": "handled"}})
            w = threading.Thread(target=self._command, args=(rid, text[len(COMMAND):].strip()), daemon=True)
            w.start()                           # (started before it is listed: join_workers may run meanwhile)
            self.workers.append(w)
            return
        if self.busy:
            return self._emit({"id": rid, "type": "response", "command": "prompt", "success": False,
                               "error": "Agent is already processing. Specify streamingBehavior ('steer' or "
                                        "'followUp') to queue the message."})
        with self.main:
            self.busy = True
            self._emit({"id": rid, "type": "response", "command": "prompt", "success": True,
                        "data": {"disposition": "started"}})
            self._emit({"type": "agent_start"})
            self._message({"role": "user", "text": text})

    # ---- Pi's pieces
    def _message(self, m: dict, via: str = "message_end"):
        self.session.append(m)
        if via == "message_end":
            out = {"role": m["role"], "content": [{"type": "text", "text": m.get("text", "")}]}
            if m.get("id") is not None:
                out.update(customType=CUSTOM_TYPE, details={"ora_async_pi": {"id": m["id"]}})
            self._emit({"type": "message_start", "message": out})
            self._emit({"type": "message_end", "message": out})
        else:                                   # a boundary entry
            self._emit({"type": "entry_appended", "entry": {
                "type": "custom_message", "id": uuid.uuid4().hex[:8], "customType": CUSTOM_TYPE,
                "content": [{"type": "text", "text": m.get("text", "")}], "display": True,
                "details": {"ora_async_pi": {"id": m["id"]}}}})

    def _pull(self, phase: str) -> list:
        pid = str(uuid.uuid4())
        slot = self.pulls[pid] = {"event": threading.Event(), "value": None}
        self._emit({"type": "extension_ui_request", "id": pid, "method": "input", "title": PULL,
                    "placeholder": json.dumps({"phase": phase}), "timeout": int(self.pull_timeout_s * 1000)})
        got = slot["event"].wait(self.pull_timeout_s)
        self.pulls.pop(pid, None)
        if not got or not slot["value"]:
            return []
        reports = json.loads(slot["value"]).get("reports") or []
        self.log.append((time.time(), f"pull {phase}: {[r['id'] for r in reports]}"))
        if self.lose_next_pull and reports:
            self.lose_next_pull = False
            self.log.append((time.time(), f"lost pull {phase}"))
            return []
        return reports

    def _command(self, rid, args=""):
        with self.main:
            if self.busy:
                self._emit({"id": rid, "type": "response", "command": "prompt", "success": True,
                            "data": {"disposition": "handled"}})
                return
            reports = self._pull("idle")
            for r in reports[:-1]:
                self._message({"role": "custom", "text": r["text"], "id": r["id"]})
            start = bool(reports) or args == "resume"
            held = self.hold_agent_start is not None and start
            if start:
                self.busy = True
                if held:                        # the turn's start comes late: everything else first
                    if reports:
                        self._message({"role": "custom", "text": reports[-1]["text"], "id": reports[-1]["id"]})
                    self._emit({"id": rid, "type": "response", "command": "prompt", "success": True,
                                "data": {"disposition": "handled"}})
                    self.hold_agent_start.wait(30)
                    self._emit({"type": "agent_start"})
                else:
                    self._emit({"type": "agent_start"})
                    if reports:
                        last = reports[-1]
                        self._message({"role": "custom", "text": last["text"], "id": last["id"]})
                if not reports:
                    self.resumes += 1
                    self._message({"role": "custom", "text": "[harness] resume"})
            if not held:
                self._emit({"id": rid, "type": "response", "command": "prompt", "success": True,
                            "data": {"disposition": "handled"}})
        if start and self.auto:
            while self.call(tool=False):
                pass
            self.finish()

    # ---- the test's steps (each one of Pi's own moments)
    def call(self, tool: bool = False, during=None) -> bool:
        """One model call: its request, `during()` while the model generates (or the tool runs), the reply, its
        turn_end. Returns whether the run goes on (a tool call, or reports handed over at turn_end)."""
        with self.main:
            self.requests.append([dict(m) for m in self.session])
            self._emit({"type": "extension_ui_request", "id": str(uuid.uuid4()), "method": "notify",   # pi_context.js
                        "message": "ora-async-pi:request " + json.dumps({"seq": len(self.requests)}),
                        "notifyType": "info"})
            if during is not None:
                during()
            # an abort while the model generates ends the reply ("aborted"); while a tool runs, the reply had
            # finished (toolUse) and the tool's result says it was aborted
            stop = "aborted" if (self.aborted and not tool) else ("toolUse" if tool else "stop")
            self._message({"role": "assistant", "text": f"reply {len(self.requests)}", "stop": stop})
            if stop == "toolUse":
                self._message({"role": "toolResult", "text": "Command aborted" if self.aborted else "tool output"})
            self._emit({"type": "turn_end", "message": {"role": "assistant", "stopReason": stop}})
            if stop == "aborted" or self.aborted:     # pi_reports.js: nothing at the turn_end of an aborted run
                return False
            reports = self._pull("turn_end")
            for r in reports:
                self._message({"role": "custom", "text": r["text"], "id": r["id"]}, via="entry")
            if reports and self.abort_after_hand_over:
                self.abort_after_hand_over, self.aborted = False, True
                self.log.append((time.time(), "aborted after a hand-over"))
                return False                     # the next request is cut off before it is sent
            return stop == "toolUse" or bool(reports)

    def finish(self, between=None, settling=None):
        """The run's end: agent_end, `between()` (after agent_end, before Pi's last check), agent_before_settle (a
        completed run: reports there get one more model call), `settling()`, agent_settled."""
        with self.main:
            while True:
                aborted = self.aborted
                self._emit({"type": "agent_end"})
                if between is not None:
                    between()
                    between = None
                time.sleep(self.settle_s)
                if aborted:
                    break
                reports = self._pull("before_settle")
                if not reports:
                    break
                for r in reports:
                    self._message({"role": "custom", "text": r["text"], "id": r["id"]}, via="entry")
                self._emit({"type": "agent_start"})
                self.call(tool=False)
            if settling is not None:
                settling()
            self.busy, self.aborted = False, False
            self._emit({"type": "agent_settled", "aborted": aborted})

    def run(self, calls: list):
        """A whole run's model calls after a prompt: calls is a list of (tool, during) pairs; more calls follow
        (no tool) while the run goes on; then finish."""
        goes_on = True
        for tool, during in calls:
            goes_on = self.call(tool=tool, during=during)
        while goes_on:
            goes_on = self.call(tool=False)
        self.finish()

    # ---- a Popen's face
    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        t0 = time.time()
        while self.returncode is None and (timeout is None or time.time() - t0 < timeout):
            time.sleep(0.01)
        return self.returncode

    def join_workers(self, timeout: float = 10.0):
        for w in list(self.workers):
            w.join(timeout)

    def delivered_ids(self) -> list:
        """The report ids in the session, in order (each once if nothing was given twice)."""
        return [m["id"] for m in self.session if m.get("id") is not None]
