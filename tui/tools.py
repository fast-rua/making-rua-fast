"""The agent's tools as the terminal UI shows them: one short typed line per vision call (RUN/vision/calls.jsonl), robot
command (robotd's request log: its spec and result) and kernel action event (RUN/workspace/.robot/events/queue.jsonl),
placed by time inside the bash call it happened in, or in the kernel action whose connection sent it. Read only, from
records that exist for other reasons: nothing the model sees changes (docs/TUI.md, "The agent's tools").

Operations (tui/adapter.py emits them, tui/presentation.mjs draws them):
- tool_event {id, t, kind, text, level}: inside bash call `id` (t: when it started; wall: when its record was written);
- action {action, name, event, text, level}: a kernel action's own lines: started opens its block; ended, dropped and
  stop close or mark it; queued is a tool_event of the call that queued it;
- action_event {action, t, kind, text, level}: inside the block of kernel action `action` (its robot commands, pushes);
- event {t, kind, text, level}: one that happened in neither (another program's command, a flush of the queue).
level: None, "warning" (a refusal, a fence or guard, a timeout, a stop) or "error" (a fault, an abort, a failed call)."""
from __future__ import annotations

KERNEL_ACTIONS = "kernel-actions"          # robot/kernel.py: the connection its actions' robot calls go through
VISION_NOUN = {"ground": "region", "segment": "mask", "grasps": "grasp"}
WARN_WORDS = ("fence", "separation", "guard", "refus", "overload", "unreachable", "limit")


def _ms(ms) -> str:
    try:
        ms = float(ms)
    except (TypeError, ValueError):
        return "?"
    return f"{ms:.0f} ms" if ms < 1000 else f"{ms / 1000:.1f} s"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _short(text, n: int = 90) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n - 1] + "…"


def _dist(m) -> str | None:
    try:
        m = float(m)
    except (TypeError, ValueError):
        return None
    return f"{m * 100:.1f} cm" if m >= 0.01 else f"{m * 1000:.0f} mm"


def vision_line(rec: dict) -> dict | None:
    """A vision call: `👁 vision.ground "blue bowl" → 2 regions · 116 ms`."""
    op = rec.get("op")
    if op not in VISION_NOUN:
        return None
    p = rec.get("params") or {}
    what = f' "{_short(p.get("text"), 40)}"' if p.get("text") else \
        f" {_plural(len(p['points_uv']), 'point')}" if isinstance(p.get("points_uv"), list) else ""
    head = f"👁 vision.{op}{what}"
    if not rec.get("ok", True):
        err = rec.get("error") or {}
        return {"kind": "vision", "level": "error",
                "text": f"{head} ✗ {err.get('code') or 'error'}: {_short(err.get('message'), 70)} · {_ms(rec.get('dur_ms'))}"}
    n = int(rec.get("returned") or 0)
    return {"kind": "vision", "level": None, "text": f"{head} → {_plural(n, VISION_NOUN[op])} · {_ms(rec.get('dur_ms'))}"}


def _arms(spec: dict) -> list:
    for key in ("ee", "name"):
        v = spec.get(key)
        if v:
            return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]
    joints = spec.get("joints")
    if isinstance(joints, list) and joints and all(isinstance(j, str) for j in joints):
        return list(dict.fromkeys(j.split("_joint")[0] for j in joints))
    return ["?"]


def _outcome(res: dict, spec: dict) -> tuple:
    status, reason = res.get("status"), str(res.get("reason") or "")
    if status == "done":
        return reason or "done", None
    if status == "stopped":
        if reason in ("stop", "operator park", "client_disconnected"):
            return f"stopped: {reason}", "warning"
        return f"until {reason}", None                    # its own until= fired: what it asked for
    if status == "replaced":
        return "replaced", None
    if status == "timeout":
        return "timeout", "warning"
    level = "warning" if any(w in reason for w in WARN_WORDS) else "error"
    return f"{status}: {_short(reason, 60)}", level


def command_line(spec: dict, rep: dict) -> dict | None:
    """A robot command and how it ended: `🦾 left move_to · 12.6 cm line · 4.0 s · reached`,
    `✋ left gripper → 40 mm · stalled · 0.9 s`; a refusal or a fault highlighted."""
    op = spec.get("op")
    if not op:
        return None
    arms = _arms(spec)
    arm = "+".join(arms)
    grip = op == "gripper"
    if grip:
        try:
            head = f"✋ {arm} gripper → {float(spec.get('width')) * 1000:.0f} mm"
        except (TypeError, ValueError):
            head = f"✋ {arm} gripper"
    else:
        head = f"🦾 {arm} {op}"
    kind = "grip" if grip else "robot"
    if not rep.get("ok", True):
        err = rep.get("error") or {}
        etype = err.get("type") or "error"
        level = "error" if etype == "Fault" else "warning"
        return {"kind": kind, "level": level, "text": f"{head} ✗ {etype}: {_short(err.get('message'), 80)}"}
    res = rep.get("result")
    if not isinstance(res, dict) or "status" not in res:
        return None                                       # wait=False: its end comes with a later wait
    outcome, level = _outcome(res, spec)
    dur = res.get("duration")
    dur = f"{float(dur):.1f} s" if isinstance(dur, (int, float)) else None
    if grip:
        parts = [head, outcome, dur]
    else:
        moved = ((res.get("at") or {}).get("travel") or {})
        travel = max((moved[a] for a in arms if isinstance(moved.get(a), (int, float))), default=None)
        how = "joints" if spec.get("joints") and op == "move_to" else "line" if spec.get("line") else None
        if op == "follow" and isinstance(spec.get("points"), list):
            how = _plural(len(spec["points"]), "point")
        dist = " ".join(x for x in (_dist(travel), how) if x)
        parts = [head, dist or None, dur, outcome]
    return {"kind": kind, "level": level, "text": " · ".join(p for p in parts if p)}


class Places:
    """When each bash call ran and each kernel action ran, to put a record in the one it happened in."""

    def __init__(self):
        self.calls = {}                                   # call id -> [start, end or None]
        self.actions = {}                                 # action id -> [start, end or None, name]

    def call_started(self, cid, wall):
        if cid is not None and wall is not None:
            self.calls[cid] = [float(wall), None]

    def call_ended(self, cid, wall):
        if cid in self.calls and wall is not None:
            self.calls[cid][1] = float(wall)

    def call_at(self, t: float):
        best = None
        for cid, (t0, t1) in self.calls.items():
            if t0 <= t + 0.05 and (t1 is None or t <= t1 + 0.05) and (best is None or t0 > best[1]):
                best = (cid, t0)
        return best[0] if best else None

    def action_at(self, t: float):
        best = None
        for aid, (t0, t1, _) in self.actions.items():
            if t0 <= t + 0.05 and (t1 is None or t <= t1 + 0.05) and (best is None or t0 > best[1]):
                best = (aid, t0)
        return best[0] if best else None


class Tools:
    """The three records -> typed operations (see the module's docstring)."""

    def __init__(self):
        self.places = Places()
        self.clients = {}                                 # robotd client id -> its hello's name
        self.pending = {}                                 # command id (wait=False) -> (spec, start, client)
        self.names = {}                                   # action id -> name

    def _put(self, line: dict | None, start: float, end: float, client=None) -> list:
        if line is None:
            return []
        if client is not None and self.clients.get(client) == KERNEL_ACTIONS:
            aid = self.places.action_at(start)
            if aid is not None:
                return [{"op": "action_event", "wall": end, "t": start, "action": aid, **line}]
        cid = self.places.call_at(start)
        if cid is not None:
            return [{"op": "tool_event", "wall": end, "t": start, "id": cid, **line}]
        aid = self.places.action_at(start)
        if aid is not None:
            return [{"op": "action_event", "wall": end, "t": start, "action": aid, **line}]
        return [{"op": "event", "wall": end, "t": start, **line}]

    def vision(self, rec: dict) -> list:
        t0 = rec.get("t")
        if not isinstance(t0, (int, float)):
            return []
        end = t0 + float(rec.get("dur_ms") or 0.0) / 1000.0
        return self._put(vision_line(rec), float(t0), end)

    def robot(self, rec: dict) -> list:
        req, rep, wall = rec.get("req") or {}, rec.get("rep") or {}, rec.get("wall")
        if not isinstance(wall, (int, float)):
            return []
        start = wall - float(rec.get("dur_s") or 0.0)
        client = rec.get("client")
        if req.get("op") == "hello":
            name = req.get("client")
            if client is not None and name:
                self.clients[client] = str(name)
            return []
        if req.get("op") == "command":
            spec = req.get("spec") or {}
            res = rep.get("result") if isinstance(rep.get("result"), dict) else {}
            if rep.get("ok", True) and "status" not in res and res.get("id") is not None:
                self.pending[res["id"]] = (spec, start, client)
                return []
            return self._put(command_line(spec, rep), start, wall, client)
        if req.get("op") == "wait":
            res = rep.get("result") if isinstance(rep.get("result"), dict) else {}
            first = self.pending.get(req.get("id"))
            if first is None or res.get("status") in (None, "running"):
                return []
            spec, t0, client = self.pending.pop(req.get("id"))
            return self._put(command_line(spec, rep), t0, wall, client)
        return []

    def queue(self, rec: dict) -> list:
        """A kernel action's queue event."""
        ev, wall, aid = rec.get("event"), rec.get("wall"), rec.get("id")
        if not isinstance(wall, (int, float)):
            return []
        name = rec.get("name") or self.names.get(aid) or "?"
        if aid is not None:
            self.names[aid] = name
        waiting = [w for w in rec.get("waiting") or () if w != aid]
        if ev == "queued":
            behind = rec.get("behind")
            text = f"⧗ kernel.queue #{aid} {name}" + (f" · behind #{behind} {self.names.get(behind, '')}".rstrip()
                                                       if behind is not None else "")
            pos = (rec.get("waiting") or []).index(aid) + 1 if aid in (rec.get("waiting") or []) else None
            if pos:
                text += f" · {pos}{'st' if pos == 1 else 'nd' if pos == 2 else 'rd' if pos == 3 else 'th'} in line"
            return self._put({"kind": "action", "level": None, "text": text}, wall, wall)
        if ev == "started":
            self.places.actions[aid] = [float(wall), None, name]
            return [{"op": "action", "wall": wall, "action": aid, "name": name, "event": "started", "level": None,
                     "text": f"action #{aid} {name}" + (f" · {len(waiting)} waiting" if waiting else "")}]
        if ev == "ended":
            if aid in self.places.actions:
                self.places.actions[aid][1] = float(rec.get("t1") or wall)
            n = rec.get("commands")
            return [{"op": "action", "wall": wall, "action": aid, "name": name, "event": "ended",
                     "level": None if rec.get("ok") else "error",
                     "text": _short(rec.get("status") or "ended", 110)
                     + (f" · {_plural(int(n), 'robot command')}" if isinstance(n, int) else "")}]
        if ev in ("dropped", "stop"):
            return [{"op": "action", "wall": wall, "action": aid, "name": name, "event": ev, "level": "warning",
                     "text": f"{'✗ dropped' if ev == 'dropped' else '■ stop'} #{aid} {name}: {_short(rec.get('why'), 80)}"}]
        if ev == "push":
            line = {"kind": "action", "level": None,
                    "text": f"📨 kernel.push {rec.get('number')}" + (f" · {_plural(int(rec['images']), 'image')}"
                                                                     if rec.get("images") else "")}
            if aid in self.places.actions:
                return [{"op": "action_event", "wall": wall, "t": wall, "action": aid, **line}]
            return self._put(line, wall, wall)
        if ev == "flushed":
            dropped = ", ".join(str(x) for x in rec.get("dropped") or ())
            return [{"op": "event", "wall": wall, "t": wall, "kind": "action", "level": "warning",
                     "text": f"✗ queue flushed: {_short(rec.get('why'), 60)}" + (f" · dropped {dropped}" if dropped
                                                                                  else "")}]
        return []
