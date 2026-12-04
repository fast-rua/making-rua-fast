"""What the status line and the footer say, folded from the UI operations as they are shown (tui/adapter.py): the
model calls and tokens, the robot commands, and what the agent is doing now (thinking, a tool, idle), with the time it
has been at it. The same fold serves a live run (the clock is now) and a replay (the clock is the replay's)."""
from __future__ import annotations


def duration(s: float | None) -> str:
    if s is None or s < 0:
        return "0s"
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{s % 3600 // 60:02d}m"


class RunState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.calls = self.requests = self.robot = self.tools = self.reports = 0
        self.tokens_in = self.tokens_out = self.context = 0
        self.last_call_s = self.request_wall = None
        self.activity, self.since, self.tool = "starting", None, None
        self.finished = None

    def apply(self, op: dict):
        kind, wall = op.get("op"), op.get("wall")
        if kind == "request":
            self.requests += 1
            self.activity, self.since, self.request_wall = "thinking", wall, wall
        elif kind == "reply":
            u = op.get("usage") or {}
            self.calls += 1
            self.tokens_in += int(u.get("input") or 0) + int(u.get("cacheRead") or 0)
            self.tokens_out += int(u.get("output") or 0)
            self.context = int(u.get("input") or 0) + int(u.get("cacheRead") or 0) or self.context
            if self.request_wall is not None and wall is not None:
                self.last_call_s = wall - self.request_wall
            self.activity, self.since = "working", wall
        elif kind == "tool_start":
            self.activity, self.since, self.tool = "tool", wall, op.get("name")
        elif kind == "tool_result":
            self.tools += 1
            self.activity, self.since = "working", wall
        elif kind == "agent":
            state = op.get("state")
            if state == "idle":
                self.activity, self.since = "idle", wall
            elif state == "running" and self.activity in ("starting", "idle"):
                self.activity, self.since = "working", wall
        elif kind == "robot":
            self.robot += 1
        elif kind == "report":
            self.reports += 1
        elif kind == "finish":
            self.finished = op.get("summary")

    def status(self, now: float | None, episode: dict | None = None) -> str:
        """The line beside the spinner; "" when there is nothing to say (the episode is over)."""
        if (episode or {}).get("state") == "done":
            return ""
        took = f" · {duration(now - self.since)}" if now is not None and self.since is not None else ""
        if self.activity == "thinking":
            return f"thinking · model call {self.requests}{took}"
        if self.activity == "tool":
            return f"{self.tool or 'tool'} running{took}"
        if self.activity == "idle":
            return f"idle · waiting for a report or your message{took}"
        if self.activity == "starting":
            return "starting the episode"
        return f"working{took}"

    def footer(self, now: float | None, episode: dict, header: dict, extra: dict | None = None) -> dict:
        started = episode.get("started") or header.get("wall")
        state = episode.get("state") or "starting"
        if state == "done":
            state = f"done · {episode.get('end_reason') or '?'}"
        where = " · ".join(str(x) for x in (header.get("task"), None if header.get("seed") is None else
                                             f"seed {header['seed']}", header.get("mode")) if x)
        elapsed = now - started if now is not None and started else None
        if state.startswith("done") and episode.get("agent_wall_s") is not None:
            elapsed = min(elapsed if elapsed is not None else 1e18, episode["agent_wall_s"])   # it stopped there
        return {"op": "footer", "where": where, "state": state,
                "elapsed": duration(elapsed) if elapsed is not None else None,
                "budget": duration(episode["wall_s"]) if episode.get("wall_s") else None,
                "calls": self.calls, "tokens_in": self.tokens_in, "tokens_out": self.tokens_out,
                "context": self.context, "last_call_s": self.last_call_s, "robot": self.robot,
                "model": header.get("model"), "effort": header.get("effort"), **(extra or {})}
