"""A replay's clock: a finished run's UI operations released as the replay clock passes their recorded times, at a
speed, with pause, seek and a jump to the next event. Gaps with nothing to show longer than max_gap recorded seconds
are cut to max_gap (the agent waited on a long motion or a slow model call), so a replay keeps moving; the clock then
jumps, and the footer's time stays the recorded one."""
from __future__ import annotations

import time


class Replay:
    def __init__(self, ops: list, t0: float | None = None, speed: float = 1.0, max_gap: float | None = 5.0,
                 now=time.monotonic):
        self.ops, self.now = ops, now
        walls = [o.get("wall") for o in ops]
        first = next((w for w in walls if w is not None), 0.0)
        self.t0 = t0 if t0 is not None else first
        self.ts, prev = [], 0.0
        for w in walls:                                  # a line without a time keeps the one before it
            prev = max(prev, w - self.t0) if w is not None else prev
            self.ts.append(prev)
        self.i, self.clock, self.speed, self.max_gap, self.paused = 0, 0.0, speed, max_gap, False
        self.last = now()

    @property
    def done(self) -> bool:
        return self.i >= len(self.ops)

    @property
    def total(self) -> float:
        return self.ts[-1] if self.ts else 0.0

    def _release(self, upto: float) -> list:
        out = []
        while self.i < len(self.ops) and self.ts[self.i] <= upto + 1e-9:
            out.append(self.ops[self.i])
            self.i += 1
        return out

    def _advance(self):
        n = self.now()
        dt, self.last = n - self.last, n
        if self.speed <= 0:
            self.clock = self.total
        elif not self.paused:
            self.clock = min(self.clock + dt * self.speed, self.total)
            if self.max_gap is not None and self.i < len(self.ts) and self.ts[self.i] - self.clock > self.max_gap:
                self.clock = self.ts[self.i] - self.max_gap

    def tick(self) -> list:
        """The operations due now (speed 0: all of them at once)."""
        self._advance()
        return self._release(float("inf") if self.speed <= 0 else self.clock)

    def next(self) -> list:
        """Jump to the next event: it and those at the same time, now."""
        if self.done:
            return []
        self.clock = max(self.clock, self.ts[self.i])
        self.last = self.now()
        return self._release(self.clock)

    def seek(self, t: float) -> tuple:
        """To t recorded seconds: (rewound, ops). Back: from the start again (the caller clears the screen first);
        forward: what lies between, at once."""
        t = max(0.0, min(float(t), self.total))
        rewound = t < self.clock
        if rewound:
            self.i = 0
        self.clock, self.last = t, self.now()
        return rewound, self._release(t)

    def set_speed(self, speed: float):
        self._advance()                                  # the time so far at the old speed
        self.speed = speed

    def toggle(self) -> bool:
        self._advance()
        self.paused = not self.paused
        return self.paused

    def status(self) -> dict:
        return {"clock": round(self.clock, 1), "total": round(self.total, 1), "speed": self.speed,
                "paused": self.paused, "done": self.done}
